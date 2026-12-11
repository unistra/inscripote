"""Admin routes for RAG corpus management: documents, folders, reindex, corpora.

Document and folder operations live in ``core.rag.documents``; every error
they can raise is defined in ``core.rag.admin``, which also owns the corpus
lock and the reindexation/copy lifecycle. Every route requires the admin
bearer token (``require_admin``). Business errors raised by ``core.rag.admin``
are mapped to HTTP status codes by ``_handle_rag_admin_errors`` (and its
async twin): ValidationError → 400, NotFoundError → 404, ConflictError → 409,
SharedProfileError → 403, SizeExceededError → 413, ContextUnavailableError →
503; storage errors go through ``api.common.storage_errors`` (422/503/500).

The ``scope`` query parameter selects the corpus: ``used`` (default) follows
the profile's stored corpus assignment, while ``own`` selects its own
corpus. When profiles are first seeded without RAG_DOCS_DIR_2, profile 2
is assigned profile 1's corpus. Document, folder and reindex mutations on
a shared corpus are rejected with 403; reads succeed and report
``shared: true``. Corpus initialization and copy always act on the profile's
own corpus.

Reindexation is split in two: POST ``/{profil}/reindex`` starts a background
build and answers 202 with the temporary table name; GET
``/{profil}/reindex/status`` reads the persisted outcome (IDLE, RUNNING,
SUCCESS or FAILED) together with the corpus index state.
"""

from typing import Literal

from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile

from api.auth import require_admin
from api.common import storage_errors
from api.schemas.rag import (
    CopyCorpusRequest,
    CreateFolderRequest,
    MoveDocumentRequest,
    RenameCorpusRequest,
    ReindexRequest,
)
from core.rag import admin
from core.rag import documents

admin_rag_router = APIRouter(
    prefix="/api/admin/rag", dependencies=[Depends(require_admin)]
)


def _rag_dirs() -> tuple[str, str]:
    import os

    return os.getenv("RAG_DOCS_DIR", "./documents"), os.getenv("RAG_DOCS_DIR_2", "")


def _handle_rag_admin_errors(func, *args, **kwargs):
    """Map core.rag.admin errors to HTTP responses around a blocking call.

    ``_handle_rag_admin_errors_async`` is the awaitable twin with the same
    mapping; both wrap the call in ``storage_errors()``.
    """
    with storage_errors():
        try:
            return func(*args, **kwargs)
        except admin.ValidationError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except admin.NotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except admin.ConflictError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except admin.SharedProfileError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except admin.SizeExceededError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except admin.ContextUnavailableError as e:
            raise HTTPException(
                status_code=503, detail="RAG context unavailable."
            ) from e


def _iter_upload_chunks(upload: UploadFile):
    while True:
        chunk = upload.file.read(documents.CHUNK_SIZE)
        if not chunk:
            break
        yield chunk


@admin_rag_router.get("/{profil}/documents")
def admin_list_documents(profil: str, scope: Literal["used", "own"] = "used"):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        documents.list_documents, profil, d1, d2, own=scope == "own"
    )


@admin_rag_router.post("/{profil}/documents", status_code=201)
def admin_add_document(
    profil: str, file: UploadFile = File(...), scope: Literal["used", "own"] = "used"
):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        documents.add_document,
        profil,
        d1,
        d2,
        file.filename or "",
        _iter_upload_chunks(file),
        own=scope == "own",
    )


@admin_rag_router.put("/{profil}/documents")
def admin_replace_document(
    profil: str,
    file: UploadFile = File(...),
    path: str = Query(...),
    new_path: str | None = Query(None),
    scope: Literal["used", "own"] = "used",
):
    d1, d2 = _rag_dirs()
    if new_path:
        new_filename = new_path
    elif file.filename:
        parent = "/".join(path.split("/")[:-1])
        base = file.filename.split("/")[-1]
        new_filename = f"{parent}/{base}" if parent else base
    else:
        new_filename = path
    return _handle_rag_admin_errors(
        documents.replace_document,
        profil,
        d1,
        d2,
        path,
        new_filename,
        _iter_upload_chunks(file),
        own=scope == "own",
    )


@admin_rag_router.delete("/{profil}/documents")
def admin_delete_document(
    profil: str, path: str = Query(...), scope: Literal["used", "own"] = "used"
):
    d1, d2 = _rag_dirs()
    _handle_rag_admin_errors(
        documents.delete_document, profil, d1, d2, path, own=scope == "own"
    )
    return {"deleted": path}


@admin_rag_router.put("/{profil}/documents/{filename}", include_in_schema=False)
def admin_replace_document_legacy(
    profil: str,
    filename: str,
    file: UploadFile = File(...),
    scope: Literal["used", "own"] = "used",
):
    """Keep the historical single-file URL using the same replacement rules."""
    return admin_replace_document(profil, file, filename, None, scope)


@admin_rag_router.delete("/{profil}/documents/{filename}", include_in_schema=False)
def admin_delete_document_legacy(
    profil: str, filename: str, scope: Literal["used", "own"] = "used"
):
    """Keep the historical single-file URL without duplicating CRUD logic."""
    return admin_delete_document(profil, filename, scope)


@admin_rag_router.post("/{profil}/documents/move")
def admin_move_document(
    profil: str,
    payload: MoveDocumentRequest = Body(...),
    scope: Literal["used", "own"] = "used",
):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        documents.move_document,
        profil,
        d1,
        d2,
        payload.from_,
        payload.to,
        own=scope == "own",
    )


@admin_rag_router.post("/{profil}/folders", status_code=201)
def admin_create_folder(
    profil: str,
    payload: CreateFolderRequest = Body(...),
    scope: Literal["used", "own"] = "used",
):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        documents.create_folder, profil, d1, d2, payload.path, own=scope == "own"
    )


@admin_rag_router.delete("/{profil}/folders")
def admin_delete_folder(
    profil: str, path: str = Query(...), scope: Literal["used", "own"] = "used"
):
    """Delete a folder and all of its contents.

    404 when the folder does not exist, 400 when ``path`` is not a folder,
    403 when the profile shares another corpus, 409 while the corpus is
    locked.
    """
    d1, d2 = _rag_dirs()
    _handle_rag_admin_errors(
        documents.delete_folder, profil, d1, d2, path, own=scope == "own"
    )
    return {"deleted": path}


@admin_rag_router.post("/{profil}/reindex", status_code=202)
async def admin_trigger_reindex(
    profil: str,
    scope: Literal["used", "own"] = "used",
    body: ReindexRequest | None = None,
):
    """Start a background reindexation and answer 202 immediately.

    The response carries the temporary table being built. 409 when the
    context is already RUNNING or its corpus is locked by another operation;
    403 when the profile shares another corpus. Read the outcome through
    GET ``/{profil}/reindex/status``.
    """
    d1, d2 = _rag_dirs()
    options = {"embedding_model": body.model} if body else {}
    return await _handle_rag_admin_errors_async(
        admin.trigger_reindex, profil, d1, d2, own=scope == "own", **options
    )


@admin_rag_router.get("/{profil}/reindex/status")
def admin_reindex_status(profil: str, scope: Literal["used", "own"] = "used"):
    """Read the persisted reindexation outcome for the context.

    Returns IDLE, RUNNING, SUCCESS or FAILED with timing, error details and
    the ``shared`` flag; reads on a shared corpus succeed.
    """
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        admin.get_reindex_status, profil, d1, d2, own=scope == "own"
    )


async def _handle_rag_admin_errors_async(func, *args, **kwargs):
    """Awaitable twin of ``_handle_rag_admin_errors`` with the same mapping."""
    with storage_errors():
        try:
            return await func(*args, **kwargs)
        except admin.ValidationError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except admin.NotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except admin.ConflictError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except admin.SharedProfileError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except admin.SizeExceededError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except admin.ContextUnavailableError as e:
            raise HTTPException(
                status_code=503, detail="RAG context unavailable."
            ) from e


@admin_rag_router.get("/corpora")
def admin_list_corpora():
    """List every permanent corpus (name and owner only, no deployment paths)."""
    return _handle_rag_admin_errors(admin.list_corpora)


@admin_rag_router.get("/{profil}/corpus")
def admin_corpus_info(profil: str, scope: Literal["used", "own"] = "used"):
    """Describe the corpus in effect: directory state, index state, shared flag."""
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        admin.corpus_info, profil, d1, d2, own=scope == "own"
    )


@admin_rag_router.patch("/{profil}/corpus")
def admin_rename_corpus(profil: str, body: RenameCorpusRequest):
    """Rename the permanent corpus display name; 404 when the owner is unknown."""
    return _handle_rag_admin_errors(admin.rename_corpus, profil, body.display_name)


@admin_rag_router.post("/{profil}/corpus", status_code=201)
def admin_initialize_corpus(profil: str):
    """Create the profile's own corpus directory; 409 when the corpus is locked."""
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(admin.initialize_corpus, profil, d1, d2)


@admin_rag_router.post("/{profil}/corpus/copy", status_code=202)
async def admin_copy_corpus(profil: str, body: CopyCorpusRequest):
    """Start a background copy of another corpus into the profile's own corpus.

    Answers 202 after scheduling the background task. Returns 409 when
    source and destination are the same, either corpus is locked, or the
    destination already has documents, an index pointer, or index data.
    """
    d1, d2 = _rag_dirs()
    return await _handle_rag_admin_errors_async(
        admin.copy_corpus,
        profil,
        d1,
        d2,
        body.source_owner_id,
        body.display_name,
    )
