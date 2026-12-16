"""Admin routes for RAG corpus management: documents, folders, reindex, corpora.

Document and folder operations live in ``core.rag.documents``; every error
they can raise is defined in ``core.rag.admin``, which also owns the corpus
lock and the reindexation/copy lifecycle. Every route requires the admin
bearer token (``require_admin``). Business errors raised by ``core.rag.admin``
are mapped to HTTP status codes by the ``_rag_admin_errors`` context manager:
ValidationError → 400, NotFoundError → 404, ConflictError → 409,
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

from contextlib import contextmanager
from typing import Iterator, Literal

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


@contextmanager
def _rag_admin_errors() -> Iterator[None]:
    """Map ``core.rag.admin`` business errors to HTTP responses around a call.

    Usable around both synchronous and awaited calls; the enclosed block runs
    inside ``storage_errors()``. The mapping order matters: the admin errors
    are caught before ``storage_errors()`` sees them, so
    ``ContextUnavailableError`` (a ``RuntimeError`` subclass) becomes a 503
    with a fixed message instead of a logged 500.
    """
    with storage_errors():
        try:
            yield
        except admin.ValidationError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except admin.NotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except admin.ConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except admin.SharedProfileError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except admin.SizeExceededError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except admin.ContextUnavailableError as error:
            raise HTTPException(
                status_code=503, detail="RAG context unavailable."
            ) from error


def _iter_upload_chunks(upload: UploadFile) -> Iterator[bytes]:
    while True:
        chunk = upload.file.read(documents.CHUNK_SIZE)
        if not chunk:
            break
        yield chunk


@admin_rag_router.get("/{profil}/documents")
def admin_list_documents(profil: str, scope: Literal["used", "own"] = "used") -> dict:
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return documents.list_documents(profil, d1, d2, own=scope == "own")


@admin_rag_router.post("/{profil}/documents", status_code=201)
def admin_add_document(
    profil: str, file: UploadFile = File(...), scope: Literal["used", "own"] = "used"
) -> dict:
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return documents.add_document(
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
) -> dict:
    d1, d2 = _rag_dirs()
    if new_path:
        new_filename = new_path
    elif file.filename:
        parent = "/".join(path.split("/")[:-1])
        base = file.filename.split("/")[-1]
        new_filename = f"{parent}/{base}" if parent else base
    else:
        new_filename = path
    with _rag_admin_errors():
        return documents.replace_document(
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
) -> dict:
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        documents.delete_document(profil, d1, d2, path, own=scope == "own")
    return {"deleted": path}


@admin_rag_router.put("/{profil}/documents/{filename}", include_in_schema=False)
def admin_replace_document_legacy(
    profil: str,
    filename: str,
    file: UploadFile = File(...),
    scope: Literal["used", "own"] = "used",
) -> dict:
    """Keep the historical single-file URL using the same replacement rules."""
    return admin_replace_document(profil, file, filename, None, scope)


@admin_rag_router.delete("/{profil}/documents/{filename}", include_in_schema=False)
def admin_delete_document_legacy(
    profil: str, filename: str, scope: Literal["used", "own"] = "used"
) -> dict:
    """Keep the historical single-file URL without duplicating CRUD logic."""
    return admin_delete_document(profil, filename, scope)


@admin_rag_router.post("/{profil}/documents/move")
def admin_move_document(
    profil: str,
    payload: MoveDocumentRequest = Body(...),
    scope: Literal["used", "own"] = "used",
) -> dict:
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return documents.move_document(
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
) -> dict:
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return documents.create_folder(profil, d1, d2, payload.path, own=scope == "own")


@admin_rag_router.delete("/{profil}/folders")
def admin_delete_folder(
    profil: str, path: str = Query(...), scope: Literal["used", "own"] = "used"
) -> dict:
    """Delete a folder and all of its contents.

    Raises:
        HTTPException: 404 when the folder does not exist; 400 when
            ``path`` is not a folder; 403 when the profile shares another
            corpus; 409 while the corpus is locked.
    """
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        documents.delete_folder(profil, d1, d2, path, own=scope == "own")
    return {"deleted": path}


@admin_rag_router.post("/{profil}/reindex", status_code=202)
async def admin_trigger_reindex(
    profil: str,
    scope: Literal["used", "own"] = "used",
    body: ReindexRequest | None = None,
) -> dict:
    """Start a background reindexation and answer 202 immediately.

    The response carries the temporary table being built; read the outcome
    through GET ``/{profil}/reindex/status``.

    Raises:
        HTTPException: 409 when the context is already RUNNING or its
            corpus is locked by another operation; 403 when the profile
            shares another corpus.
    """
    d1, d2 = _rag_dirs()
    options = {"embedding_model": body.model} if body else {}
    with _rag_admin_errors():
        return await admin.trigger_reindex(
            profil, d1, d2, own=scope == "own", **options
        )


@admin_rag_router.get("/{profil}/reindex/status")
def admin_reindex_status(profil: str, scope: Literal["used", "own"] = "used") -> dict:
    """Read the persisted reindexation outcome for the context.

    Reads on a shared corpus succeed.

    Returns:
        IDLE, RUNNING, SUCCESS or FAILED with timing, error details and
        the ``shared`` flag.
    """
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return admin.get_reindex_status(profil, d1, d2, own=scope == "own")


@admin_rag_router.get("/corpora")
def admin_list_corpora() -> dict:
    """List every permanent corpus (name and owner only, no deployment paths)."""
    with _rag_admin_errors():
        return admin.list_corpora()


@admin_rag_router.get("/{profil}/corpus")
def admin_corpus_info(profil: str, scope: Literal["used", "own"] = "used") -> dict:
    """Describe the corpus in effect: directory state, index state, shared flag."""
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return admin.corpus_info(profil, d1, d2, own=scope == "own")


@admin_rag_router.patch("/{profil}/corpus")
def admin_rename_corpus(profil: str, body: RenameCorpusRequest) -> dict:
    """Rename the permanent corpus display name; 404 when the owner is unknown."""
    with _rag_admin_errors():
        return admin.rename_corpus(profil, body.display_name)


@admin_rag_router.post("/{profil}/corpus", status_code=201)
def admin_initialize_corpus(profil: str) -> dict:
    """Create the profile's own corpus directory; 409 when the corpus is locked."""
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return admin.initialize_corpus(profil, d1, d2)


@admin_rag_router.post("/{profil}/corpus/copy", status_code=202)
async def admin_copy_corpus(profil: str, body: CopyCorpusRequest) -> dict:
    """Start a background copy of another corpus into the profile's own corpus.

    Answers 202 after scheduling the background task.

    Raises:
        HTTPException: 409 when source and destination are the same, either
            corpus is locked, or the destination already has documents, an
            index pointer, or index data.
    """
    d1, d2 = _rag_dirs()
    with _rag_admin_errors():
        return await admin.copy_corpus(
            profil,
            d1,
            d2,
            body.source_owner_id,
            body.display_name,
        )
