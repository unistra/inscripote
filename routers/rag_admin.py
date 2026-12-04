from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

import rag_admin
from admin_auth import require_admin
from routers.config_common import storage_errors

admin_rag_router = APIRouter(
    prefix="/api/admin/rag", dependencies=[Depends(require_admin)]
)


def _rag_dirs() -> tuple[str, str]:
    import os

    return os.getenv("RAG_DOCS_DIR", "./documents"), os.getenv("RAG_DOCS_DIR_2", "")


def _handle_rag_admin_errors(func, *args, **kwargs):
    with storage_errors():
        try:
            return func(*args, **kwargs)
        except rag_admin.ValidationError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except rag_admin.NotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except rag_admin.ConflictError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except rag_admin.SharedProfileError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except rag_admin.SizeExceededError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except rag_admin.ContextUnavailableError as e:
            raise HTTPException(
                status_code=503, detail="RAG context unavailable."
            ) from e


def _iter_upload_chunks(upload: UploadFile):
    while True:
        chunk = upload.file.read(rag_admin.CHUNK_SIZE)
        if not chunk:
            break
        yield chunk


class MoveDocumentRequest(BaseModel):
    from_: StrictStr
    to: StrictStr

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _rename_from(cls, data: dict) -> dict:
        if isinstance(data, dict) and "from" in data:
            data["from_"] = data.pop("from")
        return data


class CreateFolderRequest(BaseModel):
    path: StrictStr


@admin_rag_router.get("/{profil}/documents")
def admin_list_documents(profil: str, scope: Literal["used", "own"] = "used"):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        rag_admin.list_documents, profil, d1, d2, own=scope == "own"
    )


@admin_rag_router.post("/{profil}/documents", status_code=201)
def admin_add_document(
    profil: str, file: UploadFile = File(...), scope: Literal["used", "own"] = "used"
):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        rag_admin.add_document,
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
        rag_admin.replace_document,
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
        rag_admin.delete_document, profil, d1, d2, path, own=scope == "own"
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
        rag_admin.move_document,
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
        rag_admin.create_folder, profil, d1, d2, payload.path, own=scope == "own"
    )


@admin_rag_router.delete("/{profil}/folders")
def admin_delete_folder(
    profil: str, path: str = Query(...), scope: Literal["used", "own"] = "used"
):
    d1, d2 = _rag_dirs()
    _handle_rag_admin_errors(
        rag_admin.delete_folder, profil, d1, d2, path, own=scope == "own"
    )
    return {"deleted": path}


class ReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Annotated[
        str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)
    ]


@admin_rag_router.post("/{profil}/reindex", status_code=202)
async def admin_trigger_reindex(
    profil: str,
    scope: Literal["used", "own"] = "used",
    body: ReindexRequest | None = None,
):
    d1, d2 = _rag_dirs()
    options = {"embedding_model": body.model} if body else {}
    return await _handle_rag_admin_errors_async(
        rag_admin.trigger_reindex, profil, d1, d2, own=scope == "own", **options
    )


@admin_rag_router.get("/{profil}/reindex/status")
def admin_reindex_status(profil: str, scope: Literal["used", "own"] = "used"):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        rag_admin.get_reindex_status, profil, d1, d2, own=scope == "own"
    )


async def _handle_rag_admin_errors_async(func, *args, **kwargs):
    with storage_errors():
        try:
            return await func(*args, **kwargs)
        except rag_admin.ValidationError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except rag_admin.NotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except rag_admin.ConflictError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except rag_admin.SharedProfileError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except rag_admin.SizeExceededError as e:
            raise HTTPException(status_code=413, detail=str(e))
        except rag_admin.ContextUnavailableError as e:
            raise HTTPException(
                status_code=503, detail="RAG context unavailable."
            ) from e


class RenameCorpusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: StrictStr


class CopyCorpusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_owner_id: StrictInt = Field(gt=0, le=2**53 - 1)
    display_name: StrictStr | None = None


@admin_rag_router.get("/corpora")
def admin_list_corpora():
    return _handle_rag_admin_errors(rag_admin.list_corpora)


@admin_rag_router.get("/{profil}/corpus")
def admin_corpus_info(profil: str, scope: Literal["used", "own"] = "used"):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(
        rag_admin.corpus_info, profil, d1, d2, own=scope == "own"
    )


@admin_rag_router.patch("/{profil}/corpus")
def admin_rename_corpus(profil: str, body: RenameCorpusRequest):
    return _handle_rag_admin_errors(rag_admin.rename_corpus, profil, body.display_name)


@admin_rag_router.post("/{profil}/corpus", status_code=201)
def admin_initialize_corpus(profil: str):
    d1, d2 = _rag_dirs()
    return _handle_rag_admin_errors(rag_admin.initialize_corpus, profil, d1, d2)


@admin_rag_router.post("/{profil}/corpus/copy", status_code=202)
async def admin_copy_corpus(profil: str, body: CopyCorpusRequest):
    d1, d2 = _rag_dirs()
    return await _handle_rag_admin_errors_async(
        rag_admin.copy_corpus,
        profil,
        d1,
        d2,
        body.source_owner_id,
        body.display_name,
    )
