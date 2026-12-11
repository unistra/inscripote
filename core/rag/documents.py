"""File and folder operations on a corpus: list, upload, replace, delete,
move and folder management.

Upload limits and the path/filename validations live here. Governance
primitives shared with the reindexation and corpus-copy lifecycle stay in
``core.rag.admin``: error classes, the corpus lock registry, context
resolution (``resolve_profile``/``_resolve_context``), the copy-readability
check and the temporary-upload marker. The dependency is one way:
``documents`` imports ``admin``, never the reverse.
"""

import os
import shutil
import uuid
from pathlib import Path

from core.rag.admin import (
    ConflictError,
    NotFoundError,
    SharedProfileError,
    SizeExceededError,
    ValidationError,
    _corpus_lock,
    _ensure_copy_readable,
    _is_temporary,
    _resolve_context,
    resolve_profile,
)
from shared.settings import upload_limit_mb

ALLOWED_EXTENSIONS = {".txt", ".md", ".rst", ".pdf", ".docx", ".xlsx", ".xls"}
MAX_UPLOAD_SIZE_MB = upload_limit_mb()
MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
CHUNK_SIZE = 8192


def _validate_filename(filename: str) -> None:
    if not filename:
        raise ValidationError("Filename is empty.")
    if "\\" in filename:
        raise ValidationError("Filename contains a backslash.")
    if os.path.isabs(filename):
        raise ValidationError("Filename is an absolute path.")
    segments = filename.split("/")
    if any(seg in (".", "..") for seg in segments):
        raise ValidationError("Filename contains a path traversal.")
    if any(not seg for seg in segments):
        raise ValidationError("Filename contains empty path segments.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(f"Extension '{ext}' is not allowed.")
    if any(ord(c) < 32 for c in filename):
        raise ValidationError("Filename contains non-printable characters.")


def _ensure_within(docs_dir: Path, target: Path) -> None:
    resolved_dir = docs_dir.resolve()
    resolved_target = target.resolve()
    if not str(resolved_target).startswith(str(resolved_dir) + os.sep):
        raise ValidationError("Path escapes the documents directory.")


def _ensure_regular_file(target: Path) -> None:
    if target.is_symlink():
        raise ValidationError("Target is a symlink.")
    if not target.is_file():
        raise ValidationError("Target is not a regular file.")


def list_documents(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, *, own: bool = False
) -> dict:
    context = _resolve_context(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    _ensure_copy_readable(context.id)
    docs_dir, shared = context.docs_dir, context.shared
    entries: list[dict] = []
    if docs_dir.is_dir():
        for entry in sorted(docs_dir.rglob("*")):
            if entry.is_symlink():
                continue
            if _is_temporary(entry.name):
                continue
            rel_path = entry.relative_to(docs_dir).as_posix()
            if entry.is_dir():
                entries.append({"name": rel_path, "size": 0, "is_dir": True})
            elif entry.is_file():
                entries.append(
                    {"name": rel_path, "size": entry.stat().st_size, "is_dir": False}
                )
    entries.sort(key=lambda e: (e["is_dir"], e["name"]))
    return {"documents": entries, "shared": shared}


def add_document(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    filename: str,
    content_iter,
    *,
    own: bool = False,
) -> dict:
    _validate_filename(filename)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        if not docs_dir.is_dir():
            docs_dir.mkdir(parents=True, exist_ok=True)
        target = docs_dir / filename
        _ensure_within(docs_dir, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ConflictError(f"Le document '{filename}' existe déjà.")
        tmp_name = f".upload-{uuid.uuid4()}.tmp"
        tmp_path = docs_dir / tmp_name
        try:
            fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            size = 0
            with os.fdopen(fd, "wb") as f:
                for chunk in content_iter:
                    size += len(chunk)
                    if size > MAX_UPLOAD_SIZE:
                        raise SizeExceededError(
                            f"Upload exceeds {MAX_UPLOAD_SIZE_MB} MB."
                        )
                    f.write(chunk)
            os.link(str(tmp_path), str(target))
        except SizeExceededError:
            raise
        except FileExistsError:
            raise ConflictError(f"Le document '{filename}' existe déjà.")
        finally:
            if tmp_path.exists():
                os.unlink(str(tmp_path))
        return {"name": filename, "size": target.stat().st_size}
    finally:
        corpus_lock.release()


def replace_document(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    filename: str,
    new_filename: str,
    content_iter,
    *,
    own: bool = False,
) -> dict:
    _validate_filename(filename)
    _validate_filename(new_filename)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        source = docs_dir / filename
        _ensure_within(docs_dir, source)
        if not source.exists():
            raise NotFoundError(f"Le document '{filename}' est introuvable.")
        _ensure_regular_file(source)

        target = docs_dir / new_filename
        _ensure_within(docs_dir, target)
        target.parent.mkdir(parents=True, exist_ok=True)

        tmp_name = f".upload-{uuid.uuid4()}.tmp"
        tmp_path = docs_dir / tmp_name
        try:
            fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            size = 0
            with os.fdopen(fd, "wb") as f:
                for chunk in content_iter:
                    size += len(chunk)
                    if size > MAX_UPLOAD_SIZE:
                        raise SizeExceededError(
                            f"Upload exceeds {MAX_UPLOAD_SIZE_MB} MB."
                        )
                    f.write(chunk)
            if new_filename == filename:
                os.replace(str(tmp_path), str(target))
            else:
                if target.exists():
                    raise ConflictError(f"Le document '{new_filename}' existe déjà.")
                os.link(str(tmp_path), str(target))
                os.unlink(str(source))
        except SizeExceededError:
            raise
        except FileExistsError:
            raise ConflictError(f"Le document '{new_filename}' existe déjà.")
        finally:
            if tmp_path.exists():
                os.unlink(str(tmp_path))
        return {"name": new_filename, "size": target.stat().st_size}
    finally:
        corpus_lock.release()


def delete_document(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    filename: str,
    *,
    own: bool = False,
) -> None:
    _validate_filename(filename)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        target = docs_dir / filename
        _ensure_within(docs_dir, target)
        if not target.exists():
            raise NotFoundError(f"Document '{filename}' not found.")
        _ensure_regular_file(target)
        os.unlink(str(target))
    finally:
        corpus_lock.release()


def _validate_folder_path(path: str) -> None:
    if not path:
        raise ValidationError("Path is empty.")
    if "\\" in path:
        raise ValidationError("Path contains a backslash.")
    if os.path.isabs(path):
        raise ValidationError("Path is an absolute path.")
    segments = path.split("/")
    if any(seg in (".", "..") for seg in segments):
        raise ValidationError("Path contains a path traversal.")
    if any(not seg for seg in segments):
        raise ValidationError("Path contains empty path segments.")
    if any(ord(c) < 32 for c in path):
        raise ValidationError("Path contains non-printable characters.")


def create_folder(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, path: str, *, own: bool = False
) -> dict:
    _validate_folder_path(path)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        target = docs_dir / path
        _ensure_within(docs_dir, target)
        if target.exists():
            if target.is_file():
                raise ConflictError(f"Le chemin '{path}' est déjà un fichier.")
            return {"path": path}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir()
        return {"path": path}
    finally:
        corpus_lock.release()


def delete_folder(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, path: str, *, own: bool = False
) -> None:
    """Delete ``path`` together with everything it contains.

    Removal is recursive (``shutil.rmtree``). Symlinks inside the deleted
    folder are unlinked, never followed, so their external targets survive.
    Raises ``NotFoundError`` when the folder does not exist,
    ``ValidationError`` when ``path`` is not a folder, and ``ConflictError``
    while the corpus is locked by a copy or reindexation.
    """
    _validate_folder_path(path)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        target = docs_dir / path
        _ensure_within(docs_dir, target)
        if not target.exists():
            raise NotFoundError(f"Le dossier '{path}' est introuvable.")
        if not target.is_dir():
            raise ValidationError(f"Le chemin '{path}' n'est pas un dossier.")
        shutil.rmtree(target)
    finally:
        corpus_lock.release()


def move_document(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    old_path: str,
    new_path: str,
    *,
    own: bool = False,
) -> dict:
    _validate_filename(old_path)
    _validate_filename(new_path)
    docs_dir, shared = resolve_profile(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    if shared:
        raise SharedProfileError(
            "Profile shares another corpus; mutations are forbidden."
        )
    corpus_lock = _corpus_lock(docs_dir)
    if not corpus_lock.acquire(blocking=False):
        raise ConflictError(
            "Corpus is locked by a copy or reindexation; mutations are temporarily forbidden."
        )
    try:
        source = docs_dir / old_path
        _ensure_within(docs_dir, source)
        if not source.exists():
            raise NotFoundError(f"Le document '{old_path}' est introuvable.")
        _ensure_regular_file(source)
        target = docs_dir / new_path
        _ensure_within(docs_dir, target)
        if target.exists():
            raise ConflictError(f"Le document '{new_path}' existe déjà.")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(str(source), str(target))
        return {"name": new_path, "size": target.stat().st_size}
    finally:
        corpus_lock.release()
