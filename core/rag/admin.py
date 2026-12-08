import asyncio
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from db import config_store
from core.rag import index
from core.rag.contexts import ContextUnavailableError as ContextUnavailableError
from core.rag.contexts import context_id, resolve_profile_context
from shared.settings import upload_limit_mb
from core.async_workers import run_blocking

ALLOWED_EXTENSIONS = {".txt", ".md", ".rst", ".pdf", ".docx", ".xlsx", ".xls"}
MAX_UPLOAD_SIZE_MB = upload_limit_mb()
MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
CHUNK_SIZE = 8192

_reindex_locks: dict[str, asyncio.Lock] = {}
_reindex_tasks: dict[str, asyncio.Task] = {}
_corpus_locks: dict[str, threading.Lock] = {}
_corpus_locks_guard = threading.Lock()


class ValidationError(Exception):
    pass


class NotFoundError(Exception):
    pass


class ConflictError(Exception):
    pass


class SharedProfileError(Exception):
    pass


class SizeExceededError(Exception):
    pass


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


def _is_temporary(name: str) -> bool:
    return name.startswith(".upload-") and name.endswith(".tmp")


def resolve_profile(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, *, own: bool = False
):
    context = _resolve_context(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    _ensure_copy_readable(context.id)
    return context.docs_dir, context.shared


def _resolve_context(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, *, own: bool = False
):
    try:
        context = resolve_profile_context(
            profil, rag_docs_dir, rag_docs_dir_2, index.LANCEDB_PATH, own=own
        )
    except (KeyError, ValueError) as error:
        raise NotFoundError("Unknown profile.") from error
    return context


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


def _reindex_lock(profil: str) -> asyncio.Lock:
    """Per-context lock preventing two reindexations from starting together.

    Complements ``_corpus_lock``: this asyncio lock guards the trigger
    section only, while the corpus threading lock is held for the whole
    operation and blocks document mutations meanwhile.
    """
    if profil not in _reindex_locks:
        _reindex_locks[profil] = asyncio.Lock()
    return _reindex_locks[profil]


def _corpus_lock(docs_dir: Path) -> threading.Lock:
    """Corpus-wide lock serialising mutations against reindexation and copy.

    Keyed by the canonical directory path, so two profiles pointing at the
    same corpus share one lock. Mutations acquire it non-blocking and fail
    with ``ConflictError`` while an operation owns the corpus.
    """
    canonical = str(docs_dir.resolve())
    with _corpus_locks_guard:
        if canonical not in _corpus_locks:
            _corpus_locks[canonical] = threading.Lock()
        return _corpus_locks[canonical]


def _status_file_path(profil: str) -> Path:
    return Path(index.LANCEDB_PATH) / f"reindex_status_{context_id(profil)}.json"


def _read_status(profil: str) -> dict:
    try:
        return index.read_reindex_status(context_id(profil))
    except index.CorruptReindexStatusError as error:
        logging.error("[RAG] %s", error)
        return {
            "status": "FAILED",
            "started_at": None,
            "finished_at": None,
            "error": str(error),
            "error_code": "corrupt_status",
            "new_table": None,
        }


def _write_status(profil: str, status: dict) -> None:
    previous = _read_status(profil)
    if (
        not previous.get("last_success_at")
        and previous.get("status") == "SUCCESS"
        and previous.get("new_table")
        and previous.get("finished_at")
    ):
        previous["last_success_at"] = previous["finished_at"]
    status = {
        **{
            key: previous[key]
            for key in ("last_success_at", "indexed_fingerprint", "indexed_table")
            if key in previous
        },
        **status,
    }
    p = _status_file_path(profil)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(p))


def record_index_success(profil: str, table_name: str, fingerprint: str | None) -> None:
    """Persist a newly completed index using the corpus's existing status file.

    Called after the pointer switch, including during cancellation if the
    switch completed and the status still needs to be recorded. The
    cancellation path reads the persisted pending fingerprint when
    available. Startup recovery updates the existing status directly.
    """
    now = datetime.now(timezone.utc).isoformat()
    _write_status(
        profil,
        {
            "status": "SUCCESS",
            "started_at": _read_status(profil).get("started_at"),
            "finished_at": now,
            "error": None,
            "new_table": table_name,
            "last_success_at": now,
            "indexed_fingerprint": fingerprint,
            "indexed_table": table_name,
        },
    )


async def trigger_reindex(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    *,
    own: bool = False,
    embedding_model: str | None = None,
) -> dict:
    """Start a background reindexation and return immediately.

    Contract: ``ConflictError`` when the context is already RUNNING or its
    corpus is locked by another operation (copy or mutation). The corpus
    lock is acquired before RUNNING is written — mutations cannot slip in
    mid-flight — and the previous status is restored if startup fails before
    the task is created. The returned table name is the temporary target
    that ``_run_reindex`` will validate and publish.
    """
    docs_dir, shared = await run_blocking(
        resolve_profile, profil, rag_docs_dir, rag_docs_dir_2, own=own
    )
    if shared:
        raise SharedProfileError("Profile shares another corpus; reindex is forbidden.")
    profil = context_id(profil)
    await run_blocking(_ensure_copy_readable, profil)
    lock = _reindex_lock(profil)
    async with lock:
        previous_status = await run_blocking(_read_status, profil)
        if previous_status["status"] == "RUNNING":
            raise ConflictError("Reindexation already in progress.")
        # Réserver le corpus avant d'écrire RUNNING
        corpus_lock = _corpus_lock(docs_dir)
        if not corpus_lock.acquire(blocking=False):
            raise ConflictError("Corpus is locked by another operation.")
        table_name = None
        try:
            table_name = f"rag_profile_{profil}_reindex_{uuid.uuid4()}"
            now = datetime.now(timezone.utc).isoformat()
            status = {
                "status": "RUNNING",
                "started_at": now,
                "finished_at": None,
                "error": None,
                "new_table": table_name,
            }
            selected_model = (
                embedding_model
                or (
                    await run_blocking(config_store.get_embedding_settings, int(profil))
                ).model
            )
            default_model = (
                await run_blocking(config_store.get_embedding_settings)
            ).model
            await run_blocking(_write_status, profil, status)
            task = asyncio.create_task(
                _run_reindex(
                    profil,
                    str(docs_dir),
                    table_name,
                    corpus_lock,
                    embedding_model=(
                        selected_model
                        if embedding_model is not None
                        or selected_model != default_model
                        else None
                    ),
                )
            )
            _reindex_tasks[profil] = task
        except BaseException:
            # Restaurer le statut précédent et libérer le verrou
            try:
                await run_blocking(_write_status, profil, previous_status)
            except BaseException:
                logging.error(f"[RAG] Failed to restore status for profile {profil}")
            finally:
                corpus_lock.release()
            raise
    return {"status": "RUNNING", "started_at": now, "table": table_name}


async def _run_reindex(
    profil: str,
    docs_dir: str,
    table_name: str,
    corpus_lock: threading.Lock,
    *,
    embedding_model: str | None = None,
) -> None:
    """Run one reindexation to completion, in the background.

    Sequence: build → validate → fingerprint (persisted as
    ``pending_fingerprint`` so an interrupted publication can be completed)
    → pointer switch → SUCCESS status → old-table cleanup → delayed pending
    deletions (60 s).

    Cancellation waits for the ingestion thread, then decides from the
    pointer: if it already switched to the new table, the SUCCESS record is
    completed (publication is idempotent, only bookkeeping was lost);
    otherwise cleanup drops the temporary table only when safe, and the
    status is set to FAILED.
    The corpus lock is always released and the task untracked.
    """
    ingestion_done = threading.Event()

    def _ingest():
        try:
            if embedding_model is None:
                detected = index.build_index(table_name, docs_dir)
            else:
                detected = index.build_index(
                    table_name, docs_dir, embedding_model=embedding_model
                )
            index.validate_new_table(table_name, docs_dir)
            fingerprint = index.corpus_fingerprint(docs_dir)
            if fingerprint is None:
                raise RuntimeError(
                    "Documents changed while computing the index fingerprint."
                )
            if embedding_model is not None:
                config_store.save_embedding_settings(int(profil), detected)
            return fingerprint
        finally:
            ingestion_done.set()

    try:
        fingerprint = await run_blocking(_ingest)
        # Retain the validated manifest if publication is interrupted before SUCCESS.
        status = await run_blocking(_read_status, profil)
        status["pending_fingerprint"] = fingerprint
        await run_blocking(_write_status, profil, status)
        await index.update_pointer(profil, table_name)
        await run_blocking(record_index_success, profil, table_name, fingerprint)
        logging.info(
            f"[RAG] Reindex profile {profil}: SUCCESS, active table -> {table_name}"
        )
        try:
            await run_blocking(index.cleanup_old_tables, profil)
        except asyncio.CancelledError:
            # Keep the published success without starting new work on shutdown.
            return
        except Exception as e:
            logging.warning(
                f"[RAG] Cleanup old tables failed for profile {profil}: {e}"
            )
        current_task = asyncio.current_task()
        if current_task is None or not current_task.cancelling():
            asyncio.create_task(_delayed_pending_deletions())
    except asyncio.CancelledError:
        logging.warning(
            f"[RAG] Reindex profile {profil}: cancelled, waiting for ingestion thread"
        )
        await run_blocking(ingestion_done.wait)
        try:
            active_table = await run_blocking(index.get_active_table, profil)
        except (index.NoPointerEntryError, RuntimeError):
            active_table = None
        if active_table == table_name:
            published = await run_blocking(_read_status, profil)
            if (
                published["status"] != "SUCCESS"
                and published.get("error_code") != "corrupt_status"
            ):
                await run_blocking(
                    record_index_success,
                    profil,
                    table_name,
                    published.get("pending_fingerprint"),
                )
            logging.info(
                f"[RAG] Reindex profile {profil}: cancelled after pointer switch, "
                f"keeping SUCCESS status"
            )
        else:
            await _cleanup_temp_table(profil, table_name)
            now = datetime.now(timezone.utc).isoformat()
            await run_blocking(
                _write_status,
                profil,
                {
                    "status": "FAILED",
                    "started_at": (await run_blocking(_read_status, profil))[
                        "started_at"
                    ],
                    "finished_at": now,
                    "error": "Cancelled",
                    "new_table": table_name,
                },
            )
        raise
    except Exception as e:
        logging.error(f"[RAG] Reindex profile {profil}: FAILED: {e}")
        await _cleanup_temp_table(profil, table_name)
        now = datetime.now(timezone.utc).isoformat()
        await run_blocking(
            _write_status,
            profil,
            {
                "status": "FAILED",
                "started_at": (await run_blocking(_read_status, profil))["started_at"],
                "finished_at": now,
                "error": str(e),
                "new_table": table_name,
                **(
                    {"error_code": "embedding_detection_failed"}
                    if isinstance(e, index.EmbeddingDetectionError)
                    else {}
                ),
            },
        )
    finally:
        # Libérer le verrou de corpus après la fin de l'opération
        corpus_lock.release()
        _reindex_tasks.pop(profil, None)


async def _delayed_pending_deletions() -> None:
    """Attend 60s puis supprime les tables en attente de suppression."""
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(index.process_pending_deletions)
            if not await run_blocking(
                index._load_pending_deletes,
            ):
                return
        except Exception as e:
            logging.warning(f"[RAG] Delayed pending deletions failed: {e}")


async def _cleanup_temp_table(profil: str, table_name: str) -> None:
    await run_blocking(_cleanup_temp_table_sync, profil, table_name)


def _cleanup_temp_table_sync(profil: str, table_name: str) -> None:
    """Supprime la table temporaire uniquement si elle n'est pas la table active."""
    try:
        active_table = index.get_active_table(profil)
        if table_name != active_table:
            index.drop_table(table_name)
    except index.NoPointerEntryError:
        # A first failed index has no pointer; protect every published table and reader.
        with index.table_selection():
            active = index._active_tables()
            if (
                active is not None
                and table_name not in active
                and not index.is_table_in_use(table_name)
            ):
                index.drop_table(table_name)
    except RuntimeError:
        # An unreadable pointer cannot establish that deletion is safe.
        pass


async def wait_for_reindex_tasks() -> None:
    """Attend la fin des tâches de réindexation sans les annuler."""
    for profil, task in list(_reindex_tasks.items()):
        if not task.done():
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logging.error(f"[RAG] Reindex profile {profil}: error on shutdown: {e}")


def get_reindex_status(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, *, own: bool = False
) -> dict:
    context = _resolve_context(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    status = _read_status(context.id)
    status["shared"] = context.shared
    status.update(_corpus_index_state(context.id, context.docs_dir, status))
    return status


def recover_orphaned_status(profil: str) -> None:
    """Resolve a RUNNING status left behind by a restart, at startup.

    Two outcomes: if the pointer already references the interrupted table,
    the index is considered published and the status becomes SUCCESS (with
    the pending fingerprint when available); otherwise it becomes FAILED and
    the temporary table is dropped only when provably safe — not published,
    matching this context's reindex prefix, not in use. Interrupted copy
    operations recover through ``_recover_copy`` instead.
    """
    status_file = _status_file_path(profil)
    if not status_file.exists():
        return
    status = index.read_reindex_status(context_id(profil))
    try:
        if _recover_copy(profil, status):
            return
    except Exception:
        status.update(
            status="FAILED",
            error="Copy recovery failed; existing documents retained.",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            _write_status(profil, status)
        except Exception:
            logging.exception(
                "[RAG] Failed to save recovery error for corpus %s", profil
            )
        raise
    if status.get("status") != "RUNNING":
        return
    new_table = status.get("new_table", "")
    try:
        active_table = index.get_active_table(profil)
    except index.NoPointerEntryError:
        active_table = None
    pending_fingerprint = status.pop("pending_fingerprint", None)
    if new_table and new_table == active_table:
        logging.info(
            f"[RAG] Profile {profil}: pointer already switched to '{new_table}', "
            f"marking orphaned RUNNING as SUCCESS"
        )
        if status.get("indexed_table") != active_table:
            # The publication time is unknown; never reuse the previous table's date.
            status["last_success_at"] = status.get("finished_at")
            status["indexed_fingerprint"] = pending_fingerprint
        elif pending_fingerprint is not None:
            status["indexed_fingerprint"] = pending_fingerprint
        status["indexed_table"] = active_table
        status["status"] = "SUCCESS"
        status["error"] = None
    else:
        logging.info(
            f"[RAG] Profile {profil}: orphaned RUNNING, new_table='{new_table}' "
            f"!= active='{active_table}', marking FAILED and dropping temp table"
        )
        status["status"] = "FAILED"
        status["error"] = "Interrupted by restart"
        if new_table and new_table != active_table:
            with index.table_selection():
                published = index._active_tables()
                if (
                    published is not None
                    and new_table not in published
                    and new_table.startswith(f"rag_profile_{profil}_reindex_")
                    and not index.is_table_in_use(new_table)
                ):
                    index.drop_table(new_table)
    _write_status(profil, status)


def list_corpora() -> dict:
    """Expose names and ownership without exposing deployment paths."""
    profiles = {profile.id: profile for profile in config_store.list_profiles()}
    return {
        "corpora": [
            {
                "owner_profile_id": corpus.owner_profile_id,
                "display_name": corpus.display_name,
                "owner_label": profiles[corpus.owner_profile_id].label,
            }
            for corpus in config_store.list_corpora()
        ]
    }


def corpus_info(
    profil: str, rag_docs_dir: str, rag_docs_dir_2: str, *, own: bool = False
) -> dict:
    context = _resolve_context(profil, rag_docs_dir, rag_docs_dir_2, own=own)
    corpus = config_store.get_corpus(int(context.id))
    status = _read_status(context.id)
    return {
        "owner_profile_id": int(context.id),
        "display_name": corpus.display_name,
        "shared": context.shared,
        "initialized": context.docs_dir.is_dir(),
        **_corpus_index_state(context.id, context.docs_dir, status),
        "status": status,
    }


def _corpus_index_state(identity: str, docs_dir: Path, status: dict) -> dict:
    try:
        table = index.get_active_table(identity)
        indexed = index._table_exists(table)
    except index.NoPointerEntryError:
        table, indexed = None, False
    fingerprint = status.get("indexed_fingerprint")
    matches = indexed and status.get("indexed_table") == table
    current_fingerprint = (
        index.corpus_fingerprint(str(docs_dir))
        if matches and fingerprint is not None
        else None
    )
    dirty = (
        current_fingerprint != fingerprint if current_fingerprint is not None else None
    )
    last_success = status.get("last_success_at")
    if (
        status.get("status") == "SUCCESS"
        and status.get("new_table") == table
        and indexed
    ):
        last_success = last_success or status.get("finished_at")
    active_embedding = None
    embedding_error = None
    if table is not None and indexed:
        try:
            active_embedding = index.table_embedding_settings(table)._asdict()
        except index.IndexEmbeddingMetadataError as error:
            embedding_error = str(error)
    return {
        "indexed": indexed,
        "active_embedding": active_embedding,
        "embedding_error": embedding_error,
        "next_embedding": {
            "model": config_store.get_embedding_settings(int(identity)).model
        },
        "dirty": dirty,
        "last_success_at": last_success,
    }


def rename_corpus(profil: str, display_name: str) -> dict:
    try:
        corpus = config_store.rename_corpus(int(context_id(profil)), display_name)
    except KeyError as error:
        raise NotFoundError("Unknown corpus owner.") from error
    return {
        "owner_profile_id": corpus.owner_profile_id,
        "display_name": corpus.display_name,
    }


def initialize_corpus(profil: str, rag_docs_dir: str, rag_docs_dir_2: str) -> dict:
    context = _resolve_context(profil, rag_docs_dir, rag_docs_dir_2, own=True)
    lock = _corpus_lock(context.docs_dir)
    if not lock.acquire(blocking=False):
        raise ConflictError("Corpus is locked by another operation.")
    try:
        _ensure_copy_readable(context.id)
        context.docs_dir.mkdir(parents=True, exist_ok=True)
    finally:
        lock.release()
    return {"owner_profile_id": int(context.id), "initialized": True}


def _ensure_copy_readable(identity: str) -> None:
    status = _read_status(identity)
    if status.get("error_code") == "corrupt_status":
        raise ConflictError(status["error"])
    if status.get("operation") == "copy" and (
        status.get("phase") in ("COPYING", "INSTALLING")
        or (
            status.get("copy_token")
            and _staging_directory(identity, status["copy_token"]).exists()
        )
    ):
        raise ConflictError("Corpus copy is incomplete; retry after recovery.")


def _copy_documents(source: Path, staging: Path) -> None:
    """Copy regular originals and empty directories; never traverse links."""
    index.validate_corpus_path(str(source))
    staging.mkdir(parents=True, exist_ok=False)
    if not source.exists():
        return
    for entry in sorted(source.rglob("*")):
        if _is_temporary(entry.name):
            continue
        relative = entry.relative_to(source)
        target = staging / relative
        if entry.is_symlink():
            raise ValidationError("Corpus contains symbolic links.")
        if entry.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif entry.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry, target)
        else:
            raise ValidationError("Corpus contains a non-regular file.")


def _install_copy(staging: Path, destination: Path) -> None:
    """Publish a complete snapshot using exclusive links on the destination volume.

    Existing files are accepted only when they are links created from this exact
    snapshot. This makes crash recovery safe without overwriting unrelated files.
    """
    if not staging.is_dir():
        raise ConflictError(
            "Copy snapshot is unavailable; destination data was retained."
        )
    index.validate_corpus_path(str(staging))
    destination.mkdir(parents=True, exist_ok=True)
    for entry in destination.rglob("*"):
        if entry == staging or entry.is_relative_to(staging):
            continue
        expected = staging / entry.relative_to(destination)
        if entry.is_symlink() or not expected.exists():
            raise ConflictError(
                "Destination contains unrelated data; copy recovery refused."
            )
        if entry.is_file() and not entry.samefile(expected):
            raise ConflictError(
                "Destination contains unrelated data; copy recovery refused."
            )
    for entry in sorted(staging.rglob("*")):
        target = destination / entry.relative_to(staging)
        if entry.is_dir():
            target.mkdir(exist_ok=True)
        elif not target.exists():
            os.link(entry, target)
        elif not target.samefile(entry):
            raise ConflictError(
                "Destination contains unrelated data; copy recovery refused."
            )


def _staging_directory(identity: str, token: str) -> Path:
    if str(uuid.UUID(token)) != token:
        raise ContextUnavailableError("Invalid copy operation identity.")
    root = Path(config_store.get_corpus(int(context_id(identity))).docs_dir)
    directory = root / f".corpus-copy-{token}"
    if any(path.is_symlink() for path in (directory, *directory.parents)):
        raise ContextUnavailableError("Copy staging path is unsafe.")
    return directory


async def _wait_copy_worker(function, *args) -> None:
    """Do not release document locks while a cancelled worker is still writing."""
    await run_blocking(function, *args)


async def copy_corpus(
    profil: str,
    rag_docs_dir: str,
    rag_docs_dir_2: str,
    source_owner_id: int,
    display_name: str | None = None,
) -> dict:
    target = await run_blocking(
        _resolve_context, profil, rag_docs_dir, rag_docs_dir_2, own=True
    )
    source = await run_blocking(
        _resolve_context, str(source_owner_id), rag_docs_dir, rag_docs_dir_2, own=True
    )
    if source.id == target.id:
        raise ConflictError("Source and destination corpus must be different.")
    if display_name is not None and not display_name.strip():
        raise ValidationError("Corpus name must not be blank.")
    source_lock, target_lock = (
        _corpus_lock(source.docs_dir),
        _corpus_lock(target.docs_dir),
    )
    if not target_lock.acquire(blocking=False):
        raise ConflictError("Destination corpus is locked by another operation.")
    source_acquired = False
    previous_status = None
    try:
        if not source_lock.acquire(blocking=False):
            raise ConflictError("Source corpus is locked by another operation.")
        source_acquired = True
        await run_blocking(_ensure_copy_readable, source.id)
        await run_blocking(_ensure_copy_readable, target.id)
        if await run_blocking(
            lambda: target.docs_dir.is_dir() and any(target.docs_dir.iterdir())
        ):
            raise ConflictError(
                "Own corpus is not empty; copying cannot overwrite or merge it."
            )
        try:
            await run_blocking(index.get_active_table, target.id)
        except index.NoPointerEntryError:
            pass
        else:
            raise ConflictError("Own corpus already has an index pointer.")
        prefix = f"rag_profile_{target.id}"
        if await run_blocking(
            lambda: any(
                path.is_dir()
                and (path.stem == prefix or path.stem.startswith(f"{prefix}_reindex_"))
                for path in Path(index.LANCEDB_PATH).glob(f"{prefix}*.lance")
            )
        ):
            raise ConflictError("Own corpus already has index data.")
        token = str(uuid.uuid4())
        staging = await run_blocking(_staging_directory, target.id, token)
        status = {
            "status": "RUNNING",
            "operation": "copy",
            "phase": "COPYING",
            "copy_token": token,
            "source_owner_id": int(source.id),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "error": None,
            "new_table": None,
            "display_name": display_name
            if display_name is not None
            else f"Copie de {(await run_blocking(config_store.get_corpus, source_owner_id)).display_name}",
        }
        previous_status = await run_blocking(_read_status, target.id)
        await run_blocking(_write_status, target.id, status)
        task = asyncio.create_task(
            _run_copy(
                target.id,
                source.docs_dir,
                target.docs_dir,
                staging,
                source_lock,
                target_lock,
            )
        )
        _reindex_tasks[target.id] = task
    except BaseException:
        try:
            if previous_status is not None:
                await run_blocking(_write_status, target.id, previous_status)
        finally:
            if source_acquired:
                source_lock.release()
            target_lock.release()
        raise
    return status


async def _run_copy(
    identity: str,
    source: Path,
    destination: Path,
    staging: Path,
    source_lock: threading.Lock,
    target_lock: threading.Lock,
) -> None:
    handed_to_reindex = False
    try:
        try:
            await _wait_copy_worker(_copy_documents, source, staging)
        finally:
            source_lock.release()
        status = await run_blocking(_read_status, identity)
        status["phase"] = "INSTALLING"
        await run_blocking(_write_status, identity, status)
        await _wait_copy_worker(_install_copy, staging, destination)
        status["phase"] = "INDEXING"
        await run_blocking(_write_status, identity, status)
        await run_blocking(
            config_store.rename_corpus, int(identity), status["display_name"]
        )
        await run_blocking(shutil.rmtree, staging)
        if await run_blocking(index._count_corpus_files, str(destination)) == 0:
            status.update(
                status="SUCCESS",
                phase="COMPLETE",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            await run_blocking(_write_status, identity, status)
        else:
            table = f"rag_profile_{identity}_reindex_{uuid.uuid4()}"
            status["new_table"] = table
            await run_blocking(_write_status, identity, status)
            handed_to_reindex = True
            await _run_reindex(identity, str(destination), table, target_lock)
    except BaseException as error:
        status = await run_blocking(_read_status, identity)
        # Keep an interrupted installation unavailable; recovery never erases copied originals.
        status.update(
            status="FAILED",
            error="Cancelled"
            if isinstance(error, asyncio.CancelledError)
            else str(error),
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        await run_blocking(_write_status, identity, status)
        if status.get("phase") == "COPYING" and await run_blocking(staging.exists):
            await run_blocking(shutil.rmtree, staging)
            status["phase"] = "COPY_FAILED"
            await run_blocking(_write_status, identity, status)
        if isinstance(error, asyncio.CancelledError):
            raise
    finally:
        if not handed_to_reindex:
            target_lock.release()
            _reindex_tasks.pop(identity, None)


def _recover_copy(profil: str, status: dict) -> bool:
    """Complete a verified snapshot after interruption; never remove destination data."""
    if status.get("operation") != "copy":
        return False
    phase = status.get("phase")
    if phase not in ("COPYING", "INSTALLING", "INDEXING"):
        return False
    staging = _staging_directory(profil, status["copy_token"])
    if phase == "INDEXING" and not staging.exists():
        return False
    if phase == "COPYING":
        if staging.exists():
            shutil.rmtree(staging)
        status.update(
            status="FAILED",
            phase="COPY_FAILED",
            error="Copy interrupted before snapshot completed",
        )
    else:
        destination = Path(config_store.get_corpus(int(profil)).docs_dir)
        _install_copy(staging, destination)
        status.update(
            status="FAILED",
            phase="INDEXING",
            error="Documents recovered; run reindexation to build the index",
        )
        _write_status(profil, status)
        config_store.rename_corpus(int(profil), status["display_name"])
        shutil.rmtree(staging)
    status["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_status(profil, status)
    return True
