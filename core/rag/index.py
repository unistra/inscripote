"""LanceDB table management for RAG corpora: pointer, reservations, cleanup.

Lifecycle of a corpus index (orchestrated by ``core.rag.admin``):

- The pointer file ``active_index.json`` is the single source of truth for
  the active table of each context. Background reindexation publishes via
  ``update_pointer()``. Startup bootstrapping writes the pointer directly
  through the same atomic writer.
- Reindexation builds a temporary table ``rag_profile_{id}_reindex_{uuid}``,
  validates it, then switches the pointer. Readers keep serving the old
  table until that switch.
- Readers reserve the table they search with ``table_in_use()``; agent
  selection and reservation acquisition happen under ``table_selection()``.
  Reservations are process-local: run one backend process per LanceDB
  directory.
- Old tables are not dropped immediately: they are queued in
  ``pending_deletes.json`` and deleted once older than 60 seconds and no
  longer protected.
- A restart recovers interrupted operations from ``reindex_status_*.json``
  via ``recover_orphaned_status()`` (admin side).

Locking: ``_pointer_lock`` serialises ``update_pointer()`` calls within the
process. Pointer publication and cleanup share the same lock trio, taken in
this order: ``_pending_deletes_lock``, the ``pending_deletes.lock`` file
lock, then ``_in_use_lock`` — so cleanup never observes a half-published
switch.
"""

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import math
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.db.in_memory import InMemoryDb
from agno.exceptions import EmbeddingError
from agno.knowledge.content import ContentStatus
from agno.knowledge.document import Document
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.reranker.cohere import CohereReranker
from agno.vectordb.lancedb import LanceDb
from agno.vectordb.search import SearchType
from cohere import Client as CohereClient
from openai import omit
from pydantic import HttpUrl
import lancedb
import yaml

from db import config_store
from db.config_store import EmbeddingSettings
from core.rag.contexts import ContextUnavailableError, context_id
from core.async_workers import run_blocking

API_KEY = os.getenv("API_KEY")
API_BASE = os.getenv("API_BASE", "").strip()
LANCEDB_PATH = os.getenv("LANCEDB_PATH", "./lancedb")

_NO_RERANKER = config_store.RerankerSettings(False, "", 1, 1)

DOC_INCLUDE = ["*.txt", "*.md", "*.rst", "*.pdf", "*.docx", "*.xlsx", "*.xls"]

_pointer_lock = asyncio.Lock()
_pending_deletes_lock = threading.Lock()

_POINTER_FILENAME = "active_index.json"
_PENDING_DELETES_FILENAME = "pending_deletes.json"
_PENDING_DELETES_LOCK_FILENAME = "pending_deletes.lock"
_PENDING_DELETES_DELAY = 60.0

_in_use_lock = threading.RLock()
_in_use_counts: dict[str, int] = {}


@contextmanager
def table_in_use(table_name: str):
    """Reserve a table for the duration of the enclosed block.

    Counts are per table and guarded by ``_in_use_lock``; cleanup defers
    the deletion of any table with a non-zero count. Reservations are
    process-local (no cross-process signalling).
    """
    with _in_use_lock:
        _in_use_counts[table_name] = _in_use_counts.get(table_name, 0) + 1
    try:
        yield
    finally:
        with _in_use_lock:
            count = _in_use_counts.get(table_name, 0)
            if count <= 1:
                _in_use_counts.pop(table_name, None)
            else:
                _in_use_counts[table_name] = count - 1


@contextmanager
def table_selection():
    """Guard agent selection and reservation acquisition on the read path.

    Held while a reader picks the active table and enters ``table_in_use()``,
    so a reindex cannot publish (or cleanup schedule) between the two steps:
    publication needs ``_in_use_lock``, which this context manager holds.
    The reservation itself is maintained during the search by
    ``table_in_use()``.
    """
    with _in_use_lock:
        yield


def is_table_in_use(table_name: str) -> bool:
    with _in_use_lock:
        return _in_use_counts.get(table_name, 0) > 0


def in_use_tables() -> set[str]:
    with _in_use_lock:
        return {t for t, c in _in_use_counts.items() if c > 0}


class NoPointerEntryError(Exception):
    """Le profil n'a pas d'entrée dans le fichier pointeur."""


def _pointer_path() -> Path:
    return Path(LANCEDB_PATH) / _POINTER_FILENAME


def _load_pointer_raw() -> dict:
    """Lit le fichier pointeur. Lève une exception si le fichier est invalide."""
    p = _pointer_path()
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise RuntimeError(
            f"Pointer file '{p}' is invalid or unreadable: {e}. "
            f"Manual intervention required."
        ) from e
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Pointer file '{p}' must contain a JSON object, got {type(data).__name__}."
        )
    return data


def _read_pointer() -> dict:
    """Lit le pointeur et valide les entrées. Lève une exception si une entrée est malformée."""
    raw = _load_pointer_raw()
    result = {}
    for profil, entry in raw.items():
        try:
            if context_id(profil) != profil:
                raise ValueError("Noncanonical context ID.")
        except ValueError as error:
            raise RuntimeError("Invalid pointer context ID.") from error
        if (
            not isinstance(entry, dict)
            or "table" not in entry
            or not isinstance(entry["table"], str)
            or not entry["table"].strip()
        ):
            raise RuntimeError(
                f"Pointer entry for profile '{profil}' is malformed: {entry!r}. "
                f"Manual intervention required."
            )
        result[profil] = {"table": entry["table"]}
    return result


def _write_index_json(
    path: Path, value: dict | list[str | int] | EmbeddingSettings
) -> None:
    """Write JSON atomically: temp file, fsync, then rename over the target.

    A crash leaves either the previous content or the new one, never a torn
    file. Used for the pointer file and embedding metadata; pending
    deletions have their own atomic writer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4()}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_pointer_atomic(pointer: dict) -> None:
    _write_index_json(_pointer_path(), pointer)


async def update_pointer(profil: str, table: str) -> None:
    """Publish ``table`` as the active table of the context.

    ``_pointer_lock`` serialises calls within the process; the blocking body
    then takes the shared trio (``_pending_deletes_lock``, pending-deletes
    file lock, ``_in_use_lock``) in that order, so the switch is atomic with
    respect to cleanup, which reads the same trio.
    """
    profil = context_id(profil)
    async with _pointer_lock:
        await run_blocking(_update_pointer, profil, table)


def _update_pointer(profil: str, table: str) -> None:
    with _pending_deletes_lock:
        with _pending_deletes_file_lock():
            with _in_use_lock:
                pointer = _read_pointer()
                pointer[profil] = {"table": table}
                _write_pointer_atomic(pointer)
                logging.info(f"[RAG] Pointer updated: profile {profil} -> {table}")


def get_active_table(profil: str) -> str:
    profil = context_id(profil)
    pointer = _read_pointer()
    if profil not in pointer:
        raise NoPointerEntryError(
            f"Profile '{profil}' has no pointer entry. Cannot determine active table."
        )
    return pointer[profil]["table"]


def _table_exists(table_name: str) -> bool:
    conn = lancedb.connect(LANCEDB_PATH)
    return table_name in conn.list_tables().tables


def _table_row_count(table_name: str) -> int:
    conn = lancedb.connect(LANCEDB_PATH)
    if table_name not in conn.list_tables().tables:
        return -1
    return conn.open_table(table_name).count_rows()


def drop_table(table_name: str) -> None:
    conn = lancedb.connect(LANCEDB_PATH)
    if table_name in conn.list_tables().tables:
        conn.drop_table(table_name)
    _embedding_path(table_name).unlink(missing_ok=True)


def _pending_deletes_path() -> Path:
    return Path(LANCEDB_PATH) / _PENDING_DELETES_FILENAME


def _pending_deletes_lock_path() -> Path:
    return Path(LANCEDB_PATH) / _PENDING_DELETES_LOCK_FILENAME


@contextmanager
def _pending_deletes_file_lock():
    lock_path = _pending_deletes_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _load_pending_deletes() -> dict:
    p = _pending_deletes_path()
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or any(
            not isinstance(table, str)
            or not re.fullmatch(r"[\w.-]+", table)
            or type(timestamp) not in (int, float)
            or not math.isfinite(timestamp)
            or timestamp < 0
            for table, timestamp in data.items()
        ):
            raise ValueError("Invalid pending deletions")
        return data
    except (ValueError, OverflowError, OSError) as error:
        raise CorruptReindexStatusError(
            "Invalid pending deletions; cleanup suspended."
        ) from error


def _write_pending_deletes_atomic(pending: dict) -> None:
    p = _pending_deletes_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{uuid.uuid4()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(pending, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(p))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _schedule_table_deletion(table_name: str) -> None:
    """Queue a table for deferred deletion after a 60-second delay.

    Holds the pending-deletions thread and file locks while updating the
    queue. Tests use this helper to seed the queue. Production cleanup
    uses ``cleanup_old_tables()`` to reconcile the whole queue for a context.
    """
    with _pending_deletes_lock:
        with _pending_deletes_file_lock():
            pending = _load_pending_deletes()
            pending[table_name] = time.time()
            _write_pending_deletes_atomic(pending)
    logging.info(f"[RAG] Scheduled deletion of table '{table_name}' (delay: 60s)")


def _active_tables() -> set[str] | None:
    """Tables actives selon le pointeur. None si le pointeur est illisible
    (comportement sûr : ne supprimer aucune table)."""
    try:
        pointer = _read_pointer()
    except RuntimeError as e:
        logging.warning(f"[RAG] Pointer unreadable, no table will be deleted: {e}")
        return None
    return {entry["table"] for entry in pointer.values()}


def _reindexing_tables() -> set[str]:
    """Protect running contexts, including their first index without a pointer."""
    tables = set()
    for status_file in Path(LANCEDB_PATH).glob("reindex_status_*.json"):
        profil = status_file.stem.removeprefix("reindex_status_")
        try:
            if context_id(profil) != profil:
                continue
        except ValueError:
            continue
        t = _get_reindexing_table(profil)
        if t:
            tables.add(t)
    return tables


def process_pending_deletions() -> None:
    """Delete queued tables older than the delay, under the shared trio.

    Safety rules: a table that became active, or is being reindexed, leaves
    the queue instead of being deleted; a table still reserved by a request
    is deferred to a later pass; a corrupt pending file suspends cleanup
    entirely; an unreadable pointer deletes nothing. Called at startup and
    60 s after each successful reindexation.
    """
    with _pending_deletes_lock:
        with _pending_deletes_file_lock():
            with _in_use_lock:
                try:
                    pending = _load_pending_deletes()
                    reindexing = _reindexing_tables()
                except CorruptReindexStatusError as error:
                    logging.error("[RAG] %s", error)
                    return
                if not pending:
                    return
                now = time.time()
                to_delete = [
                    t for t, ts in pending.items() if now - ts >= _PENDING_DELETES_DELAY
                ]
                if not to_delete:
                    return
                active_tables = _active_tables()
                if active_tables is None:
                    return
                conn = lancedb.connect(LANCEDB_PATH)
                remaining = {}
                for table_name in to_delete:
                    if table_name in active_tables:
                        logging.warning(
                            f"[RAG] Pending table '{table_name}' is now an active table, "
                            f"removing from pending deletions"
                        )
                        continue
                    if table_name in reindexing:
                        logging.warning(
                            f"[RAG] Pending table '{table_name}' is being reindexed, "
                            f"removing from pending deletions"
                        )
                        continue
                    if is_table_in_use(table_name):
                        logging.warning(
                            f"[RAG] Pending table '{table_name}' is in use by a "
                            f"request, deferring deletion"
                        )
                        remaining[table_name] = pending[table_name]
                        continue
                    try:
                        if table_name in conn.list_tables().tables:
                            conn.drop_table(table_name)
                            logging.info(f"[RAG] Deleted pending table '{table_name}'")
                        else:
                            logging.info(
                                f"[RAG] Pending table '{table_name}' already gone"
                            )
                        _embedding_path(table_name).unlink(missing_ok=True)
                    except Exception as e:
                        logging.warning(
                            f"[RAG] Failed to delete pending table '{table_name}': {e}"
                        )
                        remaining[table_name] = pending[table_name]
                for table_name, ts in pending.items():
                    if table_name not in to_delete:
                        remaining[table_name] = ts
                _write_pending_deletes_atomic(remaining)


class CorruptReindexStatusError(RuntimeError):
    """Persisted operation metadata cannot safely drive recovery or cleanup."""


def read_reindex_status(profil: str) -> dict:
    """Validate persisted state before using it for recovery or deletion.

    A missing file yields the IDLE defaults. Any malformed content raises
    ``CorruptReindexStatusError``, which suspends recovery and cleanup
    rather than acting on untrustworthy metadata.
    """
    empty = dict(
        status="IDLE", started_at=None, finished_at=None, error=None, new_table=None
    )
    status_file = Path(LANCEDB_PATH) / f"reindex_status_{profil}.json"
    try:
        with open(status_file, "r", encoding="utf-8") as f:
            status = json.load(f)
        if not isinstance(status, dict) or not isinstance(status.get("status"), str):
            raise ValueError("Missing operation status")
        if status["status"] not in {"IDLE", "RUNNING", "SUCCESS", "FAILED"}:
            raise ValueError("Unknown operation status")
        for key in (
            "started_at",
            "finished_at",
            "last_success_at",
            "error",
            "error_code",
            "indexed_fingerprint",
            "pending_fingerprint",
            "operation",
            "phase",
            "display_name",
        ):
            if status.get(key) is not None and not isinstance(status[key], str):
                raise ValueError(f"Invalid {key}")
        for key in ("new_table", "indexed_table"):
            value = status.get(key)
            if value is not None and (
                not isinstance(value, str) or not re.fullmatch(r"[\w.-]+", value)
            ):
                raise ValueError(f"Invalid {key}")
        if status.get("operation") not in (None, "copy"):
            raise ValueError("Unknown operation")
        if status.get("operation") == "copy":
            token = status.get("copy_token")
            if not isinstance(token, str) or str(uuid.UUID(token)) != token:
                raise ValueError("Invalid copy token")
            if status.get("phase") not in {
                "COPYING",
                "INSTALLING",
                "INDEXING",
                "COMPLETE",
                "COPY_FAILED",
            }:
                raise ValueError("Invalid copy phase")
            if "source_owner_id" in status and (
                type(status["source_owner_id"]) is not int
                or status["source_owner_id"] < 1
            ):
                raise ValueError("Invalid copy source")
            if not isinstance(status.get("display_name"), str):
                raise ValueError("Missing copy name")
        elif status["status"] == "RUNNING" and not status.get("new_table"):
            raise ValueError("Missing reindex table")
        return {**empty, **status}
    except FileNotFoundError:
        return empty
    except (ValueError, OSError, TypeError) as error:
        raise CorruptReindexStatusError(
            f"Statut RAG corrompu pour le corpus {profil} ; récupération et purge suspendues."
        ) from error


def _get_reindexing_table(profil: str) -> str | None:
    status = read_reindex_status(profil)
    return status.get("new_table") if status["status"] == "RUNNING" else None


def cleanup_old_tables(profil: str) -> None:
    """Reconcile deferred deletions for one canonical corpus context.

    Keeps the active table, the table being reindexed (if any) and the most
    recent remaining table of the context (by mtime); everything else is
    queued for deferred deletion. Returns quietly when the context has no
    pointer entry or its persisted state is corrupt.
    """
    profil = context_id(profil)
    with _pending_deletes_lock:
        with _pending_deletes_file_lock():
            with _in_use_lock:
                try:
                    active_table = get_active_table(profil)
                except NoPointerEntryError:
                    return
                try:
                    reindexing_table = _get_reindexing_table(profil)
                    pending = _load_pending_deletes()
                except CorruptReindexStatusError as error:
                    logging.error("[RAG] %s", error)
                    return
                conn = lancedb.connect(LANCEDB_PATH)
                prefix = f"rag_profile_{profil}"
                profile_tables = [
                    t
                    for t in conn.list_tables().tables
                    if t == prefix or t.startswith(f"{prefix}_reindex_")
                ]
                keep = {active_table}
                if reindexing_table:
                    keep.add(reindexing_table)
                others = [t for t in profile_tables if t not in keep]
                if others:

                    def _mtime(t: str) -> float:
                        d = Path(LANCEDB_PATH) / f"{t}.lance"
                        return d.stat().st_mtime if d.exists() else 0.0

                    keep.add(max(others, key=_mtime))
                schedule = [t for t in profile_tables if t not in keep]

                for t in keep:
                    pending.pop(t, None)
                for t in schedule:
                    pending[t] = time.time()
                _write_pending_deletes_atomic(pending)
    if schedule:
        logging.info(
            f"[RAG] Profile {profil}: scheduled deletion of {schedule}, "
            f"keeping {sorted(keep)}"
        )


def _embedding_path(table_name: str) -> Path:
    return Path(LANCEDB_PATH) / f"{Path(table_name).name}.embedding.json"


class IndexEmbeddingMetadataError(ContextUnavailableError):
    """The active index cannot safely embed queries."""


class EmbeddingDetectionError(RuntimeError):
    """The gateway did not return a usable test vector."""


def table_embedding_settings(table_name: str) -> EmbeddingSettings:
    settings, _ = _read_embedding_metadata(table_name)
    return settings


def _read_embedding_metadata(table_name: str) -> tuple[EmbeddingSettings, bool]:
    try:
        metadata = json.loads(_embedding_path(table_name).read_text(encoding="utf-8"))
        if not isinstance(metadata, list) or len(metadata) not in (2, 3):
            raise ValueError("Invalid embedding metadata")
        model, dimensions = metadata[:2]
        native_dimensions = len(metadata) == 3
        if native_dimensions and metadata[2] != "native":
            raise ValueError("Invalid embedding dimension mode")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Invalid embedding model")
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("Invalid embedding dimensions")
    except (OSError, ValueError, TypeError) as error:
        raise IndexEmbeddingMetadataError(
            f"Métadonnées d’embedding absentes ou invalides pour l’index "
            f"'{table_name}'. Réindexez le corpus."
        ) from error
    return EmbeddingSettings(model, dimensions), native_dimensions


_reranking_candidates: ContextVar[list[int] | None] = ContextVar[list[int] | None](
    "reranking_candidates", default=None
)


@contextmanager
def capture_reranking_candidates():
    counts: list[int] = []
    token = _reranking_candidates.set(counts)
    try:
        yield counts
    finally:
        _reranking_candidates.reset(token)


class _CountingReranker(CohereReranker):
    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if (counts := _reranking_candidates.get()) is not None:
            counts.append(len(documents))
        results = super().rerank(query, documents)
        return results[: self.top_n]


def _embedder(
    settings: EmbeddingSettings, *, native_dimensions: bool
) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        id=settings.model,
        dimensions=settings.dimensions,
        base_url=API_BASE,
        api_key=API_KEY,
        request_params={"dimensions": omit} if native_dimensions else None,
    )


def _detect_embedding_settings(model: str) -> EmbeddingSettings:
    try:
        # Agno needs a dimension locally. The SDK omits it from the actual request.
        vector = _embedder(
            EmbeddingSettings(model, 1), native_dimensions=True
        ).get_embedding("Validation")
    except EmbeddingError as error:
        raise EmbeddingDetectionError(
            f"Impossible de détecter la dimension du modèle d’embedding « {model} »."
        ) from error
    if not vector:
        raise EmbeddingDetectionError(
            f"Le modèle d’embedding « {model} » n’a renvoyé aucun vecteur d’essai."
        )
    return EmbeddingSettings(model, len(vector))


def _build_knowledge(
    table_name: str, *, reranker: config_store.RerankerSettings | None = None
) -> Knowledge:
    settings = (
        reranker if reranker is not None else config_store.get_reranker_settings()
    )
    embedding, native_dimensions = _read_embedding_metadata(table_name)
    return Knowledge(
        max_results=settings.retrieval_k,
        vector_db=LanceDb(
            table_name=table_name,
            uri=LANCEDB_PATH,
            search_type=SearchType.hybrid,
            embedder=_embedder(embedding, native_dimensions=native_dimensions),
            reranker=(
                _CountingReranker(
                    model=settings.model,
                    cohere_client=CohereClient(base_url=API_BASE, api_key=API_KEY),
                    top_n=settings.top_n,
                )
                if settings.enabled
                else None
            ),
        ),
    )


def _source_url(value: object) -> str | None:
    """Accept only explicit absolute HTTP(S) URLs without embedded credentials."""
    if not isinstance(value, str):
        return None
    if any(character.isspace() or ord(character) < 32 for character in value):
        return None
    if "\\" in value:
        return None
    try:
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
            return None
        parsed = HttpUrl(value)
    except ValueError:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return value


def _document_metadata(path: Path, relative_path: str) -> dict[str, str]:
    """Read source URLs only from a Markdown document's initial YAML front matter."""
    metadata = {"source_path": relative_path}
    if path.suffix.lower() != ".md":
        return metadata
    # Bound metadata parsing without changing the file passed to Agno's reader.
    remaining = 65536
    try:
        with path.open(encoding="utf-8-sig") as document:
            if document.readline(remaining + 1).strip() != "---":
                return metadata
            header = []
            while remaining > 0:
                line = document.readline(remaining + 1)
                remaining -= len(line)
                if not line or remaining < 0:
                    return metadata
                if line.strip() in {"---", "..."}:
                    break
                header.append(line)
            else:
                return metadata
        fields = yaml.safe_load("".join(header))
    except (UnicodeError, yaml.YAMLError, RecursionError):
        return metadata
    if isinstance(fields, dict):
        for key in ("source_url", "url"):
            url = _source_url(fields.get(key))
            if url is not None:
                metadata["source_url"] = url
                break
    return metadata


def build_index(
    table_name: str, docs_dir: str, *, embedding_model: str | None = None
) -> EmbeddingSettings:
    """Build a fresh table from the corpus and return its embedding settings.

    Always built without reranker (``_NO_RERANKER``): reranking is a
    search-time concern. Each file's ingestion outcome is verified (Agno can
    record reader/vector failures instead of raising), so the first file
    that ingests incompletely or produces no segment aborts the build.
    """
    validate_corpus_path(docs_dir)
    model = embedding_model or config_store.get_embedding_settings().model
    settings = _detect_embedding_settings(model)
    _write_index_json(_embedding_path(table_name), [*settings, "native"])
    knowledge = _build_knowledge(table_name, reranker=_NO_RERANKER)
    database = cast(LanceDb, knowledge.vector_db)
    database.create()
    d = Path(docs_dir)
    if not d.is_dir():
        return settings
    files = corpus_files(docs_dir)
    for f in files:
        relative_path = f.relative_to(d).as_posix()
        logging.info("[RAG] Indexing %s into table '%s'", relative_path, table_name)
        try:
            # Agno records some reader/vector failures instead of raising them.
            # Keep those outcomes in memory for this file, without another database.
            knowledge.contents_db = InMemoryDb()
            previous_count = _table_row_count(table_name)
            knowledge.insert(path=str(f), metadata=_document_metadata(f, relative_path))
            contents, _ = knowledge.get_content()
            if not contents or any(
                content.status != ContentStatus.COMPLETED for content in contents
            ):
                detail = "; ".join(
                    content.status_message or "Ingestion incomplete"
                    for content in contents
                )
                raise RuntimeError(detail or "Ingestion outcome unavailable")
            if _table_row_count(table_name) <= previous_count:
                raise RuntimeError(
                    "Aucun segment produit par le lecteur ou l’ingestion."
                )
        except Exception as e:
            raise RuntimeError(
                f"Échec de l'indexation de '{relative_path}' : {e}"
            ) from e
    logging.info(
        f"[RAG] {len(files)} fichier(s) indexé(s) dans la table '{table_name}'"
    )
    return settings


def validate_corpus_path(docs_dir: str) -> None:
    """Reject links before readers can traverse outside the configured corpus."""
    directory = Path(docs_dir)
    if directory.exists() and not directory.is_dir():
        raise ContextUnavailableError("RAG corpus is not a directory.")
    if directory.is_symlink() or (
        directory.is_dir() and any(path.is_symlink() for path in directory.rglob("*"))
    ):
        raise ContextUnavailableError("RAG corpus contains symbolic links.")


def corpus_files(docs_dir: str) -> list[Path]:
    d = Path(docs_dir)
    if not d.is_dir():
        return []
    return sorted(
        {
            path
            for pattern in DOC_INCLUDE
            for path in d.rglob(pattern, case_sensitive=False)
            if path.is_file() and not path.is_symlink()
        }
    )


def corpus_fingerprint(docs_dir: str) -> str | None:
    """Track the whole corpus; return None if a concurrent removal interrupts the scan."""
    directory = Path(docs_dir)
    digest = hashlib.sha256()
    try:
        for path in corpus_files(docs_dir):
            stat = path.stat()
            record = [
                path.relative_to(directory).as_posix(),
                stat.st_size,
                stat.st_mtime_ns,
            ]
            digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
            digest.update(b"\n")
    except (FileNotFoundError, NotADirectoryError):
        return None
    return digest.hexdigest()


def _count_corpus_files(docs_dir: str) -> int:
    return len(corpus_files(docs_dir))


def validate_new_table(table_name: str, docs_dir: str) -> None:
    """Prove a built table is usable before it can be published.

    The table must exist; an empty table is only accepted when the corpus is
    empty. A trial search runs through the real knowledge stack (without
    reranker) to catch embedding metadata or vector database problems early.
    """
    if not _table_exists(table_name):
        raise RuntimeError(f"New table '{table_name}' does not exist after indexing.")
    row_count = _table_row_count(table_name)
    corpus_count = _count_corpus_files(docs_dir)
    if row_count == 0:
        if corpus_count == 0:
            logging.info(f"[RAG] Table '{table_name}' is empty (corpus empty), OK")
            return
        raise RuntimeError(
            f"Corpus non vide ({corpus_count} fichiers) mais aucun segment indexé "
            f"dans la table '{table_name}'."
        )
    knowledge = _build_knowledge(table_name, reranker=_NO_RERANKER)
    knowledge.search(query="validation", max_results=1)


def bootstrap_if_needed(profil: str, docs_dir: str) -> str | None:
    """Return the published table only when this call builds a new index.

    Three cases:
    - pointer entry exists: the referenced table is only checked; a missing
      table is never rebuilt automatically (explicit reindexation required);
    - no entry but the default table exists: the pointer is created around
      it, without indexing;
    - no entry and no default table: a fresh index is built, but only when
      the corpus contains files.
    """
    profil = context_id(profil)
    pointer = _read_pointer()
    default_table = f"rag_profile_{profil}"

    if profil in pointer:
        # Vérifier la table réellement référencée, pas la table par défaut
        referenced_table = pointer[profil]["table"]
        table_exists = _table_exists(referenced_table)
        if not table_exists:
            logging.warning(
                f"[RAG] Profile {profil}: pointer references table '{referenced_table}' "
                f"which is missing. No automatic reconstruction. "
                f"Run an explicit reindexation to rebuild the index."
            )
        return

    table_exists = _table_exists(default_table)
    if table_exists:
        logging.info(
            f"[RAG] Profile {profil}: table '{default_table}' exists, "
            f"creating pointer without indexing"
        )
        try:
            table_embedding_settings(default_table)
        except IndexEmbeddingMetadataError as error:
            logging.warning("%s", error)
        else:
            validate_new_table(default_table, docs_dir)
        _write_pointer_atomic({**pointer, profil: {"table": default_table}})
        return

    if _count_corpus_files(docs_dir) == 0:
        logging.info("[RAG] Corpus %s is empty; no automatic index creation", profil)
        return

    logging.info(
        f"[RAG] Profile {profil}: fresh install, bootstrapping table '{default_table}'"
    )
    build_index(default_table, docs_dir)
    validate_new_table(default_table, docs_dir)
    _write_pointer_atomic({**pointer, profil: {"table": default_table}})
    logging.info(f"[RAG] Profile {profil}: bootstrap complete")
    return default_table
