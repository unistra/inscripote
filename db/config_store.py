"""Persist editable settings without importing the application or loading .env.

Single-file SQLite store (CONFIG_DB_PATH, default config/config.sqlite3)
shared by the FastAPI backend. Conventions:

- Store operations open and close their own connections. Reads can run
  without an explicit transaction, while snapshot reads such as
  ``get_profile_slots()`` use one to group their queries. Write paths
  use ``BEGIN IMMEDIATE`` to acquire the write lock.
- The RAG settings migrations check the schema without a write lock on
  the fast path. When migration may be needed, they recheck under the write
  lock because another connection may have migrated in the meantime.
- The schema version lives in ``PRAGMA user_version`` (0 → 1 → 2 → 3);
  unsupported versions and divergent column layouts raise RuntimeError and
  require manual intervention.
- Environment values seed settings only once; afterwards the database is
  the source of truth. The legacy ``configuration`` table is kept as an
  archive, never written to again.
"""

import os
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from shared.profile_names import normalize_profile_name

_DEFAULTS = {
    "MODEL": "",
    "MODEL_2": "",
    "RAG_SYSTEM_PROMPT": "",
    "RAG_SYSTEM_PROMPT_2": "",
}
_LEGACY_FIELDS = {
    "MODEL": (1, "model"),
    "MODEL_2": (2, "model"),
    "RAG_SYSTEM_PROMPT": (1, "system_prompt"),
    "RAG_SYSTEM_PROMPT_2": (2, "system_prompt"),
}
# Exact expected layout of the profiles table: name -> (type, not-null,
# primary key). _initialize_schema compares the stored layout against this
# mapping and raises RuntimeError on any divergence instead of guessing.
_PROFILE_COLUMNS = {
    "id": ("INTEGER", 1, 1),
    "label": ("TEXT", 1, 0),
    "model": ("TEXT", 0, 0),
    "system_prompt": ("TEXT", 0, 0),
    "rag_context_profile_id": ("INTEGER", 0, 0),
    "is_active": ("INTEGER", 1, 0),
}


class RerankerSettings(NamedTuple):
    enabled: bool
    model: str
    top_n: int
    retrieval_k: int


@dataclass(frozen=True)
class Profile:
    """Saved profile metadata, independent of deployment settings after initialization."""

    id: int
    label: str
    model: str
    system_prompt: str
    rag_context_profile_id: int | None
    is_active: bool
    reranker: RerankerSettings = RerankerSettings(False, "", 7, 10)

    @property
    def retrieval_k(self) -> int:
        return self.reranker.retrieval_k


@dataclass(frozen=True)
class RagCorpus:
    """Permanent corpus identity and server-controlled document location."""

    owner_profile_id: int
    docs_dir: str
    display_name: str


@dataclass(frozen=True)
class ProfileSlot:
    """Stable display position, independent of the optional internal profile ID."""

    position: int
    profile_id: int | None


class EmbeddingSettings(NamedTuple):
    model: str
    dimensions: int


def _rag_env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        if value > 0:
            return value
    except ValueError:
        pass
    if os.getenv("RAG_MODE", "false").lower() == "true":
        raise ValueError(f"{name} must be a positive integer.")
    return default


def _initialize_rag_settings(connection: sqlite3.Connection) -> None:
    """Create or migrate the global search-settings tables (fast path first).

    Return early if rag_search_settings already has retrieval_k. Otherwise
    recheck under the write lock, then create the settings and embedding
    tables if the settings table is missing, or add retrieval_k and
    backfill it as MAX(10, reranker_top_n). A fresh settings table uses
    RAG_RETRIEVAL_K when set, or max(10, top_n) when it is absent.
    """
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'rag_search_settings'"
    ).fetchone()
    if exists:
        columns = {
            name
            for _, name, *_ in connection.execute(
                "PRAGMA table_info(rag_search_settings)"
            )
        }
        if "retrieval_k" in columns:
            return
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'rag_search_settings'"
    ).fetchone()
    if not exists:
        connection.execute(
            """CREATE TABLE rag_search_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            embedding_model TEXT NOT NULL,
            embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions > 0),
            reranker_enabled INTEGER NOT NULL CHECK (reranker_enabled IN (0, 1)),
            reranker_model TEXT NOT NULL,
            reranker_top_n INTEGER NOT NULL CHECK (reranker_top_n > 0),
            retrieval_k INTEGER NOT NULL DEFAULT 10 CHECK (retrieval_k > 0)
        )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS rag_corpus_embedding (
            corpus_id INTEGER PRIMARY KEY,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL CHECK (dimensions > 0)
        )"""
        )
        if connection.execute(
            "SELECT 1 FROM rag_search_settings WHERE id = 1"
        ).fetchone():
            return
        top_n = _rag_env_int("RAG_RERANKER_TOP_N", 7)
        retrieval_k_env = os.getenv("RAG_RETRIEVAL_K")
        if retrieval_k_env is not None:
            retrieval_k = _rag_env_int("RAG_RETRIEVAL_K", top_n)
        else:
            retrieval_k = max(10, top_n)
        connection.execute(
            "INSERT OR IGNORE INTO rag_search_settings "
            "(id, embedding_model, embedding_dimensions, reranker_enabled, reranker_model, reranker_top_n, retrieval_k) "
            "VALUES (1, ?, ?, ?, ?, ?, ?)",
            (
                os.getenv("RAG_EMBEDDING_MODEL", "").strip(),
                1024,  # Legacy storage column. New indexes detect their dimension.
                False,
                os.getenv("RAG_RERANKER_MODEL", "").strip(),
                top_n,
                retrieval_k,
            ),
        )
        return
    columns = {
        name
        for _, name, *_ in connection.execute("PRAGMA table_info(rag_search_settings)")
    }
    if "retrieval_k" not in columns:
        connection.execute(
            "ALTER TABLE rag_search_settings ADD COLUMN retrieval_k INTEGER NOT NULL DEFAULT 10 CHECK (retrieval_k > 0)"
        )
        connection.execute(
            "UPDATE rag_search_settings SET retrieval_k = MAX(10, reranker_top_n) WHERE id = 1"
        )


def _initialize_profile_reranking(connection: sqlite3.Connection) -> None:
    """Create or migrate the per-profile reranker table (fast path first).

    Same three-case pattern as ``_initialize_rag_settings``. On creation the
    table is seeded from the global settings for every existing profile, and
    an AFTER INSERT trigger copies the global defaults to future profiles.
    Migration adds retrieval_k (backfilled as MAX(10, top_n)) and rebuilds
    the trigger.
    """
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'profile_reranking'"
    ).fetchone()
    if exists:
        columns = {
            name
            for _, name, *_ in connection.execute(
                "PRAGMA table_info(profile_reranking)"
            )
        }
        if "retrieval_k" in columns:
            return
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'profile_reranking'"
    ).fetchone()
    if not exists:
        _initialize_rag_settings(connection)
        connection.execute(
            """CREATE TABLE profile_reranking (
            profile_id INTEGER PRIMARY KEY REFERENCES profiles(id) ON DELETE CASCADE,
            enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
            model TEXT NOT NULL,
            top_n INTEGER NOT NULL CHECK (top_n > 0),
            retrieval_k INTEGER NOT NULL DEFAULT 10 CHECK (retrieval_k > 0)
        )"""
        )
        connection.execute(
            """INSERT OR IGNORE INTO profile_reranking
            SELECT profiles.id, reranker_enabled, reranker_model, reranker_top_n, retrieval_k
            FROM profiles CROSS JOIN rag_search_settings"""
        )
        connection.execute(
            """CREATE TRIGGER IF NOT EXISTS initialize_profile_reranking
            AFTER INSERT ON profiles
            BEGIN
                INSERT INTO profile_reranking
                SELECT NEW.id, reranker_enabled, reranker_model, reranker_top_n, retrieval_k
                FROM rag_search_settings;
            END"""
        )
        return
    columns = {
        name
        for _, name, *_ in connection.execute("PRAGMA table_info(profile_reranking)")
    }
    if "retrieval_k" not in columns:
        connection.execute(
            "ALTER TABLE profile_reranking ADD COLUMN retrieval_k INTEGER NOT NULL DEFAULT 10 CHECK (retrieval_k > 0)"
        )
        connection.execute("UPDATE profile_reranking SET retrieval_k = MAX(10, top_n)")
        connection.execute("DROP TRIGGER IF EXISTS initialize_profile_reranking")
        connection.execute(
            """CREATE TRIGGER initialize_profile_reranking
            AFTER INSERT ON profiles
            BEGIN
                INSERT INTO profile_reranking
                SELECT NEW.id, reranker_enabled, reranker_model, reranker_top_n, retrieval_k
                FROM rag_search_settings;
            END"""
        )


def get_embedding_settings(corpus_id: int | None = None) -> EmbeddingSettings:
    with closing(_connect_database(None)) as connection:
        row = connection.execute(
            "SELECT model, dimensions FROM rag_corpus_embedding WHERE corpus_id = ?",
            (corpus_id,),
        ).fetchone()
        if row is None:
            row = connection.execute(
                "SELECT embedding_model, embedding_dimensions FROM rag_search_settings"
            ).fetchone()
    return EmbeddingSettings(*row)


def save_embedding_settings(corpus_id: int, settings: EmbeddingSettings) -> None:
    with closing(_connect_database(None)) as connection, connection:
        connection.execute(
            """INSERT INTO rag_corpus_embedding VALUES (?, ?, ?)
            ON CONFLICT(corpus_id) DO UPDATE SET
                model = excluded.model, dimensions = excluded.dimensions""",
            (corpus_id, *settings),
        )


def get_reranker_settings() -> RerankerSettings:
    with closing(_connect_database(None)) as connection:
        enabled, model, top_n, retrieval_k = connection.execute(
            "SELECT reranker_enabled, reranker_model, reranker_top_n, retrieval_k FROM rag_search_settings"
        ).fetchone()
    return RerankerSettings(bool(enabled), model, top_n, retrieval_k)


def _write_profile_reranker(
    connection: sqlite3.Connection, profile_id: int, settings: RerankerSettings
) -> None:
    updated = connection.execute(
        "UPDATE profile_reranking SET enabled = ?, model = ?, top_n = ?, retrieval_k = ? WHERE profile_id = ?",
        (*settings, profile_id),
    )
    if not updated.rowcount:
        raise KeyError(profile_id)


class MissingRerankerModelError(ValueError):
    """Reranking requires an explicit model."""


class RetrievalLimitConflictError(ValueError):
    """The reranker would retain more results than the search limit."""


def _check_retrieval_limit(settings: RerankerSettings) -> None:
    if settings.enabled and settings.top_n > settings.retrieval_k:
        raise RetrievalLimitConflictError(
            "top_n must be less than or equal to retrieval_k."
        )


def save_profile_reranker(
    profile_id: int, settings: tuple[bool | None, str | None, int | None, int | None]
) -> RerankerSettings:
    _validate_id(profile_id)
    enabled, model, top_n, retrieval_k = settings
    with closing(_connect_database(None)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        current = _find_profile(connection, profile_id).reranker
        updated = RerankerSettings(
            current.enabled if enabled is None else enabled,
            current.model if model is None else model,
            current.top_n if top_n is None else top_n,
            current.retrieval_k if retrieval_k is None else retrieval_k,
        )
        if updated.enabled and not updated.model.strip():
            raise MissingRerankerModelError(
                "Configure a model before enabling reranking."
            )
        _check_retrieval_limit(updated)
        _write_profile_reranker(connection, profile_id, updated)
    return updated


class ProfileNameConflictError(ValueError):
    """A profile name is already used by another active or inactive profile."""


def _used_profile_names(
    connection: sqlite3.Connection, excluding_id: int | None = None
) -> set[str]:
    """Read normalized names under the caller's transaction lock."""
    return {
        normalize_profile_name(label)
        for identity, label in connection.execute("SELECT id, label FROM profiles")
        if identity != excluding_id
    }


def _ensure_unique_name(
    connection: sqlite3.Connection, label: str, profile_id: int | None = None
) -> None:
    """Reject new conflicts while leaving pre-existing duplicate rows intact."""
    if normalize_profile_name(label) in _used_profile_names(connection, profile_id):
        raise ProfileNameConflictError("Profile name already in use.")


def _available_profile_label(connection: sqlite3.Connection, profile_id: int) -> str:
    """Name a newly required profile without renaming existing profiles."""
    label = f"Profil {profile_id}"
    used = _used_profile_names(connection)
    candidate = label
    suffix = 2
    while normalize_profile_name(candidate) in used:
        candidate = f"{label} ({suffix})"
        suffix += 1
    return candidate


def legacy_context_id(profile_id: int, secondary_docs_dir: str) -> int:
    """Historical corpus associations follow deployment settings, not saved models."""
    return 1 if profile_id == 2 and not secondary_docs_dir else profile_id


def _database_path(db_path: str | Path | None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return Path(os.getenv("CONFIG_DB_PATH", "config/config.sqlite3"))


def _connect_database(db_path: str | Path | None) -> sqlite3.Connection:
    """Open one connection for a single operation, foreign keys enabled.

    The parent directory is created when missing. Each public operation
    closes its connection afterwards, keeping SQLite's file locking as the
    only cross-process serialization.
    """
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _initialize_legacy_schema(connection: sqlite3.Connection) -> None:
    """Create the legacy configuration table once, then enforce its shape.

    Seeded from ``_DEFAULTS`` plus the environment on a fresh database;
    existing rows are never overwritten (INSERT OR IGNORE). The table is
    retained as an archive — later versions read and write the profiles
    table instead — and any other stored shape raises RuntimeError.
    """
    existing = connection.execute(
        "SELECT type FROM sqlite_master WHERE name = ?", ("configuration",)
    ).fetchone()
    if existing is None:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS configuration "
            "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT OR IGNORE INTO configuration (key, value) VALUES (?, ?)",
            [(key, os.getenv(key, default)) for key, default in _DEFAULTS.items()],
        )
    columns = {
        name: (column_type.upper(), not_null, primary_key)
        for _, name, column_type, not_null, _, primary_key in connection.execute(
            "PRAGMA table_info(configuration)"
        )
    }
    if (existing is not None and existing[0] != "table") or columns != {
        "key": ("TEXT", 1, 1),
        "value": ("TEXT", 1, 0),
    }:
        raise RuntimeError("Stored configuration schema is incompatible.")


def _validate_id(profile_id: object) -> int:
    if (
        not isinstance(profile_id, int)
        or isinstance(profile_id, bool)
        or profile_id <= 0
    ):
        raise ValueError("Profile IDs must be positive integers.")
    return profile_id


def get_activation_policy() -> tuple[int, set[int]]:
    """Derive historical active profiles from the deployment capacity alone."""
    try:
        maximum = int(os.getenv("MAX_PROFILES", "2"))
    except ValueError as error:
        raise ValueError("MAX_PROFILES must be a positive integer.") from error
    if maximum <= 0:
        raise ValueError("MAX_PROFILES must be a positive integer.")
    return maximum, {1} if maximum == 1 else {1, 2}


def _create_profiles(connection: sqlite3.Connection, values: dict[str, str]) -> None:
    """Create the profiles table and the historical profiles 1 and 2.

    Profiles 1 and 2 always exist, even when MAX_PROFILES is 1. Saved
    values (from the legacy archive on first migration, or the environment
    on a fresh install) seed model and prompt once. On a fresh install
    RAG_SYSTEM_PROMPT_2 additionally inherits RAG_SYSTEM_PROMPT when
    neither the archive nor the environment provides it, and profile 2
    shares profile 1's corpus unless RAG_DOCS_DIR_2 designates a second.
    """
    _, required = get_activation_policy()
    connection.execute(
        "CREATE TABLE profiles ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL CHECK(id > 0), "
        "label TEXT NOT NULL CHECK(length(trim(label)) > 0), "
        "model TEXT CHECK(model IS NULL OR typeof(model) = 'text'), "
        "system_prompt TEXT CHECK(system_prompt IS NULL OR typeof(system_prompt) = 'text'), "
        "rag_context_profile_id INTEGER REFERENCES profiles(id) ON DELETE RESTRICT, "
        "is_active INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0, 1)))"
    )
    for profile_id in sorted({1, 2} | required):
        connection.execute(
            "INSERT INTO profiles (id, label, is_active) VALUES (?, ?, ?)",
            (profile_id, f"Profil {profile_id}", profile_id in required),
        )
    seeded = {
        key: values.get(key, os.getenv(key, default))
        for key, default in _DEFAULTS.items()
    }
    if "RAG_SYSTEM_PROMPT_2" not in values and not seeded["RAG_SYSTEM_PROMPT_2"]:
        seeded["RAG_SYSTEM_PROMPT_2"] = seeded["RAG_SYSTEM_PROMPT"]
    for key, value in seeded.items():
        profile_id, column = _LEGACY_FIELDS[key]
        connection.execute(
            f"UPDATE profiles SET {column} = ? WHERE id = ?", (value, profile_id)
        )
    connection.execute("UPDATE profiles SET rag_context_profile_id = 1 WHERE id = 1")
    connection.execute(
        "UPDATE profiles SET rag_context_profile_id = ? WHERE id = 2",
        (2 if os.getenv("RAG_DOCS_DIR_2", "") else 1,),
    )


def _initialize_schema(connection: sqlite3.Connection) -> None:
    """Validate and migrate tables within the caller's transaction.

    Sequence: version gate (0 → 1 through the legacy archive), profiles
    table creation or exact-layout check, global reranker settings and
    per-profile reranker migration, restoration of deleted historical
    profiles, then slots (version 2) and corpora (version 3). The version
    0 gate, profiles-table creation and RAG settings migrations recheck
    their conditions under the write lock.
    """
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1, 2, 3):
        raise RuntimeError("Unsupported configuration database version.")
    if version == 0:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        # Another connection may have completed migration while we waited.
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, 2, 3):
            raise RuntimeError("Unsupported configuration database version.")
        if version == 0:
            fresh = (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'configuration'"
                ).fetchone()
                is None
            )
            _initialize_legacy_schema(connection)
            values = dict(connection.execute("SELECT key, value FROM configuration"))
            if values.keys() - _DEFAULTS.keys() or any(
                not isinstance(value, str) for value in values.values()
            ):
                raise RuntimeError(
                    "Stored configuration has unsupported keys or values."
                )
            if fresh and not values.get("RAG_SYSTEM_PROMPT_2"):
                values["RAG_SYSTEM_PROMPT_2"] = values.get("RAG_SYSTEM_PROMPT", "")
            _create_profiles(connection, values)
            connection.execute("PRAGMA user_version = 1")
    existing = connection.execute(
        "SELECT type FROM sqlite_master WHERE name = ?", ("profiles",)
    ).fetchone()
    if existing is None:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT type FROM sqlite_master WHERE name = ?", ("profiles",)
        ).fetchone()
        if existing is None:
            _create_profiles(connection, {})
    columns = {
        name: (column_type.upper(), not_null, primary_key)
        for _, name, column_type, not_null, _, primary_key in connection.execute(
            "PRAGMA table_info(profiles)"
        )
    }
    if (existing is not None and existing[0] != "table") or columns != _PROFILE_COLUMNS:
        raise RuntimeError("Stored configuration schema is incompatible.")
    _initialize_rag_settings(connection)
    _initialize_profile_reranking(connection)
    missing = {1, 2} - {
        row[0]
        for row in connection.execute("SELECT id FROM profiles WHERE id IN (1, 2)")
    }
    if missing:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        for profile_id in sorted(missing):
            connection.execute(
                "INSERT OR IGNORE INTO profiles (id, label) VALUES (?, ?)",
                (profile_id, _available_profile_label(connection, profile_id)),
            )
        for profile_id in sorted(missing):
            context_id = 2 if profile_id == 2 and os.getenv("RAG_DOCS_DIR_2", "") else 1
            connection.execute(
                "UPDATE profiles SET rag_context_profile_id = ? WHERE id = ?",
                (context_id, profile_id),
            )
        _ensure_required_profiles(connection)
    _initialize_slots(connection)
    _initialize_corpora(connection)


def initialize_database(
    db_path: str | Path | None = None, *, validate_startup: bool = False
) -> None:
    """Migrate and reconcile deployment capacity without deleting saved profiles.

    CONFIG_DB_PATH defaults to config/config.sqlite3, under /app/config when
    running in the Docker image. Mount that directory for deployment persistence.
    The caller must load any environment file before the first initialization.
    The legacy configuration table is retained as an archive, not a write target.
    """
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        _ensure_required_profiles(connection)
        _sync_slots(connection)
        _ensure_corpora(connection)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS public_page ("
            "id INTEGER PRIMARY KEY CHECK(id = 1), "
            "revision INTEGER NOT NULL, content TEXT NOT NULL)"
        )
        if validate_startup:
            _validate_startup_models(connection)


class PublicPageConflictError(RuntimeError):
    """The public page was published by another editor."""


def get_public_page() -> tuple[int, str | None]:
    with closing(_connect_database(None)) as connection:
        row = connection.execute(
            "SELECT revision, content FROM public_page WHERE id = 1"
        ).fetchone()
    return row if row is not None else (0, None)


def publish_public_page(revision: int, content: str) -> int:
    """Publish page content with optimistic concurrency on the revision.

    The caller's revision must match the stored one (0 when unpublished);
    a mismatch raises PublicPageConflictError instead of overwriting a
    concurrent publication. The check and the write share the same
    BEGIN IMMEDIATE transaction. Returns the new revision.
    """
    with closing(_connect_database(None)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT revision FROM public_page WHERE id = 1"
        ).fetchone()
        if revision != (row[0] if row is not None else 0):
            raise PublicPageConflictError
        connection.execute(
            "INSERT INTO public_page VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET revision = excluded.revision, content = excluded.content",
            (revision + 1, content),
        )
    return revision + 1


def _validate_startup_models(connection: sqlite3.Connection) -> None:
    config = _read_config(connection)
    missing = []
    if not config["MODEL"].strip():
        missing.append("MODEL")
    if os.getenv("RAG_MODE", "false").lower() == "true":
        # A database initialized in proxy mode can receive its first embedding model here.
        embedding_model = os.getenv("RAG_EMBEDDING_MODEL", "").strip()
        if embedding_model:
            connection.execute(
                "UPDATE rag_search_settings SET embedding_model = ? "
                "WHERE id = 1 AND TRIM(embedding_model) = ''",
                (embedding_model,),
            )
        saved_model = connection.execute(
            "SELECT embedding_model FROM rag_search_settings WHERE id = 1"
        ).fetchone()[0]
        if not saved_model.strip():
            missing.append("RAG_EMBEDDING_MODEL")
        _initialize_reranker_model(connection)
    if missing:
        raise RuntimeError(
            "Missing required model configuration: " + ", ".join(missing)
        )


def _initialize_reranker_model(connection: sqlite3.Connection) -> None:
    model = connection.execute(
        "SELECT reranker_model FROM rag_search_settings WHERE id = 1"
    ).fetchone()[0]
    if not model.strip():
        model = os.getenv("RAG_RERANKER_MODEL", "").strip()
        if not model:
            return
        connection.execute(
            "UPDATE rag_search_settings SET reranker_model = ? WHERE id = 1",
            (model,),
        )
    connection.execute(
        "UPDATE profile_reranking SET model = ? WHERE TRIM(model) = ''",
        (model,),
    )


def _read_config(connection: sqlite3.Connection) -> dict[str, str]:
    rows = {
        profile_id: {"model": model, "system_prompt": prompt}
        for profile_id, model, prompt in connection.execute(
            "SELECT id, model, system_prompt FROM profiles WHERE id IN (1, 2)"
        )
    }
    return {
        key: _effective_value(profile_id, column, rows[profile_id][column])
        for key, (profile_id, column) in _LEGACY_FIELDS.items()
    }


def get_config(db_path: str | Path | None = None) -> dict[str, str]:
    """Read saved settings with environment/default fallbacks; initialize if absent."""
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        return _read_config(connection)


def update_configs(
    changes: dict[str, str], db_path: str | Path | None = None
) -> dict[str, str]:
    """Atomically update allowed settings and return the complete saved snapshot."""
    if not changes:
        raise ValueError("Configuration update must not be empty.")
    for key, value in changes.items():
        if key not in _DEFAULTS:
            raise ValueError(f"Unsupported configuration key: {key!r}")
        if not isinstance(value, str):
            raise TypeError("Configuration values must be strings.")
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        _read_config(connection)
        for key, value in changes.items():
            profile_id, column = _LEGACY_FIELDS[key]
            connection.execute(
                f"UPDATE profiles SET {column} = ? WHERE id = ?", (value, profile_id)
            )
        values = _read_config(connection)
    return values


def update_config(key: str, value: str, db_path: str | Path | None = None) -> None:
    """Update one allowed setting; SQLite errors propagate to the caller."""
    update_configs({key: value}, db_path)


def _effective_value(profile_id: int, column: str, value: str | None) -> str:
    if value is not None:
        if not isinstance(value, str):
            raise RuntimeError("Stored configuration has unsupported values.")
        return value
    for key, field in _LEGACY_FIELDS.items():
        if field == (profile_id, column):
            return os.getenv(key, _DEFAULTS[key])
    return ""


def _read_profiles(
    connection: sqlite3.Connection, profile_id: int | None = None
) -> list[Profile]:
    result = []
    query = (
        "SELECT id, label, profiles.model, system_prompt, rag_context_profile_id, "
        "is_active, enabled, profile_reranking.model, top_n, retrieval_k "
        "FROM profiles JOIN profile_reranking ON profile_id = id"
    )
    parameters = () if profile_id is None else (profile_id,)
    if profile_id is not None:
        query += " WHERE id = ?"
    for (
        stored_profile_id,
        label,
        model,
        prompt,
        context_id,
        active,
        reranker_enabled,
        reranker_model,
        reranker_top_n,
        retrieval_k,
    ) in connection.execute(query + " ORDER BY id", parameters):
        model = _effective_value(stored_profile_id, "model", model)
        prompt = _effective_value(stored_profile_id, "system_prompt", prompt)
        result.append(
            Profile(
                stored_profile_id,
                label,
                model,
                prompt,
                context_id,
                bool(active),
                RerankerSettings(
                    bool(reranker_enabled), reranker_model, reranker_top_n, retrieval_k
                ),
            )
        )
    return result


def _find_profile(connection: sqlite3.Connection, profile_id: int) -> Profile:
    for profile in _read_profiles(connection, profile_id):
        if profile.id == profile_id:
            return profile
    raise KeyError(f"Unknown profile: {profile_id}")


def list_profiles(
    db_path: str | Path | None = None, *, active_only: bool = False
) -> list[Profile]:
    """Return profiles in stable ID order, including inactive ones by default."""
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        return [
            profile
            for profile in _read_profiles(connection)
            if not active_only or profile.is_active
        ]


def get_profile(profile_id: int, db_path: str | Path | None = None) -> Profile:
    """Read a profile regardless of activation, or raise KeyError if unknown."""
    _validate_id(profile_id)
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        return _find_profile(connection, profile_id)


def _ensure_required_profiles(connection: sqlite3.Connection) -> None:
    """Enable historical profiles and retain optional profiles in slot order.

    Required profiles (1, or 1 and 2 when MAX_PROFILES allows) are
    (re)activated here. When activation exceeds capacity, keep optional
    profiles in slot order, followed by unslotted profiles in ID order.
    Deactivate the profiles beyond capacity.
    Deactivation only flips is_active: saved settings, slots and corpora
    are never deleted.
    """
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    maximum, required = get_activation_policy()
    profiles = {profile.id: profile for profile in _read_profiles(connection)}
    active = {profile.id for profile in profiles.values() if profile.is_active}
    if required - active:
        for profile_id in sorted(required - active):
            connection.execute(
                "INSERT INTO profiles (id, label, is_active) VALUES (?, ?, 1) "
                "ON CONFLICT(id) DO UPDATE SET is_active = 1",
                (profile_id, _available_profile_label(connection, profile_id)),
            )
    active |= required
    if len(active) > maximum:
        positions = {}
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'profile_slots'"
        ).fetchone():
            positions = dict(
                connection.execute("SELECT profile_id, position FROM profile_slots")
            )
        optional = sorted(
            active - required,
            key=lambda identity: (positions.get(identity, maximum + 1), identity),
        )
        for profile_id in optional[maximum - len(required) :]:
            connection.execute(
                "UPDATE profiles SET is_active = 0 WHERE id = ?", (profile_id,)
            )


def _validate_changes(changes: dict[str, str | int | None]) -> None:
    """Restrict editable columns and accept null only for corpus associations."""
    if not changes or changes.keys() - {
        "label",
        "model",
        "system_prompt",
        "rag_context_profile_id",
        "retrieval_k",
    }:
        raise ValueError("Invalid profile update.")
    for key, value in changes.items():
        if key == "rag_context_profile_id":
            if value is not None:
                _validate_id(value)
        elif key == "retrieval_k":
            if type(value) is not int or not 1 <= value <= 2**53 - 1:
                raise ValueError("Invalid search result limit.")
        elif not isinstance(value, str):
            raise TypeError("Profile values must be strings.")
        elif key == "label" and not value.strip():
            raise ValueError("Profile label must not be blank.")


def update_profile(
    profile_id: int,
    changes: dict[str, str | int | None],
    db_path: str | Path | None = None,
) -> Profile:
    """Update settings atomically; activation is a separate operation."""
    _validate_id(profile_id)
    _validate_changes(changes)
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        return _update_profile(connection, profile_id, changes)


def _update_profile(
    connection: sqlite3.Connection,
    profile_id: int,
    changes: dict[str, str | int | None],
) -> Profile:
    """Apply validated fields; associations always identify a permanent corpus owner."""
    _validate_changes(changes)
    profile = _find_profile(connection, profile_id)
    if "label" in changes:
        label = changes["label"]
        assert isinstance(label, str)
        _ensure_unique_name(connection, label, profile_id)
    context_id = changes.get("rag_context_profile_id")
    if context_id is not None:
        owner = _find_profile(connection, _validate_id(context_id))
        if owner.id != profile_id and not owner.is_active:
            raise ValueError("Shared corpus owner must be active.")
    for column, value in changes.items():
        if column == "retrieval_k":
            assert isinstance(value, int)
            settings = profile.reranker._replace(retrieval_k=value)
            _check_retrieval_limit(settings)
            _write_profile_reranker(connection, profile_id, settings)
            continue
        connection.execute(
            f"UPDATE profiles SET {column} = ? WHERE id = ?", (value, profile_id)
        )
    return _find_profile(connection, profile_id)


def create_profile(
    label: str,
    db_path: str | Path | None = None,
    *,
    source_profile_id: int | None = None,
) -> Profile:
    """Create an inactive profile; copies snapshot settings and share the RAG context."""
    _validate_changes({"label": label})
    if source_profile_id is not None:
        _validate_id(source_profile_id)
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        _ensure_required_profiles(connection)
        _sync_slots(connection)
        return _insert_profile(connection, label, source_profile_id)


def _insert_profile(
    connection: sqlite3.Connection, label: str, source_profile_id: int | None
) -> Profile:
    """Create metadata only; a copy references the same corpus without copying files."""
    _validate_changes({"label": label})
    _ensure_unique_name(connection, label)
    source = (
        _find_profile(connection, source_profile_id)
        if source_profile_id is not None
        else None
    )
    cursor = connection.execute(
        "INSERT INTO profiles (label, model, system_prompt, rag_context_profile_id) VALUES (?, ?, ?, ?)",
        (
            label,
            source.model if source else "",
            source.system_prompt if source else "",
            source.rag_context_profile_id if source else None,
        ),
    )
    assert cursor.lastrowid is not None
    if source is not None:
        _write_profile_reranker(connection, cursor.lastrowid, source.reranker)
    _ensure_corpora(connection)
    return _find_profile(connection, cursor.lastrowid)


def _write_active_profiles(
    connection: sqlite3.Connection, active: set[int], *, sync_slots: bool = True
) -> None:
    """Validate activation policy and synchronize occupied positions atomically."""
    maximum, required = get_activation_policy()
    if not required <= active:
        raise ValueError("Mandatory historical profiles must remain active.")
    if len(active) > maximum:
        raise ValueError("Active profiles exceed MAX_PROFILES.")
    existing = dict(connection.execute("SELECT id, is_active FROM profiles"))
    if active - existing.keys():
        raise KeyError("Unknown active profile.")
    for profile_id in sorted(existing):
        enabled = profile_id in active
        if existing[profile_id] != enabled:
            connection.execute(
                "UPDATE profiles SET is_active = ? WHERE id = ?",
                (enabled, profile_id),
            )
    if sync_slots:
        _sync_slots(connection)


def set_active_profiles(
    profile_ids: Iterable[int], db_path: str | Path | None = None
) -> list[Profile]:
    """Explicitly replace active IDs, respecting required IDs and capacity."""
    active = {_validate_id(profile_id) for profile_id in profile_ids}
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        _write_active_profiles(connection, active)
        return _read_profiles(connection)


def set_profile_active(
    profile_id: int, is_active: bool, db_path: str | Path | None = None
) -> Profile:
    """Change activation without displacing another profile or removing its data."""
    _validate_id(profile_id)
    if type(is_active) is not bool:
        raise TypeError("is_active must be a boolean.")
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        _find_profile(connection, profile_id)
        active = {
            profile.id for profile in _read_profiles(connection) if profile.is_active
        }
        if is_active:
            active.add(profile_id)
        else:
            active.discard(profile_id)
        _write_active_profiles(connection, active)
        return _find_profile(connection, profile_id)


def _initialize_slots(connection: sqlite3.Connection) -> None:
    """Migrate profile databases to version 2 without changing profile settings."""
    existing = connection.execute(
        "SELECT type FROM sqlite_master WHERE name = 'profile_slots'"
    ).fetchone()
    if existing is None:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        _ensure_required_profiles(connection)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS profile_slots ("
            "position INTEGER PRIMARY KEY NOT NULL CHECK(position > 0), "
            "profile_id INTEGER NOT NULL UNIQUE REFERENCES profiles(id) ON DELETE CASCADE)"
        )
    columns = {
        name: (kind.upper(), not_null, primary_key)
        for _, name, kind, not_null, _, primary_key in connection.execute(
            "PRAGMA table_info(profile_slots)"
        )
    }
    if (existing is not None and existing[0] != "table") or columns != {
        "position": ("INTEGER", 1, 1),
        "profile_id": ("INTEGER", 1, 0),
    }:
        raise RuntimeError("Stored slot schema is incompatible.")
    _sync_slots(connection)
    if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
        connection.execute("PRAGMA user_version = 2")


def _sync_slots(connection: sqlite3.Connection) -> None:
    """Keep occupied positions stable when legacy activation operations are used.

    Active profiles keep their positions; gaps are filled from the lowest
    free position, required profiles first. The activation set is re-read
    after the write lock is taken, since another connection may have
    changed activation in the meantime.
    """
    maximum, required = get_activation_policy()
    active = {
        row[0]
        for row in connection.execute("SELECT id FROM profiles WHERE is_active = 1")
    }
    assigned = dict(
        connection.execute("SELECT position, profile_id FROM profile_slots")
    )
    if set(assigned.values()) == active and all(
        position <= maximum for position in assigned
    ):
        return
    if not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    # Re-read after acquiring the write lock; another connection may have changed activation.
    active = {
        row[0]
        for row in connection.execute("SELECT id FROM profiles WHERE is_active = 1")
    }
    for position, profile_id in connection.execute(
        "SELECT position, profile_id FROM profile_slots"
    ).fetchall():
        if profile_id not in active or (position > maximum and len(active) <= maximum):
            connection.execute(
                "DELETE FROM profile_slots WHERE position = ?", (position,)
            )
    assigned = dict(
        connection.execute("SELECT position, profile_id FROM profile_slots")
    )
    for profile_id in sorted(
        active - set(assigned.values()),
        key=lambda identity: (identity not in required, identity),
    ):
        position = 1
        while position in assigned:
            position += 1
        connection.execute(
            "INSERT INTO profile_slots VALUES (?, ?)", (position, profile_id)
        )
        assigned[position] = profile_id


def _read_slot_state(
    connection: sqlite3.Connection,
) -> tuple[list[Profile], list[ProfileSlot]]:
    """Read settings and positions from the same SQLite transaction."""
    maximum, required = get_activation_policy()
    profiles = _read_profiles(connection)
    active = {profile.id for profile in profiles if profile.is_active}
    if not required <= active or len(active) > maximum:
        raise ValueError("Active profiles conflict with deployment policy.")
    assigned = dict(
        connection.execute("SELECT position, profile_id FROM profile_slots")
    )
    return profiles, [
        ProfileSlot(position, assigned.get(position))
        for position in range(1, maximum + 1)
    ]


def get_profile_slots(
    db_path: str | Path | None = None,
) -> tuple[list[Profile], list[ProfileSlot]]:
    """Return all profiles and exactly MAX_PROFILES display slots in one snapshot.

    Initialization runs before the read transaction opens, so a migration
    triggered during a read cannot conflict with the deferred BEGIN.
    """
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        if not connection.in_transaction:
            connection.execute("BEGIN")
        return _read_slot_state(connection)


def assign_profile_slot(
    position: int,
    expected_profile_id: int | None,
    db_path: str | Path | None = None,
    *,
    profile_id: int | None = None,
    label: str | None = None,
    source_profile_id: int | None = None,
    changes: dict[str, str | int | None] | None = None,
    own_rag_context: bool = False,
) -> tuple[list[Profile], list[ProfileSlot]]:
    """Create, edit and activate a slot atomically, or explicitly free an optional slot.

    The expected occupant prevents stale UI submissions from replacing another
    administrator's choice. Any failure also rolls back a newly inserted profile.
    """
    _validate_id(position)
    for identity in (expected_profile_id, profile_id, source_profile_id):
        if identity is not None:
            _validate_id(identity)
    if label is not None:
        _validate_changes({"label": label})
    if changes:
        _validate_changes(changes)
    if type(own_rag_context) is not bool or (
        label is not None and profile_id is not None
    ):
        raise ValueError("Invalid slot assignment.")
    if label is None and source_profile_id is not None:
        raise ValueError("A source requires profile creation.")
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        profiles, slots = _read_slot_state(connection)
        maximum, required = get_activation_policy()
        if position > maximum:
            raise ValueError("Slot exceeds MAX_PROFILES.")
        current = slots[position - 1].profile_id
        if current != expected_profile_id:
            raise ValueError("Slot changed; reload before replacing it.")
        if current in required:
            raise ValueError("Mandatory profiles cannot be replaced.")
        active = {profile.id for profile in profiles if profile.is_active}
        if profile_id is not None:
            _find_profile(connection, profile_id)
            if profile_id in active:
                raise ValueError("Profile already occupies a slot.")
        elif label is not None:
            profile_id = _insert_profile(connection, label, source_profile_id).id
        elif changes or own_rag_context:
            raise ValueError("An empty slot has no settings.")
        updates = dict(changes or {})
        if own_rag_context and profile_id is not None:
            if "rag_context_profile_id" in updates:
                raise ValueError("Conflicting RAG context settings.")
            updates["rag_context_profile_id"] = profile_id
        context_id = updates.get("rag_context_profile_id")
        if context_id is not None and context_id == current:
            raise ValueError("Shared corpus owner would be deactivated.")
        if profile_id == 1 and "model" in updates and not str(updates["model"]).strip():
            raise ValueError("Primary model must not be blank.")
        if updates and profile_id is not None:
            _update_profile(connection, profile_id, updates)
        active.discard(current)
        if profile_id is not None:
            active.add(profile_id)
        _write_active_profiles(connection, active, sync_slots=False)
        connection.execute("DELETE FROM profile_slots WHERE position = ?", (position,))
        if profile_id is not None:
            connection.execute(
                "INSERT INTO profile_slots VALUES (?, ?)", (position, profile_id)
            )
        _sync_slots(connection)
        return _read_slot_state(connection)


def _corpus_docs_dir(profile_id: int) -> str:
    """Assign a location once, retaining configured historical paths."""
    if profile_id == 1:
        directory = os.getenv("RAG_DOCS_DIR", "./documents")
    elif profile_id == 2 and os.getenv("RAG_DOCS_DIR_2", ""):
        directory = os.environ["RAG_DOCS_DIR_2"]
    else:
        directory = str(
            Path(os.getenv("LANCEDB_PATH", "./lancedb")) / "documents" / str(profile_id)
        )
    return str(Path(directory).absolute())


def _ensure_corpora(connection: sqlite3.Connection) -> None:
    """Guarantee one permanent corpus per profile, never removing existing ones.

    Missing corpora are created from the deployment directories (see
    ``_corpus_docs_dir``); existing rows, including administrator-renamed
    ones, are left untouched.
    """
    missing = connection.execute(
        "SELECT id, label FROM profiles WHERE id NOT IN (SELECT owner_profile_id FROM rag_corpora)"
    ).fetchall()
    if missing and not connection.in_transaction:
        connection.execute("BEGIN IMMEDIATE")
    for identity, label in missing:
        connection.execute(
            "INSERT OR IGNORE INTO rag_corpora (owner_profile_id, docs_dir, display_name) VALUES (?, ?, ?)",
            (identity, _corpus_docs_dir(identity), f"Corpus de {label}"),
        )


def _initialize_corpora(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version < 3:
        if not connection.in_transaction:
            connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS rag_corpora ("
            "owner_profile_id INTEGER PRIMARY KEY NOT NULL REFERENCES profiles(id) ON DELETE RESTRICT, "
            "docs_dir TEXT NOT NULL CHECK(length(docs_dir) > 0), "
            "display_name TEXT NOT NULL CHECK(length(trim(display_name)) > 0))"
        )
        # Freeze only absent values. Existing administrator values, including empty strings, survive.
        for identity, model, prompt in connection.execute(
            "SELECT id, model, system_prompt FROM profiles"
        ).fetchall():
            connection.execute(
                "UPDATE profiles SET model = ?, system_prompt = ? WHERE id = ?",
                (
                    _effective_value(identity, "model", model),
                    _effective_value(identity, "system_prompt", prompt),
                    identity,
                ),
            )
        connection.execute("PRAGMA user_version = 3")
    columns = {
        name: (kind.upper(), not_null, primary_key)
        for _, name, kind, not_null, _, primary_key in connection.execute(
            "PRAGMA table_info(rag_corpora)"
        )
    }
    if columns != {
        "owner_profile_id": ("INTEGER", 1, 1),
        "docs_dir": ("TEXT", 1, 0),
        "display_name": ("TEXT", 1, 0),
    }:
        raise RuntimeError("Stored corpus schema is incompatible.")
    _ensure_corpora(connection)


def list_corpora(db_path: str | Path | None = None) -> list[RagCorpus]:
    """Read permanent corpora, including those belonging to inactive profiles."""
    with closing(_connect_database(db_path)) as connection, connection:
        _initialize_schema(connection)
        return [
            RagCorpus(*row)
            for row in connection.execute(
                "SELECT owner_profile_id, docs_dir, display_name FROM rag_corpora ORDER BY owner_profile_id"
            )
        ]


def get_corpus(owner_profile_id: int, db_path: str | Path | None = None) -> RagCorpus:
    _validate_id(owner_profile_id)
    for corpus in list_corpora(db_path):
        if corpus.owner_profile_id == owner_profile_id:
            return corpus
    raise KeyError("Unknown corpus owner.")


def rename_corpus(
    owner_profile_id: int, display_name: str, db_path: str | Path | None = None
) -> RagCorpus:
    _validate_id(owner_profile_id)
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("Corpus name must not be blank.")
    with closing(_connect_database(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialize_schema(connection)
        cursor = connection.execute(
            "UPDATE rag_corpora SET display_name = ? WHERE owner_profile_id = ?",
            (display_name, owner_profile_id),
        )
        if cursor.rowcount != 1:
            raise KeyError("Unknown corpus owner.")
        row = connection.execute(
            "SELECT owner_profile_id, docs_dir, display_name FROM rag_corpora WHERE owner_profile_id = ?",
            (owner_profile_id,),
        ).fetchone()
        return RagCorpus(*row)
