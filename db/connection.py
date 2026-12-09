"""SQLite connection helpers shared by the storage modules.

Database path resolution and the per-operation connection factory, used by
every store operation and by the public-page store.
"""

import os
import sqlite3
from pathlib import Path


def database_path(db_path: str | Path | None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return Path(os.getenv("CONFIG_DB_PATH", "config/config.sqlite3"))


def connect_database(db_path: str | Path | None) -> sqlite3.Connection:
    """Open one connection for a single operation, foreign keys enabled.

    The parent directory is created when missing. Each public operation
    closes its connection afterwards, keeping SQLite's file locking as the
    only cross-process serialization.
    """
    path = database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection
