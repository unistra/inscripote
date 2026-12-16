"""Persistence of the published public page.

The ``public_page`` table holds the single published page row (``id = 1``)
with its revision counter. Reads are plain selects; publication uses
optimistic concurrency — the caller's revision must match the stored one
inside a ``BEGIN IMMEDIATE`` transaction. ``ensure_schema`` creates the table
idempotently from ``config_store.initialize_database`` on the caller's
connection and transaction; the layout is not versioned and existing
databases keep their row untouched.
"""

import sqlite3
from contextlib import closing

from db.connection import connect_database


class PublicPageConflictError(RuntimeError):
    """The public page was published by another editor."""


def ensure_schema(connection: sqlite3.Connection) -> None:
    """Create the public_page table idempotently in the caller's transaction.

    Called by ``config_store.initialize_database`` on the same connection,
    without its own transaction or commit.
    """
    connection.execute(
        "CREATE TABLE IF NOT EXISTS public_page ("
        "id INTEGER PRIMARY KEY CHECK(id = 1), "
        "revision INTEGER NOT NULL, content TEXT NOT NULL)"
    )


def get_public_page() -> tuple[int, str | None]:
    with closing(connect_database(None)) as connection:
        row = connection.execute(
            "SELECT revision, content FROM public_page WHERE id = 1"
        ).fetchone()
    return row if row is not None else (0, None)


def publish_public_page(revision: int, content: str) -> int:
    """Publish page content with optimistic concurrency on the revision.

    The caller's revision must match the stored one (0 when unpublished).
    The check and the write share the same BEGIN IMMEDIATE transaction.

    Returns:
        The new revision.

    Raises:
        PublicPageConflictError: If a concurrent publication changed the
            stored revision in the meantime.
    """
    with closing(connect_database(None)) as connection, connection:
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
