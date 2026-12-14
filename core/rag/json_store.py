"""Atomic JSON file writes shared by the RAG index and admin modules.

Every persisted RAG state file (pointer, pending deletions, reindex status,
embedding metadata) is published the same way: write a uniquely named
temporary file in the target directory, fsync it, then rename it over the
target and fsync the parent directory so the rename itself is persisted. A
crash therefore leaves either the previous content or the new one, never a
torn file.

Error semantics: on any failure the temporary file is removed, but a
cleanup failure never masks the original error — the caller always sees
the exception that broke the write. The directory fsync is best-effort: a
filesystem that rejects it never fails an already-published write.
"""

import json
import os
import uuid
from pathlib import Path


def _fsync_directory(directory: Path) -> None:
    """Persist a directory entry with a best-effort ``fsync``.

    Some filesystems reject ``fsync`` on a directory descriptor; the rename
    has already succeeded at that point, so such a failure must not fail
    the write.
    """
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def write_json_atomic(path: Path, value: object) -> None:
    """Write ``value`` as JSON to ``path`` by atomic replacement.

    The content is fsynced before the rename and the parent directory is
    fsynced afterwards (best-effort), so a crash leaves either the previous
    content or the new one, and the replacement survives a power loss.

    Args:
        path: Target file; its parent directory is created when missing.
        value: JSON-serializable content.

    Raises:
        OSError: If the directory, temporary file or rename fails.
        TypeError: If ``value`` is not JSON-serializable. The temporary file
            is cleaned up and the original error propagates unchanged.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4()}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
