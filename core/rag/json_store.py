"""Atomic JSON file writes shared by the RAG index and admin modules.

Every persisted RAG state file (pointer, pending deletions, reindex status,
embedding metadata) is published the same way: write a uniquely named
temporary file in the target directory, fsync it, then rename it over the
target. A crash therefore leaves either the previous content or the new one,
never a torn file.

Error semantics: on any failure the temporary file is removed, but a
cleanup failure never masks the original error — the caller always sees
the exception that broke the write.
"""

import json
import os
import uuid
from pathlib import Path


def write_json_atomic(path: Path, value: object) -> None:
    """Write ``value`` as JSON to ``path`` by atomic replacement.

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
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
