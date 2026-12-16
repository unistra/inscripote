"""Deployment settings shared by the backend and administration UI."""

import os


def upload_limit_mb() -> int:
    raw = os.getenv("RAG_MAX_UPLOAD_SIZE_MB", "10")
    try:
        value = int(raw)
        if value <= 0:
            raise ValueError
    except (ValueError, TypeError) as error:
        raise ValueError(
            "RAG_MAX_UPLOAD_SIZE_MB doit être un entier strictement positif (en Mo)."
        ) from error
    return value
