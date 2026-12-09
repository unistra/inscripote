"""Shared validation and storage error handling for configuration routers."""

import logging
import sqlite3
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute


class ConfigRoute(APIRoute):
    """Route class keeping validation errors in the historical 422 format.

    Only ``loc``, ``type`` and ``msg`` of each error are returned: the
    rejected input values are never echoed back, which protects secrets
    accidentally submitted in a form field.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_handler = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original_handler(request)
            except RequestValidationError as exc:
                errors = [
                    {key: error[key] for key in ("loc", "type", "msg")}
                    for error in exc.errors()
                ]
                return JSONResponse(status_code=422, content={"detail": errors})

        return handler


@contextmanager
def storage_errors() -> Iterator[None]:
    """Translate configuration-storage failures into non-sensitive HTTP errors.

    Value errors become 422; a locked or busy database becomes 503 so the
    admin UI can retry; any other SQLite error and any RuntimeError
    (inconsistent stored schema) are logged with details and surfaced as a
    bare 500.
    """
    try:
        yield
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422, detail="Invalid configuration update."
        ) from exc
    except sqlite3.Error as exc:
        error_code = getattr(exc, "sqlite_errorcode", None)
        if error_code is not None and (error_code & 0xFF) in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        ):
            raise HTTPException(
                status_code=503, detail="Configuration storage temporarily unavailable."
            ) from exc
        logging.exception("Configuration storage failed.")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc
    except RuntimeError as exc:
        logging.exception("Stored configuration is inconsistent.")
        raise HTTPException(status_code=500, detail="Internal server error.") from exc
