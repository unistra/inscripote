"""Bearer token authentication for the admin API routes.

``require_admin`` compares the ``Authorization: Bearer`` header against
``ADMIN_API_TOKEN`` in constant time and never exposes the token value.
"""

import os
import secrets

from fastapi import HTTPException, Request


def require_admin(request: Request) -> None:
    """FastAPI dependency protecting the admin routes.

    ``ADMIN_API_TOKEN`` is read at call time (after the ``load_dotenv`` in
    ``main.py``); the token value is never exposed in responses.

    Raises:
        HTTPException: 401 when the Authorization header is missing or
            malformed, or when the token does not match.
    """
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401, detail="Authorization header missing or malformed."
        )
    token = auth_header[len("Bearer ") :].strip()
    if not token:
        raise HTTPException(
            status_code=401, detail="Authorization header missing or malformed."
        )
    admin_token = os.getenv("ADMIN_API_TOKEN")
    if not admin_token or not secrets.compare_digest(
        token.encode("utf-8"), admin_token.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid admin token.")
