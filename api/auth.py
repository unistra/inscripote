import os
import secrets

from fastapi import HTTPException, Request


def require_admin(request: Request) -> None:
    """Dépendance FastAPI protégeant les routes admin.

    - 401 : en-tête Authorization absent, malformé, ou token invalide.
    - Aucune exposition de la valeur du token dans les réponses.
    - ADMIN_API_TOKEN lu à l'appel (après load_dotenv dans main.py).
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
