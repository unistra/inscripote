"""Session-state helpers and API error display shared by the documents page.

Single evaluation point for the upload limit on the Streamlit side: the page
script binds ``MAX_UPLOAD_SIZE_MB = max_upload_size_mb()`` on every run, so a
changed ``RAG_MAX_UPLOAD_SIZE_MB`` is picked up on rerun (module imports are
cached, module-level constants would freeze). The backend reads its own
parameter independently (``core/rag/documents.py``).

Moved verbatim from ``ui/pages/documents.py`` (PR 13), except the 413 message
which now calls ``max_upload_size_mb()``.
"""

import httpx
import streamlit as st

from shared.settings import upload_limit_mb
from ui import api_client


def max_upload_size_mb() -> int:
    """Read the limit on each call; page scripts rerun, imported modules do not."""
    return upload_limit_mb()


def _api_error_message(error: Exception) -> str:
    if isinstance(error, api_client.ApiError):
        if error.status_code == 401:
            return "Session expirée. Veuillez vous reconnecter."
        if error.status_code == 409:
            return error.detail
        if error.status_code == 413:
            return f"Fichier trop volumineux (max {max_upload_size_mb()} Mo)."
        return f"Erreur : {error.detail}"
    if isinstance(error, httpx.HTTPError):
        return "Backend inaccessible."
    return f"Erreur inattendue : {error}"


def _handle_api_error(error: Exception) -> None:
    st.error(_api_error_message(error))


def _reindex_state(profil: str, scope: str | None = None) -> dict:
    scope = (
        scope
        if scope is not None
        else st.session_state.get(f"rag_scope_{profil}", "used")
    )
    return st.session_state.setdefault("rag_reindex", {}).setdefault(
        profil if scope == "used" else f"{profil}_own",
        {"triggered": False, "polling": False, "last_status": None},
    )
