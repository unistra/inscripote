"""HTTP client for every FastAPI admin API call made by the Streamlit UI.

Holds the shared ``httpx.Client`` (``@st.cache_resource``, base URL from
``FASTAPI_URL``), attaches the bearer token from the session state and
translates transport and API failures into ``ApiError``.
"""

import io
import os
import zipfile
from collections.abc import Callable
from functools import partial

import httpx
import streamlit as st

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{status_code}: {detail}")


@st.cache_resource
def _get_client() -> httpx.Client:
    return httpx.Client(base_url=FASTAPI_URL, timeout=30.0)


def _headers() -> dict:
    token = st.session_state.get("admin_token")
    if not token:
        raise ApiError(401, "Non authentifié.")
    return {"Authorization": f"Bearer {token}"}


def _raise_for_error(response: httpx.Response) -> None:
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise ApiError(response.status_code, str(detail))


def _request(
    method: str,
    path: str,
    *,
    params: dict | None = None,
    json: dict | None = None,
    files: dict | None = None,
) -> httpx.Response:
    """Send an admin-authenticated request.

    Client and headers are resolved through the module-level helpers at call
    time, so callers (and tests) can substitute them.

    Returns:
        The raw response; callers pick ``.json()``, ``.text`` or ``.content``.

    Raises:
        ApiError: When no admin token is in the session state, or when the
            API responds with an error status.
    """
    response = _get_client().request(
        method, path, headers=_headers(), params=params, json=json, files=files
    )
    _raise_for_error(response)
    return response


def verify_token(token: str) -> bool:
    client = _get_client()
    response = client.get(
        "/api/admin/verify",
        headers={b"Authorization": f"Bearer {token}".encode("utf-8")},
    )
    return response.status_code == 200


def get_backend_capabilities() -> tuple[bool, bool]:
    response = _request("GET", "/api/admin/verify")
    try:
        state = response.json()
        mode = state["rag_mode"]
        editable = state.get("public_page_editable", False)
    except (ValueError, KeyError, TypeError) as error:
        raise ApiError(502, "État RAG du backend invalide.") from error
    if not isinstance(mode, bool) or not isinstance(editable, bool):
        raise ApiError(502, "Fonctionnalités du backend invalides.")
    return mode, editable


def list_logs() -> dict:
    return _request("GET", "/api/admin/logs").json()


def download_log(date: str, format: str = "historical") -> bytes:
    client = _get_client()
    response = client.get(
        f"/api/admin/logs/{date}/download",
        headers=_headers(),
        params={"format": format},
        timeout=120.0,
    )
    _raise_for_error(response)
    return response.content


def build_log_download(
    dates: list[str], format: str = "historical"
) -> tuple[bytes, str, str]:
    if len(dates) == 1:
        content = download_log(dates[0], format=format)
        return content, f"logs_{dates[0]}.csv", "text/csv"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for date in dates:
            content = download_log(date, format=format)
            zf.writestr(f"logs_{date}.csv", content)
    buffer.seek(0)
    return buffer.read(), "logs.zip", "application/zip"


def delete_logs(dates: list[str]) -> dict:
    return _request("DELETE", "/api/admin/logs", json={"dates": dates}).json()


def list_documents(profil: str, *, scope: str = "used") -> dict:
    return _request(
        "GET", f"/api/admin/rag/{profil}/documents", params={"scope": scope}
    ).json()


def add_document(
    profil: str, filename: str, content: bytes, *, scope: str = "used"
) -> dict:
    return _request(
        "POST",
        f"/api/admin/rag/{profil}/documents",
        params={"scope": scope},
        files={"file": (filename, content)},
    ).json()


def replace_document(
    profil: str, path: str, new_path: str, content: bytes, *, scope: str = "used"
) -> dict:
    return _request(
        "PUT",
        f"/api/admin/rag/{profil}/documents",
        params={"scope": scope, "path": path, "new_path": new_path},
        files={"file": (new_path, content)},
    ).json()


def delete_document(profil: str, path: str, *, scope: str = "used") -> dict:
    return _request(
        "DELETE",
        f"/api/admin/rag/{profil}/documents",
        params={"scope": scope, "path": path},
    ).json()


def move_document(
    profil: str, from_path: str, to_path: str, *, scope: str = "used"
) -> dict:
    return _request(
        "POST",
        f"/api/admin/rag/{profil}/documents/move",
        params={"scope": scope},
        json={"from": from_path, "to": to_path},
    ).json()


def create_folder(profil: str, path: str, *, scope: str = "used") -> dict:
    return _request(
        "POST",
        f"/api/admin/rag/{profil}/folders",
        params={"scope": scope},
        json={"path": path},
    ).json()


def delete_folder(profil: str, path: str, *, scope: str = "used") -> dict:
    return _request(
        "DELETE",
        f"/api/admin/rag/{profil}/folders",
        params={"scope": scope, "path": path},
    ).json()


def trigger_reindex(
    profil: str, *, scope: str = "used", embedding_model: str | None = None
) -> dict:
    return _request(
        "POST",
        f"/api/admin/rag/{profil}/reindex",
        params={"scope": scope},
        json={"model": embedding_model} if embedding_model is not None else None,
    ).json()


def get_reindex_status(profil: str, *, scope: str = "used") -> dict:
    return _request(
        "GET", f"/api/admin/rag/{profil}/reindex/status", params={"scope": scope}
    ).json()


def get_reranker_configuration(profile_id: int) -> dict:
    return _request("GET", f"/api/admin/profiles/{profile_id}/reranker").json()


def save_reranker_configuration(profile_id: int, settings: dict) -> dict:
    return _request(
        "PATCH", f"/api/admin/profiles/{profile_id}/reranker", json=settings
    ).json()


def get_config() -> dict[str, str]:
    return _request("GET", "/api/admin/config").json()


def list_rag_models(mode: str) -> list[str]:
    return _request(
        "GET", "/api/admin/config/rag-models", params={"mode": mode}
    ).json()["models"]


def list_chat_models() -> list[str]:
    return _request("GET", "/api/admin/config/models").json()["models"]


def update_config(changes: dict[str, str]) -> dict[str, str]:
    if not changes:
        raise ApiError(422, "Aucune modification à enregistrer.")
    return _request("PATCH", "/api/admin/config", json=changes).json()


def list_profiles() -> dict:
    return _request("GET", "/api/admin/profiles").json()


def list_profile_slots() -> dict:
    """Read all saved profiles and their persistent display positions."""
    return _request("GET", "/api/admin/profiles/slots").json()


def assign_profile_slot(position: int, changes: dict) -> dict:
    """Submit a single atomic slot operation, including its expected occupant."""
    return _request("PUT", f"/api/admin/profiles/slots/{position}", json=changes).json()


def create_profile(label: str, source_profile_id: int | None = None) -> dict:
    body: dict = {"label": label}
    if source_profile_id is not None:
        body["source_profile_id"] = source_profile_id
    return _request("POST", "/api/admin/profiles", json=body).json()


def update_profile(profile_id: int, changes: dict) -> dict:
    if not changes:
        raise ApiError(422, "Aucune modification à enregistrer.")
    return _request("PATCH", f"/api/admin/profiles/{profile_id}", json=changes).json()


def set_active_profiles(profile_ids: list[int]) -> dict:
    return _request(
        "PUT", "/api/admin/profiles/active", json={"profile_ids": profile_ids}
    ).json()


def send_chat(
    messages: list[dict[str, str]],
    profile: str = "1",
    question_id: str | None = None,
) -> str:
    return prepare_chat(messages, profile, question_id)()


def prepare_chat(
    messages: list[dict[str, str]], profile: str = "1", question_id: str | None = None
) -> Callable[[], str]:
    """Capture session credentials on the UI thread, before starting HTTP work."""
    admin_headers = _headers()
    chat_key = os.getenv("CHATBOT_ACCESS_KEY")
    if not chat_key:
        raise ApiError(
            503, "L'accès au chatbot n'est pas configuré pour cette interface."
        )
    client = _get_client()
    return partial(
        _send_chat, client, admin_headers, chat_key, messages, profile, question_id
    )


def _send_chat(
    client: httpx.Client,
    admin_headers: dict,
    chat_key: str,
    messages: list[dict[str, str]],
    profile: str,
    question_id: str | None,
) -> str:
    verification = client.get("/api/admin/verify", headers=admin_headers)
    _raise_for_error(verification)
    body: dict = {"messages": messages, "stream": False}
    if question_id is not None:
        body["question_id"] = question_id
    response = client.post(
        "/api/chat",
        params={"type": profile},
        headers={"Authorization": f"Bearer {chat_key}"},
        json=body,
        timeout=httpx.Timeout(300.0, connect=10.0),
    )
    _raise_for_error(response)
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ApiError(502, "Réponse du chatbot invalide.") from error
    if not isinstance(content, str) or not content.strip():
        raise ApiError(502, "Le chatbot a renvoyé une réponse vide.")
    return content


def list_corpora() -> dict:
    return _request("GET", "/api/admin/rag/corpora").json()


def get_corpus_info(profil: str, *, scope: str = "used") -> dict:
    return _request(
        "GET", f"/api/admin/rag/{profil}/corpus", params={"scope": scope}
    ).json()


def rename_corpus(profil: str, display_name: str) -> dict:
    return _request(
        "PATCH", f"/api/admin/rag/{profil}/corpus", json={"display_name": display_name}
    ).json()


def initialize_corpus(profil: str) -> dict:
    return _request("POST", f"/api/admin/rag/{profil}/corpus").json()


def copy_corpus(profil: str, source_owner_id: int, display_name: str) -> dict:
    return _request(
        "POST",
        f"/api/admin/rag/{profil}/corpus/copy",
        json={"source_owner_id": source_owner_id, "display_name": display_name},
    ).json()


def get_public_page() -> dict:
    return _request("GET", "/api/admin/public-page").json()


def preview_public_page(page: dict, *, section: str = "header") -> str:
    return _request(
        "POST", "/api/admin/public-page/preview", params={"section": section}, json=page
    ).text


def publish_public_page(page: dict, revision: int) -> dict:
    return _request(
        "PUT", "/api/admin/public-page", json={"page": page, "revision": revision}
    ).json()
