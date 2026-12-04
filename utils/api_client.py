import io
import os
import zipfile
from collections.abc import Callable
from functools import partial

import httpx
import streamlit as st

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str):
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


def verify_token(token: str) -> bool:
    client = _get_client()
    response = client.get(
        "/api/admin/verify",
        headers={b"Authorization": f"Bearer {token}".encode("utf-8")},
    )
    return response.status_code == 200


def get_backend_capabilities() -> tuple[bool, bool]:
    response = _get_client().get("/api/admin/verify", headers=_headers())
    _raise_for_error(response)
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
    client = _get_client()
    response = client.get("/api/admin/logs", headers=_headers())
    _raise_for_error(response)
    return response.json()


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
    client = _get_client()
    response = client.request(
        "DELETE", "/api/admin/logs", headers=_headers(), json={"dates": dates}
    )
    _raise_for_error(response)
    return response.json()


def list_documents(profil: str, *, scope: str = "used") -> dict:
    client = _get_client()
    response = client.get(
        f"/api/admin/rag/{profil}/documents",
        headers=_headers(),
        params={"scope": scope},
    )
    _raise_for_error(response)
    return response.json()


def add_document(
    profil: str, filename: str, content: bytes, *, scope: str = "used"
) -> dict:
    client = _get_client()
    response = client.post(
        f"/api/admin/rag/{profil}/documents",
        headers=_headers(),
        params={"scope": scope},
        files={"file": (filename, content)},
    )
    _raise_for_error(response)
    return response.json()


def replace_document(
    profil: str, path: str, new_path: str, content: bytes, *, scope: str = "used"
) -> dict:
    client = _get_client()
    response = client.put(
        f"/api/admin/rag/{profil}/documents",
        headers=_headers(),
        params={"scope": scope, "path": path, "new_path": new_path},
        files={"file": (new_path, content)},
    )
    _raise_for_error(response)
    return response.json()


def delete_document(profil: str, path: str, *, scope: str = "used") -> dict:
    client = _get_client()
    response = client.delete(
        f"/api/admin/rag/{profil}/documents",
        headers=_headers(),
        params={"scope": scope, "path": path},
    )
    _raise_for_error(response)
    return response.json()


def move_document(
    profil: str, from_path: str, to_path: str, *, scope: str = "used"
) -> dict:
    client = _get_client()
    response = client.post(
        f"/api/admin/rag/{profil}/documents/move",
        headers=_headers(),
        params={"scope": scope},
        json={"from": from_path, "to": to_path},
    )
    _raise_for_error(response)
    return response.json()


def create_folder(profil: str, path: str, *, scope: str = "used") -> dict:
    client = _get_client()
    response = client.post(
        f"/api/admin/rag/{profil}/folders",
        headers=_headers(),
        params={"scope": scope},
        json={"path": path},
    )
    _raise_for_error(response)
    return response.json()


def delete_folder(profil: str, path: str, *, scope: str = "used") -> dict:
    client = _get_client()
    response = client.delete(
        f"/api/admin/rag/{profil}/folders",
        headers=_headers(),
        params={"scope": scope, "path": path},
    )
    _raise_for_error(response)
    return response.json()


def trigger_reindex(
    profil: str, *, scope: str = "used", embedding_model: str | None = None
) -> dict:
    client = _get_client()
    response = client.post(
        f"/api/admin/rag/{profil}/reindex",
        headers=_headers(),
        params={"scope": scope},
        json={"model": embedding_model} if embedding_model is not None else None,
    )
    _raise_for_error(response)
    return response.json()


def get_reindex_status(profil: str, *, scope: str = "used") -> dict:
    client = _get_client()
    response = client.get(
        f"/api/admin/rag/{profil}/reindex/status",
        headers=_headers(),
        params={"scope": scope},
    )
    _raise_for_error(response)
    return response.json()


def get_reranker_configuration(profile_id: int) -> dict:
    response = _get_client().get(
        f"/api/admin/profiles/{profile_id}/reranker", headers=_headers()
    )
    _raise_for_error(response)
    return response.json()


def save_reranker_configuration(profile_id: int, settings: dict) -> dict:
    response = _get_client().patch(
        f"/api/admin/profiles/{profile_id}/reranker", headers=_headers(), json=settings
    )
    _raise_for_error(response)
    return response.json()


def get_config() -> dict[str, str]:
    client = _get_client()
    response = client.get("/api/admin/config", headers=_headers())
    _raise_for_error(response)
    return response.json()


def list_rag_models(mode: str) -> list[str]:
    response = _get_client().get(
        "/api/admin/config/rag-models", headers=_headers(), params={"mode": mode}
    )
    _raise_for_error(response)
    return response.json()["models"]


def list_chat_models() -> list[str]:
    response = _get_client().get("/api/admin/config/models", headers=_headers())
    _raise_for_error(response)
    return response.json()["models"]


def update_config(changes: dict[str, str]) -> dict[str, str]:
    if not changes:
        raise ApiError(422, "Aucune modification à enregistrer.")
    client = _get_client()
    response = client.patch("/api/admin/config", headers=_headers(), json=changes)
    _raise_for_error(response)
    return response.json()


def list_profiles() -> dict:
    response = _get_client().get("/api/admin/profiles", headers=_headers())
    _raise_for_error(response)
    return response.json()


def list_profile_slots() -> dict:
    """Read all saved profiles and their persistent display positions."""
    response = _get_client().get("/api/admin/profiles/slots", headers=_headers())
    _raise_for_error(response)
    return response.json()


def assign_profile_slot(position: int, changes: dict) -> dict:
    """Submit a single atomic slot operation, including its expected occupant."""
    response = _get_client().put(
        f"/api/admin/profiles/slots/{position}", headers=_headers(), json=changes
    )
    _raise_for_error(response)
    return response.json()


def create_profile(label: str, source_profile_id: int | None = None) -> dict:
    body: dict = {"label": label}
    if source_profile_id is not None:
        body["source_profile_id"] = source_profile_id
    response = _get_client().post("/api/admin/profiles", headers=_headers(), json=body)
    _raise_for_error(response)
    return response.json()


def update_profile(profile_id: int, changes: dict) -> dict:
    if not changes:
        raise ApiError(422, "Aucune modification à enregistrer.")
    response = _get_client().patch(
        f"/api/admin/profiles/{profile_id}", headers=_headers(), json=changes
    )
    _raise_for_error(response)
    return response.json()


def set_active_profiles(profile_ids: list[int]) -> dict:
    response = _get_client().put(
        "/api/admin/profiles/active",
        headers=_headers(),
        json={"profile_ids": profile_ids},
    )
    _raise_for_error(response)
    return response.json()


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
    response = _get_client().get("/api/admin/rag/corpora", headers=_headers())
    _raise_for_error(response)
    return response.json()


def get_corpus_info(profil: str, *, scope: str = "used") -> dict:
    response = _get_client().get(
        f"/api/admin/rag/{profil}/corpus", headers=_headers(), params={"scope": scope}
    )
    _raise_for_error(response)
    return response.json()


def rename_corpus(profil: str, display_name: str) -> dict:
    response = _get_client().patch(
        f"/api/admin/rag/{profil}/corpus",
        headers=_headers(),
        json={"display_name": display_name},
    )
    _raise_for_error(response)
    return response.json()


def initialize_corpus(profil: str) -> dict:
    response = _get_client().post(f"/api/admin/rag/{profil}/corpus", headers=_headers())
    _raise_for_error(response)
    return response.json()


def copy_corpus(profil: str, source_owner_id: int, display_name: str) -> dict:
    response = _get_client().post(
        f"/api/admin/rag/{profil}/corpus/copy",
        headers=_headers(),
        json={"source_owner_id": source_owner_id, "display_name": display_name},
    )
    _raise_for_error(response)
    return response.json()


def get_public_page() -> dict:
    response = _get_client().get("/api/admin/public-page", headers=_headers())
    _raise_for_error(response)
    return response.json()


def preview_public_page(page: dict, *, section: str = "header") -> str:
    response = _get_client().post(
        "/api/admin/public-page/preview",
        headers=_headers(),
        params={"section": section},
        json=page,
    )
    _raise_for_error(response)
    return response.text


def publish_public_page(page: dict, revision: int) -> dict:
    response = _get_client().put(
        "/api/admin/public-page",
        headers=_headers(),
        json={"page": page, "revision": revision},
    )
    _raise_for_error(response)
    return response.json()
