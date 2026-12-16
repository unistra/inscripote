"""Streamlit admin UI entrypoint: authentication, navigation and sidebar.

Verifies the admin token against the FastAPI backend, then exposes the
authenticated pages through ``st.navigation``. ``ENVIRONMENT=test`` adds a
"— Test" title suffix and a warning banner.
"""

import os

from dotenv import load_dotenv

load_dotenv()

import httpx  # noqa: E402

import streamlit as st  # noqa: E402

from ui import api_client  # noqa: E402

ENVIRONMENT = os.getenv("ENVIRONMENT", "production")

if ENVIRONMENT == "test":
    _page_title = "Administration Chatbot — Test"
    _sidebar_caption = "Chatbot Inscripote — Test"
else:
    _page_title = "Administration Chatbot"
    _sidebar_caption = "Chatbot Inscripote"

st.set_page_config(
    page_title=_page_title,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("admin_token", None)


def _handle_login() -> None:
    if ENVIRONMENT == "test":
        st.warning("Instance de TEST — les modifications affectent la base de test.")
    else:
        st.info(
            "Instance de production — les modifications affectent la base de production."
        )
    st.title(_page_title, icon=":material/admin_panel_settings:")
    st.caption("Saisissez votre code d'accès pour continuer.")

    with st.form("login_form", border=True):
        token = st.text_input(
            "Code d'accès administrateur",
            type="password",
        )
        submitted = st.form_submit_button("Se connecter", type="primary")

    if submitted:
        if not token:
            st.error("Veuillez saisir votre code d'accès.")
            return
        try:
            if api_client.verify_token(token):
                st.session_state.admin_token = token
                st.rerun()
            else:
                st.error("Code d'accès invalide.")
        except httpx.HTTPError:
            st.error("Backend inaccessible. Vérifiez que FastAPI est démarré.")


def _handle_logout() -> None:
    st.session_state.admin_token = None
    for key in list(st.session_state):
        if (
            key.startswith(
                (
                    "config_",
                    "chat_test_",
                    "rag_",
                    "public_page_editor",
                    "logs_",
                    "log_download_",
                )
            )
            or key == "backend_rag_mode"
        ):
            del st.session_state[key]
    st.rerun()


if st.session_state.admin_token is None:
    _handle_login()
    st.stop()

if ENVIRONMENT == "test":
    st.warning("Instance de TEST — les modifications affectent la base de test.")
else:
    st.info(
        "Instance de production — les modifications affectent la base de production."
    )

with st.sidebar:
    st.title("Administration", icon=":material/admin_panel_settings:")
    st.caption(_sidebar_caption)
    st.divider()
    st.button(
        "Se déconnecter",
        icon=":material/logout:",
        on_click=_handle_logout,
        key="btn_logout",
        width="stretch",
    )

try:
    rag_enabled, public_page_editable = api_client.get_backend_capabilities()
except (api_client.ApiError, httpx.HTTPError):
    st.error(
        "Impossible de lire les fonctionnalités du backend. Réessayez ou reconnectez-vous."
    )
    st.stop()

st.session_state["backend_rag_mode"] = rag_enabled

pages = [st.Page("ui/pages/logs.py", title="Logs", icon=":material/description:")]
if rag_enabled:
    pages.append(
        st.Page(
            "ui/pages/documents.py", title="Documents RAG", icon=":material/folder:"
        )
    )
pages.append(
    st.Page(
        "ui/pages/configuration.py",
        title="Configuration",
        icon=":material/settings:",
    )
)
if public_page_editable:
    pages.append(
        st.Page(
            "ui/pages/appearance.py",
            title="Apparence",
            icon=":material/palette:",
        )
    )
pages.append(
    st.Page(
        "ui/pages/chatbot_test.py",
        title="Chatbot",
        icon=":material/chat:",
    )
)
page = st.navigation(pages, position="top")

st.title(page.title, icon=page.icon)
page.run()
