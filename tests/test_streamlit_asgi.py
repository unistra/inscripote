"""Le wrapper ASGI de l'admin Streamlit enregistre bien le middleware anti-framing.

Le comportement des en-têtes est déjà couvert pour le middleware par
``tests/test_security_headers.py`` ; ce fichier vérifie seulement le
câblage du wrapper (coût nul : ``st.App`` ne démarre pas de serveur à
l'import).
"""

import streamlit as st

import streamlit_asgi
from api.security_headers import SecurityHeadersMiddleware


def test_streamlit_wrapper_is_st_app():
    assert isinstance(streamlit_asgi.app, st.App)


def test_streamlit_wrapper_registers_security_middleware():
    # ``_user_middleware`` est l'attribut où st.App stocke les middlewares
    # utilisateur (instances de starlette.middleware.Middleware).
    registered = [entry.cls for entry in streamlit_asgi.app._user_middleware]
    assert SecurityHeadersMiddleware in registered
