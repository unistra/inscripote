"""ASGI wrapper de l'admin Streamlit avec en-têtes de sécurité anti-framing.

L'admin Streamlit est exposé publiquement (formulaire de login inclus) ; le
serveur Streamlit n'émet aucun en-tête anti-framing par défaut. Ce wrapper le
sert via ``st.App`` (intégration ASGI/uvicorn de Streamlit) avec le même
middleware que le backend FastAPI, pour que ``frame-ancestors 'none'`` et
``X-Frame-Options: DENY`` s'appliquent aussi à l'interface d'administration.

Lancer avec :

    streamlit run streamlit_asgi.py --server.port 8501 --server.address 0.0.0.0

Le middleware étant ASGI pur (``api.security_headers``), il laisse passer les
scopes non-HTTP : les WebSockets de Streamlit ne sont pas affectés.
"""

import streamlit as st
from starlette.middleware import Middleware

from api.security_headers import SecurityHeadersMiddleware

app = st.App(
    "streamlit_app.py",
    middleware=[Middleware(SecurityHeadersMiddleware)],
)
