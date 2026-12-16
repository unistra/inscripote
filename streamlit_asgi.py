"""ASGI wrapper for the Streamlit admin, with anti-framing security headers.

The Streamlit admin is exposed publicly (login form included) and the
Streamlit server sends no anti-framing headers by default. This wrapper
serves it through ``st.App`` (Streamlit's ASGI/uvicorn integration) with
the same middleware as the FastAPI backend, so ``frame-ancestors 'none'``
and ``X-Frame-Options: DENY`` also apply to the administration interface.

Run with:

    streamlit run streamlit_asgi.py --server.port 8501 --server.address 0.0.0.0

The middleware is pure ASGI (``api.security_headers``), so non-HTTP scopes
pass through untouched: Streamlit's WebSockets are unaffected.
"""

import streamlit as st
from starlette.middleware import Middleware

from api.security_headers import SecurityHeadersMiddleware

app = st.App(
    "streamlit_app.py",
    middleware=[Middleware(SecurityHeadersMiddleware)],
)
