"""Embedding and reranker model selection widget for the Streamlit UI.

``select_rag_model`` lists the catalog for the given mode through the API
client, caching it in the session state for 60 seconds.
"""

from collections.abc import Callable
from time import monotonic
from typing import Literal

import httpx
import streamlit as st

from ui import api_client


def select_rag_model(
    label: str,
    mode: Literal["embedding", "rerank"],
    saved_model: str,
    *,
    key: str,
    disabled: bool,
    draft_model: str | None = None,
    on_change: Callable[[], None] | None = None,
) -> str | None:
    cache = st.session_state.setdefault("rag_model_catalog", {})
    cached = cache.get(mode)
    if cached is None or monotonic() - cached[0] >= 60:
        try:
            models = api_client.list_rag_models(mode)
        except (api_client.ApiError, httpx.HTTPError):
            models = []
        cached = cache[mode] = (monotonic(), models)

    available = cached[1]
    options = available
    if saved_model and saved_model not in available:
        options = [saved_model, *available]
    if draft_model is not None:
        if draft_model not in options:
            options = [*options, draft_model]
        st.session_state.setdefault(key, draft_model)
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]

    model = st.selectbox(
        label,
        options,
        index=(
            options.index(saved_model)
            if draft_model is None and saved_model in options
            else None
        ),
        key=key,
        disabled=disabled or not available,
        on_change=on_change,
    )
    if not available:
        st.caption("Aucun modèle disponible dans le catalogue pour cet usage.")
    return model
