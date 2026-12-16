"""Session-owned chat results backed by a bounded local HTTP worker pool."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import streamlit as st


@st.cache_resource(show_spinner=False)
def _executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="chatbot-test")


def submit(function: Callable[[], str]) -> Future[str]:
    # Workers never access Streamlit session state or render UI elements.
    return _executor().submit(function)
