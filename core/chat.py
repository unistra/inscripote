"""Chat exchange orchestration and LLM provider calls.

The HTTP layer (``api/routes/chat.py``) owns validation, authentication and
response building; this service owns the exchange itself: profile resolution,
optional RAG context injection and the upstream LLM call. Configuration is
injected through :class:`ChatSettings` — nothing here reads the environment
at import time, so each application instance keeps its own settings even
when ``main`` is executed several times in one process.
"""

import asyncio
import logging
from dataclasses import dataclass

import anyio
import httpx

from core.chat_logs import ChatLog
from core.profiles import ChatProfile, resolve_chat_profile

UPSTREAM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


@dataclass
class ChatSettings:
    """Runtime configuration of one chat application instance."""

    access_key: str
    rag_mode: bool
    api_key: str
    api_url: str


class ChatServiceError(Exception):
    """Exchange failure carrying the HTTP status and the log code to report."""

    def __init__(
        self, status_code: int, detail: str, log_code: str | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.log_code = log_code or f"http_{status_code}"


def _build_sources(docs: list) -> list[dict]:
    """Build one source entry per retrieved passage, in injection order."""
    sources = []
    for doc in docs:
        meta = getattr(doc, "meta_data", None)
        if not isinstance(meta, dict):
            meta = {}
        sources.append(
            {
                "source": meta.get("source_path") or getattr(doc, "name", None) or None,
                "source_url": meta.get("source_url") or meta.get("url"),
                "page": meta.get("page"),
                "chunk": meta.get("chunk"),
            }
        )
    return sources


async def close_upstream(
    client: httpx.AsyncClient, response: httpx.Response | None
) -> None:
    """Close the upstream response and client under a shielded cancel scope.

    Safe to call while the enclosing task is being cancelled: the shield lets
    the connections close instead of leaking.
    """
    with anyio.CancelScope(shield=True):
        try:
            if response is not None and not response.is_closed:
                await response.aclose()
        finally:
            if not client.is_closed:
                await client.aclose()


def upstream_error_code(error: httpx.HTTPError) -> str:
    """Map an upstream transport error to the code stored in the chat log."""
    if isinstance(error, httpx.TimeoutException):
        return "upstream_timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return "upstream_http_error"
    return "upstream_transport_error"


class ChatService:
    """One chat service instance bound to the settings of its application."""

    def __init__(self, settings: ChatSettings, rag=None) -> None:
        self.settings = settings
        # RAG module, injected by the assembly when RAG_MODE is on. Never
        # imported here so that agno/lancedb stay unused in proxy mode.
        self.rag = rag

    async def resolve_selected_profile(self, model_type: str | None) -> ChatProfile:
        """Resolve the active chat profile for ``model_type`` off the loop."""
        return await asyncio.to_thread(resolve_chat_profile, model_type)

    async def inject_rag_context(
        self,
        messages: list,
        selected: ChatProfile,
        chat_log: ChatLog,
        model_type: str | None,
    ) -> list:
        """Search the knowledge base and augment the messages for RAG mode.

        The retrieved passages are recorded on ``chat_log`` (contexts, aligned
        source metadata and candidate count) and the ``<references>`` block is
        appended to the last user message.

        Raises:
            ChatServiceError: With a 503 status when the profile has no
                usable context.
        """
        from core.rag.contexts import ContextUnavailableError
        from core.rag.index import IndexEmbeddingMetadataError

        chat_log.retrieval_k = selected.profile.reranker.retrieval_k
        if selected.rag_type is None or not selected.rag_context_available:
            raise ChatServiceError(503, "RAG context unavailable for this profile.")
        logging.info("[CHAT] RAG mode: injecting context (type=%s)", model_type or "1")
        try:
            (
                augmented_messages,
                docs,
                candidate_count,
            ) = await self.rag.inject_context_with_docs(
                messages, selected.rag_type, selected.rag_config
            )
            chat_log.retrieved_contexts = [doc.content for doc in docs]
            chat_log.retrieved_sources = _build_sources(docs)
            chat_log.retrieved_count = candidate_count
        except IndexEmbeddingMetadataError as error:
            raise ChatServiceError(503, str(error)) from error
        except ContextUnavailableError as error:
            raise ChatServiceError(
                503, "RAG context unavailable or not indexed."
            ) from error
        return augmented_messages

    async def open_upstream(
        self, data: dict
    ) -> tuple[httpx.AsyncClient, httpx.Response]:
        """Build and send the upstream LLM request.

        Ownership contract: the caller owns the returned client and response
        and must close them (``close_upstream``) until it hands them to a
        streaming response. On any failure — including cancellation — this
        method closes both under a shielded scope before re-raising, so a
        failed open never leaks the connection.
        """
        is_stream = bool(data.get("stream"))
        client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)
        response: httpx.Response | None = None
        try:
            headers = {
                "Authorization": f"Bearer {self.settings.api_key}",
                "Content-Type": "application/json",
            }
            request = client.build_request(
                "POST", self.settings.api_url, headers=headers, json=data
            )
            response = await client.send(request, stream=is_stream)
            response.raise_for_status()
        except BaseException:
            await close_upstream(client, response)
            raise
        return client, response

    def parse_answer(self, response: httpx.Response) -> dict:
        """Validate the buffered upstream JSON and return the assistant payload.

        Raises:
            ChatServiceError: With a 502 status when the provider answer is
                missing or malformed.
        """
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Missing assistant text")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ChatServiceError(
                502, "Invalid response from the assistant service."
            ) from error
        return data
