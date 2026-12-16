"""SSE adaptation of the upstream chat stream for FastAPI.

Relays the provider bytes unchanged while accumulating the assistant text
for the chat log. From construction onward, :class:`ChatStreamingResponse`
owns the upstream client and response: its ``finally`` path closes them and
logs the exchange exactly once, whatever happens downstream (interruption,
client disconnect or close error).
"""

import codecs
import json
from collections.abc import AsyncIterator

import anyio
import httpx
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from core.chat import close_upstream
from core.chat_logs import ChatLog, log_chat_exchange


def _collect_delta_content(
    payload: str, assistant_parts: list[str], log: ChatLog
) -> None:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return
    if data.get("error"):
        log.task_error = "upstream_stream_error"
    choices = data.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        content = delta.get("content")
        if isinstance(content, str) and content:
            assistant_parts.append(content)


def _handle_sse_line(line: str, assistant_parts: list[str], log: ChatLog) -> None:
    line = line.strip()
    if not line.startswith("data:"):
        return
    payload = line[len("data:") :].strip()
    if not payload or payload == "[DONE]":
        return
    _collect_delta_content(payload, assistant_parts, log)


async def stream_with_log(
    response: httpx.Response, assistant_parts: list[str], log: ChatLog
) -> AsyncIterator[bytes]:
    """Relay SSE bytes while collecting the text before each downstream send."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    line_buffer = ""
    try:
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            line_buffer += decoder.decode(chunk, False)
            while "\n" in line_buffer:
                line, line_buffer = line_buffer.split("\n", 1)
                _handle_sse_line(line, assistant_parts, log)
            yield chunk
    finally:
        line_buffer += decoder.decode(b"", True)
        if line_buffer:
            _handle_sse_line(line_buffer, assistant_parts, log)


class ChatStreamingResponse(StreamingResponse):
    """Streaming response relaying the upstream SSE stream to the client.

    Ownership: construction transfers the upstream client and response to
    this response, which closes them in a shielded ``finally`` path and logs
    the exchange once the stream ends, is interrupted or the client
    disconnects.
    """

    def __init__(
        self, client: httpx.AsyncClient, response: httpx.Response, log: ChatLog
    ) -> None:
        self._assistant_parts: list[str] = []
        self._stream = stream_with_log(response, self._assistant_parts, log)
        super().__init__(self._stream, media_type="text/event-stream")
        self._client = client
        self._upstream_response = response
        self._log = log
        self._completed = False

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        except httpx.TimeoutException:
            self._log.task_error = "upstream_timeout"
            raise
        except httpx.HTTPError:
            self._log.task_error = "upstream_stream_error"
            raise
        else:
            self._completed = True

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            self._log.task_error = "stream_interrupted"
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await self._stream.aclose()
                try:
                    await close_upstream(self._client, self._upstream_response)
                except Exception:
                    self._log.task_error = (
                        self._log.task_error or "upstream_close_error"
                    )
                    raise
                finally:
                    if not self._completed and not self._log.task_error:
                        self._log.task_error = "stream_interrupted"
                    self._log.answer = "".join(self._assistant_parts)
                    await log_chat_exchange(self._log)
