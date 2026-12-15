"""HTTP route of the public chat proxy.

The route owns the HTTP contract (access key, body validation, status codes)
and delegates the exchange itself to :class:`core.chat.ChatService`. Call
:func:`create_chat_router` once per application instance: the settings and
the service are captured in the handler closures, so re-executing ``main``
in the same process builds an independent router instead of reconfiguring
applications that were already created.
"""

import asyncio
import json
import logging
import uuid

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request

from api.streaming import ChatStreamingResponse
from core.chat import ChatService, ChatServiceError, close_upstream, upstream_error_code
from core.chat_logs import ChatLog, log_chat_exchange, now_iso
from api.common import storage_errors

# Abuse guards for the public endpoint: generous versus legitimate traffic.
MAX_MESSAGES = 100
MAX_CONTENT_CHARS = 16_000


def create_chat_router(service: ChatService) -> APIRouter:
    """Build the ``/api/chat`` router bound to one application instance."""
    router = APIRouter()

    def _require_chat_access(request: Request) -> None:
        """Validate the chat access key before reading the request body."""
        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            raise HTTPException(
                status_code=401, detail="Authorization header missing or malformed."
            )

        token = auth_header.split(" ")[1]
        if token != service.settings.access_key:
            raise HTTPException(status_code=403, detail="Invalid access key.")

    async def _read_chat_data(request: Request) -> dict:
        try:
            data = await request.json()
        except ValueError as error:
            raise HTTPException(400, "Invalid JSON request body.") from error
        if not isinstance(data, dict):
            raise HTTPException(422, "Request body must be an object.")
        messages = data.get("messages", [])
        if (
            not isinstance(messages, list)
            or len(messages) > MAX_MESSAGES
            or any(
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or message.get("role") == "system"
                or not isinstance(message.get("content"), (str, list))
                or len(message["content"]) > MAX_CONTENT_CHARS
                for message in messages
            )
        ):
            raise HTTPException(422, "Invalid messages structure.")
        if "stream" in data and not isinstance(data["stream"], bool):
            raise HTTPException(422, "stream must be a boolean.")
        return data

    @router.post(
        "/api/chat",
        response_model=None,
        responses={
            400: {"description": "Invalid JSON request body."},
            401: {"description": "Authorization header missing or malformed."},
            403: {"description": "Invalid access key."},
            422: {
                "description": "Invalid request structure, messages, profile ID or question_id."
            },
            500: {"description": "Internal server error."},
            502: {"description": "Error communicating with the assistant service."},
            503: {
                "description": (
                    "Configuration storage temporarily unavailable, or RAG context "
                    "unavailable for this profile or not indexed."
                )
            },
        },
    )
    async def chat_proxy(request: Request) -> dict | ChatStreamingResponse:
        """Proxy for the chat API.

        Receives a request from the frontend, adds authentication, and
        forwards it. Requires a valid access key in the Authorization
        header.
        """
        _require_chat_access(request)

        chat_log = ChatLog(
            request_id=uuid.uuid4().hex,
            question="",
            rag_mode=service.settings.rag_mode,
            timestamp=now_iso(),
        )
        stream_owns_client = False
        try:
            model_type = request.query_params.get("type")
            data = await _read_chat_data(request)

            messages = data.get("messages", []) or []
            question = messages[-1]["content"] if messages else "[no content]"
            chat_log.question = (
                question
                if isinstance(question, str)
                else json.dumps(question, ensure_ascii=False)
            )
            question_id = data.pop("question_id", "")
            if not isinstance(question_id, str):
                raise HTTPException(
                    status_code=422, detail="question_id must be a string."
                )
            chat_log.question_id = question_id

            with storage_errors():
                selected = await service.resolve_selected_profile(model_type)
            chat_log.profile_id = str(selected.profile.id)
            chat_log.model = selected.model

            if service.settings.rag_mode:
                data["messages"] = await service.inject_rag_context(
                    messages, selected, chat_log, model_type
                )

            data["model"] = selected.model

            # Ownership phase 1: a failed open_upstream closes the connection
            # itself; from here the caller owns client and response until the
            # streaming response is built, then ChatStreamingResponse takes over.
            client, response = await service.open_upstream(data)
            try:
                if bool(data.get("stream")):
                    stream_response = ChatStreamingResponse(client, response, chat_log)
                    stream_owns_client = True
                    return stream_response
                response_data = service.parse_answer(response)
            finally:
                if not stream_owns_client:
                    await close_upstream(client, response)
            chat_log.answer = response_data["choices"][0]["message"]["content"]
            return response_data
        except HTTPException as error:
            chat_log.task_error = f"http_{error.status_code}"
            raise
        except ChatServiceError as error:
            chat_log.task_error = error.log_code
            raise HTTPException(
                status_code=error.status_code, detail=error.detail
            ) from error
        except httpx.HTTPError as error:
            logging.error("Error calling external API: %s", error)
            chat_log.task_error = upstream_error_code(error)
            raise HTTPException(
                status_code=502,
                detail="Error communicating with the assistant service.",
            ) from error
        except asyncio.CancelledError:
            chat_log.task_error = "request_interrupted"
            raise
        except Exception as error:
            logging.error("Unexpected error: %s", error)
            chat_log.task_error = "internal_error"
            raise HTTPException(
                status_code=500, detail="Internal server error."
            ) from error
        finally:
            if not stream_owns_client:
                with anyio.CancelScope(shield=True):
                    await log_chat_exchange(chat_log)

    return router
