import os
import asyncio
import logging
import httpx
import anyio
import re
import json
import codecs
import fcntl
import io
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.requests import ClientDisconnect
from jinja2 import Environment, FileSystemLoader
from starlette.types import Receive, Scope, Send
from dotenv import load_dotenv
import csv
from datetime import datetime
from pathlib import Path
from typing import cast

import config_store

# Load environment variables from .env file BEFORE importing application
# modules that read environment variables at import time (rag_index, rag).
load_dotenv()
RAG_MODE = os.getenv("RAG_MODE", "false").lower() == "true"
CUSTOMIZABLE_TEMPLATE = "index.j2"
INDEX_TEMPLATE_FILE = os.getenv("INDEX_TEMPLATE_FILE", CUSTOMIZABLE_TEMPLATE)
if (
    Path(INDEX_TEMPLATE_FILE).name != INDEX_TEMPLATE_FILE
    or not (Path("static") / INDEX_TEMPLATE_FILE).is_file()
):
    raise RuntimeError(f"Unknown INDEX_TEMPLATE_FILE: {INDEX_TEMPLATE_FILE!r}")
required_settings = [
    "API_KEY",
    "API_URL",
    "CHATBOT_ACCESS_KEY",
    "ADMIN_API_TOKEN",
]
if RAG_MODE:
    required_settings.append("API_BASE")
missing_settings = [
    name for name in required_settings if not os.getenv(name, "").strip()
]
if missing_settings:
    raise RuntimeError(
        "Missing required environment variables: " + ", ".join(missing_settings)
    )
config_store.initialize_database(validate_startup=True)

from routers.logs_admin import logs_admin_router  # noqa: E402
from routers.config_admin import config_admin_router  # noqa: E402
from routers.profiles_admin import profiles_admin_router  # noqa: E402
from routers.config_common import ConfigRoute, storage_errors  # noqa: E402
from profile_resolver import ChatProfile, resolve_chat_profile  # noqa: E402
from admin_auth import require_admin  # noqa: E402
from public_page import (  # noqa: E402
    PREVIEW_SCROLL_HASH,
    PREVIEW_SCROLL_SCRIPT,
    PageDraft,
    PreviewSection,
    PublicPage,
    bundled_images,
    initial_page,
    page_context,
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()  # Log to console
    ],
)
API_KEY = os.getenv("API_KEY")
API_URL = os.getenv("API_URL")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
CHATBOT_PROXY_URL = os.getenv("CHATBOT_PROXY_URL", "http://127.0.0.1:8000/api/chat")
CHATBOT_OPEN_BY_DEFAULT = (
    os.getenv("CHATBOT_OPEN_BY_DEFAULT", "false").lower() == "true"
)
CHATBOT_MAX_CONVERSATION_LENGTH = os.getenv("CHATBOT_MAX_CONVERSATION_LENGTH", "50")
CHATBOT_WELCOME_MESSAGE = os.getenv(
    "CHATBOT_WELCOME_MESSAGE", "Bonjour, comment puis-je vous aider ?"
)
BOT_NAME = os.getenv("BOT_NAME", "Chatbot")
BOT_TAGLINE = os.getenv("BOT_TAGLINE", "Un service expérimental")
BOT_INSTITUTION = os.getenv("BOT_INSTITUTION", "")
BOT_PRIMARY_COLOR = os.getenv("BOT_PRIMARY_COLOR", "#0073aa")
BOT_LOGO = os.getenv("BOT_LOGO", "inscripote_small.png")
BOT_FAVICON = os.getenv("BOT_FAVICON", "")

CHATBOT_ACCESS_KEY = os.getenv("CHATBOT_ACCESS_KEY")
LOG_DIR = os.getenv("LOG_DIR", "./logs")

UPSTREAM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
CSV_STATS_MARKER = "#STATS"
_LOG_LOCK_FILENAME = ".log.lock"
RICH_LOG_COLUMNS = [
    "request_id",
    "question_id",
    "question",
    "answer",
    "retrieved_contexts",
    "retrieved_sources",
    "retrieval_k",
    "profile_id",
    "rag_mode",
    "model",
    "timestamp",
    "latency_ms",
    "task_error",
    "retrieved_count",
]
HISTORICAL_LOG_COLUMNS = ["Timestamp", "User", "Assistant"]


@dataclass
class ChatLog:
    """One chat exchange, enriched with RAG retrieval metadata when available."""

    request_id: str
    question: str
    answer: str = ""
    question_id: str = ""
    retrieved_contexts: list[str] = field(default_factory=list)
    retrieved_sources: list[dict] = field(default_factory=list)
    retrieval_k: int | None = None
    profile_id: str = ""
    rag_mode: bool = False
    model: str = ""
    timestamp: str = ""
    latency_ms: int = 0
    task_error: str = ""
    retrieved_count: int | None = None
    _start: float = field(default_factory=time.monotonic, repr=False)


@contextmanager
def _csv_log_lock():
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / _LOG_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# Convert CORS origins string to a list
if CORS_ORIGINS == "*":
    allowed_origins = ["*"]
else:
    allowed_origins = [origin.strip() for origin in CORS_ORIGINS.split(",")]

if RAG_MODE:
    import rag
    import rag_index
    import rag_admin
    from rag_contexts import ContextUnavailableError, resolve_profile_context
    from routers.rag_admin import admin_rag_router

    contexts = {}
    recovered = set()
    profiles = {profile.id: profile for profile in config_store.list_profiles()}
    for corpus in config_store.list_corpora():
        identity = str(corpus.owner_profile_id)
        try:
            rag_admin.recover_orphaned_status(identity)
        except Exception:
            logging.exception("[RAG] Recovery failed for corpus %s", identity)
            continue
        recovered.add(identity)
    for profile in profiles.values():
        try:
            context = resolve_profile_context(
                str(profile.id),
                rag.RAG_DOCS_DIR,
                rag.RAG_DOCS_DIR_2,
                rag_index.LANCEDB_PATH,
                profiles=profiles,
            )
        except ContextUnavailableError:
            logging.warning("[RAG] Context unavailable for profile %s", profile.id)
            continue
        if profile.is_active and context.id in recovered:
            contexts[context.id] = context.docs_dir
    for identity, directory in contexts.items():
        try:
            table = rag_index.bootstrap_if_needed(identity, str(directory))
            if table is not None:
                rag_admin.record_index_success(
                    identity, table, rag_index.corpus_fingerprint(str(directory))
                )
        except Exception:
            logging.exception("[RAG] Bootstrap failed for context %s", identity)

    rag_index.process_pending_deletions()

    for identity in sorted(recovered, key=int):
        rag_index.cleanup_old_tables(identity)

    rag.preload()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if RAG_MODE:
        await rag_admin.wait_for_reindex_tasks()


app = FastAPI(lifespan=lifespan)

# Configure CORS to allow frontend requests
# WARNING: For production, restrict origins to your domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Jinja2Templates
templates = Jinja2Templates(
    env=Environment(loader=FileSystemLoader("static"), autoescape=True)
)


def _template_context(welcome_message: str = CHATBOT_WELCOME_MESSAGE) -> dict:
    return {
        "CHATBOT_PROXY_URL": CHATBOT_PROXY_URL,
        "CHATBOT_OPEN_BY_DEFAULT": str(CHATBOT_OPEN_BY_DEFAULT).lower(),
        "CHATBOT_MAX_CONVERSATION_LENGTH": int(CHATBOT_MAX_CONVERSATION_LENGTH),
        "CHATBOT_WELCOME_MESSAGE": welcome_message,
        "CHATBOT_ACCESS_KEY": CHATBOT_ACCESS_KEY,
        "BOT_NAME": BOT_NAME,
        "BOT_TAGLINE": BOT_TAGLINE,
        "BOT_INSTITUTION": BOT_INSTITUTION,
        "BOT_PRIMARY_COLOR": BOT_PRIMARY_COLOR,
        "BOT_LOGO": BOT_LOGO,
        "BOT_FAVICON": BOT_FAVICON,
        "PAGE_YEAR": datetime.now().year,
    }


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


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


def _row_to_rich(row: list[str]) -> list[str]:
    """Normalize historical and earlier enriched rows to the current schema."""
    if len(row) == len(RICH_LOG_COLUMNS):
        return row
    if len(row) == 13:
        return [*row[:6], "", *row[7:], row[6]]
    # Legacy 3-column row: Timestamp, User, Assistant
    if len(row) >= 3:
        return ["", "", row[1], row[2], "", "", "", "", "", "", row[0], "", "", ""]
    # Fallback: pad with empty strings
    padded = list(row) + [""] * (len(RICH_LOG_COLUMNS) - len(row))
    return padded[: len(RICH_LOG_COLUMNS)]


def log_to_csv(log: ChatLog) -> None:
    """Append one enriched chat exchange to the daily CSV."""
    log_directory = Path(LOG_DIR)
    log_directory.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    csv_filename = log_directory / f"logs_{today}.csv"

    row = [
        log.request_id,
        log.question_id,
        log.question,
        log.answer,
        json.dumps(log.retrieved_contexts, ensure_ascii=False),
        json.dumps(log.retrieved_sources, ensure_ascii=False),
        "" if log.retrieval_k is None else str(log.retrieval_k),
        log.profile_id,
        str(log.rag_mode).lower(),
        log.model,
        log.timestamp,
        str(log.latency_ms),
        log.task_error,
        "" if log.retrieved_count is None else str(log.retrieved_count),
    ]

    with _csv_log_lock():
        rows = read_rich_rows(csv_filename)

        rows.append(row)
        nb_requetes = len(rows)

        tmp_filename = csv_filename.with_suffix(".tmp")
        with open(tmp_filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(RICH_LOG_COLUMNS)
            for r in rows:
                writer.writerow(r)
            writer.writerow([])
            writer.writerow(
                [CSV_STATS_MARKER, "Nombre requêtes utilisateur", nb_requetes]
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_filename, csv_filename)


def _format_export_timestamp(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp


def render_historical_csv(rich_rows: list[list[str]]) -> str:
    """Project successful exchanges onto the legacy three-column export."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(HISTORICAL_LOG_COLUMNS)
    count = 0
    for row in rich_rows:
        if row[12]:
            continue
        writer.writerow([_format_export_timestamp(row[10]), row[2], row[3]])
        count += 1
    writer.writerow([])
    writer.writerow([CSV_STATS_MARKER, "Nombre requêtes utilisateur", count])
    return output.getvalue()


def render_rich_csv(rich_rows: list[list[str]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(RICH_LOG_COLUMNS)
    for row in rich_rows:
        writer.writerow([*row[:10], _format_export_timestamp(row[10]), *row[11:]])
    return output.getvalue()


def read_rich_rows(csv_filename: Path) -> list[list[str]]:
    """Read all data rows from a daily CSV in the current schema."""
    rows = []
    if not csv_filename.is_file():
        return rows
    with open(csv_filename, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if (
                row
                and not row[0].startswith(CSV_STATS_MARKER)
                and row[0] != RICH_LOG_COLUMNS[0]
                and row[0] != "Timestamp"
            ):
                rows.append(_row_to_rich(row))
    return rows


async def _log_chat_exchange(log: ChatLog) -> None:
    log.latency_ms = int((time.monotonic() - log._start) * 1000)
    logging.info(f"User: {log.question} | Assistant: {log.answer}")
    try:
        await asyncio.to_thread(log_to_csv, log)
    except Exception as e:
        logging.error(f"[CSV LOGGING FAILURE] {e}")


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


async def _close_upstream(
    client: httpx.AsyncClient, response: httpx.Response | None
) -> None:
    with anyio.CancelScope(shield=True):
        try:
            if response is not None and not response.is_closed:
                await response.aclose()
        finally:
            if not client.is_closed:
                await client.aclose()


async def stream_with_log(
    response: httpx.Response, assistant_parts: list[str], log: ChatLog
):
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


class _ChatStreamingResponse(StreamingResponse):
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
                    await _close_upstream(self._client, self._upstream_response)
                except Exception:
                    self._log.task_error = (
                        self._log.task_error or "upstream_close_error"
                    )
                    raise
                finally:
                    if not self._completed and not self._log.task_error:
                        self._log.task_error = "stream_interrupted"
                    self._log.answer = "".join(self._assistant_parts)
                    await _log_chat_exchange(self._log)


def _require_chat_access(request: Request) -> None:
    """Validate the chat access key before reading the request body."""
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401, detail="Authorization header missing or malformed."
        )

    token = auth_header.split(" ")[1]
    if token != CHATBOT_ACCESS_KEY:
        raise HTTPException(status_code=403, detail="Invalid access key.")


async def _inject_chat_context(
    messages: list, selected: ChatProfile, chat_log: ChatLog, model_type: str | None
) -> list:
    from rag_contexts import ContextUnavailableError
    from rag_index import IndexEmbeddingMetadataError

    chat_log.retrieval_k = selected.profile.reranker.retrieval_k
    if selected.rag_type is None or not selected.rag_context_available:
        raise HTTPException(
            status_code=503, detail="RAG context unavailable for this profile."
        )
    logging.info(f"[CHAT] RAG mode: injecting context (type={model_type or '1'})")
    try:
        augmented_messages, docs, candidate_count = await rag.inject_context_with_docs(
            messages, selected.rag_type, selected.rag_config
        )
        chat_log.retrieved_contexts = [doc.content for doc in docs]
        chat_log.retrieved_sources = _build_sources(docs)
        chat_log.retrieved_count = candidate_count
    except IndexEmbeddingMetadataError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ContextUnavailableError as error:
        raise HTTPException(
            status_code=503, detail="RAG context unavailable or not indexed."
        ) from error
    return augmented_messages


def _upstream_error_code(error: httpx.HTTPError) -> str:
    if isinstance(error, httpx.TimeoutException):
        return "upstream_timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return "upstream_http_error"
    return "upstream_transport_error"


async def _read_chat_data(request: Request) -> dict:
    try:
        data = await request.json()
    except ValueError as error:
        raise HTTPException(400, "Invalid JSON request body.") from error
    if not isinstance(data, dict):
        raise HTTPException(422, "Request body must be an object.")
    messages = data.get("messages", [])
    if not isinstance(messages, list) or any(
        not isinstance(message, dict)
        or not isinstance(message.get("role"), str)
        or not isinstance(message.get("content"), (str, list))
        for message in messages
    ):
        raise HTTPException(422, "Invalid messages structure.")
    if "stream" in data and not isinstance(data["stream"], bool):
        raise HTTPException(422, "stream must be a boolean.")
    return data


def _read_chat_response(response: httpx.Response) -> dict:
    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Missing assistant text")
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise HTTPException(
            502, "Invalid response from the assistant service."
        ) from error
    return data


@app.post(
    "/api/chat",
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
async def chat_proxy(request: Request):
    """
    Proxy for the chat API.
    Receives a request from the frontend, adds authentication, and forwards it.
    Requires a valid access key in the Authorization header.
    """
    _require_chat_access(request)

    chat_log = ChatLog(
        request_id=uuid.uuid4().hex,
        question="",
        rag_mode=RAG_MODE,
        timestamp=_now_iso(),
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
            raise HTTPException(status_code=422, detail="question_id must be a string.")
        chat_log.question_id = question_id

        with storage_errors():
            selected = await asyncio.to_thread(resolve_chat_profile, model_type)
        chat_log.profile_id = str(selected.profile.id)
        chat_log.model = selected.model

        if RAG_MODE:
            data["messages"] = await _inject_chat_context(
                messages, selected, chat_log, model_type
            )

        data["model"] = selected.model

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

        client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)
        response: httpx.Response | None = None
        try:
            upstream_request = client.build_request(
                "POST", cast(str, API_URL), headers=headers, json=data
            )
            is_stream = bool(data.get("stream"))
            response = await client.send(upstream_request, stream=is_stream)
            response.raise_for_status()

            if is_stream:
                stream_response = _ChatStreamingResponse(client, response, chat_log)
                stream_owns_client = True
                return stream_response

            response_data = _read_chat_response(response)
        finally:
            if not stream_owns_client:
                await _close_upstream(client, response)
        chat_log.answer = response_data["choices"][0]["message"]["content"]
        assistant_msg = re.sub(r"\[[^\]\n]*\]", "", chat_log.answer).strip()
        response_data["choices"][0]["message"]["content"] = assistant_msg
        return response_data
    except HTTPException as error:
        chat_log.task_error = f"http_{error.status_code}"
        raise
    except httpx.HTTPError as error:
        logging.error("Error calling external API: %s", error)
        chat_log.task_error = _upstream_error_code(error)
        raise HTTPException(
            status_code=502, detail="Error communicating with the assistant service."
        )
    except asyncio.CancelledError:
        chat_log.task_error = "request_interrupted"
        raise
    except Exception as error:
        logging.error("Unexpected error: %s", error)
        chat_log.task_error = "internal_error"
        raise HTTPException(status_code=500, detail="Internal server error.")
    finally:
        if not stream_owns_client:
            with anyio.CancelScope(shield=True):
                await _log_chat_exchange(chat_log)


# Serve static files (CSS, JS) from the 'static' directory
# These mounts must be after specific routes like /api/chat
app.mount("/images", StaticFiles(directory="static/images"), name="images")
app.mount("/fonts", StaticFiles(directory="static/fonts"), name="fonts")


@app.get("/health")
async def health():
    """Liveness probe for the backend proxy."""
    return {"status": True}


def _public_page_settings(context: dict) -> PageDraft:
    revision, content = config_store.get_public_page()
    page = PublicPage.model_validate_json(content) if content else initial_page(context)
    return PageDraft(revision=revision, page=page)


def _require_customizable_template() -> None:
    if INDEX_TEMPLATE_FILE != CUSTOMIZABLE_TEMPLATE:
        raise HTTPException(
            status_code=409,
            detail=f"Le gabarit {CUSTOMIZABLE_TEMPLATE} doit être actif.",
        )


public_page_router = APIRouter(
    prefix="/api/admin/public-page",
    dependencies=[Depends(require_admin)],
    route_class=ConfigRoute,
)


@public_page_router.get("")
def admin_read_public_page() -> dict:
    if INDEX_TEMPLATE_FILE != CUSTOMIZABLE_TEMPLATE:
        return {"template": INDEX_TEMPLATE_FILE}
    with storage_errors():
        context = _template_context()
        draft = _public_page_settings(context)
        return {
            "template": INDEX_TEMPLATE_FILE,
            "images": bundled_images(),
            "defaults": initial_page(context).model_dump(),
            **draft.model_dump(),
        }


@public_page_router.post(
    "/preview",
    response_class=HTMLResponse,
    responses={
        409: {"description": "Le gabarit actif ne permet pas la personnalisation."}
    },
)
def admin_preview_public_page(
    page: PublicPage, section: PreviewSection = "header"
) -> HTMLResponse:
    _require_customizable_template()
    with storage_errors():
        profiles = config_store.list_profiles(active_only=True)
    context = _template_context()
    context.pop("CHATBOT_ACCESS_KEY")
    context.pop("CHATBOT_PROXY_URL")
    context.update(page_context(page, profiles, None, preview=True))
    if section != "header":
        context.update(
            PREVIEW_ANCHOR=f"appearance-{section}",
            PREVIEW_SCROLL_HASH=PREVIEW_SCROLL_HASH,
            PREVIEW_SCROLL_SCRIPT=PREVIEW_SCROLL_SCRIPT,
        )
    return HTMLResponse(
        templates.env.get_template(CUSTOMIZABLE_TEMPLATE).render(context)
    )


@public_page_router.put(
    "",
    responses={
        409: {
            "description": (
                "Le gabarit actif ne permet pas la personnalisation ou la page "
                "a été publiée depuis une autre session."
            )
        }
    },
)
def admin_publish_public_page(draft: PageDraft) -> PageDraft:
    _require_customizable_template()
    with storage_errors():
        try:
            revision = config_store.publish_public_page(
                draft.revision, draft.page.model_dump_json()
            )
        except config_store.PublicPageConflictError as error:
            raise HTTPException(
                status_code=409,
                detail="La page a été publiée ailleurs. Rechargez la version publiée.",
            ) from error
    return draft.model_copy(update={"revision": revision})


@app.get("/")
async def read_index(request: Request):
    """Serves the main index.html file."""
    context = _template_context()
    if INDEX_TEMPLATE_FILE == CUSTOMIZABLE_TEMPLATE:
        with storage_errors():
            draft = await asyncio.to_thread(_public_page_settings, context)
            active = await asyncio.to_thread(
                config_store.list_profiles, active_only=True
            )
        context.update(
            page_context(draft.page, active, request.query_params.get("profile"))
        )
    elif INDEX_TEMPLATE_FILE == "profiles_demo.j2":
        with storage_errors():
            active = await asyncio.to_thread(
                config_store.list_profiles, active_only=True
            )
        selected = next(
            (
                profile.id
                for profile in active
                if str(profile.id) == request.query_params.get("profile")
            ),
            active[0].id if active else None,
        )
        context.update(
            DEMO_PROFILES=[
                {"id": profile.id, "label": profile.label} for profile in active
            ],
            DEMO_SELECTED_PROFILE=selected,
            DEMO_STREAM=request.query_params.get("stream") != "false",
        )
    return templates.TemplateResponse(
        request=request, name=INDEX_TEMPLATE_FILE, context=context
    )


@app.get("/inscripote")
async def read_inscripote_fr(request: Request):
    """Serves the French version of Inscripote."""
    return templates.TemplateResponse(
        request=request, name="inscripote.j2", context=_template_context()
    )


@app.get("/accueil_international")
async def read_accueil_international_fr(request: Request):
    """Serves the French version of the International Welcome chatbot."""
    return templates.TemplateResponse(
        request=request, name="accueil_international.j2", context=_template_context()
    )


@app.get("/accueil_international_en")
async def read_accueil_international_en(request: Request):
    """Serves the English version of the International Welcome chatbot."""
    english_welcome_message = (
        CHATBOT_WELCOME_MESSAGE.replace("Bonjour", "Hello")
        .replace("comment puis-je vous aider ?", "how can I help you?")
        .replace(
            "Merci de ne pas renseigner de données à caractère personnel.",
            "Please do not provide any personal data.",
        )
    )
    return templates.TemplateResponse(
        request=request,
        name="accueil_international_en.j2",
        context=_template_context(english_welcome_message),
    )


if RAG_MODE:
    app.include_router(admin_rag_router)
app.include_router(logs_admin_router)
app.include_router(config_admin_router)
app.include_router(public_page_router)
app.include_router(profiles_admin_router)


@app.get(
    "/api/admin/verify",
    responses={
        401: {
            "description": (
                "Authorization header missing or malformed, or invalid admin token."
            )
        }
    },
)
async def verify_admin(request: Request):
    require_admin(request)
    return {
        "status": "ok",
        "rag_mode": RAG_MODE,
        "public_page_editable": INDEX_TEMPLATE_FILE == CUSTOMIZABLE_TEMPLATE,
    }


# To run the server, use the command:
# uvicorn main:app --reload
