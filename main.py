"""FastAPI application assembly: configuration, routers, templates and lifespan.

Loads ``.env``, validates the required environment variables and initializes
the SQLite settings store before importing application modules. Builds the
FastAPI app with the chat, public page and admin routers, mounts the static
directories, and runs the RAG startup sequence in the lifespan when
``RAG_MODE=true``.
"""

import os
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates

from api.security_headers import SecurityHeadersMiddleware
from jinja2 import Environment, FileSystemLoader
from dotenv import load_dotenv
from datetime import datetime
from pathlib import Path

from db import config_store

# Load environment variables from .env file BEFORE importing application
# modules that read environment variables at import time (core.rag.*).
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
try:
    CHATBOT_MAX_CONVERSATION_LENGTH = int(
        os.getenv("CHATBOT_MAX_CONVERSATION_LENGTH", "50")
    )
except ValueError:
    raise RuntimeError("CHATBOT_MAX_CONVERSATION_LENGTH must be an integer.") from None
config_store.initialize_database(validate_startup=True)

from api.routes.logs_admin import logs_admin_router  # noqa: E402
from api.routes.config_admin import config_admin_router  # noqa: E402
from api.routes.profiles_admin import profiles_admin_router  # noqa: E402
from core.chat import ChatService, ChatSettings  # noqa: E402
from api.routes.chat import create_chat_router  # noqa: E402
from api.routes.public_pages import (  # noqa: E402
    PublicPagesSettings,
    create_admin_pages_router,
    create_public_pages_router,
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()  # Log to console
    ],
)
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
CHATBOT_PROXY_URL = os.getenv("CHATBOT_PROXY_URL", "http://127.0.0.1:8000/api/chat")
CHATBOT_OPEN_BY_DEFAULT = (
    os.getenv("CHATBOT_OPEN_BY_DEFAULT", "false").lower() == "true"
)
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

# Convert CORS origins string to a list
if CORS_ORIGINS == "*":
    allowed_origins = ["*"]
else:
    allowed_origins = [origin.strip() for origin in CORS_ORIGINS.split(",")]

rag_module = None
if RAG_MODE:
    from core.rag import admin, index, search
    from core.rag.contexts import ContextUnavailableError, resolve_profile_context
    from api.routes.rag_admin import admin_rag_router

    rag_module = search
    contexts = {}
    recovered = set()
    profiles = {profile.id: profile for profile in config_store.list_profiles()}
    for corpus in config_store.list_corpora():
        identity = str(corpus.owner_profile_id)
        try:
            admin.recover_orphaned_status(identity)
        except Exception:
            logging.exception("[RAG] Recovery failed for corpus %s", identity)
            continue
        recovered.add(identity)
    for profile in profiles.values():
        try:
            context = resolve_profile_context(
                str(profile.id),
                search.RAG_DOCS_DIR,
                search.RAG_DOCS_DIR_2,
                index.LANCEDB_PATH,
                profiles=profiles,
            )
        except ContextUnavailableError:
            logging.warning("[RAG] Context unavailable for profile %s", profile.id)
            continue
        if profile.is_active and context.id in recovered:
            contexts[context.id] = context.docs_dir
    for identity, directory in contexts.items():
        try:
            table = index.bootstrap_if_needed(identity, str(directory))
            if table is not None:
                admin.record_index_success(
                    identity, table, index.corpus_fingerprint(str(directory))
                )
        except Exception:
            logging.exception("[RAG] Bootstrap failed for context %s", identity)

    index.process_pending_deletions()

    for identity in sorted(recovered, key=int):
        index.cleanup_old_tables(identity)

    search.preload()

# Chat assembly: settings and service are captured per application instance
# (create_chat_router closures), so re-executing this module in the same
# process never reconfigures an application that was already built.
# The required-settings check above guarantees these values are present;
# the empty-string fallbacks only narrow the types for the checker.
chat_settings = ChatSettings(
    access_key=CHATBOT_ACCESS_KEY or "",
    rag_mode=RAG_MODE,
    api_key=os.getenv("API_KEY") or "",
    api_url=os.getenv("API_URL") or "",
)
chat_service = ChatService(chat_settings, rag=rag_module)
chat_router = create_chat_router(chat_service)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    if RAG_MODE:
        await admin.wait_for_reindex_tasks()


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

# Anti-framing headers on every response (clickjacking protection).
# Added last so it wraps the CORS middleware and headers are also sent on
# preflight and error responses.
app.add_middleware(SecurityHeadersMiddleware)

# Configure Jinja2Templates
templates = Jinja2Templates(
    env=Environment(loader=FileSystemLoader("static"), autoescape=True)
)


def _template_context(welcome_message: str = CHATBOT_WELCOME_MESSAGE) -> dict:
    return {
        "CHATBOT_PROXY_URL": CHATBOT_PROXY_URL,
        "CHATBOT_OPEN_BY_DEFAULT": str(CHATBOT_OPEN_BY_DEFAULT).lower(),
        "CHATBOT_MAX_CONVERSATION_LENGTH": CHATBOT_MAX_CONVERSATION_LENGTH,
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


public_pages_settings = PublicPagesSettings(
    templates=templates,
    template_context=_template_context,
    index_template_file=INDEX_TEMPLATE_FILE,
    customizable_template=CUSTOMIZABLE_TEMPLATE,
    welcome_message=CHATBOT_WELCOME_MESSAGE,
    rag_mode=RAG_MODE,
)


# Serve static files (CSS, JS) from the 'static' directory
# These mounts must be after specific routes like /api/chat
app.mount("/images", StaticFiles(directory="static/images"), name="images")
app.mount("/fonts", StaticFiles(directory="static/fonts"), name="fonts")


@app.get("/health")
async def health() -> dict:
    """Liveness probe for the backend proxy."""
    return {"status": True}


if RAG_MODE:
    app.include_router(admin_rag_router)
app.include_router(chat_router)
app.include_router(logs_admin_router)
app.include_router(config_admin_router)
app.include_router(create_public_pages_router(public_pages_settings))
app.include_router(create_admin_pages_router(public_pages_settings))
app.include_router(profiles_admin_router)


# To run the server, use the command:
# uvicorn main:app --reload
