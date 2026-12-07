import os
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader
from dotenv import load_dotenv
from datetime import datetime
from pathlib import Path

from db import config_store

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
from core.chat import ChatService, ChatSettings  # noqa: E402
from api.routes.chat import create_chat_router  # noqa: E402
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

# Convert CORS origins string to a list
if CORS_ORIGINS == "*":
    allowed_origins = ["*"]
else:
    allowed_origins = [origin.strip() for origin in CORS_ORIGINS.split(",")]

rag_module = None
if RAG_MODE:
    import rag
    import rag_index
    import rag_admin
    from rag_contexts import ContextUnavailableError, resolve_profile_context
    from routers.rag_admin import admin_rag_router

    rag_module = rag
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
app.include_router(chat_router)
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
