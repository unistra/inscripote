"""Public template pages and public-page administration routers.

``main`` owns the assembly: it builds ``PublicPagesSettings`` (templates,
context builder, template selection, RAG flag) and includes the routers
returned by the two factories below. Handlers read the settings at request
time — like ``ChatSettings`` in ``core.chat``, the dataclass stays mutable so
tests can patch ``main.public_pages_settings``.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.templating import _TemplateResponse as TemplateResponse

from api.auth import require_admin
from api.common import ConfigRoute, storage_errors
from core.public_page import (
    PREVIEW_SCROLL_HASH,
    PREVIEW_SCROLL_SCRIPT,
    PageDraft,
    PreviewSection,
    PublicPage,
    bundled_images,
    initial_page,
    page_context,
)
from db import config_store
from db import public_page_store


@dataclass
class PublicPagesSettings:
    """Page assembly values shared by the public and admin page routers.

    ``template_context`` is ``main``'s context builder (it reads the
    CHATBOT_*/BOT_* constants at request time). ``rag_mode`` and
    ``public_page_editable`` (derived from the two template fields) feed
    ``/api/admin/verify`` from the same settings as the rest of the app.
    """

    templates: Jinja2Templates
    template_context: Callable[..., dict]
    index_template_file: str
    customizable_template: str
    welcome_message: str
    rag_mode: bool


def _public_page_settings(context: dict) -> PageDraft:
    revision, content = public_page_store.get_public_page()
    page = PublicPage.model_validate_json(content) if content else initial_page(context)
    return PageDraft(revision=revision, page=page)


def _require_customizable_template(settings: PublicPagesSettings) -> None:
    if settings.index_template_file != settings.customizable_template:
        raise HTTPException(
            status_code=409,
            detail=f"Le gabarit {settings.customizable_template} doit être actif.",
        )


def create_public_pages_router(settings: PublicPagesSettings) -> APIRouter:
    """Public landing pages rendered from the Jinja templates in ``static/``."""
    router = APIRouter()

    @router.get("/")
    async def read_index(request: Request) -> TemplateResponse:
        """Serves the main index.html file."""
        context = settings.template_context()
        if settings.index_template_file == settings.customizable_template:
            with storage_errors():
                draft = await asyncio.to_thread(_public_page_settings, context)
                active = await asyncio.to_thread(
                    config_store.list_profiles, active_only=True
                )
            context.update(
                page_context(draft.page, active, request.query_params.get("profile"))
            )
        elif settings.index_template_file == "profiles_demo.j2":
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
        return settings.templates.TemplateResponse(
            request=request, name=settings.index_template_file, context=context
        )

    @router.get("/inscripote")
    async def read_inscripote_fr(request: Request) -> TemplateResponse:
        """Serves the French version of Inscripote."""
        return settings.templates.TemplateResponse(
            request=request, name="inscripote.j2", context=settings.template_context()
        )

    @router.get("/accueil_international")
    async def read_accueil_international_fr(request: Request) -> TemplateResponse:
        """Serves the French version of the International Welcome chatbot."""
        return settings.templates.TemplateResponse(
            request=request,
            name="accueil_international.j2",
            context=settings.template_context(),
        )

    @router.get("/accueil_international_en")
    async def read_accueil_international_en(request: Request) -> TemplateResponse:
        """Serves the English version of the International Welcome chatbot."""
        english_welcome_message = (
            settings.welcome_message.replace("Bonjour", "Hello")
            .replace("comment puis-je vous aider ?", "how can I help you?")
            .replace(
                "Merci de ne pas renseigner de données à caractère personnel.",
                "Please do not provide any personal data.",
            )
        )
        return settings.templates.TemplateResponse(
            request=request,
            name="accueil_international_en.j2",
            context=settings.template_context(english_welcome_message),
        )

    return router


def create_admin_pages_router(settings: PublicPagesSettings) -> APIRouter:
    """Public-page administration (read, preview, publish) and ``verify``.

    Paths are spelled in full because ``/api/admin/verify`` sits outside the
    ``/api/admin/public-page`` prefix; ``route_class`` matches the former
    ``public_page_router`` so validation errors keep their 422 format.
    """
    router = APIRouter(route_class=ConfigRoute)

    @router.get("/api/admin/public-page", dependencies=[Depends(require_admin)])
    def admin_read_public_page() -> dict:
        """Return the page editor state: template, image catalog, defaults, draft.

        When the active template is not the customizable one, the editor has
        nothing to edit and only the template name is returned.
        """
        if settings.index_template_file != settings.customizable_template:
            return {"template": settings.index_template_file}
        with storage_errors():
            context = settings.template_context()
            draft = _public_page_settings(context)
            return {
                "template": settings.index_template_file,
                "images": bundled_images(),
                "defaults": initial_page(context).model_dump(),
                **draft.model_dump(),
            }

    @router.post(
        "/api/admin/public-page/preview",
        dependencies=[Depends(require_admin)],
        response_class=HTMLResponse,
        responses={
            409: {"description": "Le gabarit actif ne permet pas la personnalisation."}
        },
    )
    def admin_preview_public_page(
        page: PublicPage, section: PreviewSection = "header"
    ) -> HTMLResponse:
        """Render the customizable template with the draft, without persisting.

        Secrets are stripped from the template context (CHATBOT_ACCESS_KEY
        and CHATBOT_PROXY_URL are popped) so the preview never exposes them.

        Raises:
            HTTPException: 409 when the active template is not customizable.
        """
        _require_customizable_template(settings)
        with storage_errors():
            profiles = config_store.list_profiles(active_only=True)
        context = settings.template_context()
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
            settings.templates.env.get_template(settings.customizable_template).render(
                context
            )
        )

    @router.put(
        "/api/admin/public-page",
        dependencies=[Depends(require_admin)],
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
        """Persist the draft with optimistic concurrency on the revision.

        Returns:
            The draft with the new revision.

        Raises:
            HTTPException: 409 when the revision is stale (published from
                another session since), instead of overwriting it.
        """
        _require_customizable_template(settings)
        with storage_errors():
            try:
                revision = public_page_store.publish_public_page(
                    draft.revision, draft.page.model_dump_json()
                )
            except public_page_store.PublicPageConflictError as error:
                raise HTTPException(
                    status_code=409,
                    detail="La page a été publiée ailleurs. Rechargez la version publiée.",
                ) from error
        return draft.model_copy(update={"revision": revision})

    @router.get(
        "/api/admin/verify",
        responses={
            401: {
                "description": (
                    "Authorization header missing or malformed, or invalid admin token."
                )
            }
        },
    )
    async def verify_admin(request: Request) -> dict:
        """Verify the admin token and report the two UI-affecting flags.

        ``rag_mode`` shows or hides the Documents page; ``public_page_editable``
        tells whether the active template supports page customization.
        """
        require_admin(request)
        return {
            "status": "ok",
            "rag_mode": settings.rag_mode,
            "public_page_editable": (
                settings.index_template_file == settings.customizable_template
            ),
        }

    return router
