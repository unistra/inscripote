"""Validation and rendering context for the customizable public landing page."""

import base64
import binascii
import hashlib
import io
import mimetypes
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, get_args
from urllib.parse import quote, urlsplit

from markdown_it import MarkdownIt
from markupsafe import Markup
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from db.config_store import Profile

STATIC = Path(__file__).resolve().parent.parent / "static"
IMAGE_LIMIT = 1024 * 1024
BLOCK_LIMIT = 20
MIN_LOGO_HEIGHT = 24
MAX_LOGO_HEIGHT = 240
LINK_LIMIT = 10
IMAGE_PATTERN = r"[\w .-]+\.(?:png|jpe?g|webp|gif|ico|svg)"
UPLOAD_PATTERN = r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)"
MARKDOWN = MarkdownIt("commonmark", {"html": False}).disable("image")
FontFamily = Literal["Lato", "Luciole", "UnistraA"]
FONT_FAMILIES = get_args(FontFamily)
FONT_STYLES = (
    ("Regular", "normal", "normal"),
    ("Bold", "bold", "normal"),
    ("Italic", "normal", "italic"),
    ("BoldItalic", "bold", "italic"),
)


def _plain_inline(text: str) -> str:
    children = MARKDOWN.parseInline(text)[0].children or []
    return "".join(
        " " if token.type in {"softbreak", "hardbreak"} else token.content
        for token in children
        if token.type in {"text", "code_inline", "softbreak", "hardbreak"}
    )


NAME_MARKER = "{nom_du_chatbot}"
PreviewSection = Literal["header", "body", "footer"]
PREVIEW_SCROLL_SCRIPT = """window.addEventListener("load", () => {
    const target = document.getElementById(document.body.dataset.previewAnchor);
    if (target) window.scrollTo(0, target.getBoundingClientRect().top + window.scrollY);
});"""
PREVIEW_SCROLL_HASH = base64.b64encode(
    hashlib.sha256(PREVIEW_SCROLL_SCRIPT.encode()).digest()
).decode("ascii")


class PageBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field("", max_length=160)
    text: str = Field("", max_length=12_000)


class PageLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=100)
    url: str = Field(max_length=1000)

    @model_validator(mode="after")
    def check_link(self) -> "PageLink":
        url = urlsplit(self.url)
        if (
            not self.label.strip()
            or url.scheme not in {"https", "http"}
            or not url.hostname
            or not self.url.startswith(("https://", "http://"))
            or any(character.isspace() for character in self.url)
        ):
            raise ValueError("Indiquez un libellé et une URL HTTP ou HTTPS.")
        return self


@lru_cache(maxsize=8)
def _check_upload(value: str) -> None:
    match = re.fullmatch(UPLOAD_PATTERN, value)
    if not match:
        raise ValueError("Utilisez une image PNG, JPEG ou WebP.")
    try:
        data = base64.b64decode(match[2], validate=True)
        if len(data) > IMAGE_LIMIT:
            raise ValueError("L’image doit faire au maximum 1 Mio.")
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if (
                image.format != match[1].upper()
                or max(image.size) > 2048
                or getattr(image, "is_animated", False)
            ):
                raise ValueError(
                    "L’image doit être fixe et mesurer au plus 2048 pixels par côté."
                )
            image.verify()
    except (
        binascii.Error,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as error:
        raise ValueError("L’image importée est invalide.") from error


def bundled_images() -> list[str]:
    return sorted(
        path.name
        for path in (STATIC / "images").iterdir()
        if path.is_file() and re.fullmatch(IMAGE_PATTERN, path.name, re.IGNORECASE)
    )


class PublicPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120, pattern=r"\S")
    tagline: str = Field("", max_length=240)
    institution: str = Field("", max_length=200)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    font_family: FontFamily = "Lato"
    logo: str = Field("", max_length=1_398_130)
    logo_height: int = Field(60, ge=MIN_LOGO_HEIGHT, le=MAX_LOGO_HEIGHT)
    favicon: str = Field("", max_length=1_398_130)
    blocks: list[PageBlock] = Field(max_length=BLOCK_LIMIT)
    require_terms: bool = True
    terms: PageBlock
    footer_note: str = Field("", max_length=500)
    footer_links: list[PageLink] = Field(default_factory=list, max_length=LINK_LIMIT)

    @model_validator(mode="after")
    def check_page(self) -> "PublicPage":
        if self.require_terms and not (
            self.terms.title.strip() and self.terms.text.strip()
        ):
            raise ValueError(
                "Renseignez le titre et le texte des CGU pour exiger leur acceptation."
            )
        for asset in (self.logo, self.favicon):
            if asset.startswith("data:"):
                _check_upload(asset)
            elif asset and asset not in bundled_images():
                raise ValueError("Choisissez une image fournie ou importez une image.")
        return self


class PageDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: PublicPage
    revision: Annotated[int, Field(ge=0, le=2**53 - 1)]


@lru_cache(maxsize=1)
def _default_content() -> dict:
    import json

    return json.loads((STATIC / "index_defaults.json").read_text(encoding="utf-8"))


def initial_page(context: dict) -> PublicPage:
    color = context["BOT_PRIMARY_COLOR"]
    if re.fullmatch(r"#[a-fA-F0-9]{3}", color):
        color = "#" + "".join(character * 2 for character in color[1:])
    if not re.fullmatch(r"#[a-fA-F0-9]{6}", color):
        color = "#0073aa"
    images = bundled_images()
    return PublicPage(  # ty: ignore[missing-argument]
        name=context["BOT_NAME"].strip()[:120] or "Chatbot",
        tagline=context["BOT_TAGLINE"][:240],
        institution=context["BOT_INSTITUTION"][:200],
        color=color,
        logo=context["BOT_LOGO"] if context["BOT_LOGO"] in images else "",
        favicon=context["BOT_FAVICON"] if context["BOT_FAVICON"] in images else "",
        **_default_content(),
    )


@lru_cache(maxsize=32)
def _asset_data(path: Path) -> str:
    media_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{data}"


def _asset_url(value: str, preview: bool) -> str:
    if not value or value.startswith("data:"):
        return value
    if preview:
        return _asset_data(STATIC / "images" / value)
    return "/images/" + quote(value)


def page_context(
    page: PublicPage,
    profiles: list[Profile],
    selected: str | None,
    *,
    preview: bool = False,
) -> dict:
    plain_name = _plain_inline(page.name)
    name_markdown = re.sub(r"([^\w\s])", r"\\\1", " ".join(plain_name.split()))

    def render_block(block: PageBlock) -> dict:
        return {
            "title": Markup(
                MARKDOWN.renderInline(block.title.replace(NAME_MARKER, name_markdown))
            ),
            "html": Markup(
                MARKDOWN.render(block.text.replace(NAME_MARKER, name_markdown))
            ),
        }

    terms = render_block(page.terms) if page.require_terms else None
    terms_digest = (
        hashlib.sha256(f"{terms['title']}\0{terms['html']}".encode()).hexdigest()
        if terms
        else ""
    )
    font_dir = STATIC / "fonts"
    faces = []
    for variant, weight, style in FONT_STYLES:
        filename = f"{page.font_family}-{variant}.ttf"
        url = _asset_data(font_dir / filename) if preview else f"/fonts/{filename}"
        faces.append({"url": url, "weight": weight, "style": style})
    return {
        "BOT_NAME": plain_name,
        "HEADER_NAME": Markup(MARKDOWN.renderInline(page.name)),
        "BOT_TAGLINE": _plain_inline(page.tagline),
        "HEADER_TAGLINE": Markup(MARKDOWN.renderInline(page.tagline)),
        "BOT_INSTITUTION": Markup(MARKDOWN.renderInline(page.institution)),
        "BOT_PRIMARY_COLOR": page.color,
        "BOT_LOGO": _asset_url(page.logo, preview),
        "BOT_LOGO_HEIGHT": page.logo_height,
        "BOT_FAVICON": _asset_url(page.favicon, preview),
        "BODY_BLOCKS": [render_block(block) for block in page.blocks],
        "TERMS": terms,
        "CONSENT_KEY": f"chatbotConsent:public:{terms_digest}",
        "FOOTER_NOTE": Markup(MARKDOWN.renderInline(page.footer_note)),
        "PUBLIC_PROFILES": profiles,
        "PUBLIC_PROFILE_ID": next(
            (profile.id for profile in profiles if str(profile.id) == selected),
            profiles[0].id if profiles else 1,
        ),
        "PREVIEW": preview,
        "FONT_FAMILY": page.font_family,
        "FONT_FACES": faces,
    }
