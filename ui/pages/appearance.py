"""Edit and preview the public landing page before publishing it."""

import base64
from copy import deepcopy
from uuid import uuid4

import httpx
import streamlit as st

from shared.page_schemas import (
    BLOCK_LIMIT,
    FONT_FAMILIES,
    IMAGE_LIMIT,
    MAX_LOGO_HEIGHT,
    MIN_LOGO_HEIGHT,
)
from ui import api_client
from ui.components.live_text_area import live_text_area

STATE_KEY = "public_page_editor"
EDITOR_TABS = {"En-tête": "header", "Corps de page": "body", "Pied de page": "footer"}
TAB_KEY = "public_page_editor_tab"


def make_draft(page: dict) -> dict:
    draft = deepcopy(page)
    for block in draft["blocks"]:
        block["key"] = uuid4().hex
    return draft


def load_editor() -> dict:
    response = api_client.get_public_page()
    if "page" not in response:
        return response
    return {
        "template": response["template"],
        "images": response["images"],
        "draft": make_draft(response["page"]),
        "revision": response["revision"],
        "published": response["page"],
        "widget_prefix": f"{STATE_KEY}_{uuid4().hex}",
    }


def widget_key(name: str) -> str:
    return f"{editor['widget_prefix']}_{name}"


def edit_field(label: str, data: dict, field: str, widget, key: str, **kwargs) -> None:
    def remember() -> None:
        data[field] = st.session_state[key]

    widget(label, value=data[field], key=key, on_change=remember, **kwargs)


def edit_asset(label: str, field: str) -> None:
    bundled = editor["images"]
    options = ["", *bundled]
    if draft[field].startswith("data:"):
        options.append("upload")
    selected = "upload" if draft[field].startswith("data:") else draft[field]
    chooser_key = widget_key(f"{field}_choice")

    def choose() -> None:
        selection = st.session_state[chooser_key]
        if selection != "upload":
            draft[field] = selection

    st.selectbox(
        label,
        options,
        index=options.index(selected),
        format_func=lambda value: {"": "Aucune image", "upload": "Image importée"}.get(
            value, value
        ),
        key=chooser_key,
        on_change=choose,
    )
    if selected == "upload":
        st.image(draft[field], width=64)

    upload = st.file_uploader(
        f"Importer · {label}",
        type=["png", "jpg", "jpeg", "webp"],
        max_upload_size=1,
        key=widget_key(f"{field}_upload"),
    )
    if upload is not None and st.button(
        f"Utiliser cette image · {label}", key=widget_key(f"{field}_apply")
    ):
        if upload.size > IMAGE_LIMIT:
            st.error("L’image doit faire au maximum 1 Mio.")
        else:
            extension = upload.name.rsplit(".", 1)[-1].lower()
            media_type = "jpeg" if extension == "jpg" else extension
            encoded = base64.b64encode(upload.getvalue()).decode("ascii")
            draft[field] = f"data:image/{media_type};base64,{encoded}"
            editor["widget_prefix"] = f"{STATE_KEY}_{uuid4().hex}"
            st.rerun()


def move_item(items: list, position: int, step: int) -> None:
    other = position + step
    items[position], items[other] = items[other], items[position]


def add_item(items: list, **fields) -> None:
    items.append({"key": uuid4().hex, **fields})


def editable_text(label: str, item: dict, key: str) -> None:
    edit_field("Titre", item, "title", st.text_input, f"{key}_title", max_chars=160)
    edit_markdown(label, item, "text", f"{key}_text", height=150, max_chars=12_000)


def edit_markdown(
    label: str, item: dict, field: str, key: str, *, height: int, max_chars: int
) -> None:
    st.session_state.setdefault(key, item[field])

    def remember() -> None:
        item[field] = st.session_state[key]

    live_text_area(
        label,
        key=key,
        height=height,
        on_change=remember,
        args=(),
        max_chars=max_chars,
    )


def page_payload() -> dict:
    return {
        **draft,
        "terms": draft["terms"].copy(),
        "blocks": [
            {"title": block["title"], "text": block["text"]}
            for block in draft["blocks"]
        ],
    }


editor_actions = st.container(horizontal=True)
reload_published = editor_actions.button("Recharger la version publiée")
if reload_published or STATE_KEY not in st.session_state:
    try:
        st.session_state[STATE_KEY] = load_editor()
    except (api_client.ApiError, httpx.HTTPError) as error:
        st.error(f"Impossible de charger l’apparence publique. {error}")
        if STATE_KEY not in st.session_state:
            st.stop()

editor = st.session_state[STATE_KEY]
if "draft" not in editor:
    st.info(
        "L’éditeur est disponible avec le gabarit index.j2. "
        f"Le gabarit actif est {editor['template']}."
    )
    st.stop()

if editor_actions.button("Rétablir les paramètres par défaut"):
    try:
        settings = api_client.get_public_page()
    except (api_client.ApiError, httpx.HTTPError) as error:
        st.error(f"Restauration impossible. {error}")
    else:
        if "defaults" not in settings:
            st.error("Le gabarit actif ne permet pas la personnalisation.")
        else:
            editor["draft"] = make_draft(settings["defaults"])
            editor["widget_prefix"] = f"{STATE_KEY}_{uuid4().hex}"

draft = editor["draft"]
payload = page_payload()
st.caption(
    "Mise en forme Markdown · `**gras**` · `*italique*` · "
    "`[texte du lien](https://exemple.fr)` · "
    "`[Nous contacter](mailto:contact@exemple.fr)`."
)
controls, preview = st.columns((2, 3))
with controls:
    header, body, footer = st.tabs(list(EDITOR_TABS), key=TAB_KEY, on_change="rerun")
    with header:
        edit_field(
            "Nom du chatbot",
            draft,
            "name",
            st.text_input,
            widget_key("name"),
            max_chars=120,
        )
        edit_field(
            "Sous-titre",
            draft,
            "tagline",
            st.text_input,
            widget_key("tagline"),
            max_chars=240,
        )
        edit_field(
            "Couleur principale", draft, "color", st.color_picker, widget_key("color")
        )
        font_key = widget_key("font_family")

        def remember_font() -> None:
            draft["font_family"] = st.session_state[font_key]

        st.selectbox(
            "Police de caractères",
            FONT_FAMILIES,
            index=FONT_FAMILIES.index(draft["font_family"]),
            key=font_key,
            on_change=remember_font,
        )
        edit_asset("Logo", "logo")
        edit_field(
            "Hauteur du logo (px)",
            draft,
            "logo_height",
            st.number_input,
            widget_key("logo_height"),
            min_value=MIN_LOGO_HEIGHT,
            max_value=MAX_LOGO_HEIGHT,
        )
        edit_asset("Favicon", "favicon")
    with body:
        st.caption("Le marqueur `{nom_du_chatbot}` reprend le nom de l’en-tête.")
        for index, block in enumerate(draft["blocks"]):
            key = widget_key(block["key"])
            with st.expander(block["title"] or f"Bloc {index + 1}"):
                editable_text("Texte du bloc", block, key)
                actions = st.container(horizontal=True)
                actions.button(
                    "Monter",
                    key=f"{key}_up",
                    disabled=index == 0,
                    on_click=move_item,
                    args=(draft["blocks"], index, -1),
                )
                actions.button(
                    "Descendre",
                    key=f"{key}_down",
                    disabled=index == len(draft["blocks"]) - 1,
                    on_click=move_item,
                    args=(draft["blocks"], index, 1),
                )
                actions.button(
                    "Supprimer le bloc",
                    key=f"{key}_remove",
                    on_click=draft["blocks"].pop,
                    args=(index,),
                )
        st.button(
            "Ajouter un bloc",
            disabled=len(draft["blocks"]) >= BLOCK_LIMIT,
            on_click=add_item,
            args=(draft["blocks"],),
            kwargs={"title": "", "text": ""},
        )
        with st.expander("Conditions d’utilisation"):
            edit_field(
                "Exiger l’acceptation",
                draft,
                "require_terms",
                st.toggle,
                widget_key("terms_required"),
            )
            if draft["require_terms"]:
                editable_text("Texte des CGU", draft["terms"], widget_key("terms"))
    with footer:
        edit_field(
            "Établissement",
            draft,
            "institution",
            st.text_input,
            widget_key("institution"),
            max_chars=200,
        )
        edit_markdown(
            "Mention complémentaire",
            draft,
            "footer_note",
            widget_key("footer"),
            height=80,
            max_chars=500,
        )
    if st.button(
        "Publier",
        type="primary",
        disabled=payload == editor["published"],
    ):
        try:
            result = api_client.publish_public_page(payload, editor["revision"])
        except (api_client.ApiError, httpx.HTTPError) as error:
            st.error(f"Publication impossible. {error}")
        else:
            editor["revision"] = result["revision"]
            editor["published"] = result["page"]
            editor["publish_success"] = True
            st.rerun()
    if editor.pop("publish_success", False):
        st.success("La page publique a été mise à jour.")

with preview:
    section = EDITOR_TABS[st.session_state[TAB_KEY]]
    preview_input = (section, payload)
    st.subheader("Aperçu de la page publique")
    if editor.get("preview_input") != preview_input:
        try:
            editor["preview_html"] = api_client.preview_public_page(
                payload, section=section
            )
        except (api_client.ApiError, httpx.HTTPError) as error:
            st.info(f"Aperçu indisponible. {error}")
            editor.pop("preview_html", None)
            editor.pop("preview_input", None)
            st.button("Réessayer l’aperçu")
        else:
            editor["preview_input"] = preview_input
    if "preview_html" in editor:
        st.iframe(
            editor["preview_html"],
            width="stretch",
            height=730,
            alt="Aperçu de la page publique du chatbot",
        )
