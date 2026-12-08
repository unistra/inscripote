"""Corpus selection, shared-corpus navigation and corpus creation for the documents page.

Moved verbatim from ``ui/pages/documents.py`` (PR 13): chat corpus mode radio,
shared-corpus selector, own-corpus creation/copy panel and the
``_render_corpus_controls`` entry point. Session-state keys (``rag_chat_mode_*``,
``rag_context_*``, ``rag_saved_owner_*``, ``rag_manage_own_*``, ``rag_scope_*``,
``rag_document_view_*``, ``rag_notices``, ``rag_reindex``) and widget callbacks
are unchanged. The only signature change: ``_render_corpus_controls`` takes
``profile_data`` explicitly instead of reading the page script's global.
"""

from collections.abc import Callable

import httpx
import streamlit as st

from ui import api_client
from ui.components.profiles_ui import show_profile_error
from ui.documents_state import _handle_api_error, _reindex_state


def _set_own_management(identity: str, enabled: bool) -> None:
    st.session_state[f"rag_manage_own_{identity}"] = enabled


def _save_chat_corpus(profile_id: int, owner: int) -> None:
    identity = str(profile_id)
    if owner == st.session_state.get(f"rag_saved_owner_{identity}"):
        return
    try:
        api_client.update_profile(profile_id, {"rag_context_profile_id": owner})
    except (api_client.ApiError, httpx.HTTPError) as error:
        st.session_state[f"rag_chat_error_{identity}"] = error
    else:
        st.session_state.setdefault("rag_reindex", {}).pop(identity, None)
        st.session_state[f"rag_chat_notice_{identity}"] = True


def _on_chat_mode_change(profile_id: int) -> None:
    identity = str(profile_id)
    _set_own_management(identity, False)
    if st.session_state[f"rag_chat_mode_{identity}"] == "own":
        _save_chat_corpus(profile_id, profile_id)
    else:
        st.session_state[f"rag_context_{identity}"] = None


def _on_shared_corpus_change(profile_id: int) -> None:
    identity = str(profile_id)
    _set_own_management(identity, False)
    owner = st.session_state.get(f"rag_context_{identity}")
    if owner is not None:
        _save_chat_corpus(profile_id, owner)


def _sync_chat_corpus_state(selected_profile: dict) -> None:
    """Restore corpus widgets from the fresh backend snapshot."""
    identity = str(selected_profile["id"])
    owner = selected_profile["rag_context_profile_id"]
    mode_key = f"rag_chat_mode_{identity}"
    shared_key = f"rag_context_{identity}"
    saved_key = f"rag_saved_owner_{identity}"
    saved_mode = None
    if owner is not None:
        saved_mode = "own" if owner == selected_profile["id"] else "shared"
    st.session_state.setdefault(mode_key, saved_mode)
    error = st.session_state.pop(f"rag_chat_error_{identity}", None)
    if error is not None or (
        saved_key in st.session_state and st.session_state[saved_key] != owner
    ):
        st.session_state[mode_key] = saved_mode
        st.session_state[shared_key] = owner
        _set_own_management(identity, False)
        st.session_state.setdefault("rag_reindex", {}).pop(identity, None)
    st.session_state[saved_key] = owner
    if error is not None:
        show_profile_error(error)
    if st.session_state.pop(f"rag_chat_notice_{identity}", False):
        st.toast("Corpus utilisé pour le chat enregistré.", icon=":material/check:")


def _render_shared_corpus_selector(
    selected_profile: dict, corpora: dict, corpus_label: Callable[[int], str]
) -> int | None:
    shared_key = f"rag_context_{selected_profile['id']}"
    owner = selected_profile["rag_context_profile_id"]
    choices = [key for key in corpora if key != selected_profile["id"]]
    if st.session_state.get(shared_key) not in choices:
        st.session_state[shared_key] = owner if owner in choices else None
    return st.selectbox(
        "Profil propriétaire",
        choices,
        index=None,
        format_func=corpus_label,
        key=shared_key,
        on_change=_on_shared_corpus_change,
        args=(selected_profile["id"],),
    )


def _render_chat_corpus(
    selected_profile: dict, corpora: dict, corpus_label: Callable[[int], str]
) -> int | None:
    """Render chat corpus selection and independent document navigation."""
    _sync_chat_corpus_state(selected_profile)
    identity = str(selected_profile["id"])
    owner = selected_profile["rag_context_profile_id"]
    mode_key = f"rag_chat_mode_{identity}"
    show_navigation = (
        owner is not None
        and owner != selected_profile["id"]
        and st.session_state[mode_key] == "shared"
    )
    managing_own = show_navigation and st.session_state.get(
        f"rag_manage_own_{identity}", False
    )
    if show_navigation:
        # Share the panel's rows so the external button stays aligned with the radios.
        st.html(
            f"""<style>
            .st-key-rag_corpus_header_{identity} {{
                display: grid;
                grid-template-columns: max-content max-content;
                grid-template-rows: repeat(3, auto);
                row-gap: 1rem;
            }}
            .st-key-rag_corpus_header_{identity} > [data-testid="stLayoutWrapper"] {{
                grid-column: 1;
                grid-row: 1 / -1;
                display: grid;
                grid-template-rows: subgrid;
            }}
            .st-key-rag_corpus_selection_{identity} {{
                grid-row: 1 / -1;
                display: grid;
                grid-template-rows: subgrid;
            }}
            .st-key-rag_manage_own_button_{identity} {{
                grid-column: 2;
                grid-row: 2;
            }}
            </style>"""
        )
    with st.container(
        horizontal=True,
        wrap=False,
        horizontal_alignment="left",
        vertical_alignment="center",
        gap="medium",
        key=f"rag_corpus_header_{identity}",
    ):
        with st.container(
            border=True,
            width="content",
            key=f"rag_corpus_selection_{identity}",
        ):
            st.caption(
                "Gestion de mon corpus"
                if managing_own
                else "Corpus utilisé pour le chat"
            )
            mode = st.radio(
                "Choix du corpus",
                ["own", "shared"],
                index=None,
                format_func=lambda value: "Mon corpus"
                if value == "own"
                else "Corpus partagé",
                horizontal=True,
                width="content",
                key=mode_key,
                label_visibility="collapsed",
                on_change=_on_chat_mode_change,
                args=(selected_profile["id"],),
            )
            selected = selected_profile["id"]
            if mode == "shared":
                selected = _render_shared_corpus_selector(
                    selected_profile, corpora, corpus_label
                )
        if show_navigation:
            st.button(
                "Revenir au corpus partagé" if managing_own else "Gérer mon corpus",
                key=f"rag_manage_own_button_{identity}",
                type="secondary",
                help=(
                    "Permet de gérer son propre corpus pendant que le chatbot continue "
                    "d'utiliser le corpus partagé sélectionné."
                    if not managing_own
                    else None
                ),
                on_click=_set_own_management,
                args=(identity, not managing_own),
            )
    return selected


def _render_own_corpus_creation(
    selected_profile: dict, corpora: dict, corpus_label
) -> None:
    identity = str(selected_profile["id"])
    st.info("Créez d’abord votre corpus pour ajouter des documents ou des dossiers.")
    if st.button("Créer un corpus vide", key=f"rag_initialize_{identity}"):
        try:
            api_client.initialize_corpus(identity)
        except (api_client.ApiError, httpx.HTTPError) as error:
            _handle_api_error(error)
        else:
            st.session_state.setdefault("rag_notices", {})[identity] = (
                "Corpus vide créé."
            )
            st.rerun()
    with st.expander("Copier un corpus existant"):
        sources = [key for key in corpora if key != selected_profile["id"]]
        source = st.selectbox(
            "Profil propriétaire du corpus source",
            sources,
            index=None,
            format_func=corpus_label,
            key=f"rag_copy_source_{identity}",
        )
        if (
            st.button("Copier", key=f"rag_copy_{identity}", disabled=source is None)
            and source is not None
        ):
            try:
                api_client.copy_corpus(identity, source, selected_profile["label"])
            except (api_client.ApiError, httpx.HTTPError) as error:
                _handle_api_error(error)
            else:
                operation_scope = (
                    "used"
                    if selected_profile["rag_context_profile_id"]
                    == selected_profile["id"]
                    else "own"
                )
                state = _reindex_state(identity, operation_scope)
                state.update(polling=True, copying=True, last_status=None)
                st.rerun()


def _render_corpus_controls(
    selected_profile: dict, profile_data: dict
) -> tuple[str, str, dict, bool]:
    identity = str(selected_profile["id"])
    try:
        corpora = {
            item["owner_profile_id"]: item
            for item in api_client.list_corpora()["corpora"]
        }
    except (api_client.ApiError, httpx.HTTPError) as error:
        _handle_api_error(error)
        st.stop()
    labels = {key: item["owner_label"] for key, item in corpora.items()}

    def corpus_label(value: int) -> str:
        label = labels[value]
        return (
            f"{label} (profil {value})"
            if list(labels.values()).count(label) > 1
            else label
        )

    active_owners = {
        profile["id"] for profile in profile_data["profiles"] if profile["is_active"]
    }
    if profile_data["max_profiles"] == 1 and len(active_owners) == 1:
        selected = selected_profile["id"]
    else:
        shared_corpora = {
            owner: corpus for owner, corpus in corpora.items() if owner in active_owners
        }
        selected = _render_chat_corpus(selected_profile, shared_corpora, corpus_label)
        managing_own = st.session_state.get(f"rag_manage_own_{identity}", False)
        if st.session_state[f"rag_chat_mode_{identity}"] == "shared" and managing_own:
            selected = selected_profile["id"]
    if selected is None:
        st.info(
            "Choisissez un profil propriétaire pour consulter son corpus."
            if active_owners - {selected_profile["id"]}
            else "Aucun corpus partagé disponible."
        )
        st.stop()

    shared = selected != selected_profile["id"]
    owner = selected_profile["rag_context_profile_id"]
    # Own-corpus management remains independent of the saved chat association.
    view_profile = identity if selected == owner else str(selected)
    scope = "used" if selected == owner else "own"
    st.session_state[f"rag_scope_{identity}"] = scope
    view = (selected, view_profile, scope, shared)
    view_key = f"rag_document_view_{identity}"
    if st.session_state.get(view_key) != view:
        for key in ("docs_table", "folder_select", "row_action"):
            st.session_state.pop(f"{key}_{identity}", None)
        st.session_state[view_key] = view
    try:
        info = api_client.get_corpus_info(
            view_profile, **({"scope": "own"} if scope == "own" else {})
        )
    except (api_client.ApiError, httpx.HTTPError) as error:
        _handle_api_error(error)
        st.stop()
    if not info["initialized"] and info.get("status", {}).get("status") != "RUNNING":
        if shared:
            st.info("Ce corpus partagé n’a pas encore été créé par son propriétaire.")
        else:
            _render_own_corpus_creation(selected_profile, corpora, corpus_label)
        st.stop()
    return view_profile, scope, info, shared
