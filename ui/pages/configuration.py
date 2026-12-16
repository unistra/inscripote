"""Configuration page: active-profile settings and persistent slot management.

Edits model, prompt and reranker settings through ``/api/admin/profiles``;
prompts are hidden when RAG is disabled without erasing the saved values.
"""

import warnings
from collections.abc import Callable
from time import monotonic

import httpx
import streamlit as st

from ui import api_client
from ui.components.live_text_area import live_text_area
from shared.profile_names import normalize_profile_name
from ui.components.rag_model_ui import select_rag_model
from ui.components.profiles_ui import (
    load_profiles,
    profile_label,
    show_profile_error,
)

FIELDS = ("label", "model", "system_prompt", "retrieval_k")
MAX_SEARCH_RESULTS = 2**53 - 1
MODEL_INPUT_MODES = {
    "manual": "Saisir un modèle manuellement",
    "available": "Choisir parmi les modèles disponibles",
}


def _remember_value(identity: str, field: str) -> None:
    """Retain a field independently of Streamlit widget cleanup."""
    st.session_state["config_draft"][identity][field] = st.session_state[
        f"config_{identity}_{field}"
    ]


def _remember_result_count(key: str, draft: dict, field: str) -> None:
    raw = st.session_state[key]
    digits = raw.lstrip("0")
    value = (
        int(digits)
        if digits.isascii() and digits.isdecimal() and len(digits) <= 16
        else None
    )
    draft[field] = value if value is not None and value <= MAX_SEARCH_RESULTS else raw


def _step_result_count(draft: dict, field: str, step: int) -> None:
    value = draft[field]
    if isinstance(value, int) and 1 <= value + step <= MAX_SEARCH_RESULTS:
        draft[field] = value + step


def _live_text_input(
    label: str, key: str, on_change: Callable[..., None], args: tuple
) -> None:
    with warnings.catch_warnings():
        # Streamlit's duration parser emits this upstream pandas/NumPy warning.
        warnings.filterwarnings(
            "ignore",
            message="The 'generic' unit for NumPy timedelta is deprecated.*",
            category=DeprecationWarning,
            module=r"^streamlit\.time_util$",
        )
        st.text_input(label, key=key, live="0ms", on_change=on_change, args=args)


def _render_result_count(label: str, key: str, draft: dict, field: str) -> None:
    value = draft[field]
    if st.session_state.get(key) != str(value):
        st.session_state[key] = str(value)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        _live_text_input(label, key, _remember_result_count, (key, draft, field))
        for step, symbol, help_text in (
            (-1, "−", "Diminuer le nombre de résultats"),
            (1, "+", "Augmenter le nombre de résultats"),
        ):
            st.button(
                symbol,
                help=help_text,
                key=f"{key}_{step}",
                disabled=not isinstance(value, int)
                or not 1 <= value + step <= MAX_SEARCH_RESULTS,
                on_click=_step_result_count,
                args=(draft, field, step),
            )


def _load_model_catalog() -> tuple[list[str], bool]:
    """Cache names and temporary failures within the authenticated UI session."""
    cached = st.session_state.get("config_model_catalog")
    if cached is None or monotonic() - cached[0] >= 60:
        try:
            models, available = api_client.list_chat_models(), True
        except (api_client.ApiError, httpx.HTTPError):
            models, available = [], False
        cached = (monotonic(), models, available)
        st.session_state["config_model_catalog"] = cached
    return cached[1], cached[2]


def _choose_model(identity: str) -> None:
    model = st.session_state[f"config_{identity}_model_choice"]
    if model is not None:
        st.session_state[f"config_{identity}_model"] = model
        st.session_state["config_draft"][identity]["model"] = model


def _remember_model_mode(identity: str) -> None:
    st.session_state.setdefault("config_model_input_modes", {})[identity] = (
        st.session_state[f"config_{identity}_model_mode"]
    )


def _render_model_choice(identity: str) -> bool:
    """Render the input mode and report whether the manual field is hidden."""
    mode_key = f"config_{identity}_model_mode"
    if mode_key not in st.session_state:
        st.session_state[mode_key] = st.session_state.setdefault(
            "config_model_input_modes", {}
        ).get(identity, "manual")
    mode = st.radio(
        "Choix du modèle",
        list(MODEL_INPUT_MODES),
        index=None,
        format_func=MODEL_INPUT_MODES.__getitem__,
        key=mode_key,
        on_change=_remember_model_mode,
        args=(identity,),
    )
    if mode == "available":
        choice_key = f"config_{identity}_model_choice"
        model = st.session_state["config_draft"][identity]["model"]
        selected = model if model in available_models else None
        if st.session_state.get(choice_key) != selected:
            st.session_state[choice_key] = selected
        st.selectbox(
            "Modèles disponibles sur le Gateway",
            available_models,
            index=None,
            key=choice_key,
            placeholder="Choisir un modèle",
            disabled=not available_models,
            on_change=_choose_model,
            args=(identity,),
        )
        return True
    return False


def _request_reload(identity: str) -> None:
    """Request a fresh snapshot before resetting drafts or rendering their widgets."""
    st.session_state["config_reload_requested"] = identity


def _merge_profiles(
    profiles: list[dict],
    *,
    reset_identity: str | None = None,
    applied: tuple[str, ...] = (),
) -> None:
    """Merge saved values while preserving dirty fields and hidden prompts."""
    saved = st.session_state.setdefault("config_saved", {})
    drafts = st.session_state.setdefault("config_draft", {})
    for profile in profiles:
        identity = str(profile["id"])
        previous = saved.get(identity, {})
        draft = drafts.setdefault(identity, {})
        profile = {"retrieval_k": 10, **profile}
        for field in FIELDS:
            if (
                identity == reset_identity
                or field in applied
                or field not in draft
                or draft[field] == previous.get(field)
            ):
                draft[field] = profile[field]
        saved[identity] = {field: profile[field] for field in FIELDS}


def _remember_choice(choice_key: str, field: str) -> None:
    """Keep per-slot actions and source selection across navigation."""
    st.session_state["config_slot_choices"][choice_key][field] = st.session_state[
        f"config_{choice_key}_{field}"
    ]


def _valid_fields(
    identity: str, profile_id: int | None = None, *, show_errors: bool = True
) -> bool:
    """Validate editable values against all saved profiles, including inactive ones."""
    draft = st.session_state["config_draft"][identity]
    name = normalize_profile_name(draft["label"])
    if not name:
        if show_errors and profile_id is not None:
            st.error("Le nom du profil est obligatoire.")
        return False
    if any(
        profile["id"] != profile_id and normalize_profile_name(profile["label"]) == name
        for profile in profiles
    ):
        if show_errors:
            st.error("Ce nom de profil est déjà utilisé. Choisissez un autre nom.")
        return False
    model = draft["model"]
    if (profile_id == 1 and not model.strip()) or (model and not model.strip()):
        if show_errors:
            st.error(
                "Renseignez un modèle valide ; seul le modèle principal est obligatoire."
            )
        return False
    if rag_enabled and not isinstance(draft["retrieval_k"], int):
        if show_errors:
            st.error(f"Saisissez un nombre entier entre 1 et {MAX_SEARCH_RESULTS}.")
        return False
    return True


def _render_fields(identity: str) -> list[str]:
    """Render editable fields, retaining hidden RAG values in the draft."""
    draft = st.session_state["config_draft"][identity]
    fields = ["label", "model"]
    for field, label in (("label", "Nom du profil"), ("model", "Modèle")):
        if field == "model" and _render_model_choice(identity):
            continue
        key = f"config_{identity}_{field}"
        # Reassigning even the same value sends a browser reset during live typing.
        if key not in st.session_state or st.session_state[key] != draft[field]:
            st.session_state[key] = draft[field]
        _live_text_input(label, key, _remember_value, (identity, field))
    if not rag_enabled:
        return fields
    fields.append("system_prompt")
    key = f"config_{identity}_system_prompt"
    if key not in st.session_state or st.session_state[key] != draft["system_prompt"]:
        st.session_state[key] = draft["system_prompt"]
    live_text_area(
        "Prompt système",
        key=key,
        height=180,
        on_change=_remember_value,
        args=(identity, "system_prompt"),
    )
    fields.append("retrieval_k")
    _render_result_count(
        "Nombre de résultats de recherche",
        f"config_{identity}_retrieval_k",
        draft,
        "retrieval_k",
    )
    return fields


def _apply_slot(
    position: int, payload: dict, draft_identity: str | None = None
) -> None:
    """Apply one transaction and clear only its successful creation draft."""
    try:
        updated = api_client.assign_profile_slot(position, payload)
    except (api_client.ApiError, httpx.HTTPError) as error:
        show_profile_error(error)
    else:
        _merge_profiles(updated["profiles"])
        if draft_identity is not None:
            for key in ("config_draft", "config_saved"):
                st.session_state[key].pop(draft_identity, None)
        identity = str(updated["slots"][position - 1]["profile_id"])
        st.session_state["config_notice"] = (identity, "Profil enregistré.")
        st.rerun()


def _render_assignment(position: int) -> None:
    """Offer activation or atomic creation only for an available slot."""
    choice_key = f"slot_{position}_None"
    choices = st.session_state.setdefault("config_slot_choices", {}).setdefault(
        choice_key, {"mode": "existing" if inactive else "empty", "source": None}
    )
    modes = {}
    if inactive:
        modes["existing"] = "Activer un profil enregistré"
    modes["empty"] = "Créer un profil"
    if rag_enabled:
        modes["copy"] = "Créer à partir d'un profil existant"
    # Backend capabilities can change while a creation draft is retained.
    if choices["mode"] not in modes:
        choices["mode"] = next(iter(modes))
    st.session_state[f"config_{choice_key}_mode"] = choices["mode"]
    st.radio(
        "Action",
        list(modes),
        key=f"config_{choice_key}_mode",
        format_func=lambda value: modes[value],
        on_change=_remember_choice,
        args=(choice_key, "mode"),
    )
    if choices["mode"] == "existing":
        if choices["source"] not in inactive:
            choices["source"] = None
        options = inactive
        label = "Profil à activer"
    elif choices["mode"] == "copy":
        if choices["source"] not in by_id:
            choices["source"] = None
        options = by_id
        label = "Profil à copier"
    else:
        options = {}
        label = ""
    if options:
        st.session_state[f"config_{choice_key}_source"] = choices["source"]
        st.selectbox(
            label,
            list(options),
            index=None,
            key=f"config_{choice_key}_source",
            format_func=lambda value: profile_label(options[value]),
            on_change=_remember_choice,
            args=(choice_key, "source"),
        )
        if choices["source"] is None:
            return
    payload: dict[str, object] = {"expected_profile_id": None}
    draft_identity = None
    if choices["mode"] == "existing":
        payload["profile_id"] = choices["source"]
        valid = True
    else:
        source = (
            by_id[choices["source"]]
            if choices["mode"] == "copy"
            else {
                "label": "",
                "model": "",
                "system_prompt": "",
            }
        )
        draft_identity = f"new_{position}_None_{choices['mode']}_{choices['source'] if choices['mode'] == 'copy' else 'empty'}"
        initial = {**source, "id": draft_identity}
        if choices["mode"] == "copy":
            initial["label"] = f"Profil {position}"
        # A creation draft is user-owned after initialization, not a saved profile.
        if draft_identity not in st.session_state["config_draft"]:
            _merge_profiles([initial])
        fields = _render_fields(draft_identity)
        pristine = (
            st.session_state["config_draft"][draft_identity]
            == st.session_state["config_saved"][draft_identity]
        )
        valid = _valid_fields(draft_identity, show_errors=not pristine)
        draft = st.session_state["config_draft"][draft_identity]
        create: dict[str, str | int] = {"label": draft["label"]}
        if choices["mode"] == "copy":
            create["source_profile_id"] = choices["source"]
        payload["create"] = create
        # Hidden prompts and context associations are inherited inside the transaction.
        changes = {
            field: draft[field]
            for field in fields
            if field != "label"
            and (
                field != "retrieval_k"
                or draft[field]
                != st.session_state["config_saved"][draft_identity][field]
            )
        }
        if changes:
            payload["changes"] = changes
    if st.button(
        "Valider le profil",
        key=f"config_{choice_key}_apply",
        type="primary",
        disabled=not valid,
    ):
        if valid:
            _apply_slot(position, payload, draft_identity)


def _write_reranker(profile_id: int, changes: dict, *, notify: bool = False) -> None:
    """Reconcile uncertain writes with the backend before rendering the toggle."""
    prefix = f"rag_reranker_{profile_id}"
    try:
        settings = api_client.save_reranker_configuration(profile_id, changes)
    except (api_client.ApiError, httpx.HTTPError) as error:
        st.session_state[f"{prefix}_write"] = (changes, notify, error)
    else:
        st.session_state[f"{prefix}_response"] = settings
        st.session_state[f"{prefix}_write"] = (changes, notify, None)


def _toggle_reranker(profile_id: int, key: str) -> None:
    _write_reranker(profile_id, {"enabled": st.session_state[key]})


def _render_reranker(profile_id: int, *, reload: bool) -> None:
    prefix = f"rag_reranker_{profile_id}"
    changes, notify, write_error = st.session_state.get(
        f"{prefix}_write", ({}, False, None)
    )
    try:
        settings = st.session_state.pop(f"{prefix}_response", None)
        if settings is None:
            settings = api_client.get_reranker_configuration(profile_id)
    except (api_client.ApiError, httpx.HTTPError) as error:
        if changes:
            st.warning(
                "État du reranking à confirmer. Les réglages seront vérifiés au prochain accès."
            )
        show_profile_error(error)
        return
    st.session_state.pop(f"{prefix}_write", None)
    applied = all(settings[field] == value for field, value in changes.items())

    snapshots = st.session_state.setdefault("config_reranker_saved", {})
    previous = snapshots.get(profile_id, {})
    snapshots[profile_id] = settings
    drafts = st.session_state.setdefault("config_reranker_drafts", {})
    with st.container(border=True):
        st.markdown("**Reranking**")
        if write_error is not None and not applied:
            show_profile_error(write_error)
        elif notify and applied:
            st.success(
                "Réglages enregistrés pour les prochaines recherches de ce profil."
            )

        if not settings["model"].strip():
            st.caption("Aucun modèle de reranking disponible.")
            return

        enabled_key = f"{prefix}_enabled"
        if st.session_state.get(enabled_key) != settings["enabled"]:
            st.session_state[enabled_key] = settings["enabled"]
        st.toggle(
            "Activer le reranking",
            key=enabled_key,
            on_change=_toggle_reranker,
            args=(profile_id, enabled_key),
        )
        if not settings["enabled"]:
            drafts.pop(profile_id, None)
            for field in ("model", "top_n"):
                st.session_state.pop(f"{prefix}_{field}", None)
            return

        draft = drafts.setdefault(profile_id, {})
        for field in ("model", "top_n"):
            refresh = (
                reload
                or field not in draft
                or draft[field] == previous.get(field)
                or (applied and field in changes)
            )
            if refresh and (reload or draft.get(field) != settings[field]):
                draft[field] = settings[field]
                st.session_state.pop(f"{prefix}_{field}", None)

        def remember(field: str) -> None:
            draft[field] = st.session_state[f"{prefix}_{field}"]

        select_rag_model(
            "Modèle de reranking",
            "rerank",
            settings["model"],
            disabled=False,
            key=f"{prefix}_model",
            draft_model=draft["model"],
            on_change=lambda: remember("model"),
        )
        _render_result_count(
            "Nombre de résultats après reranking", f"{prefix}_top_n", draft, "top_n"
        )
        edits = {
            field: draft[field]
            for field in ("model", "top_n")
            if draft[field] != settings[field]
        }
        limit = settings.get(
            "retrieval_k",
            st.session_state["config_saved"][str(profile_id)]["retrieval_k"],
        )
        top_n = draft["top_n"]
        within_limit = isinstance(top_n, int) and top_n <= limit
        if not isinstance(top_n, int):
            st.warning(f"Saisissez un nombre entier entre 1 et {limit}.")
        elif not within_limit:
            st.warning(
                f"Le nombre de résultats après reranking doit être inférieur ou égal à la limite de recherche enregistrée ({limit})."
            )
        st.button(
            "Enregistrer le reranking",
            key=f"{prefix}_save",
            type="primary",
            disabled=not edits or not draft["model"] or not within_limit,
            on_click=_write_reranker,
            args=(profile_id, edits),
            kwargs={"notify": True},
        )


reload_requested = st.session_state.pop("config_reload_requested", None)
data = load_profiles(slots=True)
profiles = data["profiles"]
by_id = {profile["id"]: profile for profile in profiles}
inactive = {
    identity: profile for identity, profile in by_id.items() if not profile["is_active"]
}
rag_enabled = st.session_state["backend_rag_mode"]
st.header("Configuration des profils")
available_models, catalog_available = _load_model_catalog()
if not catalog_available:
    st.caption("Liste des modèles indisponible. La saisie libre reste disponible.")
_merge_profiles(profiles, reset_identity=reload_requested)
notice = st.session_state.pop("config_notice", None)
if reload_requested is not None:
    notice = (reload_requested, "Valeurs enregistrées rechargées.")

for slot in data["slots"]:
    position, profile_id = slot["position"], slot["profile_id"]
    label = (
        profile_label(by_id[profile_id])
        if profile_id is not None
        else f"Profil {position} — Disponible"
    )
    with st.expander(label, expanded=False, key=f"config_profile_{position}"):
        st.subheader(
            f"Profil {position}" + (" — Disponible" if profile_id is None else "")
        )
        if profile_id is None:
            _render_assignment(position)
            continue
        identity = str(profile_id)
        fields = _render_fields(identity)
        valid = _valid_fields(identity, profile_id)
        changes = {
            field: st.session_state["config_draft"][identity][field]
            for field in fields
            if st.session_state["config_draft"][identity][field]
            != st.session_state["config_saved"][identity][field]
        }
        with st.container(
            horizontal=True,
            wrap=False,
            vertical_alignment="center",
            gap="small",
            key=f"config_actions_{identity}",
        ):
            save_requested = st.button(
                "Enregistrer",
                key=f"config_save_{identity}",
                type="primary",
                disabled=not changes or not valid,
            )
            st.button(
                "Recharger les valeurs enregistrées",
                key=f"config_reload_{identity}",
                type="secondary",
                icon=":material/refresh:",
                help="Abandonne les modifications de ce profil et recharge ses valeurs depuis le backend.",
                on_click=_request_reload,
                args=(identity,),
            )
            if notice is not None and notice[0] == identity:
                st.success(notice[1])
        if save_requested and changes and valid:
            try:
                updated = api_client.update_profile(profile_id, changes)
            except (api_client.ApiError, httpx.HTTPError) as error:
                show_profile_error(error)
            else:
                _merge_profiles([updated], applied=tuple(changes))
                st.session_state["config_notice"] = (
                    identity,
                    "Configuration enregistrée. Elle s'applique aux nouvelles requêtes de chat.",
                )
                st.rerun()
        if rag_enabled:
            _render_reranker(profile_id, reload=identity == reload_requested)
