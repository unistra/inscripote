"""Documents page: corpus selection, document CRUD and reindexation controls.

Renders the corpus picker, the document table with folder-scoped actions and
the reindexation status fragment; dialogs and row actions are delegated to
``ui.components.document_actions`` and session-state helpers to
``ui.documents_state``.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ui import api_client
from ui.components.corpus_selection import _render_corpus_controls
from ui.components.document_actions import (
    _add_dialog,
    _create_folder_dialog,
    _delete_folder_dialog,
    _document_api,
    _on_row_action,
    _render_document_notices,
)
from ui.components.rag_model_ui import select_rag_model
from ui.components.profiles_ui import (
    load_profiles,
    select_profile,
)
from ui.document_paths import display_name
from ui.documents_state import (
    _handle_api_error,
    _reindex_state,
)


def _seed_operation_state(profil: str, info: dict, scope: str) -> None:
    status = info.get("status", {})
    state = _reindex_state(profil, scope)
    state["last_success_at"] = info.get("last_success_at") or status.get(
        "last_success_at"
    )
    if status.get("status") == "RUNNING":
        state["polling"] = True
        state["refresh_on_finish"] = True
    elif not state["polling"]:
        state["last_status"] = (
            status if status.get("status") in ("SUCCESS", "FAILED") else None
        )


def _display_corpus_state(info: dict, documents: list[dict]) -> None:
    files = [item for item in documents if not item.get("is_dir")]
    if not files:
        st.info("Aucun document dans ce corpus. Il est créé et vide.")
    if info.get("embedding_error"):
        st.caption("Index indisponible.")
    else:
        st.caption("Index disponible" if info["indexed"] else "Aucun index disponible.")


def _format_timestamp(value: str | None) -> str | None:
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(ZoneInfo("Europe/Paris")).strftime("%d/%m/%Y à %H:%M")


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} o"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} Ko"
    return f"{size_bytes / (1024 * 1024):.2f} Mo"


def _extract_folders(documents: list[dict]) -> list[str]:
    folders: set[str] = set()
    for d in documents:
        if d.get("is_dir"):
            folders.add(d["name"])
        elif "/" in d["name"]:
            parts = d["name"].split("/")
            for i in range(1, len(parts)):
                folders.add("/".join(parts[:i]))
    return sorted(folders)


def _display_final_status(status: dict, last_success_at: str | None = None) -> None:
    operation = (
        "Création du corpus" if status.get("operation") == "copy" else "Réindexation"
    )
    succeeded = status.get("status") == "SUCCESS" and (
        status.get("operation") != "copy" or bool(status.get("new_table"))
    )
    success_at = status.get("last_success_at") or last_success_at
    if success_at is None and succeeded:
        success_at = status.get("finished_at")
    if date := _format_timestamp(success_at):
        st.caption(f":material/check_circle: Dernière indexation réussie : {date}")
    elif succeeded:
        st.caption(":material/check_circle: Réindexation réussie.")
    if status.get("status") == "FAILED":
        if status.get("error_code") in {
            "embedding_dimension_mismatch",
            "embedding_detection_failed",
        }:
            st.error(f"{operation} échouée. {status['error']}")
            return
        st.error(
            f"{operation} échouée. Vérifiez les documents et le service d’indexation avant de réessayer."
        )


@st.fragment(run_every=2)
def _reindex_status_fragment(profil: str, scope: str) -> None:
    if not _reindex_state(profil, scope)["polling"]:
        if _reindex_state(profil, scope).pop("notify_success", False):
            st.toast("Réindexation terminée avec succès.", icon=":material/check:")
        _display_final_status(
            _reindex_state(profil, scope)["last_status"] or {},
            _reindex_state(profil, scope).get("last_success_at"),
        )
        return

    try:
        status = _document_api(api_client.get_reindex_status, profil, scope=scope)
    except Exception as e:
        _display_final_status({}, _reindex_state(profil, scope).get("last_success_at"))
        _handle_api_error(e)
        _reindex_state(profil, scope)["polling"] = False
        return

    state = status.get("status", "IDLE")
    _display_final_status(status, _reindex_state(profil, scope).get("last_success_at"))

    if state == "RUNNING":
        message = (
            "Création du corpus en cours..."
            if status.get("operation") == "copy"
            else "Réindexation en cours..."
        )
        date = _format_timestamp(status.get("started_at"))
        st.caption(f"{message} Démarrée le {date}" if date else message)
    elif state in ("SUCCESS", "FAILED"):
        _reindex_state(profil, scope)["last_status"] = status
        _reindex_state(profil, scope)["polling"] = False
        refresh = _reindex_state(profil, scope).pop("copying", False)
        refresh = (
            _reindex_state(profil, scope).pop("refresh_on_finish", False) or refresh
        )
        if state == "SUCCESS":
            if not status.get("shared", False):
                st.session_state.setdefault("rag_upload_notices", {}).pop(profil, None)
            refresh = True
        if refresh and status.get("phase") not in ("COPYING", "INSTALLING"):
            _reindex_state(profil, scope)["notify_success"] = state == "SUCCESS"
            st.rerun()
        elif state == "SUCCESS":
            st.toast("Réindexation terminée avec succès.", icon=":material/check:")


def _trigger_reindex(profil: str, scope: str) -> None:
    _reindex_state(profil, scope)["triggered"] = True
    _reindex_state(profil, scope)["polling"] = True
    _reindex_state(profil, scope)["last_status"] = None


def _show_active_embedding(info: dict) -> None:
    active = info.get("active_embedding")
    if error := info.get("embedding_error"):
        st.warning(error)
    elif active:
        st.caption(
            f"Index actif · {active['model']} · {active['dimensions']} dimensions"
        )
    elif "active_embedding" in info:
        st.caption("Aucun index actif.")


def _render_reindex(profil: str, info: dict, scope: str) -> None:
    selected = info.get("next_embedding")
    owner = info.get("owner_profile_id", profil)
    model_key = f"rag_embedding_model_{owner}"
    if _reindex_state(profil, scope)["triggered"]:
        _reindex_state(profil, scope)["triggered"] = False
        try:
            options = {}
            if selected:
                options["embedding_model"] = st.session_state[model_key]
            _document_api(api_client.trigger_reindex, profil, scope=scope, **options)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)
            _reindex_state(profil, scope)["polling"] = False

    with st.container(border=True, key=f"rag_reindex_controls_{profil}"):
        st.subheader("Réindexation")
        _show_active_embedding(info)
        running = info.get("status", {}).get("status") == "RUNNING"
        valid = True
        if selected:
            st.caption("Paramètres de la prochaine réindexation")
            model = select_rag_model(
                "Modèle d’embedding",
                "embedding",
                selected["model"],
                key=model_key,
                disabled=running,
            )
            valid = bool(model)
        _reindex_status_fragment(profil, scope)

        st.button(
            "Lancer la réindexation",
            key=f"btn_reindex_{profil}",
            type="primary",
            disabled=running or not valid,
            icon=":material/build:",
            on_click=_trigger_reindex,
            args=(profil, scope),
        )


st.caption("Gérez les documents de la base de connaissance RAG.")

if not st.session_state.get("backend_rag_mode", False):
    st.info("Le RAG est désactivé sur le backend.")
    st.stop()

profile_data = load_profiles()
active = [profile for profile in profile_data["profiles"] if profile["is_active"]]
selected_profile = select_profile(active, "rag_profil_v2")
profil = str(selected_profile["id"])
notice = st.session_state.setdefault("rag_notices", {}).pop(profil, None)
folder_notice = None
if isinstance(notice, dict) and notice.get("location") == "folders":
    folder_notice = notice["message"]
elif notice:
    for message in notice if isinstance(notice, list) else [notice]:
        st.success(message)
view_profile, view_scope, corpus_info, shared_preview = _render_corpus_controls(
    selected_profile, profile_data
)
_seed_operation_state(view_profile, corpus_info, view_scope)

docs_slot = st.container()

with docs_slot.skeleton():
    try:
        data = _document_api(api_client.list_documents, view_profile, scope=view_scope)
    except Exception as e:
        if isinstance(e, api_client.ApiError) and e.status_code == 409:
            _reindex_state(view_profile, view_scope)["polling"] = True
            _reindex_state(view_profile, view_scope)["copying"] = True
            st.info(
                "La copie documentaire est en cours ou nécessite une reprise. Les documents incomplets restent indisponibles."
            )
            _reindex_status_fragment(view_profile, scope=view_scope)
        else:
            _handle_api_error(e)
        st.stop()

documents = data.get("documents", [])
shared = shared_preview or data.get("shared", False)
editable = not shared and corpus_info.get("status", {}).get("status") != "RUNNING"
_display_corpus_state(corpus_info, documents)

if shared:
    st.caption("Lecture seule")

folders = _extract_folders(documents)

sidebar_col, main_col, _ = st.columns(3, wrap=False)

with sidebar_col:
    with st.container(border=True):
        st.markdown("**Dossiers**")
        folder_options = ["/", ""] + folders
        selected_folder = st.selectbox(
            "Dossier",
            folder_options,
            index=0,
            format_func=lambda f: "Tous les documents"
            if f == "/"
            else f or "Documents sans dossier",
            key=f"folder_select_{profil}",
            label_visibility="collapsed",
        )

        if editable:
            with st.container(horizontal=True):
                if st.button(
                    "Nouveau",
                    icon=":material/create_new_folder:",
                    key=f"btn_new_folder_{profil}",
                ):
                    _create_folder_dialog(
                        profil,
                        view_scope,
                        selected_folder if selected_folder != "/" else "",
                    )
                if selected_folder not in ("/", ""):
                    if st.button(
                        "Supprimer",
                        icon=":material/delete:",
                        key=f"btn_del_folder_{profil}",
                    ):
                        _delete_folder_dialog(
                            profil, view_scope, selected_folder, documents, corpus_info
                        )

    if folder_notice:
        st.success(folder_notice)

with main_col:
    if selected_folder == "/":
        current_docs = [d for d in documents if not d.get("is_dir")]
    elif selected_folder == "":
        current_docs = [
            d for d in documents if not d.get("is_dir") and "/" not in d["name"]
        ]
    else:
        prefix = selected_folder + "/"
        current_docs = [
            d for d in documents if not d.get("is_dir") and d["name"].startswith(prefix)
        ]

    search = st.text_input(
        "Rechercher",
        type="search",
        placeholder="Filtrer les documents...",
        key=f"search_{profil}",
        label_visibility="collapsed",
    )

    if search:
        term = search.lower()
        current_docs = [d for d in current_docs if term in d["name"].lower()]

    if not current_docs:
        if documents:
            st.caption("Aucun document dans ce dossier.")
    else:
        docs_display = [
            {
                "actions": []
                if not editable
                else [
                    ":material/swap_horiz: Remplacer",
                    ":material/drive_file_move: Déplacer",
                    ":material/delete: Supprimer",
                ],
                "name": display_name(d["name"], selected_folder),
                "size": _format_size(d["size"]),
            }
            for d in current_docs
        ]
        st.dataframe(
            pd.DataFrame(docs_display),
            column_config={
                "actions": st.column_config.ButtonColumn(
                    "Actions",
                    on_click=lambda: _on_row_action(
                        profil, view_scope, current_docs, folders, corpus_info
                    ),
                    key=f"row_action_{profil}",
                ),
                "name": st.column_config.TextColumn("Nom"),
                "size": st.column_config.TextColumn("Taille"),
            },
            hide_index=True,
            key=f"docs_table_{profil}",
            alt="Liste des documents RAG",
        )

    if editable:
        if st.button(
            "Ajouter un document",
            type="primary",
            icon=":material/add:",
            key=f"btn_open_add_{profil}",
        ):
            _add_dialog(
                profil,
                view_scope,
                selected_folder if selected_folder != "/" else "",
                corpus_info,
            )

if not shared:
    _render_document_notices(profil, corpus_info)
    _render_reindex(view_profile, corpus_info, view_scope)
else:
    _show_active_embedding(corpus_info)
    selected_embedding = corpus_info.get("next_embedding")
    if selected_embedding:
        st.caption(f"Prochaine réindexation · {selected_embedding['model']}")
    _reindex_status_fragment(view_profile, scope=view_scope)
