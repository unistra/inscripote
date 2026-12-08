from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import streamlit as st

from ui import api_client
from ui.components.corpus_selection import _render_corpus_controls
from ui.components.rag_model_ui import select_rag_model
from ui.components.profiles_ui import (
    load_profiles,
    select_profile,
)
from ui.document_paths import (
    compute_move_options,
    compute_replace_path,
    display_name,
)
from ui.documents_state import (
    _api_error_message,
    _handle_api_error,
    _reindex_state,
    max_upload_size_mb,
)

ALLOWED_TYPES = ["txt", "md", "rst", "pdf", "docx", "xlsx", "xls"]
MAX_UPLOAD_SIZE_MB = max_upload_size_mb()


def _document_api(function, profil: str, *args, scope: str | None = None, **kwargs):
    """Keep document actions bound to the displayed corpus scope."""
    if (view_scope if scope is None else scope) == "own":
        return function(profil, *args, scope="own", **kwargs)
    return function(profil, *args, **kwargs)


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
def _reindex_status_fragment(profil: str, scope: str | None = None) -> None:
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


def _trigger_reindex(profil: str) -> None:
    _reindex_state(profil)["triggered"] = True
    _reindex_state(profil)["polling"] = True
    _reindex_state(profil)["last_status"] = None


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


def _render_reindex(profil: str, info: dict) -> None:
    selected = info.get("next_embedding")
    owner = info.get("owner_profile_id", profil)
    model_key = f"rag_embedding_model_{owner}"
    if _reindex_state(profil)["triggered"]:
        _reindex_state(profil)["triggered"] = False
        try:
            options = {}
            if selected:
                options["embedding_model"] = st.session_state[model_key]
            _document_api(api_client.trigger_reindex, profil, **options)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)
            _reindex_state(profil)["polling"] = False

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
        _reindex_status_fragment(profil)

        st.button(
            "Lancer la réindexation",
            key=f"btn_reindex_{profil}",
            type="primary",
            disabled=running or not valid,
            icon=":material/build:",
            on_click=_trigger_reindex,
            args=(profil,),
        )


def _queue_document_notices(
    profil: str, messages: list[str], *, needs_reindex: bool = True
) -> None:
    notices = messages.copy()
    if needs_reindex:
        notices[-1] += (
            " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
        )
    st.session_state.setdefault("rag_upload_notices", {})[profil] = {
        "messages": notices,
        "last_success_at": corpus_info.get("last_success_at")
        or corpus_info.get("status", {}).get("last_success_at"),
    }


def _finish_upload(profil: str, identity: str, paths: list[str]) -> None:
    _queue_document_notices(profil, [f"Document '{path}' ajouté." for path in paths])
    st.session_state.pop(f"docs_table_{profil}", None)
    st.session_state.pop(f"rag_upload_results_{identity}", None)
    st.rerun()


def _render_document_notices(profil: str, info: dict) -> None:
    notice = st.session_state.setdefault("rag_upload_notices", {}).pop(profil, None)
    if notice is None:
        return
    last_success = info.get("last_success_at") or info.get("status", {}).get(
        "last_success_at"
    )
    if last_success is not None and last_success != notice["last_success_at"]:
        return
    with st.container(key=f"rag_upload_notice_{profil}"):
        for message in notice["messages"]:
            st.success(message)


@st.dialog("Ajouter des documents", icon=":material/add:")
def _add_dialog(profil: str, current_folder: str = "") -> None:
    st.caption(
        f"Formats acceptés : {', '.join(ALLOWED_TYPES)}. Taille max : {MAX_UPLOAD_SIZE_MB} Mo par fichier."
    )
    st.caption(
        "Vous pouvez ajouter plusieurs fichiers, compléter la sélection et retirer chaque fichier avant de valider."
    )
    identity = profil if view_scope == "used" else f"{profil}_own"
    uploaded = st.file_uploader(
        "Documents à ajouter",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        key=f"upload_add_{identity}",
    )
    st.caption(f"Destination : {current_folder or '(racine)'}")
    results_key = f"rag_upload_results_{identity}"
    previous = st.session_state.get(results_key, {})
    results = {
        file.file_id: previous[file.file_id]
        for file in uploaded
        if file.file_id in previous
    }
    st.session_state[results_key] = results
    pending = [
        file for file in uploaded if not results.get(file.file_id, {}).get("success")
    ]
    if uploaded and st.button(
        "Ajouter", type="primary", key=f"btn_add_{identity}", disabled=not pending
    ):
        destination = current_folder
        counts = Counter(file.name for file in uploaded)
        for file in pending:
            path = f"{destination}/{file.name}" if destination else file.name
            message = None
            if counts[file.name] > 1:
                message = "Plusieurs fichiers portent ce nom. Retirez les doublons de la sélection."
            elif Path(file.name).name != file.name or "\\" in file.name:
                message = "Nom de fichier invalide."
            elif Path(file.name).suffix.lower().lstrip(".") not in ALLOWED_TYPES:
                message = "Extension non autorisée."
            elif file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                message = f"Fichier trop volumineux (max {MAX_UPLOAD_SIZE_MB} Mo)."
            if message is None:
                try:
                    _document_api(
                        api_client.add_document, profil, path, file.getvalue()
                    )
                except (api_client.ApiError, httpx.HTTPError) as error:
                    message = _api_error_message(error)
            results[file.file_id] = {
                "path": path,
                "success": message is None,
                "error": message,
            }
        st.session_state[results_key] = results
        if all(results.get(file.file_id, {}).get("success") for file in uploaded):
            paths = [results[file.file_id]["path"] for file in uploaded]
            _finish_upload(profil, identity, paths)
    for file in uploaded:
        result = results.get(file.file_id)
        if result is not None:
            if result["success"]:
                st.success(f"Document '{result['path']}' ajouté.")
            else:
                st.error(f"{file.name} : {result['error']}")
    if any(result["success"] for result in results.values()):
        st.caption(
            "Les fichiers ajoutés seront ignorés lors d’une nouvelle tentative. Réindexez le corpus après vos ajouts."
        )
        if st.button("Terminer", key=f"upload_done_{identity}"):
            _finish_upload(
                profil,
                identity,
                [result["path"] for result in results.values() if result["success"]],
            )


@st.dialog("Remplacer un document", icon=":material/swap_horiz:")
def _replace_dialog(profil: str, filename: str) -> None:
    st.caption(f"Document : **{filename}**")
    st.caption(
        f"Formats acceptés : {', '.join(ALLOWED_TYPES)}. "
        f"Taille max : {MAX_UPLOAD_SIZE_MB} Mo."
    )
    uploaded = st.file_uploader(
        "Nouveau fichier",
        type=ALLOWED_TYPES,
        key=f"upload_replace_{profil}",
    )
    if uploaded is not None:
        if st.button("Remplacer", type="primary", key=f"btn_replace_{profil}"):
            try:
                new_name = compute_replace_path(filename, uploaded.name)
                _document_api(
                    api_client.replace_document,
                    profil,
                    filename,
                    new_name,
                    uploaded.getvalue(),
                )
                if new_name == filename:
                    msg = f"Document '{filename}' remplacé."
                else:
                    msg = f"Document '{filename}' supprimé, '{new_name}' ajouté."
                st.session_state.setdefault("rag_notices", {})[profil] = (
                    msg
                    + " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
                )
                st.session_state.pop(f"docs_table_{profil}", None)
                st.rerun()
            except Exception as e:
                _handle_api_error(e)


@st.dialog("Supprimer un document", icon=":material/delete:")
def _delete_dialog(profil: str, filename: str) -> None:
    st.warning(f"Êtes-vous sûr de vouloir supprimer **{filename}** ?")
    st.caption("Cette action est irréversible.")
    if st.button(
        "Supprimer",
        type="primary",
        icon=":material/delete:",
        key=f"btn_delete_{profil}",
    ):
        try:
            _document_api(api_client.delete_document, profil, filename)
            _queue_document_notices(profil, [f"Document '{filename}' supprimé."])
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Nouveau dossier", icon=":material/create_new_folder:")
def _create_folder_dialog(profil: str, current_folder: str = "") -> None:
    st.caption(
        "Crée un dossier dans l'arborescence. "
        "Les dossiers intermédiaires sont créés automatiquement."
    )
    new_name = st.text_input(
        "Nom du dossier",
        placeholder="ex. faq, guides/accueil",
        key=f"folder_name_{profil}",
    )
    if st.button("Créer", type="primary", key=f"btn_create_folder_{profil}"):
        try:
            new_name = new_name.strip().strip("/")
            if not new_name:
                st.error("Le nom du dossier est vide.")
                return
            if current_folder:
                full_path = f"{current_folder}/{new_name}"
            else:
                full_path = new_name
            _document_api(api_client.create_folder, profil, full_path)
            st.session_state.setdefault("rag_notices", {})[profil] = {
                "location": "folders",
                "message": f"Dossier '{full_path}' créé.",
            }
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Supprimer un dossier", icon=":material/delete:")
def _delete_folder_dialog(profil: str, folder: str) -> None:
    st.warning(
        f"Êtes-vous sûr de vouloir supprimer le dossier **{folder}** "
        "et **tout son contenu** ?"
    )
    if st.button(
        "Supprimer",
        type="primary",
        icon=":material/delete:",
        key=f"btn_delete_folder_{profil}",
    ):
        try:
            # Inspect the complete listing, including descendants hidden by the UI filter.
            has_documents = any(
                not document.get("is_dir") and document["name"].startswith(folder + "/")
                for document in documents
            )
            _document_api(api_client.delete_folder, profil, folder)
            _queue_document_notices(
                profil,
                [f"Dossier '{folder}' supprimé."],
                needs_reindex=has_documents,
            )
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Déplacer un document", icon=":material/drive_file_move:")
def _move_dialog(profil: str, filename: str, folders: list[str]) -> None:
    st.caption(f"Document : **{filename}**")
    options, default_index = compute_move_options(filename, folders)
    dest_folder = st.selectbox(
        "Dossier de destination",
        options,
        index=default_index,
        format_func=lambda f: "(racine)" if f == "" else f,
        key=f"move_dest_{profil}",
    )
    if st.button("Déplacer", type="primary", key=f"btn_move_{profil}"):
        try:
            file_name = Path(filename).name
            if dest_folder:
                new_path = f"{dest_folder}/{file_name}"
            else:
                new_path = file_name
            _document_api(api_client.move_document, profil, filename, new_path)
            _queue_document_notices(
                profil, [f"Document '{filename}' déplacé vers '{new_path}'."]
            )
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


def _on_row_action(profil: str, documents: list[dict], folders: list[str]) -> None:
    click = st.session_state.get(f"row_action_{profil}")
    if click is None:
        return
    row = click.row
    if row < 0 or row >= len(documents):
        return
    doc = documents[row]
    label = click.label
    if "Remplacer" in label:
        _replace_dialog(profil, doc["name"])
    elif "Déplacer" in label:
        _move_dialog(profil, doc["name"], folders)
    elif "Supprimer" in label:
        _delete_dialog(profil, doc["name"])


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
        data = _document_api(api_client.list_documents, view_profile)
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
                        profil, selected_folder if selected_folder != "/" else ""
                    )
                if selected_folder not in ("/", ""):
                    if st.button(
                        "Supprimer",
                        icon=":material/delete:",
                        key=f"btn_del_folder_{profil}",
                    ):
                        _delete_folder_dialog(profil, selected_folder)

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
                    on_click=lambda: _on_row_action(profil, current_docs, folders),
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
            _add_dialog(profil, selected_folder if selected_folder != "/" else "")

if not shared:
    _render_document_notices(profil, corpus_info)
    _render_reindex(view_profile, corpus_info)
else:
    _show_active_embedding(corpus_info)
    selected_embedding = corpus_info.get("next_embedding")
    if selected_embedding:
        st.caption(f"Prochaine réindexation · {selected_embedding['model']}")
    _reindex_status_fragment(view_profile, scope=view_scope)
