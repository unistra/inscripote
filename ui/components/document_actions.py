"""Document file management for the documents page."""

from collections import Counter
from pathlib import Path

import httpx
import streamlit as st

from ui import api_client
from ui.document_paths import compute_move_options, compute_replace_path
from ui.documents_state import (
    _api_error_message,
    _handle_api_error,
    max_upload_size_mb,
)

ALLOWED_TYPES = ["txt", "md", "rst", "pdf", "docx", "xlsx", "xls"]


def _document_api(function, profil: str, *args, scope: str, **kwargs) -> dict:
    """Keep document actions bound to the displayed corpus scope."""
    if scope == "own":
        return function(profil, *args, scope="own", **kwargs)
    return function(profil, *args, **kwargs)


def _queue_document_notices(
    profil: str,
    messages: list[str],
    *,
    corpus_info: dict,
    needs_reindex: bool = True,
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


def _finish_upload(
    profil: str, identity: str, paths: list[str], corpus_info: dict
) -> None:
    _queue_document_notices(
        profil,
        [f"Document '{path}' ajouté." for path in paths],
        corpus_info=corpus_info,
    )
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
def _add_dialog(
    profil: str, scope: str, current_folder: str, corpus_info: dict
) -> None:
    MAX_UPLOAD_SIZE_MB = max_upload_size_mb()
    st.caption(
        f"Formats acceptés : {', '.join(ALLOWED_TYPES)}. Taille max : {MAX_UPLOAD_SIZE_MB} Mo par fichier."
    )
    st.caption(
        "Vous pouvez ajouter plusieurs fichiers, compléter la sélection et retirer chaque fichier avant de valider."
    )
    identity = profil if scope == "used" else f"{profil}_own"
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
                        api_client.add_document,
                        profil,
                        path,
                        file.getvalue(),
                        scope=scope,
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
            _finish_upload(profil, identity, paths, corpus_info)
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
                corpus_info,
            )


@st.dialog("Remplacer un document", icon=":material/swap_horiz:")
def _replace_dialog(profil: str, scope: str, filename: str) -> None:
    MAX_UPLOAD_SIZE_MB = max_upload_size_mb()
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
                    scope=scope,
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
def _delete_dialog(profil: str, scope: str, filename: str, corpus_info: dict) -> None:
    st.warning(f"Êtes-vous sûr de vouloir supprimer **{filename}** ?")
    st.caption("Cette action est irréversible.")
    if st.button(
        "Supprimer",
        type="primary",
        icon=":material/delete:",
        key=f"btn_delete_{profil}",
    ):
        try:
            _document_api(api_client.delete_document, profil, filename, scope=scope)
            _queue_document_notices(
                profil, [f"Document '{filename}' supprimé."], corpus_info=corpus_info
            )
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Nouveau dossier", icon=":material/create_new_folder:")
def _create_folder_dialog(profil: str, scope: str, current_folder: str) -> None:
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
            _document_api(api_client.create_folder, profil, full_path, scope=scope)
            st.session_state.setdefault("rag_notices", {})[profil] = {
                "location": "folders",
                "message": f"Dossier '{full_path}' créé.",
            }
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Supprimer un dossier", icon=":material/delete:")
def _delete_folder_dialog(
    profil: str, scope: str, folder: str, documents: list[dict], corpus_info: dict
) -> None:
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
            _document_api(api_client.delete_folder, profil, folder, scope=scope)
            _queue_document_notices(
                profil,
                [f"Dossier '{folder}' supprimé."],
                corpus_info=corpus_info,
                needs_reindex=has_documents,
            )
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


@st.dialog("Déplacer un document", icon=":material/drive_file_move:")
def _move_dialog(
    profil: str, scope: str, filename: str, folders: list[str], corpus_info: dict
) -> None:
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
            _document_api(
                api_client.move_document, profil, filename, new_path, scope=scope
            )
            _queue_document_notices(
                profil,
                [f"Document '{filename}' déplacé vers '{new_path}'."],
                corpus_info=corpus_info,
            )
            st.session_state.pop(f"docs_table_{profil}", None)
            st.rerun()
        except Exception as e:
            _handle_api_error(e)


def _on_row_action(
    profil: str,
    scope: str,
    documents: list[dict],
    folders: list[str],
    corpus_info: dict,
) -> None:
    click = st.session_state.get(f"row_action_{profil}")
    if click is None:
        return
    row = click.row
    if row < 0 or row >= len(documents):
        return
    doc = documents[row]
    label = click.label
    if "Remplacer" in label:
        _replace_dialog(profil, scope, doc["name"])
    elif "Déplacer" in label:
        _move_dialog(profil, scope, doc["name"], folders, corpus_info)
    elif "Supprimer" in label:
        _delete_dialog(profil, scope, doc["name"], corpus_info)
