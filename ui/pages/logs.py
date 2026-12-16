"""Logs page: daily chat log listing and CSV download.

Lists the log files through the admin API and downloads a given day in the
historical three-column format or the enriched format, optionally as a zip.
"""

import io
import hashlib
import json
import re
import zipfile
from contextlib import ExitStack
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ui import api_client

LOGS_PER_PAGE = 25


def _remember_log_setting(key: str, saved_key: str) -> None:
    st.session_state[saved_key] = st.session_state[key]


def _remember_log_expander(key: str) -> None:
    st.session_state.setdefault("logs_view_expanded", {})[key] = st.session_state[key]


def _log_expander(label: str, identity: str) -> DeltaGenerator:
    key = f"logs_expand_{identity}"
    saved = st.session_state.setdefault("logs_view_expanded", {})
    st.session_state[key] = saved.get(key, False)
    return st.expander(label, key=key, on_change=_remember_log_expander, args=(key,))


def _reset_log_view() -> None:
    st.session_state["logs_view_page"] = 1
    st.session_state["logs_saved_page"] = 1
    st.session_state["logs_view_expanded"] = {}


def _toggle_log_view() -> None:
    st.session_state["logs_view_open"] = not st.session_state.get(
        "logs_view_open", False
    )
    _reset_log_view()


def _read_log_page(
    content: bytes, dates: list[str], offset: int
) -> tuple[list[tuple[str, dict]], int]:
    """Read the existing download in chunks, retaining only the displayed page."""
    entries = []
    total = 0
    with ExitStack() as stack:
        archive = (
            stack.enter_context(zipfile.ZipFile(io.BytesIO(content)))
            if len(dates) > 1
            else None
        )
        for date in dates:
            source = (
                archive.open(f"logs_{date}.csv") if archive else io.BytesIO(content)
            )
            with source:
                try:
                    chunks = pd.read_csv(
                        source, dtype=str, keep_default_na=False, chunksize=1000
                    )
                except pd.errors.EmptyDataError:
                    continue
                with chunks:
                    for chunk in chunks:
                        chunk = chunk[~chunk.iloc[:, 0].str.startswith("#STATS")]
                        start = max(0, offset - total)
                        remaining = LOGS_PER_PAGE - len(entries)
                        if remaining:
                            entries.extend(
                                (date, row)
                                for row in chunk.iloc[
                                    start : start + remaining
                                ].to_dict("records")
                            )
                        total += len(chunk)
    return entries, total


def _show_log_text(value: str) -> None:
    # st.code removes one boundary newline; preserve the original whitespace.
    st.code(f"\n{value}\n", language=None, wrap_lines=True)


def _show_log_collection(label: str, item_label: str, raw: str, identity: str) -> None:
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw if raw else []
    values = value if isinstance(value, list) else [value]
    with _log_expander(f"{label} ({len(values)})", identity):
        if not values:
            st.caption("Aucun élément." if raw else "Non renseigné")
        for position, item in enumerate(values, 1):
            with _log_expander(f"{item_label} {position}", f"{identity}_{position}"):
                if isinstance(item, str):
                    _show_log_text(item)
                else:
                    st.code(
                        json.dumps(item, ensure_ascii=False, indent=2),
                        language="json",
                        wrap_lines=True,
                    )


def _show_log_metadata(label: str, value: str) -> None:
    with st.container(horizontal=True, gap="small"):
        st.markdown(f"**{label} :**")
        st.text(value or "Non renseigné")


def _show_log_entry(row: dict, number: int, log_format: str, date: str) -> None:
    digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    identity = f"{date}_{number}_{digest}"
    timestamp = row.get("timestamp") or row.get("Timestamp") or "Heure non renseignée"
    try:
        time = datetime.fromisoformat(timestamp).strftime("%H:%M:%S")
    except ValueError:
        time = timestamp
    question = row.get("question") or row.get("User") or ""
    preview = " ".join(question.split())
    preview = preview[:120] + ("…" if len(preview) > 120 else "")
    preview = re.sub(r"([\\`*_\[\]<>])", r"\\\1", preview)
    with _log_expander(
        f"{time} · {number} · {preview or 'Question non renseignée'}", identity
    ):
        st.markdown("**Question**")
        _show_log_text(question or "Non renseignée.")
        with _log_expander("Réponse", f"{identity}_answer"):
            _show_log_text(
                row.get("answer") or row.get("Assistant") or "Non renseignée."
            )
        if log_format == "rich":
            metadata = {
                "Identifiant de requête": "request_id",
                "Identifiant de question": "question_id",
                "Horodatage": "timestamp",
                "Profil": "profile_id",
                "Modèle": "model",
                "RAG activé": "rag_mode",
                "Limite de recherche (retrieval_k)": "retrieval_k",
                "Candidats récupérés avant reranking (retrieved_count)": "retrieved_count",
                "Latence (ms)": "latency_ms",
                "Erreur": "task_error",
            }
            with _log_expander("Paramètres et métadonnées", f"{identity}_metadata"):
                for label, field in metadata.items():
                    value = row.get(field, "")
                    if field == "rag_mode":
                        value = {"true": "Oui", "false": "Non"}.get(
                            value.lower(), value
                        )
                    _show_log_metadata(label, value)
            _show_log_collection(
                "Contextes récupérés",
                "Contexte",
                row.get("retrieved_contexts", ""),
                f"{identity}_contexts",
            )
            _show_log_collection(
                "Sources récupérées",
                "Source",
                row.get("retrieved_sources", ""),
                f"{identity}_sources",
            )
        else:
            _show_log_metadata("Horodatage", row.get("Timestamp", ""))


def _show_log_view(content: bytes, dates: list[str], log_format: str) -> None:
    st.session_state["logs_view_page"] = st.session_state.get("logs_saved_page", 1)
    page = st.session_state.get("logs_view_page", 1)
    offset = (page - 1) * LOGS_PER_PAGE
    try:
        entries, total = _read_log_page(content, dates, offset)
    except (pd.errors.ParserError, UnicodeError, zipfile.BadZipFile, KeyError):
        st.error("Impossible de lire les logs sélectionnés : le fichier est invalide.")
        return
    if not total:
        st.info("Aucune requête pour les dates sélectionnées.")
        return
    pages = (total + LOGS_PER_PAGE - 1) // LOGS_PER_PAGE
    if page > pages:
        st.session_state["logs_view_page"] = 1
        st.session_state["logs_saved_page"] = 1
        st.rerun()
    st.caption(f"{total} requête(s) · {LOGS_PER_PAGE} par page.")
    if pages > 1:
        st.number_input(
            "Page",
            min_value=1,
            max_value=pages,
            step=1,
            key="logs_view_page",
            on_change=_remember_log_setting,
            args=("logs_view_page", "logs_saved_page"),
        )
    previous_date = None
    for number, (date, row) in enumerate(entries, offset + 1):
        if date != previous_date:
            st.markdown(f"**{date}**")
            previous_date = date
        _show_log_entry(row, number, log_format, date)


@st.dialog("Supprimer des logs", icon=":material/delete:")
def _delete_logs_dialog(dates: list[str]) -> None:
    st.warning(f"Êtes-vous sûr de vouloir supprimer **{len(dates)}** log(s) ?")
    st.caption("Cette action est irréversible.")
    if st.button(
        "Supprimer", type="primary", icon=":material/delete:", key="btn_delete_logs"
    ):
        try:
            result = api_client.delete_logs(dates)
            st.session_state["logs_delete_result"] = result
            st.session_state["logs_selection_version"] = (
                st.session_state.get("logs_selection_version", 0) + 1
            )
            st.rerun()
        except api_client.ApiError as e:
            st.error(f"Erreur lors de la suppression : {e.detail}")
        except httpx.HTTPError:
            st.error("Backend inaccessible.")


st.subheader("Logs de conversation")
st.caption(
    "Les logs contiennent les messages utilisateur et les réponses de l'assistant. "
    "Ils peuvent contenir des données personnelles."
)

result = st.session_state.pop("logs_delete_result", None)
if result is not None:
    st.session_state["logs_view_open"] = False
    st.session_state["logs_selected_dates"] = []
    st.session_state["logs_view_expanded"] = {}
    st.session_state["logs_saved_page"] = 1
    deleted = result.get("deleted", [])
    not_found = result.get("not_found", [])
    if deleted:
        st.success(f"{len(deleted)} log(s) supprimé(s).")
    if not_found:
        st.warning(f"Non trouvés : {', '.join(not_found)}")

logs_slot = st.container()

with logs_slot.skeleton():
    try:
        data = api_client.list_logs()
    except api_client.ApiError as e:
        if e.status_code == 401:
            st.error("Session expirée. Veuillez vous reconnecter.")
            st.stop()
        st.error(f"Erreur lors du chargement des logs : {e.detail}")
        st.stop()
    except httpx.HTTPError:
        st.error("Backend inaccessible.")
        st.stop()

logs = data.get("logs", [])
total = data.get("total_files", 0)

if total == 0:
    st.session_state["logs_view_open"] = False
    st.session_state["logs_selected_dates"] = []
    st.session_state["logs_view_expanded"] = {}
    st.info("Aucun log disponible.")
    st.stop()

st.caption(f"{total} fichier(s) de log disponible(s).")

df = pd.DataFrame(logs, columns=["date"])

selection_key = f"logs_selection_{st.session_state.get('logs_selection_version', 0)}"
available_dates = tuple(item["date"] for item in logs)
if (
    selection_key not in st.session_state
    or st.session_state.get("logs_available_dates") != available_dates
):
    saved_dates = st.session_state.get("logs_selected_dates", [])
    st.session_state[selection_key] = {
        "selection": {
            "rows": [
                index
                for index, date in enumerate(available_dates)
                if date in saved_dates
            ]
        }
    }
st.session_state["logs_available_dates"] = available_dates

state = st.dataframe(
    df,
    column_config={
        "date": st.column_config.TextColumn("Date"),
    },
    hide_index=True,
    selection_mode="multi-row",
    on_select=_reset_log_view,
    key=selection_key,
    alt="Liste des fichiers de log",
)

selected_rows = state.selection.rows if state is not None else []
selected_dates = [logs[i]["date"] for i in selected_rows if i < len(logs)]
st.session_state["logs_selected_dates"] = selected_dates

if selected_dates:
    st.session_state["log_download_format"] = st.session_state.get(
        "logs_saved_format", "historical"
    )
    log_format = st.radio(
        "Format de logs",
        options=["historical", "rich"],
        format_func=lambda v: {
            "historical": "Standard",
            "rich": "Enrichi",
        }[v],
        horizontal=True,
        key="log_download_format",
        on_change=_remember_log_setting,
        args=("log_download_format", "logs_saved_format"),
    )
    signature = (tuple(selected_dates), log_format)
    if st.session_state.get("logs_view_selection") != signature:
        st.session_state["logs_view_selection"] = signature
        st.session_state["logs_view_page"] = 1
        st.session_state["logs_saved_page"] = 1
    content = None
    with st.container(
        horizontal=True, vertical_alignment="center", gap="small", key="logs_actions"
    ):
        try:
            content, filename, mime = api_client.build_log_download(
                selected_dates, format=log_format
            )
            st.download_button(
                "Télécharger",
                data=content,
                file_name=filename,
                mime=mime,
                key="download_log",
                icon=":material/download:",
            )
        except api_client.ApiError as e:
            st.error(f"Erreur lors du téléchargement : {e.detail}")
        except httpx.HTTPError:
            st.error("Backend inaccessible.")

        st.button(
            "Consulter",
            key="view_logs",
            icon=":material/visibility:",
            disabled=content is None,
            on_click=_toggle_log_view,
        )
        if st.button("Supprimer", icon=":material/delete:", key="open_delete_logs"):
            _delete_logs_dialog(selected_dates)
    if content is not None and st.session_state.get("logs_view_open"):
        _show_log_view(content, selected_dates, log_format)
else:
    st.session_state["logs_view_open"] = False
