import csv
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import api_client


def test_logs_page_no_files(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/logs.py").run()
    assert not at.exception
    assert at.info
    assert any("Aucun log disponible" in i.value for i in at.info)


def test_logs_page_with_files(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_logs",
        lambda: {
            "logs": [
                {"date": "2026-10-28"},
                {"date": "2026-10-29"},
            ],
            "total_files": 2,
        },
    )
    build_mock = Mock(return_value=(b"CSV", "logs_2026-10-28.csv", "text/csv"))
    monkeypatch.setattr(api_client, "build_log_download", build_mock)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/logs.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert not any(b.key == "btn_download_logs" for b in at.button)
    assert not at.download_button
    build_mock.assert_not_called()


def _log_csv(rows: list[dict], *, stats: bool = False) -> bytes:
    output = io.StringIO()
    columns = list(rows[0]) if rows else ["Timestamp", "User", "Assistant"]
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    if stats:
        writer.writerow({columns[0]: "#STATS"})
    return output.getvalue().encode("utf-8")


@pytest.fixture
def log_view_page(app, monkeypatch):
    files = {
        date: {
            "historical": _log_csv(
                [
                    {
                        "Timestamp": f"{date} 10:02:03",
                        "User": f"Question {date}",
                        "Assistant": "Réponse\ncomplète",
                    }
                ],
                stats=True,
            ),
            "rich": _log_csv(
                [
                    {
                        "timestamp": f"{date} 10:02:03",
                        "question": f"Question {date}",
                        "answer": "Réponse enrichie",
                        "profile_id": "2",
                        "model": "chat-model",
                        "rag_mode": "true",
                        "retrieval_k": "10",
                        "retrieved_count": "4",
                        "latency_ms": "250",
                        "task_error": "",
                        "retrieved_contexts": '["Passage 1", "Passage 2"]',
                        "retrieved_sources": '[{"source": "a/guide.md"}, {"source": "b/guide.md"}]',
                    }
                ]
            ),
        }
        for date in ("2026-10-28", "2026-10-29")
    }
    selection = {"rows": [0]}
    dataframe = st.dataframe

    def selected_dataframe(*args, **kwargs):
        result = dataframe(*args, **kwargs)
        if kwargs.get("key") == "logs_selection_0":
            return SimpleNamespace(selection=SimpleNamespace(rows=selection["rows"]))
        return result

    monkeypatch.setattr(st, "dataframe", selected_dataframe)
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_logs",
        lambda: {"logs": [{"date": date} for date in files], "total_files": len(files)},
    )
    download = Mock(side_effect=lambda date, format="historical": files[date][format])
    monkeypatch.setattr(api_client, "download_log", download)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    assert not at.exception
    return at, files, selection, download


def _log_requests(at):
    return [entry for entry in at.expander if " · " in entry.label]


def test_logs_view_standard_opens_and_closes_without_another_download(log_view_page):
    at, _, _, download = log_view_page
    assert at.radio(key="log_download_format").label == "Format de logs"
    assert at.radio(key="log_download_format").options == ["Standard", "Enrichi"]
    assert not at.expander
    actions = at.container(key="logs_actions")
    assert [child.type for child in actions.children.values()] == [
        "download_button",
        "button",
        "button",
    ]
    assert [button.label for button in actions.button] == ["Consulter", "Supprimer"]
    assert (
        actions.proto.flex_container.direction
        == actions.proto.flex_container.HORIZONTAL
    )
    download.reset_mock()
    at.button(key="view_logs").click().run()
    assert not at.exception
    download.assert_called_once_with("2026-10-28", format="historical")
    assert len(_log_requests(at)) == 1
    assert "10:02:03" in _log_requests(at)[0].label
    assert "Question 2026-10-28" in _log_requests(at)[0].label
    assert [item.value for item in _log_requests(at)[0].code] == [
        "Question 2026-10-28",
        "Réponse\ncomplète",
    ]
    assert _log_requests(at)[0].text[0].value == "2026-10-28 10:02:03"
    assert not at.number_input
    assert [entry.label for entry in at.expander] == [
        "10:02:03 · 1 · Question 2026-10-28",
        "Réponse",
    ]
    assert all(not entry.proto.expanded for entry in at.expander)
    at.button(key="view_logs").click().run()
    assert not at.exception and not at.expander and not at.number_input
    assert at.download_button and at.button(key="open_delete_logs")


def test_logs_view_rich_preserves_complete_passages_and_sources(log_view_page):
    at, files, _, download = log_view_page
    passage = "\n  Contexte complet\n    日本語 " + "a" * 150_000 + "  \n\n"
    answer = "\n  Réponse complète\n    Été 日本語 " + "b" * 150_000 + "  \n\n"
    sources = [
        {
            "source": "a/guide.md",
            "page": 2,
            "extra": {"title": "Été 日本語", "tags": ["a", "b"]},
        },
        {"source": "b/guide.md", "url": "https://example.invalid/source"},
    ]
    files["2026-10-28"]["rich"] = _log_csv(
        [
            {
                "timestamp": "2026-10-28 11:12:13",
                "question": "Question complète\nsuite",
                "answer": answer,
                "profile_id": "17",
                "model": "chat-model",
                "rag_mode": "true",
                "retrieval_k": "10",
                "retrieved_count": "4",
                "latency_ms": "250",
                "task_error": "upstream_timeout",
                "request_id": "request-1",
                "question_id": "q-1",
                "retrieved_contexts": json.dumps(
                    [passage, "Passage suivant"], ensure_ascii=False
                ),
                "retrieved_sources": json.dumps(sources),
            }
        ]
    )
    at.radio(key="log_download_format").set_value("rich").run()
    download.reset_mock()
    at.button(key="view_logs").click().run()
    assert not at.exception
    download.assert_called_once_with("2026-10-28", format="rich")
    texts = [item.value for item in _log_requests(at)[0].text]
    assert [item.value for item in _log_requests(at)[0].code][:2] == [
        "Question complète\nsuite",
        answer,
    ]
    for text in (
        "request-1",
        "q-1",
        "2026-10-28 11:12:13",
        "17",
        "chat-model",
        "Oui",
        "10",
        "4",
        "250",
        "upstream_timeout",
    ):
        assert text in texts
    groups = _log_requests(at)[0].expander
    assert [entry.label for entry in groups] == [
        "Réponse",
        "Paramètres et métadonnées",
        "Contextes récupérés (2)",
        "Contexte 1",
        "Contexte 2",
        "Sources récupérées (2)",
        "Source 1",
        "Source 2",
    ]
    assert all(not entry.proto.expanded for entry in at.expander)
    assert [text.value for text in groups[0].code] == [answer]
    assert [text.value for text in groups[2].code] == [passage, "Passage suivant"]
    assert [entry.label for entry in groups[2].expander] == ["Contexte 1", "Contexte 2"]
    assert [entry.label for entry in groups[5].expander] == ["Source 1", "Source 2"]
    assert [json.loads(item.value) for item in groups[5].code] == sources
    assert [item.value for item in groups[1].markdown] == [
        "**Identifiant de requête :**",
        "**Identifiant de question :**",
        "**Horodatage :**",
        "**Profil :**",
        "**Modèle :**",
        "**RAG activé :**",
        "**Limite de recherche (retrieval_k) :**",
        "**Candidats récupérés avant reranking (retrieved_count) :**",
        "**Latence (ms) :**",
        "**Erreur :**",
    ]


def test_logs_view_groups_multiple_dates_and_follows_format_and_selection(
    log_view_page,
):
    at, _, selection, download = log_view_page
    selection["rows"] = [0, 1]
    at.run()
    download.reset_mock()
    at.button(key="view_logs").click().run()
    assert not at.exception
    assert download.call_args_list == [
        call("2026-10-28", format="historical"),
        call("2026-10-29", format="historical"),
    ]
    assert [item.value for item in at.markdown if item.value.startswith("**2026-")] == [
        "**2026-10-28**",
        "**2026-10-29**",
    ]
    assert len(_log_requests(at)) == 2
    at.radio(key="log_download_format").set_value("rich").run()
    assert not at.exception
    assert all(
        "Réponse enrichie" in [item.value for item in entry.code]
        for entry in _log_requests(at)
    )
    selection["rows"] = [1]
    at.run()
    assert len(_log_requests(at)) == 1 and "2026-10-29" in _log_requests(at)[0].label
    selection["rows"] = []
    at.run()
    assert not at.expander and not any(
        button.key == "view_logs" for button in at.button
    )
    selection["rows"] = [0]
    at.run()
    assert not at.expander


def test_logs_view_paginates_across_chunks_and_dates(log_view_page):
    at, files, selection, _ = log_view_page
    for date, count in (("2026-10-28", 1017), ("2026-10-29", 37)):
        files[date]["historical"] = _log_csv(
            [
                {
                    "Timestamp": f"{date} 10:00:00",
                    "User": f"Question {date} {i}",
                    "Assistant": f"Réponse {i}",
                }
                for i in range(count)
            ],
            stats=True,
        )
    selection["rows"] = [0, 1]
    at.button(key="view_logs").click().run()
    assert not at.exception and len(_log_requests(at)) == 25
    assert at.number_input(key="logs_view_page").max == 43
    at.number_input(key="logs_view_page").set_value(41).run()
    assert not at.exception and len(_log_requests(at)) == 25
    assert _log_requests(at)[0].code[0].value == "Question 2026-10-28 1000"
    assert _log_requests(at)[-1].code[0].value == "Question 2026-10-29 7"
    at.number_input(key="logs_view_page").set_value(43).run()
    assert not at.exception and len(_log_requests(at)) == 4
    assert _log_requests(at)[0].code[0].value == "Question 2026-10-29 33"
    files["2026-10-29"]["historical"] = _log_csv([])
    selection["rows"] = [1]
    at.run()
    assert not at.exception and not at.expander
    assert any("Aucune requête" in item.value for item in at.info)


@pytest.mark.parametrize("format", ["historical", "rich"])
def test_logs_view_handles_missing_fields(log_view_page, format):
    at, files, _, _ = log_view_page
    files["2026-10-28"][format] = _log_csv(
        [{"User" if format == "historical" else "question": "Question seule"}]
    )
    at.radio(key="log_download_format").set_value(format).run()
    at.button(key="view_logs").click().run()
    assert not at.exception and len(_log_requests(at)) == 1
    assert "Heure non renseignée" in _log_requests(at)[0].label
    assert _log_requests(at)[0].code[1].value == "Non renseignée."
    assert not at.number_input
    if format == "rich":
        metadata = next(
            entry for entry in at.expander if entry.label == "Paramètres et métadonnées"
        )
        assert len(metadata.markdown) == 10
        assert [item.value for item in metadata.text] == ["Non renseigné"] * 10
        assert [entry.label for entry in at.expander][-2:] == [
            "Contextes récupérés (0)",
            "Sources récupérées (0)",
        ]
    else:
        assert _log_requests(at)[0].text[-1].value == "Non renseigné"


@pytest.mark.parametrize("raw, expected", [("true", "Oui"), ("False", "Non")])
def test_logs_view_formats_rag_boolean(log_view_page, raw, expected):
    at, files, _, _ = log_view_page
    files["2026-10-28"]["rich"] = _log_csv([{"rag_mode": raw}])
    at.radio(key="log_download_format").set_value("rich").run()
    at.button(key="view_logs").click().run()
    assert not at.exception
    metadata = next(
        entry for entry in at.expander if entry.label == "Paramètres et métadonnées"
    )
    assert metadata.text[5].value == expected


@pytest.mark.parametrize("raw", ["", "[]", "not JSON", '{"source": "guide.md"}'])
def test_logs_view_handles_missing_or_older_context_fields(log_view_page, raw):
    at, files, _, _ = log_view_page
    files["2026-10-28"]["rich"] = _log_csv(
        [{"question": "Question", "retrieved_contexts": raw, "retrieved_sources": raw}]
    )
    at.radio(key="log_download_format").set_value("rich").run()
    at.button(key="view_logs").click().run()
    assert not at.exception and len(_log_requests(at)) == 1
    if raw == "not JSON":
        assert [item.value for item in _log_requests(at)[0].code][-2:] == [raw, raw]


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"Timestamp,User,Assistant\n",
        b'Timestamp,User,Assistant\n"unclosed',
        b"\xff",
    ],
)
def test_logs_view_empty_and_invalid_csv(log_view_page, content):
    at, files, _, _ = log_view_page
    files["2026-10-28"]["historical"] = content
    at.button(key="view_logs").click().run()
    assert not at.exception and not at.expander
    assert (
        at.error
        if content in (b"\xff", b'Timestamp,User,Assistant\n"unclosed')
        else any("Aucune requête" in item.value for item in at.info)
    )


@pytest.mark.parametrize(
    "error",
    [api_client.ApiError(401, "Session expirée"), httpx.ConnectError("Unavailable")],
)
def test_logs_view_does_not_keep_content_after_api_failure(log_view_page, error):
    at, _, _, download = log_view_page
    at.button(key="view_logs").click().run()
    assert len(_log_requests(at)) == 1
    download.side_effect = error
    at.run()
    assert not at.exception and not at.expander and at.error
    assert at.button(key="view_logs").disabled
    assert at.button(key="open_delete_logs")


def test_logs_view_closes_after_deletion(log_view_page, monkeypatch):
    at, files, _, _ = log_view_page

    def delete(dates):
        for date in dates:
            del files[date]
        return {"deleted": dates, "not_found": []}

    deleted = Mock(side_effect=delete)
    monkeypatch.setattr(api_client, "delete_logs", deleted)
    at.button(key="view_logs").click().run()
    assert len(_log_requests(at)) == 1
    at.button(key="open_delete_logs").click().run()
    at.button(key="open_delete_logs").click()
    at.button(key="btn_delete_logs").click().run()
    assert not at.exception and not at.expander
    deleted.assert_called_once_with(["2026-10-28"])
    assert not at.session_state["logs_view_open"]
    assert not at.download_button
    assert any("1 log(s) supprimé(s)." in item.value for item in at.success)


def test_logs_page_delete_button_hidden_without_selection(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_logs",
        lambda: {
            "logs": [
                {"date": "2026-10-28"},
                {"date": "2026-10-29"},
            ],
            "total_files": 2,
        },
    )
    monkeypatch.setattr(
        api_client,
        "build_log_download",
        lambda dates, format="historical": (b"CSV", "logs_2026-10-28.csv", "text/csv"),
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/logs.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert not any(b.key == "open_delete_logs" for b in at.button)


@pytest.mark.parametrize("not_found", [[], ["2026-10-29"]])
@pytest.mark.parametrize("remaining_logs", [False, True])
def test_logs_page_delete_dialog_confirms(
    app: AppTest, monkeypatch: pytest.MonkeyPatch, not_found, remaining_logs
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_logs",
        lambda: {
            "logs": [
                {"date": "2026-10-28"},
                {"date": "2026-10-29"},
            ],
            "total_files": 2,
        },
    )
    monkeypatch.setattr(
        api_client,
        "build_log_download",
        lambda dates, format="historical": (b"CSV", "logs_2026-10-28.csv", "text/csv"),
    )
    # AppTest cannot select dataframe rows; stub only the selection boundary.
    dataframe = st.dataframe

    def selected_dataframe(*args, **kwargs):
        result = dataframe(*args, **kwargs)
        if kwargs.get("key") == "logs_selection_0":
            return SimpleNamespace(selection=SimpleNamespace(rows=[0, 1]))
        return result

    monkeypatch.setattr(st, "dataframe", selected_dataframe)

    def delete_logs(dates):
        monkeypatch.setattr(
            api_client,
            "list_logs",
            lambda: {
                "logs": [{"date": "2026-10-30"}] if remaining_logs else [],
                "total_files": 1 if remaining_logs else 0,
            },
        )
        return {"deleted": ["2026-10-28"], "not_found": not_found}

    delete_mock = Mock(side_effect=delete_logs)
    monkeypatch.setattr(api_client, "delete_logs", delete_mock)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/logs.py").run()
    assert not at.exception
    delete_mock.assert_not_called()
    at.button(key="open_delete_logs").click().run()
    assert not at.exception
    assert any("irréversible" in caption.value for caption in at.caption)
    delete_mock.assert_not_called()
    # AppTest reruns the whole script rather than only the dialog fragment.
    at.button(key="open_delete_logs").click()
    at.button(key="btn_delete_logs").click().run()
    assert not at.exception
    delete_mock.assert_called_once_with(["2026-10-28", "2026-10-29"])
    assert any("1 log(s) supprimé(s)." in message.value for message in at.success)
    if remaining_logs:
        assert len(at.dataframe) == 1
        assert not at.session_state["logs_selection_1"]["selection"]["rows"]
        assert not any(b.key == "open_delete_logs" for b in at.button)
        assert not any(b.key == "download_log" for b in at.get("download_button"))
    else:
        assert any("Aucun log disponible." in message.value for message in at.info)
    assert [message.value for message in at.warning] == (
        ["Non trouvés : 2026-10-29"] if not_found else []
    )
    at.run()
    assert not at.exception
    assert not at.success
    assert not at.warning


# --- Documents RAG ---


@pytest.fixture
def log_navigation_page(app, monkeypatch):
    dates = ["2026-10-28", "2026-10-29"]
    rich_content = _log_csv(
        [
            {
                "timestamp": "2026-10-28 10:02:03",
                "question": f"Question {index}",
                "answer": "Réponse complète",
                "retrieved_contexts": '["Passage complet"]',
                "retrieved_sources": '[{"source_url": "https://example.org"}]',
            }
            for index in range(60)
        ]
    )
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_logs",
        lambda: {"logs": [{"date": date} for date in dates], "total_files": len(dates)},
    )
    standard_content = _log_csv(
        [
            {
                "Timestamp": "2026-10-28 10:02:03",
                "User": f"Question {index}",
                "Assistant": "Réponse complète",
            }
            for index in range(60)
        ]
    )
    download = Mock(
        side_effect=lambda selected, format: (
            rich_content if format == "rich" else standard_content,
            "logs.csv",
            "text/csv",
        )
    )
    monkeypatch.setattr(api_client, "build_log_download", download)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda *args, **kwargs: {"documents": [], "shared": False},
    )
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    _select_log_rows(at, [0])
    return at, dates, download


def _select_log_rows(at, rows):
    states = at._tree.get_widget_states()
    states.widgets.add(
        id=at.dataframe[0].proto.id,
        string_value=json.dumps(
            {"selection": {"rows": rows, "columns": [], "cells": []}}
        ),
    )
    at._run(states)
    assert not at.exception


def _expand_log_request(at):
    first = _log_requests(at)[0]
    states = at._tree.get_widget_states()
    for expander in (first, *first.expander):
        states.widgets.add(id=expander.proto.id, bool_value=True)
    at._run(states)
    assert not at.exception
    assert _log_requests(at)[0].proto.expanded
    assert all(entry.proto.expanded for entry in _log_requests(at)[0].expander)


@pytest.mark.parametrize("log_format", ["historical", "rich"])
def test_logs_selection_page_and_expanders_survive_navigation(
    log_navigation_page, log_format
):
    at, dates, download = log_navigation_page
    at.radio(key="log_download_format").set_value(log_format).run()
    at.button(key="view_logs").click().run()
    at.number_input(key="logs_view_page").set_value(2).run()
    assert at.session_state["logs_saved_page"] == 2
    _expand_log_request(at)
    for _ in range(3):
        download.reset_mock()
        at.run()
        assert not at.exception
        assert at.number_input(key="logs_view_page").value == 2
        assert _log_requests(at)[0].proto.expanded
        assert all(entry.proto.expanded for entry in _log_requests(at)[0].expander)
        download.assert_called_once()
    download.reset_mock()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert at.session_state["logs_saved_page"] == 2
    at.switch_page("ui/pages/logs.py").run()
    assert not at.exception
    assert at.session_state["logs_view_open"]
    assert at.session_state["logs_selected_dates"] == [dates[0]]
    assert at.radio(key="log_download_format").value == log_format
    assert at.number_input(key="logs_view_page").value == 2
    assert _log_requests(at)[0].proto.expanded
    assert all(entry.proto.expanded for entry in _log_requests(at)[0].expander)
    download.assert_called_once()
    at.button(key="view_logs").click().run()
    at.switch_page("ui/pages/documents.py").run()
    at.switch_page("ui/pages/logs.py").run()
    assert not at.session_state["logs_view_open"]
    dates.remove(dates[0])
    at.run()
    assert not at.session_state["logs_selected_dates"]
    at.button(key="btn_logout").click().run()
    assert not any(
        key.startswith(("logs_", "log_download_")) for key in at.session_state
    )


@pytest.mark.parametrize("log_format", ["historical", "rich"])
def test_logs_close_and_consult_again_reset_all_viewer_state(
    log_navigation_page, log_format
):
    at, dates, _ = log_navigation_page
    at.radio(key="log_download_format").set_value(log_format).run()
    at.button(key="view_logs").click().run()
    _expand_log_request(at)
    at.number_input(key="logs_view_page").set_value(2).run()
    _expand_log_request(at)

    at.button(key="view_logs").click().run()
    assert not at.exception and not at.expander
    assert not at.session_state["logs_view_open"]
    assert at.session_state["logs_saved_page"] == 1
    assert not at.session_state["logs_view_expanded"]
    at.run()
    assert not at.session_state["logs_view_open"]

    at.button(key="view_logs").click().run()
    assert not at.exception
    assert at.session_state["logs_view_open"]
    assert at.session_state["logs_selected_dates"] == [dates[0]]
    assert at.radio(key="log_download_format").value == log_format
    assert at.number_input(key="logs_view_page").value == 1
    assert all(not entry.proto.expanded for entry in at.expander)
    at.number_input(key="logs_view_page").set_value(2).run()
    assert all(not entry.proto.expanded for entry in at.expander)


def test_logs_explicit_selection_resets_even_when_reselecting_the_same_log(
    log_navigation_page,
):
    at, dates, _ = log_navigation_page
    at.radio(key="log_download_format").set_value("rich").run()
    at.button(key="view_logs").click().run()
    at.number_input(key="logs_view_page").set_value(2).run()
    _expand_log_request(at)

    for rows in ([1], [0]):
        _select_log_rows(at, rows)
        assert at.session_state["logs_selected_dates"] == [dates[rows[0]]]
        assert at.session_state["logs_view_open"]
        assert at.number_input(key="logs_view_page").value == 1
        assert all(not entry.proto.expanded for entry in at.expander)
        assert not at.session_state["logs_view_expanded"]
        at.number_input(key="logs_view_page").set_value(2).run()
        _expand_log_request(at)

    _select_log_rows(at, [])
    assert not at.session_state["logs_view_open"]
    assert not at.session_state["logs_view_expanded"]
    _select_log_rows(at, [0])
    assert not at.session_state["logs_view_open"]
    at.button(key="view_logs").click().run()
    assert at.number_input(key="logs_view_page").value == 1
    assert all(not entry.proto.expanded for entry in at.expander)
