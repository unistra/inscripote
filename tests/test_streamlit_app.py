import csv
import io
import json
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import api_client
from ui.components import live_text_area
from ui import chat_jobs


@pytest.fixture(autouse=True)
def app_test_prompt_input(monkeypatch):
    # AppTest cannot drive Components v2. Browser tests cover the real input;
    # retain native widgets here to exercise the existing configuration workflows.
    monkeypatch.setattr(live_text_area, "live_text_area", st.text_area)
    monkeypatch.setattr(api_client, "list_chat_models", lambda: [])
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: [])
    monkeypatch.setattr(
        api_client,
        "prepare_chat",
        lambda *args, **kwargs: partial(api_client.send_chat, *args, **kwargs),
    )

    def immediate(function):
        future = Future()
        try:
            future.set_result(function())
        except Exception as error:
            future.set_exception(error)
        return future

    monkeypatch.setattr(chat_jobs, "submit", immediate)


def _slot_snapshot(data):
    """Simulate the slot API boundary while tests mutate their backend fixture."""
    active = {p["id"] for p in data["profiles"] if p["is_active"]}
    assigned = {
        slot["position"]: slot["profile_id"]
        for slot in data.get("slots", [])
        if slot["profile_id"] in active and slot["position"] <= data["max_profiles"]
    }
    for identity in sorted(active - set(assigned.values())):
        position = next(
            p for p in range(1, data["max_profiles"] + 1) if p not in assigned
        )
        assigned[position] = identity
    data["slots"] = [
        {"position": position, "profile_id": assigned.get(position)}
        for position in range(1, data["max_profiles"] + 1)
    ]
    return deepcopy(data)


@pytest.fixture
def profile_data():
    return {
        "profiles": [
            {
                "id": 1,
                "label": "Profil 1",
                "model": "primary-model",
                "system_prompt": "  Premier prompt\nÉté  ",
                "rag_context_profile_id": 1,
                "is_active": True,
            },
            {
                "id": 2,
                "label": "Profil 2",
                "model": "secondary-model",
                "system_prompt": "Second prompt",
                "rag_context_profile_id": 2,
                "is_active": True,
            },
        ],
        "max_profiles": 2,
        "required_profile_ids": [1, 2],
    }


@pytest.fixture
def app(monkeypatch, profile_data) -> AppTest:
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    monkeypatch.setattr(
        api_client,
        "get_reranker_configuration",
        lambda profile_id: {
            "enabled": True,
            "model": "bge-reranker",
            "top_n": 7,
            "retrieval_k": 10,
        },
    )
    monkeypatch.setattr(
        api_client,
        "list_corpora",
        lambda: {
            "corpora": [
                {
                    "owner_profile_id": item["id"],
                    "display_name": f"Corpus de {item['label']}",
                    "owner_label": item["label"],
                }
                for item in profile_data["profiles"]
            ]
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "owner_profile_id": int(profil),
            "initialized": True,
            "indexed": True,
            "status": {"status": "IDLE"},
        },
    )
    monkeypatch.setattr(api_client, "list_profiles", lambda: deepcopy(profile_data))
    monkeypatch.setattr(
        api_client, "list_profile_slots", lambda: _slot_snapshot(profile_data)
    )
    return AppTest.from_file(
        Path(__file__).parent.parent / "streamlit_app.py", default_timeout=10
    )


def test_login_page_shown_without_token(app: AppTest) -> None:
    at = app.run()
    assert not at.exception
    assert at.title[0].value == "Administration Chatbot"
    assert at.info
    assert "Instance de production" in at.info[0].value
    assert len(at.text_input) == 1
    assert at.text_input[0].label == "Code d'accès administrateur"


def test_login_page_test_environment(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "test")
    at = app.run()
    assert not at.exception
    assert at.title[0].value == "Administration Chatbot — Test"
    assert at.warning
    assert "Instance de TEST" in at.warning[0].value
    assert len(at.text_input) == 1
    assert at.text_input[0].label == "Code d'accès administrateur"


def test_login_invalid_token(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: False)
    at = app.run()
    at.text_input[0].set_value("bad-token")
    at.button[0].click().run()
    assert not at.exception
    assert at.error
    assert "Code d'accès invalide" in at.error[0].value


def test_login_valid_token(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["admin_token"] == "good-token"


def test_login_backend_unreachable(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    def _raise(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(api_client, "verify_token", _raise)
    at = app.run()
    at.text_input[0].set_value("any-token")
    at.button[0].click().run()
    assert not at.exception
    assert at.error
    assert "Backend inaccessible" in at.error[0].value


def test_logout_clears_token(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    assert at.session_state["admin_token"] == "good-token"

    at.button(key="btn_logout").click().run()
    assert at.session_state["admin_token"] is None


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


def test_documents_single_profile(
    app: AppTest, monkeypatch: pytest.MonkeyPatch, profile_data
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    profile_data["profiles"][1]["is_active"] = False
    profile_data["required_profile_ids"] = [1]
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    # Pas de segmented control quand un seul profil
    assert len(at.segmented_control) == 0
    assert len(at.selectbox(key="rag_profil_v2").options) == 1
    assert len(at.dataframe) == 1
    assert at.selectbox(key="folder_select_1").value == "/"


def test_documents_two_profiles(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setenv("RAG_DOCS_DIR_2", "./documents2")
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    # Segmented control présent quand deux profils
    assert len(at.selectbox(key="rag_profil_v2").options) == 2
    assert len(at.dataframe) == 1


def test_documents_page_profile1(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc1.pdf", "size": 1000, "is_dir": False},
                {"name": "doc2.txt", "size": 500, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_documents_page_with_subdirectory(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc1.pdf", "size": 1000, "is_dir": False},
                {"name": "faq", "size": 0, "is_dir": True},
                {"name": "faq/aide.txt", "size": 500, "is_dir": False},
                {"name": "guides", "size": 0, "is_dir": True},
                {"name": "guides/accueil", "size": 0, "is_dir": True},
                {"name": "guides/accueil/bienvenue.md", "size": 300, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_documents_display_names_with_subdirectories(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc.pdf", "size": 1000, "is_dir": False},
                {"name": "faq", "size": 0, "is_dir": True},
                {"name": "faq/doc.pdf", "size": 500, "is_dir": False},
                {"name": "guides", "size": 0, "is_dir": True},
                {"name": "guides/doc.pdf", "size": 600, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception

    df = at.dataframe[0].value
    assert df["name"].tolist() == ["doc.pdf", "faq/doc.pdf", "guides/doc.pdf"]

    at.selectbox(key="folder_select_1").set_value("faq").run()
    df_faq = at.dataframe[0].value
    assert df_faq["name"].tolist() == ["doc.pdf"]

    at.selectbox(key="folder_select_1").set_value("guides").run()
    df_guides = at.dataframe[0].value
    assert df_guides["name"].tolist() == ["doc.pdf"]

    # Fichiers homonymes dans des sous-dossiers différents :
    # la racine affiche le chemin relatif pour les distinguer.
    from ui.document_paths import display_name

    assert display_name("doc.pdf", "/") == "doc.pdf"
    assert display_name("faq/doc.pdf", "/") == "faq/doc.pdf"
    assert display_name("guides/doc.pdf", "/") == "guides/doc.pdf"
    assert display_name("faq/doc.pdf", "faq") == "doc.pdf"
    assert display_name("guides/doc.pdf", "guides") == "doc.pdf"
    assert (
        display_name("guides/accueil/bienvenue.md", "guides") == "accueil/bienvenue.md"
    )


@pytest.mark.parametrize("profile_id", [1, 2])
def test_documents_repeated_parent_child_selection_with_active_filter(
    document_upload_page, profile_data, monkeypatch, profile_id
):
    at, upload = document_upload_page
    parent = "Test Prof 1"
    child = f"{parent}/Test 2 Prof 1"
    documents = [
        {"name": parent, "size": 0, "is_dir": True},
        {"name": child, "size": 0, "is_dir": True},
        {"name": "Vide", "size": 0, "is_dir": True},
    ] + [
        {"name": name, "size": 12, "is_dir": False}
        for name in (
            "root-guide.md",
            f"{parent}/parent-guide.md",
            f"{parent}/parent-note.txt",
            f"{child}/child-guide.md",
            f"{child}/child-note.txt",
            "Test Prof 10/other-guide.md",
        )
    ]
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    listing = Mock(return_value={"documents": documents, "shared": profile_id == 2})
    monkeypatch.setattr(api_client, "list_documents", listing)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value(str(profile_id)).run()
    expected_by_folder = {
        "": ["root-guide.md"],
        "/": [
            "root-guide.md",
            f"{parent}/parent-guide.md",
            f"{parent}/parent-note.txt",
            f"{child}/child-guide.md",
            f"{child}/child-note.txt",
            "Test Prof 10/other-guide.md",
        ],
        parent: [
            "parent-guide.md",
            "parent-note.txt",
            "Test 2 Prof 1/child-guide.md",
            "Test 2 Prof 1/child-note.txt",
        ],
        child: ["child-guide.md", "child-note.txt"],
        "Vide": [],
    }
    for search in ("", "guide", "note", "absent", "GUIDE", ""):
        at.text_input(key=f"search_{profile_id}").set_value(search).run()
        for folder in (
            parent,
            child,
            "",
            parent,
            child,
            "/",
            "",
            "Vide",
            parent,
            child,
        ):
            at.selectbox(key=f"folder_select_{profile_id}").set_value(folder).run()
            assert not at.exception
            assert at.selectbox(key=f"folder_select_{profile_id}").value == folder
            assert at.text_input(key=f"search_{profile_id}").value == search
            expected = [
                name
                for name in expected_by_folder[folder]
                if search.lower() in name.lower()
            ]
            actual = at.dataframe[0].value["name"].tolist() if at.dataframe else []
            assert actual == expected
    listing.assert_called_with(str(profile_id))
    upload.assert_not_called()


@pytest.mark.parametrize("folder", ["/", ""])
def test_documents_root_upload_uses_main_folder_selection(
    document_upload_page, folder, monkeypatch
):
    at, upload = document_upload_page
    create_folder = Mock()
    monkeypatch.setattr(api_client, "create_folder", create_folder)
    at.selectbox(key="folder_select_1").set_value(folder).run()
    assert not any(button.key == "btn_del_folder_1" for button in at.button)
    assert (
        at.selectbox(key="folder_select_1").options.count("Documents sans dossier") == 1
    )
    _run_add_dialog(at)
    assert not any(item.label == "Dossier (optionnel)" for item in at.text_input)
    assert any(item.value == "Destination : (racine)" for item in at.caption)
    at.file_uploader(key="upload_add_1").set_value(
        [("one.md", b"One", "text/markdown"), ("two.txt", b"Two", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "one.md", b"One"),
        call("1", "two.txt", b"Two"),
    ]
    create_folder.assert_not_called()


def test_documents_folder_and_filter_follow_profile_and_corpus_navigation(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def documents(profile_id, **kwargs):
        owner = 2 if profile_id == "2" and kwargs.get("scope") == "own" else 1
        return {
            "documents": [
                {"name": f"parent/owner-{owner}-guide.md", "size": 8},
                {"name": f"parent/child/owner-{owner}-guide.md", "size": 8},
            ],
            "shared": profile_id == "2" and owner == 1,
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    for _ in range(3):
        for profile_id in ("1", "2", "1", "2"):
            at.selectbox(key="rag_profil_v2").set_value(profile_id).run()
            modes = (False, True, False) if profile_id == "2" else (False,)
            for managing_own in modes:
                if (
                    at.session_state.get(f"rag_manage_own_{profile_id}", False)
                    != managing_own
                ):
                    at.button(key=f"rag_manage_own_button_{profile_id}").click().run()
                at.text_input(key=f"search_{profile_id}").set_value("guide").run()
                owner = 2 if managing_own else 1
                for folder, expected in (
                    (
                        "parent",
                        [f"owner-{owner}-guide.md", f"child/owner-{owner}-guide.md"],
                    ),
                    ("parent/child", [f"owner-{owner}-guide.md"]),
                    (
                        "parent",
                        [f"owner-{owner}-guide.md", f"child/owner-{owner}-guide.md"],
                    ),
                ):
                    at.selectbox(key=f"folder_select_{profile_id}").set_value(
                        folder
                    ).run()
                    assert not at.exception
                    assert at.dataframe[0].value["name"].tolist() == expected
    upload.assert_not_called()
    changed.assert_not_called()


def test_documents_empty_state(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert at.info
    assert any("Aucun document" in i.value for i in at.info)


@pytest.fixture
def document_upload_page(app, monkeypatch):
    monkeypatch.setenv("RAG_DOCS_DIR_2", "./documents2")
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    monkeypatch.setattr(
        api_client, "list_documents", lambda profil: {"documents": [], "shared": False}
    )
    monkeypatch.setattr(
        api_client, "get_reindex_status", lambda profil, **kwargs: {"status": "IDLE"}
    )
    upload = Mock(spec=api_client.add_document, return_value={"name": "guide.txt"})
    monkeypatch.setattr(api_client, "add_document", upload)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    return at, upload


def _run_add_dialog(at, profil="1"):
    # AppTest reruns the whole page; use the real opening button to render the dialog.
    at.button(key=f"btn_open_add_{profil}").click().run()


def _select_upload_folder(at, monkeypatch, folder, profil="1"):
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda *args, **kwargs: {
            "documents": [{"name": folder, "size": 0, "is_dir": True}],
            "shared": False,
        },
    )
    at.run()
    at.selectbox(key=f"folder_select_{profil}").set_value(folder).run()


def _assert_document_notice_position(at, profil):
    elements = list(at.main)
    add_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"btn_open_add_{profil}"
    )
    notice_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"rag_upload_notice_{profil}"
    )
    reindex_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"rag_reindex_controls_{profil}"
    )
    assert add_position < notice_position < reindex_position
    assert len(at.container(key=f"rag_upload_notice_{profil}").success) == 1


def test_documents_add_dialog_opens(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    assert not at.exception
    uploader = at.file_uploader(key="upload_add_1")
    assert uploader.value == []
    assert set(uploader.allowed_type) == {
        ".txt",
        ".md",
        ".rst",
        ".pdf",
        ".docx",
        ".xlsx",
        ".xls",
    }
    assert uploader.accept_multiple_files
    assert uploader.proto.max_upload_size_mb == 10
    assert any(
        "Taille max : 10 Mo par fichier." in caption.value for caption in at.caption
    )
    assert not any(button.key == "btn_add_1" for button in at.button)
    assert not at.success
    assert not at.error
    upload.assert_not_called()


@pytest.mark.parametrize("profil", ["1", "2"])
def test_documents_add_success(document_upload_page, profil):
    at, upload = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    _run_add_dialog(at, profil)
    content = "Inscription été\r\nPièces à fournir.\n".encode()
    at.file_uploader(key=f"upload_add_{profil}").set_value(
        ("guide.txt", content, "text/plain")
    )
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_not_called()
    assert not at.success
    at.button(key=f"btn_add_{profil}").click()
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_called_once_with(profil, "guide.txt", content)
    assert not at.error
    assert [message.value for message in at.success] == [
        "Document 'guide.txt' ajouté. "
        "Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]
    _assert_document_notice_position(at, profil)
    at.run()
    assert not at.exception
    assert not at.success
    upload.assert_called_once_with(profil, "guide.txt", content)


@pytest.mark.parametrize("profil", ["1", "2"])
@pytest.mark.parametrize("operation", ["move", "delete"])
def test_documents_move_and_delete_notices_use_upload_location(
    document_upload_page, monkeypatch, profil, operation
):
    path = Path(__file__).parent.parent / "ui/pages/documents.py"
    corpus_info = {}
    # AppTest cannot click ButtonColumn cells; open the real dialogs from a test button.
    at = AppTest.from_string(
        f"""
import runpy
import streamlit as st
from ui.components.document_actions import _delete_dialog, _move_dialog
st.session_state['backend_rag_mode'] = True
runpy.run_path({str(path)!r})
if st.button('Open document dialog', key='open_test_dialog'):
    if {operation!r} == 'move':
        _move_dialog({profil!r}, 'used', 'faq/guide.txt', ['faq', 'target'], {corpus_info!r})
    else:
        _delete_dialog({profil!r}, 'used', 'faq/guide.txt', {corpus_info!r})
""",
        default_timeout=10,
    )
    mutation = Mock()
    reindex = Mock()
    monkeypatch.setattr(api_client, f"{operation}_document", mutation)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    at.button(key="open_test_dialog").click().run()
    if operation == "move":
        at.selectbox(key=f"move_dest_{profil}").set_value("target")
        at.button(key="open_test_dialog").click().run()
        expected = "Document 'faq/guide.txt' déplacé vers 'target/guide.txt'."
        arguments = (profil, "faq/guide.txt", "target/guide.txt")
    else:
        expected = "Document 'faq/guide.txt' supprimé."
        arguments = (profil, "faq/guide.txt")
    at.button(key=f"btn_{operation}_{profil}").click()
    at.button(key="open_test_dialog").click().run()
    assert not at.exception and not at.error
    mutation.assert_called_once_with(*arguments)
    assert [message.value for message in at.success] == [
        expected
        + " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]
    _assert_document_notice_position(at, profil)
    assert not at.session_state.get("rag_notices")
    at.text_input(key=f"search_{profil}").set_value("guide").run()
    assert not at.exception and not at.success
    mutation.assert_called_once_with(*arguments)
    reindex.assert_not_called()


@pytest.mark.parametrize(
    "profil,managing_own",
    [("1", False), ("2", False), ("2", True)],
    ids=["own-1", "own-2", "own-while-sharing"],
)
@pytest.mark.parametrize("parent", ["/", "existing"])
def test_documents_folder_creation_notice_is_below_folder_frame(
    document_upload_page, profile_data, monkeypatch, profil, managing_own, parent
):
    at, _ = document_upload_page
    if managing_own:
        profile_data["profiles"][1]["rag_context_profile_id"] = 1
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda identity, **kwargs: {
            "documents": [{"name": "existing", "size": 0, "is_dir": True}],
            "shared": managing_own and kwargs.get("scope") != "own",
        },
    )
    creation = Mock(return_value={"path": "new"})
    reindex = Mock()
    monkeypatch.setattr(api_client, "create_folder", creation)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    if managing_own:
        at.button(key=f"rag_manage_own_button_{profil}").click().run()
    at.selectbox(key=f"folder_select_{profil}").set_value(parent).run()
    at.button(key=f"btn_new_folder_{profil}").click().run()
    at.text_input(key=f"folder_name_{profil}").set_value("new")
    at.button(key=f"btn_new_folder_{profil}").click().run()
    at.button(key=f"btn_create_folder_{profil}").click()
    at.button(key=f"btn_new_folder_{profil}").click().run()
    assert not at.exception and not at.error
    path = "new" if parent == "/" else "existing/new"
    creation.assert_called_once_with(
        profil, path, **({"scope": "own"} if managing_own else {})
    )
    assert [item.value for item in at.success] == [f"Dossier '{path}' créé."]
    column = at.get("column")[0]
    frame, confirmation = column.children.values()
    assert frame.proto.flex_container.border
    assert frame.selectbox[0].key == f"folder_select_{profil}"
    assert not frame.success
    assert confirmation is at.success[0]
    assert not at.session_state.get("rag_notices")
    assert not any("réindexation" in item.value.lower() for item in at.success)
    assert not any(
        getattr(child, "key", None) == f"rag_upload_notice_{profil}"
        for child in at.main
    )
    at.text_input(key=f"search_{profil}").set_value("next interaction").run()
    assert not at.exception and not at.success
    creation.assert_called_once()
    reindex.assert_not_called()
    assert profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"] == (
        1 if managing_own else int(profil)
    )


def test_documents_failed_folder_creation_has_no_success_notice(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    creation = Mock(side_effect=api_client.ApiError(409, "Corpus verrouillé."))
    monkeypatch.setattr(api_client, "create_folder", creation)
    at.button(key="btn_new_folder_1").click().run()
    at.text_input(key="folder_name_1").set_value("new")
    at.button(key="btn_new_folder_1").click().run()
    at.button(key="btn_create_folder_1").click()
    at.button(key="btn_new_folder_1").click().run()
    assert not at.exception and not at.success
    assert any(error.value == "Corpus verrouillé." for error in at.error)
    assert not at.session_state.get("rag_notices")
    creation.assert_called_once_with("1", "new")


@pytest.mark.parametrize(
    "profil,managing_own",
    [("1", False), ("2", False), ("2", True)],
    ids=["own-1", "own-2", "own-while-sharing"],
)
@pytest.mark.parametrize("contains_documents", [False, True], ids=["empty", "nested"])
def test_documents_folder_deletion_notices_use_document_location(
    document_upload_page,
    profile_data,
    monkeypatch,
    profil,
    managing_own,
    contains_documents,
):
    at, _ = document_upload_page
    entries = [
        {"name": "faq", "size": 0, "is_dir": True},
        {"name": "faq/sub", "size": 0, "is_dir": True},
        {"name": "faq_archive/keep.md", "size": 10, "is_dir": False},
    ]
    if contains_documents:
        entries.extend(
            {"name": name, "size": 10, "is_dir": False}
            for name in ("faq/sub/one.md", "faq/sub/two.txt")
        )
    if managing_own:
        profile_data["profiles"][1]["rag_context_profile_id"] = 1
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda identity, **kwargs: {
            "documents": deepcopy(entries),
            "shared": managing_own and kwargs.get("scope") != "own",
        },
    )

    def remove(identity, folder, **kwargs):
        entries[:] = [
            item
            for item in entries
            if item["name"] != folder and not item["name"].startswith(folder + "/")
        ]
        return {"deleted": folder}

    deletion = Mock(side_effect=remove)
    reindex = Mock()
    monkeypatch.setattr(api_client, "delete_folder", deletion)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    if managing_own:
        at.button(key=f"rag_manage_own_button_{profil}").click().run()
    at.selectbox(key=f"folder_select_{profil}").set_value("faq").run()
    at.text_input(key=f"search_{profil}").set_value("not-a-document").run()
    at.button(key=f"btn_del_folder_{profil}").click().run()
    at.button(key=f"btn_delete_folder_{profil}").click()
    at.button(key=f"btn_del_folder_{profil}").click().run()
    assert not at.exception and not at.error
    deletion.assert_called_once_with(
        profil, "faq", **({"scope": "own"} if managing_own else {})
    )
    expected = "Dossier 'faq' supprimé."
    if contains_documents:
        expected += " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    assert [message.value for message in at.success] == [expected]
    _assert_document_notice_position(at, profil)
    assert not at.session_state.get("rag_notices")
    assert "faq" not in at.selectbox(key=f"folder_select_{profil}").options
    at.text_input(key=f"search_{profil}").set_value("").run()
    assert not at.exception and not at.success
    assert not at.session_state.get("rag_upload_notices")
    reindex.assert_not_called()
    assert profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"] == (
        1 if managing_own else int(profil)
    )


def test_documents_failed_folder_deletion_does_not_queue_success(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    _select_upload_folder(at, monkeypatch, "faq")
    deletion = Mock(side_effect=api_client.ApiError(409, "Corpus verrouillé."))
    reindex = Mock()
    monkeypatch.setattr(api_client, "delete_folder", deletion)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.button(key="btn_del_folder_1").click().run()
    at.button(key="btn_delete_folder_1").click()
    at.button(key="btn_del_folder_1").click().run()
    assert not at.exception and not at.success
    assert any(error.value == "Corpus verrouillé." for error in at.error)
    assert not at.session_state.get("rag_upload_notices")
    assert not at.session_state.get("rag_notices")
    deletion.assert_called_once_with("1", "faq")
    reindex.assert_not_called()


@pytest.mark.parametrize("profil", ["1", "2"])
def test_documents_add_with_folder(document_upload_page, monkeypatch, profil):
    at, upload = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    _select_upload_folder(at, monkeypatch, "faq", profil)
    _run_add_dialog(at, profil)
    content = "Content".encode()
    at.file_uploader(key=f"upload_add_{profil}").set_value(
        ("guide.txt", content, "text/plain")
    )
    assert not any(item.label == "Dossier (optionnel)" for item in at.text_input)
    assert any(item.value == "Destination : faq" for item in at.caption)
    _run_add_dialog(at, profil)
    at.button(key=f"btn_add_{profil}").click()
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_called_once_with(profil, "faq/guide.txt", content)
    assert not at.error


@pytest.mark.parametrize(
    "error,message",
    [
        (
            api_client.ApiError(401, "Unauthorized"),
            "Session expirée. Veuillez vous reconnecter.",
        ),
        (api_client.ApiError(409, "Document déjà présent."), "Document déjà présent."),
        (api_client.ApiError(413, "Too large"), "Fichier trop volumineux (max 10 Mo)."),
        (api_client.ApiError(500, "Internal error"), "Erreur : Internal error"),
        (httpx.ConnectError("offline"), "Backend inaccessible."),
    ],
    ids=["unauthorized", "conflict", "too-large", "server-error", "network"],
)
def test_documents_add_error_and_retry(document_upload_page, error, message):
    at, upload = document_upload_page
    upload.side_effect = error
    _run_add_dialog(at)
    content = b"Temporary document"
    at.file_uploader(key="upload_add_1").set_value(("guide.txt", content, "text/plain"))
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "guide.txt", content)
    assert [item.value for item in at.error] == [f"guide.txt : {message}"]
    assert not at.success
    assert not at.session_state.get("rag_notices")
    assert at.file_uploader(key="upload_add_1").value[0].getvalue() == content

    upload.side_effect = None
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "guide.txt", content),
        call("1", "guide.txt", content),
    ]
    assert not at.error
    assert [item.value for item in at.success] == [
        "Document 'guide.txt' ajouté. "
        "Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]


@pytest.mark.parametrize(
    "filename,folders,expected_options,expected_index",
    [
        ("faq/doc.txt", ["faq"], ["faq", ""], 0),
        ("faq/guides/doc.txt", ["faq", "faq/guides"], ["faq", "faq/guides", ""], 1),
        ("doc.txt", ["faq"], ["faq", ""], 1),
        ("faq/doc.txt", ["faq", "other"], ["other", "faq", ""], 1),
    ],
    ids=["subfolder", "nested", "root", "siblings"],
)
def test_documents_move_dialog_options(
    filename, folders, expected_options, expected_index
):
    from ui.document_paths import compute_move_options

    options, default_index = compute_move_options(filename, folders)
    assert options == expected_options
    assert default_index == expected_index


def test_documents_add_rejects_invalid_extension(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        ("guide.exe", b"Not an allowed document", "application/octet-stream")
    )
    _run_add_dialog(at)
    # AppTest bypasses the browser filter; Streamlit rejects the extension on deserialize.
    assert len(at.exception) == 1
    assert "Invalid file extension" in at.exception[0].message
    assert not at.success
    upload.assert_not_called()


def test_documents_add_forbidden_for_shared_profile(document_upload_page, monkeypatch):
    at, upload = document_upload_page
    monkeypatch.setattr(
        api_client, "list_documents", lambda profil: {"documents": [], "shared": True}
    )
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert any(item.value == "Lecture seule" for item in at.caption)
    assert not any(button.key == "btn_open_add_2" for button in at.button)
    assert not at.file_uploader
    upload.assert_not_called()


@pytest.mark.parametrize(
    "current_path,new_filename,expected",
    [
        ("faq/aide.txt", "nouveau.txt", "faq/nouveau.txt"),
        ("doc.txt", "nouveau.txt", "nouveau.txt"),
        ("guides/accueil/bienvenue.md", "accueil.md", "guides/accueil/accueil.md"),
        ("faq/aide.txt", "aide.txt", "faq/aide.txt"),
    ],
    ids=["subfolder", "root", "nested", "same-name"],
)
def test_compute_replace_path(current_path, new_filename, expected):
    from ui.document_paths import compute_replace_path

    assert compute_replace_path(current_path, new_filename) == expected


def test_documents_shared_profile2(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": True,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert any(item.value == "Lecture seule" for item in at.caption)
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert at.dataframe[0].value["size"].tolist() == ["1000 o"]


def test_reindex_status_running(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "RUNNING",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": None,
            "error": None,
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception


def test_reindex_status_success(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "SUCCESS",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": "2026-10-29T10:01:00",
            "error": None,
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "dirty": False,
            "status": api_client.get_reindex_status(profil),
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert not at.success
    assert "Réindexation terminée avec succès" in at.get("toast")[0].proto.body
    assert at.session_state["rag_reindex"]["1"]["polling"] is False
    assert at.session_state["rag_reindex"]["1"]["last_status"] is not None

    expected = (
        ":material/check_circle: Dernière indexation réussie : 29/10/2026 à 11:01"
    )
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected

    # The notification is transient; the successful result remains visible.
    at.run()
    assert not at.success and not at.get("toast")
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected


def test_reindex_status_failed(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "FAILED",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": "2026-10-29T10:01:00",
            "error": "Test error",
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": api_client.get_reindex_status(profil),
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert at.error
    assert "Réindexation échouée" in at.error[0].value
    assert at.session_state["rag_reindex"]["1"]["polling"] is False
    assert at.session_state["rag_reindex"]["1"]["last_status"] is not None

    # Le message persiste au rerun suivant (reindex_polling est False)
    at.run()
    assert at.error
    assert "Réindexation échouée" in at.error[0].value


@pytest.fixture
def configuration_page(app, monkeypatch, profile_data):
    fetch = Mock(side_effect=lambda: _slot_snapshot(profile_data))

    def update(identity, changes):
        profile = next(p for p in profile_data["profiles"] if p["id"] == identity)
        profile.update(changes)
        return deepcopy(profile)

    def create(label, source_profile_id=None):
        identity = max(p["id"] for p in profile_data["profiles"]) + 1
        source = next(
            (p for p in profile_data["profiles"] if p["id"] == source_profile_id), None
        )
        profile = {
            "id": identity,
            "label": label,
            "model": "",
            "system_prompt": "",
            "rag_context_profile_id": None,
            "is_active": False,
        }
        if source:
            profile.update(
                {
                    field: source[field]
                    for field in ("model", "system_prompt", "rag_context_profile_id")
                }
            )
        profile_data["profiles"].append(profile)
        return deepcopy(profile)

    def assign(position, body):
        _slot_snapshot(profile_data)
        slot = profile_data["slots"][position - 1]
        assert slot["profile_id"] == body["expected_profile_id"]
        if "create" in body:
            created = create_call(**body["create"])
            target = next(
                p for p in profile_data["profiles"] if p["id"] == created["id"]
            )
            target.update(body.get("changes", {}))
            if body.get("own_rag_context"):
                target["rag_context_profile_id"] = target["id"]
            identity = target["id"]
        else:
            identity = body["profile_id"]
        for profile in profile_data["profiles"]:
            if profile["id"] == slot["profile_id"]:
                profile["is_active"] = False
            if profile["id"] == identity:
                profile["is_active"] = True
        slot["profile_id"] = identity
        return _slot_snapshot(profile_data)

    save, create_call, activate_call = (
        Mock(side_effect=update),
        Mock(side_effect=create),
        Mock(side_effect=assign),
    )
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    monkeypatch.setattr(api_client, "list_profiles", fetch)
    monkeypatch.setattr(api_client, "list_profile_slots", fetch)
    monkeypatch.setattr(api_client, "update_profile", save)
    monkeypatch.setattr(api_client, "create_profile", create_call)
    monkeypatch.setattr(api_client, "assign_profile_slot", activate_call)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    return at, profile_data, fetch, save, create_call, activate_call


def test_configuration_prefills_active_profiles_and_policy(configuration_page):
    at, data, _, save, _, assign = configuration_page
    assert len(at.expander) == data["max_profiles"]
    assert [section.label for section in at.expander] == [
        profile["label"] for profile in data["profiles"]
    ]
    assert all(not section.proto.expanded for section in at.expander)
    assert not any(selector.key == "config_profile" for selector in at.selectbox)
    assert not at.warning
    assert [item.value for item in at.header] == ["Configuration des profils"]
    for position, profile in enumerate(data["profiles"], 1):
        assert at.expander[position - 1].subheader[0].value == f"Profil {position}"
        assert (
            at.text_input(key=f"config_{profile['id']}_label").value == profile["label"]
        )
        assert (
            at.text_input(key=f"config_{profile['id']}_model").value == profile["model"]
        )
        assert (
            at.text_area(key=f"config_{profile['id']}_system_prompt").value
            == profile["system_prompt"]
        )
    assert not any(
        radio.key is not None and radio.key.startswith("config_slot_")
        for radio in at.radio
    )
    assert not any(
        "(#" in item.value or "Profils actifs :" in item.value for item in at.caption
    )
    save.assert_not_called()
    assign.assert_not_called()


def test_configuration_gateway_choices_only_change_the_selected_profile_draft(
    configuration_page, monkeypatch
):
    at, data, _, save, _, _ = configuration_page
    fetch = Mock(return_value=["gateway-a", "gateway-b"])
    monkeypatch.setattr(api_client, "list_chat_models", fetch)
    del at.session_state["config_model_catalog"]
    at.run()
    original = deepcopy(data["profiles"])
    assert at.radio(key="config_1_model_mode").options == [
        "Saisir un modèle manuellement",
        "Choisir parmi les modèles disponibles",
    ]
    assert at.radio(key="config_1_model_mode").value == "manual"
    assert not any(item.key == "config_1_model_choice" for item in at.selectbox)

    at.text_area(key="config_2_system_prompt").set_value("Other prompt draft").run()

    at.radio(key="config_1_model_mode").set_value("available").run()
    assert not any(item.key == "config_1_model" for item in at.text_input)
    at.selectbox(key="config_1_model_choice").set_value("gateway-a").run()
    assert not at.exception
    assert at.selectbox(key="config_1_model_choice").value == "gateway-a"

    assert at.text_input(key="config_2_model").value == original[1]["model"]
    assert at.text_area(key="config_2_system_prompt").value == "Other prompt draft"

    assert not at.button(key="config_save_1").disabled
    assert data["profiles"] == original
    save.assert_not_called()

    at.radio(key="config_2_model_mode").set_value("available").run()
    at.selectbox(key="config_2_model_choice").set_value("gateway-b").run()

    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "gateway-a"
    at.text_input(key="config_1_model").set_value("manually-entered-model").run()
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "manually-entered-model"})

    assert at.selectbox(key="config_2_model_choice").value == "gateway-b"
    assert at.text_area(key="config_2_system_prompt").value == "Other prompt draft"
    at.button(key="config_reload_2").click().run()
    assert at.selectbox(key="config_2_model_choice").value is None
    at.radio(key="config_2_model_mode").set_value("manual").run()
    assert at.text_input(key="config_2_model").value == original[1]["model"]
    assert at.button(key="config_save_2").disabled

    assert at.text_input(key="config_1_model").value == "manually-entered-model"
    fetch.assert_called_once()


@pytest.mark.parametrize(
    "failure", [api_client.ApiError(502, "private"), httpx.ConnectError("private")]
)
def test_configuration_gateway_failure_keeps_manual_entry_and_drafts(
    configuration_page, monkeypatch, failure
):
    at, _, _, save, _, _ = configuration_page
    fetch = Mock(side_effect=failure)
    monkeypatch.setattr(api_client, "list_chat_models", fetch)
    del at.session_state["config_model_catalog"]
    at.run()
    assert not at.exception
    assert not any(item.key == "config_1_model_choice" for item in at.selectbox)
    assert any("saisie libre reste disponible" in item.value for item in at.caption)
    at.text_input(key="config_1_model").set_value("unlisted-model").run()
    at.radio(key="config_1_model_mode").set_value("available").run()
    assert at.selectbox(key="config_1_model_choice").disabled
    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "unlisted-model"
    assert not at.button(key="config_save_1").disabled
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "unlisted-model"})
    assert "private" not in str(at)
    fetch.assert_called_once()


def test_configuration_new_dynamic_profile_can_use_gateway_choices(
    configuration_page, monkeypatch
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(api_client, "list_chat_models", lambda: ["gateway-model"])
    del at.session_state["config_model_catalog"]
    at.run()

    identity = "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("New campus")
    at.radio(key=f"config_{identity}_model_mode").set_value("available").run()
    at.selectbox(key=f"config_{identity}_model_choice").set_value("gateway-model").run()
    assert not at.exception
    assert at.selectbox(key=f"config_{identity}_model_choice").value == "gateway-model"
    at.button(key="config_slot_3_None_apply").click().run()
    assert assign.call_args.args[1]["changes"]["model"] == "gateway-model"
    assert at.text_input(key="config_3_model").value == "gateway-model"
    assert at.radio(key="config_3_model_mode").value == "manual"
    at.radio(key="config_3_model_mode").set_value("available").run()
    assert at.selectbox(key="config_3_model_choice").options == ["gateway-model"]


def test_configuration_model_mode_preserves_unlisted_draft_and_navigation(
    configuration_page, monkeypatch
):
    at, data, _, save, _, _ = configuration_page
    monkeypatch.setattr(api_client, "list_chat_models", lambda: ["gateway-model"])
    del at.session_state["config_model_catalog"]
    at.run()
    original = deepcopy(data["profiles"])
    at.text_input(key="config_1_model").set_value("  private-unlisted-model  ").run()
    for _ in range(3):
        at.radio(key="config_1_model_mode").set_value("available").run()
        assert not at.exception
        assert at.selectbox(key="config_1_model_choice").value is None
        assert not any(item.key == "config_1_model" for item in at.text_input)

        assert at.radio(key="config_2_model_mode").value == "manual"
        assert at.text_input(key="config_2_model").value == original[1]["model"]

        at.radio(key="config_1_model_mode").set_value("manual").run()
        assert at.text_input(key="config_1_model").value == "  private-unlisted-model  "
        assert not any(item.key == "config_1_model_choice" for item in at.selectbox)
    assert data["profiles"] == original
    save.assert_not_called()
    at.radio(key="config_1_model_mode").set_value("available").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert at.radio(key="config_1_model_mode").value == "available"
    assert (
        at.session_state["config_draft"]["1"]["model"] == "  private-unlisted-model  "
    )
    at.selectbox(key="config_1_model_choice").set_value("gateway-model").run()
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "gateway-model"})
    assert at.button(key="config_save_1").disabled
    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "gateway-model"


@pytest.mark.parametrize("rag_mode", [False, True])
@pytest.mark.parametrize("has_inactive", [False, True])
def test_configuration_free_slot_offers_only_available_actions(
    configuration_page, monkeypatch, rag_mode, has_inactive
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 4
    if has_inactive:
        data["profiles"].append(
            {**data["profiles"][0], "id": 17, "label": "Archive", "is_active": False}
        )
    original = deepcopy(data["profiles"])
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    assert not at.exception
    assert [section.label for section in at.expander] == [
        *(profile["label"] for profile in data["profiles"] if profile["is_active"]),
        "Profil 3 — Disponible",
        "Profil 4 — Disponible",
    ]
    assert len(at.expander) == 4
    expected = (["Activer un profil enregistré"] if has_inactive else []) + [
        "Créer un profil"
    ]
    if rag_mode:
        expected.append("Créer à partir d'un profil existant")
    for position in (3, 4):
        section = at.expander[position - 1]
        assert [title.value for title in section.subheader] == [
            f"Profil {position} — Disponible"
        ]
        assert not any(
            (button.key or "").startswith("config_save_") for button in section.button
        )
        assert at.radio(key=f"config_slot_{position}_None_mode").options == expected
        if has_inactive:
            assert at.selectbox(key=f"config_slot_{position}_None_source").options == [
                "Archive"
            ]
    if not has_inactive:
        assert not any(
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    if not rag_mode:
        assert not at.text_area
    assert not any("Aucun profil inactif disponible" in item.value for item in at.info)
    assert data["profiles"] == original
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_hidden_copy_action_cannot_submit_a_stale_selection(
    configuration_page, monkeypatch
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    prompt = "  Brouillon copié\r\n日本語  "
    at.text_area(key="config_new_3_None_copy_2_system_prompt").set_value(prompt).run()
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, True))
    at.run()
    assert not at.exception
    assert at.radio(key="config_slot_3_None_mode").options == ["Créer un profil"]
    assert at.radio(key="config_slot_3_None_mode").value == "empty"
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert not at.text_area
    assert (
        at.session_state["config_draft"]["new_3_None_copy_2"]["system_prompt"] == prompt
    )
    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Campus proxy"
    ).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Campus proxy")
    assign.assert_called_once_with(
        3,
        {
            "expected_profile_id": None,
            "create": {"label": "Campus proxy"},
            "changes": {"model": ""},
        },
    )
    assert data["profiles"][-1]["system_prompt"] == ""
    assert data["profiles"][-1]["rag_context_profile_id"] is None


def test_configuration_creation_choices_preserve_hidden_source_and_drafts(
    configuration_page,
):
    at, data, _, save, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()
    at.text_input(key="config_1_model").set_value("unsaved-model").run()

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Nouveau campus"
    ).run()
    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    at.text_input(key="config_new_3_None_copy_2_label").set_value(
        "Copie brouillon"
    ).run()
    at.radio(key="config_slot_3_None_mode").set_value("empty").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert (
        at.text_input(key="config_new_3_None_empty_empty_label").value
        == "Nouveau campus"
    )

    assert at.text_input(key="config_1_model").value == "unsaved-model"

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    assert at.selectbox(key="config_slot_3_None_source").value == 2
    assert (
        at.text_input(key="config_new_3_None_copy_2_label").value == "Copie brouillon"
    )
    at.radio(key="config_slot_3_None_mode").set_value("empty").run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Nouveau campus")
    assert data["profiles"][-1]["is_active"]
    assert data["profiles"][-1]["model"] == ""
    assert assign.call_args.args[0] == 3
    save.assert_not_called()


def test_configuration_copy_requires_source_before_api_call(configuration_page):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    assert at.selectbox(key="config_slot_3_None_source").value is None
    assert not any(button.key == "config_slot_3_None_apply" for button in at.button)
    assert not any(
        field.label == "Nom du profil" and field.key.startswith("config_new_")
        for field in at.text_input
    )
    create.assert_not_called()
    assign.assert_not_called()


@pytest.mark.parametrize("position", [4, 5])
@pytest.mark.parametrize("custom_name", [None, "Assistant international"])
def test_configuration_copy_names_the_destination_and_preserves_source_settings(
    configuration_page, position, custom_name
):
    at, data, _, _, create, assign = configuration_page
    source = {
        **data["profiles"][0],
        "id": 17,
        "label": "Assistant médecine",
        "model": "medical-model",
        "system_prompt": "  Médecine\r\n日本語  ",
    }
    data["profiles"].append(source)
    data["max_profiles"] = 5
    original_source = deepcopy(source)
    at.run()

    at.radio(key=f"config_slot_{position}_None_mode").set_value("copy").run()
    at.selectbox(key=f"config_slot_{position}_None_source").set_value(17).run()
    identity = f"new_{position}_None_copy_17"
    assert at.text_input(key=f"config_{identity}_label").value == f"Profil {position}"
    assert at.text_input(key=f"config_{identity}_model").value == source["model"]
    assert (
        at.text_area(key=f"config_{identity}_system_prompt").value
        == source["system_prompt"]
    )
    if custom_name is not None:
        at.text_input(key=f"config_{identity}_label").set_value(custom_name).run()
    expected_name = custom_name or f"Profil {position}"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.text_input(key=f"config_{identity}_label").value == expected_name
    at.button(key=f"config_slot_{position}_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label=expected_name, source_profile_id=17)
    assign.assert_called_once_with(
        position,
        {
            "expected_profile_id": None,
            "create": {"label": expected_name, "source_profile_id": 17},
            "changes": {
                "model": source["model"],
                "system_prompt": source["system_prompt"],
            },
        },
    )
    created = data["profiles"][-1]
    assert created["id"] != source["id"]
    assert created["label"] == expected_name
    assert created["model"] == source["model"]
    assert created["system_prompt"] == source["system_prompt"]
    assert created["rag_context_profile_id"] == source["rag_context_profile_id"]
    assert source == original_source
    assert at.expander[position - 1].subheader[0].value == f"Profil {position}"
    assert at.text_input(key=f"config_{created['id']}_label").value == expected_name
    assert at.button(key=f"config_save_{created['id']}").disabled


def test_configuration_activation_with_free_capacity_hides_replacement(
    configuration_page,
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {
            **data["profiles"][0],
            "id": 17,
            "label": "Campus disponible",
            "is_active": False,
        }
    )
    at.run()

    assert at.expander[2].label == "Profil 3 — Disponible"
    assert at.selectbox(key="config_slot_3_None_source").options == [
        "Campus disponible"
    ]
    at.selectbox(key="config_slot_3_None_source").set_value(17).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assign.assert_called_once_with(3, {"expected_profile_id": None, "profile_id": 17})
    assert at.expander[2].label == "Campus disponible"
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_17_label").value == "Campus disponible"


def test_configuration_mandatory_profile_name_remains_editable(configuration_page):
    at, data, _, save, _, assign = configuration_page
    at.text_input(key="config_1_label").set_value("Campus principal").run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    save.assert_called_once_with(1, {"label": "Campus principal"})
    assert at.subheader[0].value == "Profil 1"
    assert at.text_input(key="config_1_label").value == "Campus principal"
    assert data["profiles"][0]["is_active"]
    assert not at.checkbox
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assign.assert_not_called()


def test_configuration_uses_persisted_slot_order_instead_of_ids(configuration_page):
    at, data, _, _, _, _ = configuration_page
    primary = deepcopy(data["profiles"][0])
    for profile in data["profiles"]:
        profile["is_active"] = False
    data["profiles"].extend(
        [
            {**primary, "id": 4, "label": "Campus quatre"},
            {**primary, "id": 17, "label": "Campus distant"},
            {**primary, "id": 93, "label": "Assistant international"},
        ]
    )
    data["max_profiles"] = 5
    data["required_profile_ids"] = [4]
    data["slots"] = [
        {"position": 1, "profile_id": 17},
        {"position": 2, "profile_id": 4},
        {"position": 3, "profile_id": None},
        {"position": 4, "profile_id": None},
        {"position": 5, "profile_id": 93},
    ]
    at.run()
    assert not at.exception
    assert len(at.expander) == 5
    assert [section.label for section in at.expander] == [
        "Campus distant",
        "Campus quatre",
        "Profil 3 — Disponible",
        "Profil 4 — Disponible",
        "Assistant international",
    ]
    assert at.text_input(key="config_17_label").value == "Campus distant"

    assert at.text_input(key="config_4_label").value == "Campus quatre"

    assert at.text_input(key="config_93_label").value == "Assistant international"
    assert not any(
        "#" in option for select in at.selectbox for option in select.options
    )


def test_configuration_new_profile_does_not_change_corpus_rules(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    identity = "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("Nouveau campus").run()
    at.text_input(key=f"config_{identity}_model").set_value("campus-model").run()
    at.text_area(key=f"config_{identity}_system_prompt").set_value(
        "  Prompt\r\n日本語 "
    ).run()
    assert not any(
        not (selector.key or "").startswith("rag_reranker_")
        for selector in at.selectbox
    )
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assign.assert_called_once_with(
        3,
        {
            "expected_profile_id": None,
            "create": {"label": "Nouveau campus"},
            "changes": {
                "model": "campus-model",
                "system_prompt": "  Prompt\r\n日本語 ",
            },
        },
    )
    assert data["profiles"][-1]["rag_context_profile_id"] is None


def test_configuration_optional_profile_keeps_its_corpus_when_saved(
    configuration_page,
):
    at, data, _, save, _, assign = configuration_page
    data["required_profile_ids"] = [1]
    data["profiles"][1]["is_active"] = False
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus partagé"}
    )
    at.run()

    assert at.expander[1].subheader[0].value == "Profil 2"
    assert at.text_input(key="config_17_label").value == "Campus partagé"
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert [
        button.label for button in at.container(key="config_actions_17").button
    ] == [
        "Enregistrer",
        "Recharger les valeurs enregistrées",
    ]
    at.text_input(key="config_17_model").set_value("campus-model").run()
    at.text_area(key="config_17_system_prompt").set_value("  Texte\r\n日本語 ").run()
    at.button(key="config_save_17").click().run()
    assert not at.exception
    save.assert_called_once_with(
        17, {"model": "campus-model", "system_prompt": "  Texte\r\n日本語 "}
    )
    assert data["profiles"][-1]["rag_context_profile_id"] == 1
    assert data["profiles"][-1]["is_active"]
    assign.assert_not_called()


def test_configuration_partial_save_is_per_profile_and_preserves_other_drafts(
    configuration_page,
):
    at, data, _, save, _, _ = configuration_page
    prompt = "  Zoë — Καλημέρα\r\n\t日本語\n  "

    at.text_input(key="config_2_model").set_value("unsaved-secondary").run()

    at.text_input(key="config_1_label").set_value("Campus A")
    at.text_area(key="config_1_system_prompt").set_value(prompt)
    at.run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    save.assert_called_once_with(1, {"label": "Campus A", "system_prompt": prompt})
    assert data["profiles"][0]["system_prompt"] == prompt
    assert data["profiles"][1]["model"] == "secondary-model"
    assert at.button(key="config_save_1").disabled
    at.run()
    save.assert_called_once()

    assert at.text_input(key="config_2_model").value == "unsaved-secondary"
    at.button(key="config_save_2").click().run()
    assert save.call_args == call(2, {"model": "unsaved-secondary"})


def test_configuration_saves_search_limit_with_profile_fields(configuration_page):
    at, data, _, save, _, _ = configuration_page
    data["profiles"][0]["retrieval_k"] = 12
    at.run()
    field = at.text_input(key="config_1_retrieval_k")
    assert field.value == "12"
    assert not field.disabled

    field.set_value("").run()
    assert at.button(key="config_save_1").disabled
    field.set_value("14").run()
    assert not at.button(key="config_save_1").disabled
    at.button(key="config_1_retrieval_k_1").click().run()
    at.text_input(key="config_1_label").set_value("Nouveau nom").run()
    at.button(key="config_save_1").click().run()

    assert not at.exception
    save.assert_called_once_with(1, {"label": "Nouveau nom", "retrieval_k": 15})
    assert at.text_input(key="config_1_retrieval_k").value == "15"
    assert at.button(key="config_save_1").disabled


def test_configuration_uses_patch_response_for_the_saved_profile(configuration_page):
    at, data, _, save, _, _ = configuration_page

    def update(identity, changes):
        data["profiles"][0].update(
            {**changes, "system_prompt": "Updated by another administrator"}
        )
        return deepcopy(data["profiles"][0])

    save.side_effect = update
    at.text_input(key="config_1_model").set_value("new-model").run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert (
        at.text_area(key="config_1_system_prompt").value
        == "Updated by another administrator"
    )
    assert at.session_state["config_saved"]["1"]["model"] == "new-model"
    assert at.button(key="config_save_1").disabled
    at.run()
    save.assert_called_once_with(1, {"model": "new-model"})


def test_configuration_no_patch_without_changes(configuration_page):
    at, _, _, save, _, _ = configuration_page
    assert at.button(key="config_save_1").disabled
    at.run()
    assert not at.exception
    save.assert_not_called()
    assert at.button(key="config_save_1").disabled


@pytest.mark.parametrize("profile_id", [1, 2, 17])
@pytest.mark.parametrize("action", ["save", "reload"])
def test_configuration_confirmation_is_inline_and_scoped_to_clicked_profile(
    configuration_page, profile_id, action
):
    at, data, _, save, _, _ = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Dernier campus"}
    )
    at.run()

    at.text_input(key=f"config_{profile_id}_model").set_value("modified-model").run()
    at.button(key=f"config_{action}_{profile_id}").click().run()
    assert not at.exception
    message = (
        "Configuration enregistrée. Elle s'applique aux nouvelles requêtes de chat."
        if action == "save"
        else "Valeurs enregistrées rechargées."
    )
    assert [item.value for item in at.success] == [message]
    footer = at.container(key=f"config_actions_{profile_id}")
    assert [child.type for child in footer.children.values()] == [
        "button",
        "button",
        "success",
    ]
    assert footer.success[0].value == message
    layout = footer.proto.flex_container
    assert layout.direction == layout.HORIZONTAL
    assert not layout.wrap
    assert at.button(key=f"config_save_{profile_id}").disabled
    if action == "save":
        save.assert_called_once_with(profile_id, {"model": "modified-model"})
    else:
        save.assert_not_called()
    other_profile_id = 2 if profile_id == 1 else 1

    at.text_input(key=f"config_{other_profile_id}_model").set_value("new-draft").run()
    assert not at.exception and not at.success
    at.run()
    assert not at.success


@pytest.mark.parametrize("profile_id", [1, 2, 17])
@pytest.mark.parametrize(
    ("rag_mode", "field"),
    [
        (False, "label"),
        (False, "model"),
        (True, "label"),
        (True, "model"),
        (True, "system_prompt"),
    ],
)
def test_configuration_save_button_tracks_visible_changes_and_saved_values(
    configuration_page, monkeypatch, rag_mode, field, profile_id
):
    at, data, _, save, _, _ = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus dynamique"}
    )
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()

    profile = next(item for item in data["profiles"] if item["id"] == profile_id)
    original = profile[field]
    widget_key = f"config_{profile_id}_{field}"
    save_key = f"config_save_{profile_id}"
    actions = at.container(key=f"config_actions_{profile_id}")
    assert [child.type for child in actions.children.values()] == ["button", "button"]
    assert [button.key for button in actions.button] == [
        save_key,
        f"config_reload_{profile_id}",
    ]
    modified = (
        "  Nouveau contenu\n日本語  " if field == "system_prompt" else "Modified value"
    )
    widgets = at.text_area if field == "system_prompt" else at.text_input
    if field != "system_prompt":
        assert widgets(key=widget_key).proto.HasField("live_debounce_ms")
        assert widgets(key=widget_key).proto.live_debounce_ms == 0
    assert at.button(key=save_key).disabled
    assert at.button(key=save_key).proto.type == "primary"
    widgets(key=widget_key).set_value(modified).run()
    assert not at.button(key=save_key).disabled
    assert at.button(key=f"config_save_{2 if profile_id == 1 else 1}").disabled
    at.run()
    assert not at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(original).run()
    assert at.button(key=save_key).disabled
    save.assert_not_called()
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(modified).run()
    at.button(key=save_key).click().run()
    assert not at.exception
    save.assert_called_once_with(profile_id, {field: modified})
    assert profile[field] == modified
    assert at.session_state["config_saved"][str(profile_id)][field] == modified
    assert at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(original).run()
    assert not at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(modified).run()
    assert at.button(key=save_key).disabled


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_failed_save_keeps_button_active_until_retry_succeeds(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, save, _, _ = configuration_page
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    original = deepcopy(at.session_state["config_saved"]["1"])
    at.text_input(key="config_1_model").set_value("retry-model").run()
    successful_update = save.side_effect
    save.side_effect = api_client.ApiError(503, "private-diagnostic")
    at.button(key="config_save_1").click().run()
    assert not at.exception and at.error
    assert not at.button(key="config_save_1").disabled
    assert at.session_state["config_saved"]["1"] == original
    assert data["profiles"][0]["model"] == original["model"]
    save.side_effect = successful_update
    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert save.call_count == 2
    assert save.call_args == call(1, {"model": "retry-model"})
    assert data["profiles"][0]["model"] == "retry-model"
    assert at.session_state["config_saved"]["1"]["model"] == "retry-model"
    assert at.button(key="config_save_1").disabled


def test_configuration_preserves_drafts_across_navigation_and_reload_restores_saved(
    configuration_page,
):
    at, data, _, save, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("draft-model").run()

    at.text_area(key="config_2_system_prompt").set_value("  Brouillon\n日本語  ").run()
    data["profiles"][0]["model"] = "changed-on-server"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception

    assert at.text_input(key="config_1_model").value == "draft-model"

    assert at.text_area(key="config_2_system_prompt").value == "  Brouillon\n日本語  "

    at.button(key="config_reload_1").click().run()
    assert at.text_input(key="config_1_model").value == "changed-on-server"
    assert at.button(key="config_save_1").disabled

    assert at.text_area(key="config_2_system_prompt").value == "  Brouillon\n日本語  "
    assert not at.button(key="config_save_2").disabled
    save.assert_not_called()


@pytest.mark.parametrize("profile_id", [1, 2, 17])
def test_configuration_footer_reload_restores_only_clicked_profile(
    configuration_page, profile_id
):
    at, data, fetch, save, _, _ = configuration_page
    data["max_profiles"] = 4
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus dynamique"}
    )
    at.run()
    for profile in data["profiles"]:
        identity = profile["id"]

        at.text_input(key=f"config_{identity}_label").set_value(f"Brouillon {identity}")
        at.text_input(key=f"config_{identity}_model").set_value("draft-model")
        at.text_area(key=f"config_{identity}_system_prompt").set_value(
            "draft-prompt"
        ).run()

    at.text_input(key="config_new_4_None_empty_empty_label").set_value("Nouveau")
    at.run()
    for profile in data["profiles"]:
        assert not at.button(key=f"config_save_{profile['id']}").disabled
        profile.update(
            label=f"Enregistré {profile['id']}",
            model="backend-model",
            system_prompt="backend-prompt",
        )

    reads_before_reload = fetch.call_count
    at.button(key=f"config_reload_{profile_id}").click().run()
    assert not at.exception
    assert fetch.call_count > reads_before_reload
    for profile in data["profiles"]:
        identity = profile["id"]

        reloaded = identity == profile_id
        assert at.text_input(key=f"config_{identity}_label").value == (
            profile["label"] if reloaded else f"Brouillon {identity}"
        )
        assert at.text_input(key=f"config_{identity}_model").value == (
            profile["model"] if reloaded else "draft-model"
        )
        assert at.text_area(key=f"config_{identity}_system_prompt").value == (
            profile["system_prompt"] if reloaded else "draft-prompt"
        )
        assert at.button(key=f"config_save_{identity}").disabled == reloaded
        assert not at.button(key=f"config_reload_{identity}").disabled

    assert at.text_input(key="config_new_4_None_empty_empty_label").value == "Nouveau"
    assert not at.button(key="config_slot_4_None_apply").disabled
    save.assert_not_called()
    at.run()
    assert not at.exception
    assert not at.success


@pytest.mark.parametrize("mode", [False, True])
def test_configuration_and_navigation_follow_backend_rag_mode(
    configuration_page, monkeypatch, mode
):
    at, data, _, save, _, _ = configuration_page
    prompt = "  Prompt draft\r\n日本語  "
    at.text_area(key="config_1_system_prompt").set_value(prompt).run()
    monkeypatch.setenv("RAG_MODE", str(not mode).lower())
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (mode, True))
    documents = Mock(return_value={"documents": [], "shared": False})
    monkeypatch.setattr(api_client, "list_documents", documents)
    at.run()
    assert not at.exception
    if mode:
        assert at.text_area(key="config_1_system_prompt").value == prompt
        assert not at.button(key="config_save_1").disabled
        at.switch_page("ui/pages/documents.py").run()
        documents.assert_called_once_with("1")
    else:
        assert not at.text_area
        assert at.button(key="config_save_1").disabled
        with pytest.raises(ValueError, match="registered"):
            at.switch_page("ui/pages/documents.py")
        at.text_input(key="config_1_model").set_value("proxy-model").run()
        at.button(key="config_save_1").click().run()
        save.assert_called_once_with(1, {"model": "proxy-model"})
        assert data["profiles"][0]["system_prompt"] != prompt
        assert at.session_state["config_draft"]["1"]["system_prompt"] == prompt
        assert at.button(key="config_save_1").disabled
        documents.assert_not_called()
        monkeypatch.setattr(
            api_client, "get_backend_capabilities", lambda: (True, True)
        )
        at.run()
        assert at.text_area(key="config_1_system_prompt").value == prompt
        assert not at.button(key="config_save_1").disabled


@pytest.mark.parametrize("status", [401, 404, 409, 422, 500, 503])
def test_configuration_save_errors_preserve_all_drafts(configuration_page, status):
    at, data, _, save, _, _ = configuration_page
    initial = deepcopy(data)
    at.text_input(key="config_1_model").set_value("draft-model").run()

    at.text_area(key="config_2_system_prompt").set_value("  Draft\n日本語  ").run()
    draft = deepcopy(at.session_state["config_draft"])
    save.side_effect = api_client.ApiError(status, "private-diagnostic")

    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert at.error
    assert "private-diagnostic" not in at.error[0].value
    assert at.session_state["config_draft"] == draft
    assert data == initial
    assert at.text_input(key="config_1_model").value == "draft-model"


def test_configuration_network_and_reload_errors_preserve_drafts(configuration_page):
    at, _, fetch, save, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("draft-model").run()
    save.side_effect = httpx.ConnectError("private-diagnostic")
    at.button(key="config_save_1").click().run()
    assert "Backend inaccessible" in at.error[0].value
    fetch.side_effect = httpx.ConnectError("private-diagnostic")
    at.button(key="config_reload_1").click().run()
    assert not at.exception
    assert at.session_state["config_draft"]["1"]["model"] == "draft-model"
    fetch.side_effect = None
    fetch.return_value = {
        "profiles": [],
        "max_profiles": 2,
        "required_profile_ids": [],
        "slots": [
            {"position": 1, "profile_id": None},
            {"position": 2, "profile_id": None},
        ],
    }
    at.run()
    assert not at.exception
    assert at.session_state["config_draft"]["1"]["model"] == "draft-model"


@pytest.mark.parametrize("source", [None, 1, 2])
def test_configuration_creates_and_activates_profiles_atomically(
    configuration_page, source
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    if source is not None:
        at.radio(key="config_slot_3_None_mode").set_value("copy").run()
        at.selectbox(key="config_slot_3_None_source").set_value(source).run()
    identity = f"new_3_None_copy_{source}" if source else "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("Nouveau campus").run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    expected = {"label": "Nouveau campus"}
    if source is not None:
        expected["source_profile_id"] = source
    create.assert_called_once_with(**expected)
    assert data["profiles"][-1]["is_active"]
    if source:
        assert (
            data["profiles"][-1]["system_prompt"]
            == data["profiles"][source - 1]["system_prompt"]
        )
        assert (
            data["profiles"][-1]["rag_context_profile_id"]
            == data["profiles"][source - 1]["rag_context_profile_id"]
        )
    else:
        assert (
            data["profiles"][-1]["model"] == data["profiles"][-1]["system_prompt"] == ""
        )
    assert assign.call_count == 1
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_3_label").value == "Nouveau campus"


def test_configuration_optional_profile_has_no_replacement_actions(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["required_profile_ids"] = [1]
    data["profiles"].append(
        {**data["profiles"][1], "id": 17, "label": "Archive", "is_active": False}
    )
    original = deepcopy(data["profiles"])

    at.text_input(key="config_2_model").set_value("profile-2-draft").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert not any(button.key.startswith("config_deactivate_") for button in at.button)
    assert not any("doit rester actif" in item.value for item in at.caption)
    assert at.text_input(key="config_2_model").value == "profile-2-draft"
    assert data["profiles"] == original
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_cannot_replace_mandatory_profiles(configuration_page):
    at, data, _, _, create, assign = configuration_page
    data["profiles"].append({**data["profiles"][0], "id": 7, "is_active": False})
    at.run()
    assert not at.exception
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert not any(button.key.startswith("config_deactivate_") for button in at.button)
    assert len(at.expander) == data["max_profiles"]
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_created_profile_has_the_same_controls_as_required_profiles(
    configuration_page,
):
    at, data, _, save, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Campus créé"
    ).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert [item.value for item in at.success] == ["Profil enregistré."]
    assert at.container(key="config_actions_3").success[0].value == "Profil enregistré."
    assign.reset_mock()
    at.text_input(key="config_3_model").set_value("created-model").run()
    at.button(key="config_save_3").click().run()
    assert not at.exception
    save.assert_called_once_with(3, {"model": "created-model"})
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_3_label").value == "Campus créé"
    assert {
        item.key for item in at.expander[2].text_input if item.key.startswith("config_")
    } == {
        "config_3_label",
        "config_3_model",
        "config_3_retrieval_k",
    }
    assert len(at.expander[2].text_area) == 1
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert [button.label for button in at.container(key="config_actions_3").button] == [
        "Enregistrer",
        "Recharger les valeurs enregistrées",
    ]
    assert data["profiles"][-1]["is_active"]
    assign.assert_not_called()


def test_configuration_creation_and_activation_errors_do_not_lose_inputs(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    at.text_input(key="config_new_3_None_copy_2_label").set_value("Keep label").run()
    assign.side_effect = api_client.ApiError(503, "private-diagnostic")
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assert at.text_input(key="config_new_3_None_copy_2_label").value == "Keep label"
    assert at.selectbox(key="config_slot_3_None_source").value == 2
    assert len(data["profiles"]) == 2
    create.assert_not_called()
    assert "private-diagnostic" not in at.error[0].value


@pytest.mark.parametrize("status", [401, 500, 503])
def test_configuration_initial_fetch_failure_stops_fields(app, monkeypatch, status):
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    monkeypatch.setattr(
        api_client,
        "list_profile_slots",
        Mock(side_effect=api_client.ApiError(status, "private-diagnostic")),
    )
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert at.error and not at.text_input and not at.text_area
    assert "private-diagnostic" not in at.error[0].value


def test_configuration_logout_clears_only_its_state(configuration_page):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("unsaved").run()
    at.session_state["other_page_state"] = "keep"
    at.button(key="btn_logout").click().run()
    assert not at.exception
    assert not any(
        key.startswith(("config_", "chat_test_", "rag_")) for key in at.session_state
    )
    assert at.session_state["other_page_state"] == "keep"


def test_mode_failure_stops_pages_and_preserves_drafts(configuration_page, monkeypatch):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("keep-draft").run()
    documents = Mock()
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(
        api_client,
        "get_backend_capabilities",
        Mock(side_effect=api_client.ApiError(401, "private-diagnostic")),
    )
    at.run()
    assert not at.exception
    assert "Impossible de lire les fonctionnalités" in at.error[0].value
    assert at.session_state["config_draft"]["1"]["model"] == "keep-draft"
    documents.assert_not_called()


@pytest.mark.parametrize("identity", [3, 17])
def test_configuration_uses_arbitrary_mandatory_profile_ids(
    configuration_page, identity
):
    at, data, _, save, _, assign = configuration_page
    primary = deepcopy(data["profiles"][0])
    for profile in data["profiles"]:
        profile["is_active"] = False
    data["profiles"].append({**primary, "id": identity, "label": "Campus actif"})
    data["required_profile_ids"] = [identity]
    at.run()
    assert not at.exception
    assert at.subheader[0].value == "Profil 1"
    assert at.text_input(key=f"config_{identity}_label").value == "Campus actif"
    at.text_input(key=f"config_{identity}_model").set_value("model-dynamic").run()
    at.button(key=f"config_save_{identity}").click().run()
    save.assert_called_once_with(identity, {"model": "model-dynamic"})
    assert not any(
        button.key == f"config_deactivate_{identity}" for button in at.button
    )

    at.selectbox(key="config_slot_2_None_source").set_value(2).run()
    at.button(key="config_slot_2_None_apply").click().run()
    assign.assert_called_once_with(2, {"expected_profile_id": None, "profile_id": 2})


def test_documents_use_active_backend_profiles_and_shared_permissions(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["required_profile_ids"] = [1]
    profile_data["profiles"][1]["is_active"] = False
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][0],
            "id": 17,
            "label": "Campus partagé",
            "rag_context_profile_id": 1,
        }
    )
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    documents = Mock(
        return_value={"documents": [{"name": "guide.txt", "size": 10}], "shared": True}
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    at.run()
    assert at.selectbox(key="rag_profil_v2").options == [
        "Profil 1",
        "Campus partagé",
    ]
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    assert not at.exception
    documents.assert_called_with("17")
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert not any(
        button.label
        in ("Ajouter un document", "Lancer la réindexation", "Remplacer", "Supprimer")
        for button in at.button
    )
    upload.assert_not_called()


@pytest.mark.parametrize("owner", [1, 17])
def test_documents_can_associate_a_new_own_or_shared_context(
    document_upload_page, profile_data, monkeypatch, owner
):
    at, _ = document_upload_page
    for profile in profile_data["profiles"]:
        profile["is_active"] = False
    profile_data["profiles"][0]["is_active"] = owner == 1
    profile_data["required_profile_ids"] = [17]
    profile_data["profiles"].append(
        {
            "id": 17,
            "label": "Nouveau",
            "model": "model",
            "system_prompt": "",
            "rag_context_profile_id": None,
            "is_active": True,
        }
    )
    documents = Mock(return_value={"documents": [], "shared": owner != 17})
    monkeypatch.setattr(api_client, "list_documents", documents)

    def update(identity, changes):
        profile_data["profiles"][-1].update(changes)
        return deepcopy(profile_data["profiles"][-1])

    update_call = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", update_call)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    assert not at.exception
    documents.assert_called_with("17", scope="own")
    update_call.assert_not_called()
    if owner == 17:
        at.radio(key="rag_chat_mode_17").set_value("own").run()
    else:
        at.radio(key="rag_chat_mode_17").set_value("shared").run()
        update_call.assert_not_called()
        at.selectbox(key="rag_context_17").set_value(owner).run()
    assert not at.exception
    update_call.assert_called_once_with(17, {"rag_context_profile_id": owner})
    documents.assert_called_with("17")


def test_documents_keep_reindex_status_per_profile(document_upload_page, monkeypatch):
    at, _ = document_upload_page
    status = Mock(
        side_effect=lambda identity: {
            "status": "SUCCESS" if identity == "1" else "FAILED"
        }
    )
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.run()
    assert at.get("toast") and not at.success
    status.reset_mock()
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert not at.success and not at.error
    status.assert_not_called()
    at.session_state["rag_reindex"]["2"]["polling"] = True
    at.run()
    assert any("échouée" in item.value for item in at.error)
    at.selectbox(key="rag_profil_v2").set_value("1").run()
    assert not at.get("toast") and not at.success
    assert not at.error


def test_documents_stop_polling_if_reindex_request_fails(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "trigger_reindex",
        Mock(side_effect=api_client.ApiError(503, "Unavailable")),
    )
    at.button(key="btn_reindex_1").click().run()
    assert not at.exception
    assert at.error
    assert at.session_state["rag_reindex"]["1"]["polling"] is False


def test_documents_become_inaccessible_after_backend_disables_rag(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    documents, status, upload = Mock(), Mock(), Mock()
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(api_client, "add_document", upload)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, True))
    at.run()
    assert not at.exception
    with pytest.raises(ValueError, match="registered"):
        at.switch_page("ui/pages/documents.py")
    documents.assert_not_called()
    status.assert_not_called()
    upload.assert_not_called()


@pytest.fixture
def chatbot_page(app, monkeypatch):
    sender = Mock(return_value="Réponse du chatbot")
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    monkeypatch.setattr(api_client, "send_chat", sender)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/chatbot_test.py").run()
    assert not at.exception
    return at, sender


def _ask_chat(at, question):
    at.text_area(
        key=f"chat_test_question_{at.selectbox(key='chat_test_profile').value}"
    ).set_value(question)
    return (
        at.button(key=f"chat_test_send_{at.selectbox(key='chat_test_profile').value}")
        .click()
        .run()
    )


def test_chatbot_page_requires_login(app, monkeypatch):
    sender = Mock()
    monkeypatch.setattr(api_client, "send_chat", sender)
    at = app.run()
    at.switch_page("ui/pages/chatbot_test.py").run()

    assert not at.exception
    assert at.title[0].value == "Administration Chatbot"
    assert not at.chat_message
    sender.assert_not_called()


def test_chatbot_sends_history_and_displays_answers(chatbot_page):
    at, sender = chatbot_page
    assert at.main.title[0].value == "Chatbot"
    assert [caption.value for caption in at.main.caption] == [
        "Posez vos questions pour vérifier les réponses du chatbot avec les documents et la configuration actuels."
    ]
    first = "  Bonjour\n日本語  "
    at.text_input(key="chat_test_question_id_1").set_value("  test-001  ").run()
    _ask_chat(at, first)

    assert not at.exception
    sender.assert_called_once_with(
        [{"role": "user", "content": first}], "1", question_id="  test-001  "
    )
    assert [message.name for message in at.chat_message] == ["user", "assistant"]
    assert all(
        message.avatar.startswith("data:image/svg+xml;base64,")
        for message in at.chat_message
    )
    assert at.chat_message[0].avatar != at.chat_message[1].avatar
    assert at.chat_message[1].markdown[0].value == "Réponse du chatbot"
    assert (
        at.text_area(
            key=f"chat_test_question_{at.selectbox(key='chat_test_profile').value}"
        ).value
        == ""
    )
    _ask_chat(at, "Et ensuite ?")
    expected = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Réponse du chatbot"},
        {"role": "user", "content": "Et ensuite ?"},
    ]
    sender.assert_called_with(expected, "1", question_id="  test-001  ")
    assert len(at.chat_message) == 4
    at.run()
    assert len(at.chat_message) == 4
    assert sender.call_count == 2


def test_chatbot_profiles_keep_separate_histories(chatbot_page, monkeypatch):
    at, sender = chatbot_page
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    assert len(at.selectbox(key="chat_test_profile").options) == 2
    _ask_chat(at, "Question profil 1")
    at.selectbox(key="chat_test_profile").set_value("2").run()
    assert not at.chat_message
    _ask_chat(at, "Question profil 2")
    sender.assert_called_with(
        [{"role": "user", "content": "Question profil 2"}], "2", question_id=None
    )

    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/chatbot_test.py").run()

    assert not at.exception
    assert at.selectbox(key="chat_test_profile").value == "2"
    assert at.chat_message[0].markdown[0].value == "Question profil 2"
    at.selectbox(key="chat_test_profile").set_value("1").run()
    assert at.chat_message[0].markdown[0].value == "Question profil 1"
    assert sender.call_count == 2


def test_chatbot_new_conversation_clears_only_current_profile(chatbot_page):
    at, sender = chatbot_page
    _ask_chat(at, "Question profil 1")
    at.selectbox(key="chat_test_profile").set_value("2").run()
    _ask_chat(at, "Question profil 2")
    at.button(key="chat_test_clear").click().run()

    assert not at.exception
    assert not at.chat_message
    assert at.session_state["chat_test_histories"]["2"] == []
    at.selectbox(key="chat_test_profile").set_value("1").run()
    assert len(at.chat_message) == 2
    assert sender.call_count == 2


@pytest.mark.parametrize("question", ["", " \t\n"])
def test_chatbot_rejects_blank_questions(chatbot_page, question):
    at, sender = chatbot_page
    _ask_chat(at, question)

    assert not at.exception
    assert "Veuillez saisir" in at.error[0].value
    sender.assert_not_called()
    assert at.session_state["chat_test_histories"]["1"] == []


@pytest.mark.parametrize(
    "error,message",
    [
        (api_client.ApiError(401, "private detail"), "Session expirée"),
        (api_client.ApiError(403, "private detail"), "Accès au chatbot refusé"),
        (api_client.ApiError(500, "private detail"), "réponse valide"),
        (api_client.ApiError(502, "private detail"), "réponse valide"),
        (api_client.ApiError(503, "private detail"), "indisponible"),
        (httpx.ConnectError("private detail"), "Backend inaccessible"),
        (httpx.ReadTimeout("private detail"), "trop de temps"),
    ],
)
def test_chatbot_errors_preserve_history_and_question(chatbot_page, error, message):
    at, sender = chatbot_page
    _ask_chat(at, "Première question")
    original = list(at.session_state["chat_test_histories"]["1"])
    sender.side_effect = error
    _ask_chat(at, "Question à réessayer")

    assert not at.exception
    assert message in at.error[0].value
    assert "private detail" not in at.error[0].value
    assert at.session_state["chat_test_histories"]["1"] == original
    assert (
        at.text_area(
            key=f"chat_test_question_{at.selectbox(key='chat_test_profile').value}"
        ).value
        == "Question à réessayer"
    )
    assert len(at.chat_message) == 2
    sender.side_effect = None
    at.button(
        key=f"chat_test_send_{at.selectbox(key='chat_test_profile').value}"
    ).click().run()
    assert not at.exception
    assert len(at.chat_message) == 4


def test_chatbot_history_is_not_shared_between_sessions(chatbot_page):
    at, _ = chatbot_page
    _ask_chat(at, "Question privée")
    other = AppTest.from_file(Path(__file__).parent.parent / "streamlit_app.py")
    other.run()
    other.text_input[0].set_value("other-admin")
    other.button[0].click().run()
    other.switch_page("ui/pages/chatbot_test.py").run()

    assert not other.exception
    assert not other.chat_message
    assert other.session_state["chat_test_histories"] == {"1": []}


def test_chatbot_logout_clears_history(chatbot_page):
    at, _ = chatbot_page
    _ask_chat(at, "Question privée")
    at.session_state["reindex_last_status"] = {"status": "SUCCESS"}
    at.button(key="btn_logout").click().run()

    assert not at.exception
    assert at.session_state["admin_token"] is None
    assert not any(key.startswith("chat_test_") for key in at.session_state)
    assert at.session_state["reindex_last_status"] == {"status": "SUCCESS"}


@pytest.mark.parametrize("complete_while_away", [False, True])
def test_chatbot_request_finishes_while_away_without_resubmission(
    chatbot_page, monkeypatch, complete_while_away
):
    at, sender = chatbot_page
    entered, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return "Réponse obtenue pendant la navigation"

    def assert_pending_message():
        assert not at.exception
        assert [message.name for message in at.chat_message] == ["user", "assistant"]
        assert at.chat_message[0].markdown[0].value == "Question à conserver"
        pending = at.chat_message[1]
        assert pending.avatar.startswith("data:image/svg+xml;base64,")
        assert pending.avatar != at.chat_message[0].avatar
        assert len(pending.status) == 1
        assert pending.status[0].state == "running"
        assert pending.status[0].icon == "spinner"
        assert pending.status[0].label == "Réponse en cours..."
        assert pending.status[0].proto.type == pending.status[0].proto.COMPACT
        assert not any(info.value == "Réponse en cours..." for info in at.info)
        assert not at.text_area and not at.text_input
        assert not any(button.key == "chat_test_send_1" for button in at.button)
        assert at.session_state["chat_test_questions"]["1"] == "Question à conserver"
        assert at.session_state["chat_test_histories"]["1"] == []
        return pending.avatar

    sender.side_effect = slow
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(chat_jobs, "submit", executor.submit)
        try:
            at.text_input(key="chat_test_question_id_1").set_value("request-001").run()
            _ask_chat(at, "Question à conserver")
            assert entered.wait(1)
            pending_avatar = assert_pending_message()
            job = at.session_state["chat_test_jobs"]["1"]
            assert job["id"]
            at.run()
            assert_pending_message()
            assert at.session_state["chat_test_jobs"]["1"] is job
            at.selectbox(key="chat_test_profile").set_value("2").run()
            assert not at.chat_message and not at.status
            assert at.session_state["chat_test_jobs"]["1"] is job
            at.selectbox(key="chat_test_profile").set_value("1").run()
            assert_pending_message()
            at.switch_page("ui/pages/logs.py").run()
            assert not at.exception
            if not complete_while_away:
                at.switch_page("ui/pages/chatbot_test.py").run()
                assert_pending_message()
                assert at.session_state["chat_test_jobs"]["1"] is job
                sender.assert_called_once()
        finally:
            release.set()
        assert (
            job["future"].result(timeout=2) == "Réponse obtenue pendant la navigation"
        )
        if complete_while_away:
            at.switch_page("ui/pages/chatbot_test.py").run()
        else:
            at.run()
        assert not at.exception
        assert [message.markdown[0].value for message in at.chat_message] == [
            "Question à conserver",
            "Réponse obtenue pendant la navigation",
        ]
        at.run()
        sender.assert_called_once_with(
            [{"role": "user", "content": "Question à conserver"}],
            "1",
            question_id="request-001",
        )
        assert len(at.chat_message) == 2
        assert at.chat_message[1].avatar == pending_avatar
        assert not at.status
        assert "1" not in at.session_state["chat_test_jobs"]
        assert len(at.session_state["chat_test_histories"]["1"]) == 2
        assert at.text_area(key="chat_test_question_1").value == ""
        assert at.text_input(key="chat_test_question_id_1").value == "request-001"
        assert not at.button(key="chat_test_send_1").disabled


@pytest.mark.parametrize(
    "error,message",
    [
        (api_client.ApiError(502, "private detail"), "réponse valide"),
        (httpx.ConnectError("private detail"), "Backend inaccessible"),
        (httpx.ReadTimeout("private detail"), "trop de temps"),
    ],
)
def test_chatbot_pending_error_restores_form_and_allows_explicit_retry(
    chatbot_page, monkeypatch, error, message
):
    at, _ = chatbot_page
    _ask_chat(at, "Première question")
    original = list(at.session_state["chat_test_histories"]["1"])
    at.text_input(key="chat_test_question_id_1").set_value("retry-001").run()
    future = Future()
    submit = Mock(return_value=future)
    monkeypatch.setattr(chat_jobs, "submit", submit)

    _ask_chat(at, "Question à réessayer")
    assert not at.exception
    assert not at.text_area and not at.text_input
    assert not any(button.key == "chat_test_send_1" for button in at.button)
    assert at.status[0].state == "running"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/chatbot_test.py").run()
    assert not at.text_area and not at.text_input
    submit.assert_called_once()

    future.set_exception(error)
    at.run()
    assert not at.exception and not at.status
    assert message in at.error[0].value
    assert "private detail" not in at.error[0].value
    assert at.session_state["chat_test_histories"]["1"] == original
    assert len(at.chat_message) == 2
    assert at.text_area(key="chat_test_question_1").value == "Question à réessayer"
    assert at.text_input(key="chat_test_question_id_1").value == "retry-001"
    assert not at.button(key="chat_test_send_1").disabled
    submit.assert_called_once()

    completed = Future()
    completed.set_result("Réponse après nouvel essai")
    submit.return_value = completed
    at.button(key="chat_test_send_1").click().run()
    assert not at.exception and not at.status
    assert submit.call_count == 2
    assert len(at.chat_message) == 4
    assert at.chat_message[-1].markdown[0].value == "Réponse après nouvel essai"
    assert at.text_area(key="chat_test_question_1").value == ""
    assert at.text_input(key="chat_test_question_id_1").value == "retry-001"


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


def test_banner_test_environment(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    assert not at.exception
    assert at.warning
    assert "Instance de TEST" in at.warning[0].value
    assert "base de test" in at.warning[0].value


def test_banner_production_environment(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    assert not at.exception
    assert at.info
    assert "Instance de production" in at.info[0].value
    assert "base de production" in at.info[0].value


def test_chatbot_dynamic_profiles_keep_drafts_and_histories_when_reactivated(
    chatbot_page, profile_data
):
    at, sender = chatbot_page
    profile_data["required_profile_ids"] = [1]
    profile_data["profiles"].append(
        {**profile_data["profiles"][0], "id": 17, "label": "Campus distant"}
    )
    profile_data["profiles"][1]["is_active"] = False
    at.run()
    assert at.selectbox(key="chat_test_profile").options == [
        "Profil 1",
        "Campus distant",
    ]
    _ask_chat(at, "Question campus 1")
    at.text_area(key="chat_test_question_1").set_value("  Brouillon 1\n日本語  ").run()
    at.selectbox(key="chat_test_profile").set_value("17").run()
    assert at.text_area(key="chat_test_question_17").value == ""
    _ask_chat(at, "Question campus 17")
    sender.assert_called_with(
        [{"role": "user", "content": "Question campus 17"}], "17", question_id=None
    )
    at.text_area(key="chat_test_question_17").set_value("  Brouillon 17  ").run()
    profile_data["profiles"][-1]["is_active"] = False
    at.run()
    assert not at.exception
    assert at.selectbox(key="chat_test_profile").value == "1"
    assert at.text_area(key="chat_test_question_1").value == "  Brouillon 1\n日本語  "
    assert at.chat_message[0].markdown[0].value == "Question campus 1"
    assert sender.call_count == 2
    profile_data["profiles"][-1]["is_active"] = True
    at.run()
    at.selectbox(key="chat_test_profile").set_value("17").run()
    assert at.text_area(key="chat_test_question_17").value == "  Brouillon 17  "
    assert at.chat_message[0].markdown[0].value == "Question campus 17"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/chatbot_test.py").run()
    assert at.text_area(key="chat_test_question_17").value == "  Brouillon 17  "


def test_chatbot_does_not_send_an_old_submit_to_a_replacement_profile(
    chatbot_page, profile_data
):
    at, sender = chatbot_page
    profile_data["required_profile_ids"] = [2]
    at.text_area(key="chat_test_question_1").set_value("Question for profile 1").run()
    profile_data["profiles"][0]["is_active"] = False
    at.button(key="chat_test_send_1").click().run()
    assert not at.exception
    assert at.selectbox(key="chat_test_profile").value == "2"
    assert at.text_area(key="chat_test_question_2").value == ""
    assert at.session_state["chat_test_questions"]["1"] == "Question for profile 1"
    sender.assert_not_called()


def test_no_active_profiles_stops_chat_calls(chatbot_page, profile_data):
    at, sender = chatbot_page
    profile_data["required_profile_ids"] = []
    for profile in profile_data["profiles"]:
        profile["is_active"] = False
    at.run()
    assert not at.exception
    assert not at.text_area
    assert any("Aucun profil actif" in item.value for item in at.info)
    sender.assert_not_called()


def test_ui_profile_workflow_with_real_fastapi_and_temporary_sqlite(
    config_db, monkeypatch
):
    from db import config_store
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setattr(main, "RAG_MODE", False)
    prompt = "  Prompt enregistré\r\n日本語  "
    config_store.update_configs(
        {
            "MODEL": "primary-model",
            "MODEL_2": "secondary-model",
            "RAG_SYSTEM_PROMPT": prompt,
            "RAG_SYSTEM_PROMPT_2": prompt,
        }
    )
    requests = []
    with TestClient(main.app) as backend:

        def handle(request):
            requests.append((request.method, request.url.path))
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            response = backend.request(
                request.method,
                request.url.path,
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(
                response.status_code, headers=response.headers, content=response.content
            )

        with httpx.Client(
            base_url="http://backend.test", transport=httpx.MockTransport(handle)
        ) as transport:
            monkeypatch.setattr(api_client, "_get_client", lambda: transport)
            at = AppTest.from_file(
                Path(__file__).parent.parent / "streamlit_app.py", default_timeout=10
            ).run()
            at.text_input[0].set_value("ui-test-token")
            at.button[0].click().run()
            at.switch_page("ui/pages/configuration.py").run()
            assert not at.exception and not at.text_area
            at.text_input(key="config_1_model").set_value("  ").run()
            assert at.button(key="config_save_1").disabled
            assert not at.exception
            assert "Renseignez un modèle valide" in at.error[0].value
            assert config_store.get_config()["MODEL"] == "primary-model"
            assert at.text_input(key="config_1_model").value == "  "
            at.text_input(key="config_1_model").set_value("proxy-model").run()
            at.button(key="config_save_1").click().run()
            assert config_store.get_config()["RAG_SYSTEM_PROMPT"] == prompt

            at.text_input(key="config_2_model").set_value("").run()
            at.button(key="config_save_2").click().run()
            assert config_store.get_config()["MODEL_2"] == ""
            original_profiles = config_store.list_profiles()

            at.text_input(key="config_new_3_None_empty_empty_label").set_value(
                "  PROFIL   2 "
            ).run()
            assert at.button(key="config_slot_3_None_apply").disabled
            assert any("déjà utilisé" in error.value for error in at.error)
            assert config_store.list_profiles() == original_profiles
            assert not any(
                method == "PUT" and path.endswith("/slots/3")
                for method, path in requests
            )
            at.text_input(key="config_new_3_None_empty_empty_label").set_value(
                "Nouveau campus"
            ).run()
            at.button(key="config_slot_3_None_apply").click().run()
            assert not at.exception
            assert config_store.get_profile(3).is_active
            original_profiles = config_store.list_profiles()

            at.text_input(key="config_1_label").set_value(" NOUVEAU  CAMPUS ").run()
            assert at.button(key="config_save_1").disabled
            assert at.text_input(key="config_1_label").value == " NOUVEAU  CAMPUS "
            assert config_store.list_profiles() == original_profiles
            at.text_input(key="config_1_label").set_value("Profil 1").run()

            at.text_input(key="config_3_model").set_value("new-profile-model").run()
            at.button(key="config_save_3").click().run()
            assert not at.exception
            assert {p.id for p in config_store.list_profiles(active_only=True)} == {
                1,
                2,
                3,
            }
            assert not any(
                (
                    radio.key is not None and radio.key.startswith("config_slot_")
                    for radio in at.radio
                )
            )
            assert not at.checkbox
            assert not any(
                (
                    not (selector.key or "").startswith("rag_reranker_")
                    for selector in at.selectbox
                )
            )
            assert config_store.get_profile(2).system_prompt == prompt
            assert config_store.get_profile(3).model == "new-profile-model"
            _, slots_before = config_store.get_profile_slots(config_db)
            config_store.initialize_database(config_db)
            _, slots_after = config_store.get_profile_slots(config_db)
            assert slots_after == slots_before
            assert config_store.get_profile(3, config_db).is_active
            with pytest.raises(ValueError, match="registered"):
                at.switch_page("ui/pages/documents.py")
    assert ("GET", "/api/admin/verify") in requests
    assert ("PATCH", "/api/admin/profiles/1") in requests
    assert ("PUT", "/api/admin/profiles/slots/3") in requests
    assert not any("/api/admin/rag" in path for _, path in requests)


@pytest.mark.parametrize("mode", [False, True])
def test_chatbot_without_corpus_can_only_send_in_proxy_mode(
    chatbot_page, profile_data, monkeypatch, mode
):
    at, sender = chatbot_page
    profile_data["profiles"].append(
        {**profile_data["profiles"][0], "id": 17, "rag_context_profile_id": None}
    )
    profile_data["max_profiles"] = 3
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (mode, True))
    at.run()
    at.selectbox(key="chat_test_profile").set_value("17").run()
    assert at.button(key="chat_test_send_17").disabled is mode
    if not mode:
        _ask_chat(at, "Question sans RAG")
        sender.assert_called_once_with(
            [{"role": "user", "content": "Question sans RAG"}], "17", question_id=None
        )
    else:
        assert any("Associez un corpus" in item.value for item in at.warning)
        sender.assert_not_called()


def test_documents_notices_do_not_mix_between_profiles(document_upload_page):
    at, _ = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    at.session_state["rag_notices"] = {"1": "Document du profil 1 ajouté."}
    at.run()
    assert not at.success
    at.selectbox(key="rag_profil_v2").set_value("1").run()
    assert at.success[0].value == "Document du profil 1 ajouté."
    assert at.session_state["rag_notices"] == {}


@pytest.mark.parametrize("prompt", ["", "  \r\n  "])
def test_configuration_preserves_explicit_empty_models_and_prompt_whitespace(
    configuration_page, prompt
):
    at, data, _, save, _, _ = configuration_page
    original_primary = deepcopy(data["profiles"][0])

    at.text_input(key="config_2_model").set_value("")
    at.text_area(key="config_2_system_prompt").set_value(prompt)
    at.run()
    at.button(key="config_save_2").click().run()
    assert not at.exception
    save.assert_called_once_with(2, {"model": "", "system_prompt": prompt})
    assert data["profiles"][0] == original_primary
    assert at.text_area(key="config_2_system_prompt").value == prompt


def test_documents_restore_corpus_choices_without_duplicate_widget_initialization(
    document_upload_page, profile_data, monkeypatch
):
    from streamlit.elements.lib import policies

    at, _ = document_upload_page
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    warning = Mock(wraps=policies._LOGGER.warning)
    monkeypatch.setattr(policies._LOGGER, "warning", warning)
    update = Mock(side_effect=api_client.ApiError(503, "Unavailable"))
    monkeypatch.setattr(api_client, "update_profile", update)
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    at.run()
    assert not at.exception
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    at.radio(key="rag_chat_mode_1").set_value("own").run()
    assert not at.exception and at.error
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    for identity, owner in (("2", 1), ("1", 2), ("2", 1), ("1", 2)):
        at.selectbox(key="rag_profil_v2").set_value(identity).run()
        assert not at.exception
        assert at.radio(key=f"rag_chat_mode_{identity}").value == "shared"
        assert at.selectbox(key=f"rag_context_{identity}").value == owner
    update.assert_called_once_with(1, {"rag_context_profile_id": 1})
    warning.assert_not_called()


@pytest.mark.parametrize("initial_owner,target", [(1, 2), (2, 1), (2, 17), (None, 2)])
@pytest.mark.parametrize("connection_error", [False, True])
def test_documents_failed_auto_save_restores_backend_selection(
    document_upload_page,
    profile_data,
    monkeypatch,
    initial_owner,
    target,
    connection_error,
):
    at, _ = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = initial_owner
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][1],
            "id": 17,
            "label": "Archive",
            "is_active": True,
        }
    )
    documents = Mock(
        return_value={
            "documents": [{"name": "saved.txt", "size": 8}],
            "shared": initial_owner not in (None, 1),
        }
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    error = (
        httpx.ConnectError("private-diagnostic")
        if connection_error
        else api_client.ApiError(503, "private-diagnostic")
    )
    update = Mock(side_effect=error)
    monkeypatch.setattr(api_client, "update_profile", update)
    at.run()
    documents.reset_mock()
    if target == 1:
        at.radio(key="rag_chat_mode_1").set_value("own").run()
    else:
        if initial_owner in (None, 1):
            at.radio(key="rag_chat_mode_1").set_value("shared").run()
            update.assert_not_called()
        at.selectbox(key="rag_context_1").set_value(target).run()
    assert not at.exception
    update.assert_called_once_with(1, {"rag_context_profile_id": target})
    assert at.error and "private-diagnostic" not in at.error[0].value
    expected_mode = (
        None if initial_owner is None else "own" if initial_owner == 1 else "shared"
    )
    assert at.radio(key="rag_chat_mode_1").value == expected_mode
    if expected_mode == "shared":
        assert at.selectbox(key="rag_context_1").value == initial_owner
    else:
        assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert profile_data["profiles"][0]["rag_context_profile_id"] == initial_owner
    if initial_owner is None:
        documents.assert_called_with("1", scope="own")
    else:
        documents.assert_called_with("1")
    assert at.dataframe[0].value["name"].tolist() == ["saved.txt"]
    assert not at.get("toast")
    at.run()
    assert not at.exception and not at.error
    assert update.call_count == 1


def test_documents_reindex_uses_dynamic_profile_id(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"].append(
        {**profile_data["profiles"][0], "id": 17, "rag_context_profile_id": 17}
    )
    profile_data["max_profiles"] = 3
    events = []
    snapshots = {}

    def launch(identity):
        events.append(("POST", identity))
        snapshots[identity] = {"status": "RUNNING", "new_table": "new-task"}
        return {"status": "RUNNING"}

    def status(identity):
        launched = any(method == "POST" for method, _ in events)
        polls = sum(method == "GET" for method, _ in events)
        events.append(("GET", identity))
        if not launched:
            return {"status": "SUCCESS", "new_table": "previous-task"}
        snapshots[identity] = {
            "status": "RUNNING" if polls == 0 else "SUCCESS",
            "new_table": "new-task",
        }
        return deepcopy(snapshots[identity])

    trigger = Mock(side_effect=launch)
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)
    monkeypatch.setattr(api_client, "get_reindex_status", Mock(side_effect=status))
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda identity, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": deepcopy(snapshots.get(identity, {"status": "IDLE"})),
        },
    )
    at.run()
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    at.button(key="btn_reindex_17").click().run()
    assert not at.exception
    trigger.assert_called_once_with("17")
    assert not at.success
    assert events[:2] == [("POST", "17"), ("GET", "17")]
    at.run()
    assert not at.exception
    assert at.session_state["rag_reindex"]["17"]["last_status"] == {
        "status": "SUCCESS",
        "new_table": "new-task",
    }
    assert at.session_state["rag_reindex"]["1"]["last_status"] is None


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_creation_requires_a_valid_unique_name_and_model(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()

    name_key = "config_new_3_None_empty_empty_label"
    model_key = "config_new_3_None_empty_empty_model"
    assert at.button(key="config_slot_3_None_apply").disabled
    for field in (name_key, model_key):
        assert at.text_input(key=field).proto.HasField("live_debounce_ms")
        assert at.text_input(key=field).proto.live_debounce_ms == 0
    at.text_input(key=name_key).set_value(" ").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=name_key).set_value("PROFIL  1").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    assert any("déjà utilisé" in error.value for error in at.error)
    at.text_input(key=name_key).set_value("N").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=model_key).set_value("  ").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=model_key).set_value("m").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=name_key).set_value("").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_copy_requires_renaming_if_default_name_is_already_used(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": " profil  3 ", "is_active": False}
    )
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    name_key = "config_new_3_None_copy_2_label"
    assert at.text_input(key=name_key).value == "Profil 3"
    assert at.button(key="config_slot_3_None_apply").disabled
    assert not at.error
    at.text_input(key=name_key).set_value("Assistant international").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Assistant international", source_profile_id=2)
    assert assign.call_count == 1
    assert data["profiles"][-1]["system_prompt"] == data["profiles"][1]["system_prompt"]
    assert (
        data["profiles"][-1]["rag_context_profile_id"]
        == data["profiles"][1]["rag_context_profile_id"]
    )


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_rename_rejects_equivalent_inactive_names(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, save, _, _ = configuration_page
    data["profiles"].append(
        {
            **data["profiles"][0],
            "id": 17,
            "label": "Campus médecine",
            "is_active": False,
        }
    )
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.text_input(key="config_1_label").set_value(" CAMPUS\tMÉDECINE ").run()
    assert not at.exception
    assert at.button(key="config_save_1").disabled
    assert any("déjà utilisé" in error.value for error in at.error)
    at.text_input(key="config_1_label").set_value("Profil 1").run()
    assert at.button(key="config_save_1").disabled
    at.text_input(key="config_1_label").set_value("Campus libre").run()
    assert not at.button(key="config_save_1").disabled
    save.assert_not_called()


@pytest.mark.parametrize("rag_mode", [False, True])
@pytest.mark.parametrize("creating", [False, True])
def test_configuration_name_conflict_from_api_preserves_unsaved_values(
    configuration_page, monkeypatch, rag_mode, creating
):
    at, data, _, save, create, assign = configuration_page
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    data["max_profiles"] = 3 if creating else 2
    at.run()
    identity = "new_3_None_empty_empty" if creating else "1"
    name_key = f"config_{identity}_label"
    button_key = "config_slot_3_None_apply" if creating else "config_save_1"
    at.text_input(key=name_key).set_value("Nom concurrent").run()
    operation = assign if creating else save
    operation.side_effect = api_client.ApiError(409, "Profile name already in use.")
    before = deepcopy(data["profiles"])
    saved = deepcopy(at.session_state["config_saved"])
    at.button(key=button_key).click().run()
    assert not at.exception
    assert any("Ce nom de profil est déjà utilisé" in error.value for error in at.error)
    assert at.text_input(key=name_key).value == "Nom concurrent"
    assert not at.button(key=button_key).disabled
    assert at.session_state["config_saved"] == saved
    assert data["profiles"] == before
    assert operation.call_count == 1
    create.assert_not_called()


def test_configuration_reruns_do_not_force_values_back_into_text_widgets(
    configuration_page,
):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_label").set_value("Assistant médecine").run()
    at.text_input(key="config_1_model").set_value("live-model").run()
    at.text_area(key="config_1_system_prompt").set_value(
        "  Brouillon\r\n日本語  "
    ).run()
    at.run()
    for field, value in (
        ("label", "Assistant médecine"),
        ("model", "live-model"),
        ("system_prompt", "  Brouillon\r\n日本語  "),
    ):
        widgets = at.text_area if field == "system_prompt" else at.text_input
        assert widgets(key=f"config_1_{field}").value == value
        assert not widgets(key=f"config_1_{field}").proto.set_value


@pytest.mark.parametrize("copying", [False, True])
def test_configuration_sixth_creation_keeps_a_duplicate_name_during_reruns(
    configuration_page, copying
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 6
    data["profiles"].extend(
        [
            {**data["profiles"][0], "id": identity, "label": f"Profil {position}"}
            for position, identity in ((3, 7), (4, 17), (5, 31))
        ]
    )
    at.run()

    if copying:
        at.radio(key="config_slot_6_None_mode").set_value("copy").run()
        at.selectbox(key="config_slot_6_None_source").set_value(2).run()
    identity = "new_6_None_copy_2" if copying else "new_6_None_empty_empty"
    if copying:
        assert at.text_input(key=f"config_{identity}_label").value == "Profil 6"
    at.text_input(key=f"config_{identity}_model").set_value("keep-model").run()
    at.text_area(key=f"config_{identity}_system_prompt").set_value(
        "  Prompt\r\n日本語  "
    ).run()
    at.text_input(key=f"config_{identity}_label").set_value("Profil 4").run()
    for _ in range(3):
        at.run()
        assert not at.exception
        assert at.text_input(key=f"config_{identity}_label").value == "Profil 4"
        assert not at.text_input(key=f"config_{identity}_label").proto.set_value
        assert at.text_input(key=f"config_{identity}_model").value == "keep-model"
        assert (
            at.text_area(key=f"config_{identity}_system_prompt").value
            == "  Prompt\r\n日本語  "
        )
        assert at.button(key="config_slot_6_None_apply").disabled
        assert any("déjà utilisé" in error.value for error in at.error)
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.text_input(key=f"config_{identity}_label").value == "Profil 4"
    assert at.button(key="config_slot_6_None_apply").disabled
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_copy_draft_is_initialized_once(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    identity = "new_3_None_copy_2"
    at.text_input(key=f"config_{identity}_label").set_value("Profil 2").run()
    original = deepcopy(at.session_state["config_draft"][identity])
    data["profiles"][1]["model"] = "source-updated-elsewhere"
    data["profiles"][1]["system_prompt"] = "source prompt updated elsewhere"
    at.run()
    assert not at.exception
    assert at.session_state["config_draft"][identity] == original
    assert at.text_input(key=f"config_{identity}_label").value == "Profil 2"
    assert at.button(key="config_slot_3_None_apply").disabled
    assign.assert_not_called()


def test_configuration_live_duration_warning_filter_is_local(
    configuration_page, monkeypatch, recwarn
):
    import warnings
    import streamlit as st

    at, _, _, _, _, _ = configuration_page
    text_input = st.text_input

    def emitting_input(*args, **kwargs):
        warnings.warn("Unrelated widget deprecation", DeprecationWarning, stacklevel=1)
        return text_input(*args, **kwargs)

    monkeypatch.setattr(st, "text_input", emitting_input)
    at.run()
    assert not at.exception
    messages = [str(item.message) for item in recwarn]
    assert "Unrelated widget deprecation" in messages
    assert not any(
        "'generic' unit for NumPy timedelta" in message for message in messages
    )
    assert at.text_input(key="config_1_label").proto.live_debounce_ms == 0


def test_documents_administers_own_corpus_without_changing_chat_selection(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    documents = Mock(
        side_effect=lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        }
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    renamed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    monkeypatch.setattr(api_client, "rename_corpus", renamed)
    mutations = [Mock() for _ in range(3)]
    for name, mock in zip(
        ("trigger_reindex", "copy_corpus", "delete_document"), mutations, strict=True
    ):
        monkeypatch.setattr(api_client, name, mock)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert not any(button.label == "Ajouter un document" for button in at.button)
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    assert len(at.radio) == 1
    header = at.container(key="rag_corpus_header_2")
    layout = header.proto.flex_container
    assert layout.direction == layout.HORIZONTAL
    assert not layout.wrap
    assert layout.justify == layout.JUSTIFY_START
    assert layout.align == layout.ALIGN_CENTER
    assert any(item.value == "Corpus utilisé pour le chat" for item in at.caption)
    selection = at.container(key="rag_corpus_selection_2")
    assert list(header.children.values())[0] is selection
    assert selection.proto.flex_container.border
    assert not selection.button
    assert header.radio[0].key == "rag_chat_mode_2"
    assert header.button[0].label == "Gérer mon corpus"
    assert header.button[0].proto.type == "secondary"
    assert header.button[0].proto.help == (
        "Permet de gérer son propre corpus pendant que le chatbot continue "
        "d'utiliser le corpus partagé sélectionné."
    )
    assert not any(
        button.key in ("rag_initialize_2", "rag_copy_2", "rag_name_save_2")
        for button in at.button
    )
    at.text_input(key="search_2").set_value("guide").run()
    at.button(key="rag_manage_own_button_2").click().run()
    assert not at.exception
    documents.assert_called_with("2", scope="own")
    assert at.button(key="btn_open_add_2")
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    header = at.container(key="rag_corpus_header_2")
    assert any(item.value == "Gestion de mon corpus" for item in at.caption)
    assert header.proto.flex_container.justify == layout.JUSTIFY_START
    selection = at.container(key="rag_corpus_selection_2")
    assert list(header.children.values())[0] is selection
    assert selection.proto.flex_container.border
    assert not selection.button
    assert header.radio[0].key == "rag_chat_mode_2"
    assert header.button[0].label == "Revenir au corpus partagé"
    assert header.button[0].proto.type == "secondary"
    assert len(header.children) == 2
    assert not header.title and not header.header and not header.subheader
    assert at.text_input(key="search_2").value == "guide"
    at.button(key="rag_manage_own_button_2").click().run()
    documents.assert_called_with("2")
    assert not any(button.key == "btn_open_add_2" for button in at.button)
    assert at.text_input(key="search_2").value == "guide"
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    changed.assert_not_called()
    renamed.assert_not_called()
    upload.assert_not_called()
    for mock in mutations:
        mock.assert_not_called()


@pytest.mark.parametrize(
    "mode,owner", [("own", 1), ("shared", 1), ("shared", 2), ("shared", None)]
)
def test_documents_selection_border_contains_only_chat_controls(
    document_upload_page, profile_data, monkeypatch, mode, owner
):
    at, _ = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = owner
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    if at.radio(key="rag_chat_mode_1").value != mode:
        at.radio(key="rag_chat_mode_1").set_value(mode).run()
    assert not at.exception
    selection = at.container(key="rag_corpus_selection_1")
    assert selection.proto.flex_container.border
    assert selection.caption[0].value == "Corpus utilisé pour le chat"
    assert selection.radio[0].key == "rag_chat_mode_1"
    assert not selection.button
    if mode == "shared":
        assert selection.selectbox[0].key == "rag_context_1"
        assert selection.selectbox[0].value == (2 if owner == 2 else None)
    else:
        assert not selection.selectbox
    header = at.container(key="rag_corpus_header_1")
    assert list(header.children.values())[0] is selection
    if owner == 2:
        assert len(header.children) == 2
        assert list(header.children.values())[1].key == "rag_manage_own_button_1"
        assert header.button[0].proto.type == "secondary"
        assert header.button[0].proto.help == (
            "Permet de gérer son propre corpus pendant que le chatbot continue "
            "d'utiliser le corpus partagé sélectionné."
        )
    else:
        assert not header.button
    changed.assert_not_called()
    assert profile_data["profiles"][0]["rag_context_profile_id"] == owner


@pytest.mark.parametrize(
    "maximum,active_ids,choices",
    [(1, {1}, []), (2, {1, 2}, ["Profil 2"]), (4, {1, 2, 17}, ["Profil 2", "Campus"])],
)
def test_documents_shared_choices_only_include_other_active_profiles(
    document_upload_page, profile_data, monkeypatch, maximum, active_ids, choices
):
    at, _ = document_upload_page
    profile_data["max_profiles"] = maximum
    for identity, label in ((17, "Campus"), (18, "Inactive")):
        profile_data["profiles"].append(
            {**profile_data["profiles"][0], "id": identity, "label": label}
        )
    for profile in profile_data["profiles"]:
        profile["is_active"] = profile["id"] in active_ids
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    if maximum == 1:
        assert not at.radio
        assert not any(item.key == "rag_context_1" for item in at.selectbox)
        assert at.button(key="btn_open_add_1")
    else:
        at.radio(key="rag_chat_mode_1").set_value("shared").run()
        assert at.selectbox(key="rag_context_1").options == choices
        assert at.selectbox(key="rag_context_1").value is None
    assert not at.exception
    changed.assert_not_called()


@pytest.mark.parametrize("saved_owner", [None, 1, 2])
def test_documents_single_profile_manages_own_corpus_without_changing_association(
    document_upload_page, profile_data, monkeypatch, saved_owner
):
    at, upload = document_upload_page
    profile_data["max_profiles"] = 1
    profile_data["profiles"][0]["rag_context_profile_id"] = saved_owner
    profile_data["profiles"][1]["is_active"] = False
    documents = Mock(
        return_value={"documents": [{"name": "own.md", "size": 12}], "shared": False}
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    assert not at.exception
    assert at.selectbox(key="rag_profil_v2").options == ["Profil 1"]
    assert not at.radio
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert not any(item.key == "rag_manage_own_button_1" for item in at.button)
    assert not any(item.value == "Corpus utilisé pour le chat" for item in at.caption)
    assert at.button(key="btn_open_add_1")
    assert at.button(key="btn_reindex_1")
    documents.assert_called_with("1", **({} if saved_owner == 1 else {"scope": "own"}))
    assert at.dataframe[0].value["name"].tolist() == ["own.md"]
    at.run()
    assert not at.exception
    assert profile_data["profiles"][0]["rag_context_profile_id"] == saved_owner
    changed.assert_not_called()
    upload.assert_not_called()


def test_documents_shared_choices_follow_owner_activation(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {"documents": [], "shared": False},
    )
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][0],
            "id": 17,
            "label": "Archive",
            "is_active": False,
            "rag_context_profile_id": 2,
        }
    )

    def update(identity, changes):
        profile_data["profiles"][0].update(changes)
        return deepcopy(profile_data["profiles"][0])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2"]
    changed.assert_not_called()
    profile_data["max_profiles"] = 3
    profile_data["profiles"][2]["is_active"] = True
    at.run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2", "Archive"]
    at.selectbox(key="rag_context_1").set_value(17).run()
    assert not at.exception
    changed.assert_called_once_with(1, {"rag_context_profile_id": 17})
    assert profile_data["profiles"][2]["rag_context_profile_id"] == 2
    assert at.text_input(key="search_1").value == ""
    profile_data["max_profiles"] = 1
    for profile in profile_data["profiles"][1:]:
        profile["is_active"] = False
    at.run()
    assert not at.exception
    assert not at.radio
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 17
    assert at.button(key="btn_open_add_1")
    profile_data["max_profiles"] = 3
    for profile in profile_data["profiles"][1:]:
        profile["is_active"] = True
    at.run()
    assert not at.exception
    assert at.selectbox(key="rag_context_1").options == ["Profil 2", "Archive"]
    assert at.selectbox(key="rag_context_1").value == 17
    assert changed.call_count == 1


def test_configuration_creation_has_no_corpus_control(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()
    assert not at.error

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Independent"
    ).run()
    assert not any(
        not (selector.key or "").startswith("rag_reranker_")
        for selector in at.selectbox
    )
    assert not at.error
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assert "own_rag_context" not in assign.call_args.args[1]
    assert assign.call_args.args[1]["changes"] == {"model": "", "system_prompt": ""}


def test_fresh_secondary_prompt_is_visible_and_persistent_in_configuration(
    config_db, tmp_path, monkeypatch
):
    from dataclasses import asdict
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from db import config_store
    from api.routes.profiles_admin import profiles_admin_router

    monkeypatch.setenv("CONFIG_DB_PATH", str(tmp_path / "fresh-ui.sqlite3"))
    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Initial primary prompt")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "")
    config_store.initialize_database()
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    backend_app = FastAPI()
    backend_app.include_router(profiles_admin_router)
    with TestClient(backend_app) as backend:

        def handle(request):
            response = backend.request(
                request.method,
                str(request.url.copy_with(scheme="http", host="testserver")),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(response.status_code, json=response.json())

        with httpx.Client(
            base_url="http://backend.test", transport=httpx.MockTransport(handle)
        ) as transport:
            monkeypatch.setattr(api_client, "_get_client", lambda: transport)
            at = AppTest.from_file(
                Path(__file__).parent.parent / "streamlit_app.py", default_timeout=10
            ).run()
            at.text_input[0].set_value("ui-test-token")
            at.button[0].click().run()
            at.switch_page("ui/pages/configuration.py").run()
            assert not at.exception

            assert (
                at.text_area(key="config_2_system_prompt").value
                == "Initial primary prompt"
            )
            at.text_area(key="config_2_system_prompt").set_value("").run()
            at.button(key="config_save_2").click().run()
            assert not at.exception
            monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Changed environment")
            monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "Changed secondary")
            config_store.initialize_database()
            at.button(key="config_reload_2").click().run()
            assert at.text_area(key="config_2_system_prompt").value == ""
            assert (
                asdict(config_store.get_profile(1))["system_prompt"]
                == "Initial primary prompt"
            )


def test_documents_polls_copy_without_exposing_partial_files(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    copying = {"active": False, "started": False}

    def documents(profil, **kwargs):
        if copying["active"]:
            raise api_client.ApiError(
                409, "Corpus copy is incomplete; retry after recovery."
            )
        return {"documents": [{"name": "copied.txt", "size": 8}], "shared": False}

    def copy(*args):
        copying.update(active=True, started=True)
        return {"status": "RUNNING"}

    def status(*args, **kwargs):
        return {
            "status": "RUNNING" if copying["active"] else "SUCCESS",
            "operation": "copy",
            "phase": "COPYING" if copying["active"] else "COMPLETE",
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "copy_corpus", copy)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": copying["started"],
            "indexed": copying["started"] and not copying["active"],
            "shared": False,
            "status": status() if copying["started"] else {"status": "IDLE"},
        },
    )
    at.run()
    at.selectbox(key="rag_copy_source_1").set_value(2).run()
    at.button(key="rag_copy_1").click().run()
    assert not at.exception and not at.error
    assert copying["started"]
    assert not at.dataframe
    assert at.session_state["rag_reindex"]["1"]["polling"]
    copying["active"] = False
    at.run()
    assert not at.exception
    assert at.dataframe[0].value["name"].tolist() == ["copied.txt"]
    assert not at.session_state["rag_reindex"]["1"]["polling"]


def test_documents_multiple_uploads_keep_selection_and_allow_individual_removal(
    document_upload_page,
    monkeypatch,
):
    at, upload = document_upload_page
    _select_upload_folder(at, monkeypatch, "guides/accueil/etrangers")
    _run_add_dialog(at)
    first = ("first.txt", b"First", "text/plain")
    removed = ("removed.md", b"Removed", "text/markdown")
    last = ("last.pdf", b"Last", "application/pdf")
    at.file_uploader(key="upload_add_1").set_value([first, removed])
    _run_add_dialog(at)
    assert [file.name for file in at.file_uploader(key="upload_add_1").value] == [
        "first.txt",
        "removed.md",
    ]
    # Browser additions and removals submit the updated native widget list.
    at.file_uploader(key="upload_add_1").set_value([first, removed, last])
    _run_add_dialog(at)
    assert [file.name for file in at.file_uploader(key="upload_add_1").value] == [
        "first.txt",
        "removed.md",
        "last.pdf",
    ]
    at.file_uploader(key="upload_add_1").set_value([first, last])
    _run_add_dialog(at)
    upload.assert_not_called()
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    assert upload.call_args_list == [
        call("1", "guides/accueil/etrangers/first.txt", b"First"),
        call("1", "guides/accueil/etrangers/last.pdf", b"Last"),
    ]
    assert len(at.success) == 2
    assert "first.txt" in at.success[0].value
    assert "last.pdf" in at.success[1].value
    assert "removed.md" not in " ".join(item.value for item in at.success)


def test_documents_partial_upload_retries_only_failed_files(document_upload_page):
    at, upload = document_upload_page

    def add(profil, path, content):
        if path.endswith("second.txt"):
            raise api_client.ApiError(409, "Ce document existe déjà.")
        return {"name": path}

    upload.side_effect = add
    _run_add_dialog(at)
    files = [
        (name, name.encode(), "text/plain")
        for name in ("first.txt", "second.txt", "third.txt")
    ]
    at.file_uploader(key="upload_add_1").set_value(files)
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert len(at.success) == 2 and len(at.error) == 1
    assert at.error[0].value == "second.txt : Ce document existe déjà."
    assert len(at.file_uploader(key="upload_add_1").value) == 3
    assert upload.call_count == 3
    upload.side_effect = None
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    assert upload.call_args_list == [
        call("1", "first.txt", b"first.txt"),
        call("1", "second.txt", b"second.txt"),
        call("1", "third.txt", b"third.txt"),
        call("1", "second.txt", b"second.txt"),
    ]
    assert len(at.success) == 3


def test_documents_rejects_duplicate_names_in_upload_selection(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        [
            ("guide.txt", b"First source", "text/plain"),
            ("guide.txt", b"Second source", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_not_called()
    assert len(at.error) == 2
    assert all("Retirez les doublons" in item.value for item in at.error)
    at.file_uploader(key="upload_add_1").set_value(
        [("guide.txt", b"Second source", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    upload.assert_called_once_with("1", "guide.txt", b"Second source")


def test_documents_upload_size_is_checked_per_file(document_upload_page, monkeypatch):
    at, upload = document_upload_page
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "1")
    at.run()
    _run_add_dialog(at)
    assert at.file_uploader(key="upload_add_1").proto.max_upload_size_mb == 1
    at.file_uploader(key="upload_add_1").set_value(
        [
            ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain"),
            ("small.txt", b"Small", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "small.txt", b"Small")
    assert any(
        "large.txt" in item.value and "max 1 Mo" in item.value for item in at.error
    )
    assert any("small.txt" in item.value for item in at.success)
    at.button(key="upload_done_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert any("small.txt" in item.value for item in at.success)
    upload.assert_called_once_with("1", "small.txt", b"Small")


def test_documents_multiple_uploads_use_own_corpus_scope(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        },
    )
    at.run()
    at.button(key="rag_manage_own_button_1").click().run()
    _select_upload_folder(at, monkeypatch, "nested/folder")
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1_own").set_value(
        [
            ("one.txt", b"One", "text/plain"),
            ("two.txt", b"Two", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1_own").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "nested/folder/one.txt", b"One", scope="own"),
        call("1", "nested/folder/two.txt", b"Two", scope="own"),
    ]
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 2


@pytest.mark.parametrize(
    "initialized,indexed,status,documents,expected",
    [
        (False, False, "IDLE", [], "Créez d’abord votre corpus"),
        (True, False, "IDLE", [], "Il est créé et vide"),
        (
            True,
            False,
            "IDLE",
            [{"name": "guide.txt", "size": 5}],
            "Aucun index disponible",
        ),
        (
            True,
            True,
            "IDLE",
            [{"name": "guide.txt", "size": 5}],
            "Index disponible",
        ),
        (True, False, "RUNNING", [{"name": "guide.txt", "size": 5}], "Démarrée le"),
        (
            True,
            False,
            "FAILED",
            [{"name": "guide.txt", "size": 5}],
            "Réindexation échouée",
        ),
    ],
)
def test_documents_corpus_states_are_consistent(
    document_upload_page, monkeypatch, initialized, indexed, status, documents, expected
):
    at, _ = document_upload_page
    info = {
        "initialized": initialized,
        "indexed": indexed,
        "shared": False,
        "status": {
            "status": status,
            "started_at": "2026-11-12",
            "error": "Simulated indexing error" if status == "FAILED" else None,
        },
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda profil, **kwargs: info)
    listing = Mock(return_value={"documents": documents, "shared": False})
    monkeypatch.setattr(api_client, "list_documents", listing)
    monkeypatch.setattr(
        api_client, "get_reindex_status", lambda profil, **kwargs: info["status"]
    )
    at.run()
    assert not at.exception
    messages = [
        item.value for elements in (at.info, at.caption, at.error) for item in elements
    ]
    assert any(expected in message for message in messages)
    if not initialized:
        assert at.button(key="rag_initialize_1").label == "Créer un corpus vide"
        assert not any(
            button.key in ("btn_open_add_1", "btn_new_folder_1") for button in at.button
        )
        listing.assert_not_called()
    else:
        assert not any(button.key == "rag_initialize_1" for button in at.button)
    if status == "RUNNING":
        assert at.button(key="btn_reindex_1").disabled
        assert not any(
            button.key in ("btn_open_add_1", "btn_new_folder_1") for button in at.button
        )


def test_documents_create_empty_corpus_then_show_document_actions(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    info = {
        "initialized": False,
        "indexed": False,
        "shared": False,
        "status": {"status": "IDLE"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda profil, **kwargs: info)

    def initialize(profil):
        info["initialized"] = True
        return {"initialized": True}

    created = Mock(side_effect=initialize)
    monkeypatch.setattr(api_client, "initialize_corpus", created)
    at.run()
    assert not at.error and not at.exception
    at.button(key="rag_initialize_1").click().run()
    assert not at.exception and not at.error
    created.assert_called_once_with("1")
    assert any("Corpus vide créé" in item.value for item in at.success)
    assert not any(button.key == "rag_initialize_1" for button in at.button)
    assert at.button(key="btn_open_add_1")
    assert at.button(key="btn_new_folder_1")


def test_documents_copy_own_corpus_without_changing_chat_selection(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def info(profil, **kwargs):
        own = kwargs.get("scope") == "own"
        return {
            "initialized": not own,
            "indexed": not own,
            "shared": not own,
            "status": {"status": "IDLE"},
        }

    monkeypatch.setattr(api_client, "get_corpus_info", info)
    documents = Mock(return_value={"documents": [], "shared": True})
    monkeypatch.setattr(api_client, "list_documents", documents)
    copied = Mock(return_value={"status": "RUNNING"})
    changed = Mock()
    monkeypatch.setattr(api_client, "copy_corpus", copied)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception and not at.error
    assert not any(button.key == "rag_copy_2" for button in at.button)
    at.button(key="rag_manage_own_button_2").click().run()
    documents.reset_mock()
    assert at.button(key="rag_initialize_2")
    assert at.selectbox(key="rag_copy_source_2").options == ["Profil 1"]
    at.selectbox(key="rag_copy_source_2").set_value(1).run()
    assert not any(item.label == "Nom de la copie" for item in at.text_input)
    copied.assert_not_called()
    at.button(key="rag_copy_2").click().run()
    assert not at.exception and not at.error
    copied.assert_called_once_with("2", 1, "Profil 2")
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    documents.assert_not_called()
    changed.assert_not_called()


def test_documents_use_profile_names_and_hide_custom_corpus_names(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    original = api_client.list_corpora()
    for item in original["corpora"]:
        item["display_name"] = "Existing custom name"
    monkeypatch.setattr(api_client, "list_corpora", lambda: deepcopy(original))
    renamed = Mock()
    monkeypatch.setattr(api_client, "rename_corpus", renamed)
    at.run()
    assert not at.exception
    assert not any(item.label == "Nom du corpus" for item in at.text_input)
    assert not any(button.key == "rag_name_save_1" for button in at.button)
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert not any(item.value == "Mon corpus" for item in at.subheader)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2"]
    assert at.selectbox(key="rag_context_1").value is None
    assert not at.dataframe
    assert len(at.radio) == 1
    assert "Existing custom name" not in str(at)
    renamed.assert_not_called()


def test_documents_automatically_save_shared_owner_and_refresh_documents(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def documents(profil, **kwargs):
        owner = (
            int(profil)
            if kwargs.get("scope") == "own"
            else profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"]
        )
        return {
            "documents": [{"name": f"owner-{owner}.txt", "size": 8}],
            "shared": owner != int(profil),
        }

    listing = Mock(side_effect=documents)
    monkeypatch.setattr(api_client, "list_documents", listing)

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", changed)
    mutations = [Mock() for _ in range(4)]
    for name, mock in zip(
        ("trigger_reindex", "delete_document", "copy_corpus", "initialize_corpus"),
        mutations,
        strict=True,
    ):
        monkeypatch.setattr(api_client, name, mock)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    changed.assert_not_called()
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 1
    assert at.selectbox(key="rag_context_1").value is None
    assert not any(button.label == "Confirmer le changement" for button in at.button)
    assert not any("Confirmez pour changer" in item.value for item in at.caption)
    listing.reset_mock()
    at.selectbox(key="rag_context_1").set_value(2).run()
    assert not at.exception
    changed.assert_called_once_with(1, {"rag_context_profile_id": 2})
    listing.assert_called_once_with("1")
    assert at.dataframe[0].value["name"].tolist() == ["owner-2.txt"]
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert not any(
        button.key
        in (
            "btn_open_add_1",
            "btn_new_folder_1",
            "btn_reindex_1",
            "rag_copy_1",
            "rag_initialize_1",
        )
        for button in at.button
    )
    assert at.get("toast")[0].proto.body == "Corpus utilisé pour le chat enregistré."
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 2
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    at.run()
    assert not at.get("toast")
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    changed.assert_called_once()
    upload.assert_not_called()
    for mock in mutations:
        mock.assert_not_called()


def test_documents_automatically_save_own_corpus(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    documents = Mock(return_value={"documents": [], "shared": False})

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    at.radio(key="rag_chat_mode_2").set_value("own").run()
    assert not at.exception
    changed.assert_called_once_with(2, {"rag_context_profile_id": 2})
    documents.assert_called_with("2")
    assert at.button(key="btn_open_add_2")
    assert not any(button.key == "rag_manage_own_button_2" for button in at.button)
    assert not any(item.key == "rag_context_2" for item in at.selectbox)
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 2
    assert at.get("toast")
    at.run()
    assert not at.get("toast")
    changed.assert_called_once()
    at.radio(key="rag_chat_mode_2").set_value("shared").run()
    assert at.selectbox(key="rag_context_2").value is None
    assert not any(button.key == "rag_manage_own_button_2" for button in at.button)
    changed.assert_called_once()
    at.radio(key="rag_chat_mode_2").set_value("own").run()
    assert not at.exception
    changed.assert_called_once()


@pytest.mark.parametrize("target_owner", [1, 2])
@pytest.mark.parametrize("lost_response", [False, True])
def test_documents_auto_save_persists_in_sqlite_after_new_session(
    config_db, monkeypatch, target_owner, lost_response
):
    from db import config_store
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routes.profiles_admin import profiles_admin_router

    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("MAX_PROFILES", "2")
    config_store.update_configs(
        {"MODEL": "primary-model", "MODEL_2": "secondary-model"}
    )
    config_store.update_profile(1, {"rag_context_profile_id": 3 - target_owner})
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    monkeypatch.setattr(
        api_client,
        "list_corpora",
        lambda: {
            "corpora": [
                {"owner_profile_id": profile.id, "owner_label": profile.label}
                for profile in config_store.list_profiles()
            ]
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": {"status": "IDLE"},
        },
    )

    def documents(profil, **kwargs):
        owner = config_store.get_profile(int(profil)).rag_context_profile_id
        return {
            "documents": [{"name": f"owner-{owner}.txt", "size": 8}],
            "shared": owner != int(profil),
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    mutations = [Mock() for _ in range(3)]
    for name, mock in zip(
        ("trigger_reindex", "delete_document", "copy_corpus"), mutations, strict=True
    ):
        monkeypatch.setattr(api_client, name, mock)

    def open_documents():
        page = AppTest.from_file(
            Path(__file__).parent.parent / "streamlit_app.py", default_timeout=10
        ).run()
        page.text_input[0].set_value("ui-test-token")
        page.button[0].click().run()
        page.switch_page("ui/pages/documents.py").run()
        assert not page.exception
        return page

    backend_app = FastAPI()
    backend_app.include_router(profiles_admin_router)
    writes = []
    with TestClient(backend_app) as backend:

        def handle(request):
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            response = backend.request(
                request.method,
                request.url.path,
                content=request.content,
                headers=dict(request.headers),
            )
            if request.method != "GET":
                writes.append((request.method, request.url.path))
                if lost_response:
                    assert response.status_code == 200
                    raise httpx.ReadTimeout("Simulated lost response after commit")
            return httpx.Response(response.status_code, json=response.json())

        with httpx.Client(
            base_url="http://backend.test", transport=httpx.MockTransport(handle)
        ) as transport:
            monkeypatch.setattr(api_client, "_get_client", lambda: transport)
            at = open_documents()
            if target_owner == 1:
                at.radio(key="rag_chat_mode_1").set_value("own").run()
            else:
                at.radio(key="rag_chat_mode_1").set_value("shared").run()
                assert writes == []
                at.selectbox(key="rag_context_1").set_value(2).run()
            assert not at.exception
            assert bool(at.error) == lost_response
            assert bool(at.get("toast")) != lost_response
            assert config_store.get_profile(1).rag_context_profile_id == target_owner
            expected_mode = "own" if target_owner == 1 else "shared"
            assert at.radio(key="rag_chat_mode_1").value == expected_mode
            if target_owner == 2:
                assert at.selectbox(key="rag_context_1").value == 2
            assert at.dataframe[0].value["name"].tolist() == [
                f"owner-{target_owner}.txt"
            ]
            reloaded = open_documents()
            assert not reloaded.error and not reloaded.get("toast")
            assert reloaded.radio(key="rag_chat_mode_1").value == expected_mode
            if target_owner == 2:
                assert reloaded.selectbox(key="rag_context_1").value == 2
            assert reloaded.dataframe[0].value["name"].tolist() == [
                f"owner-{target_owner}.txt"
            ]
            assert config_store.get_profile(1).rag_context_profile_id == target_owner
    assert writes == [("PATCH", "/api/admin/profiles/1")]
    for mock in mutations:
        mock.assert_not_called()


def test_documents_missing_shared_corpus_has_no_creation_controls(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {"initialized": False, "status": {"status": "IDLE"}},
    )
    listing = Mock()

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "list_documents", listing)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    at.selectbox(key="rag_context_1").set_value(2).run()
    assert not at.exception
    assert any("pas encore été créé" in item.value for item in at.info)
    assert not any(
        button.key
        in ("rag_initialize_1", "rag_copy_1", "btn_open_add_1", "btn_reindex_1")
        for button in at.button
    )
    listing.assert_not_called()
    changed.assert_called_once_with(1, {"rag_context_profile_id": 2})


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_does_not_show_required_name_error_before_creation(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    assert not at.error

    at.text_input(key="config_new_3_None_empty_empty_model").set_value("My model").run()
    assert not at.error
    assert at.button(key="config_slot_3_None_apply").disabled
    if rag_mode:
        at.text_area(key="config_new_3_None_empty_empty_system_prompt").set_value(
            "My prompt"
        ).run()
        assert not at.error
    assign.assert_not_called()


@pytest.mark.parametrize(
    "utc,expected",
    [
        ("2026-11-12T17:02:43.123456+00:00", "12/11/2026 à 18:02"),
        ("2026-07-12T16:02:00Z", "12/07/2026 à 18:02"),
        ("2026-03-29T00:30:00+00:00", "29/03/2026 à 01:30"),
        ("2026-03-29T01:30:00+00:00", "29/03/2026 à 03:30"),
        ("2026-10-25T00:30:00Z", "25/10/2026 à 02:30"),
        ("2026-10-25T01:30:00Z", "25/10/2026 à 02:30"),
    ],
)
def test_documents_index_dates_use_paris_time(
    document_upload_page, monkeypatch, utc, expected
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": utc,
        "status": {"status": "SUCCESS"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception and not at.success
    assert any(
        item.value
        == f":material/check_circle: Dernière indexation réussie : {expected}"
        for item in at.caption
    )
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any(utc in item.value for item in at.caption)


def test_documents_upload_invalidates_displayed_success_and_failure_keeps_date(
    document_upload_page, monkeypatch
):
    at, upload = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": "2026-11-12T17:02:00+00:00",
        "status": {"status": "SUCCESS", "finished_at": "2026-11-12T17:02:00+00:00"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))

    def add(*args, **kwargs):
        info["dirty"] = True
        return {"name": "new.md"}

    upload.side_effect = add
    at.run()
    assert not at.success
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        [("new.md", b"# Nouveau", "text/markdown")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    at.run()
    assert not at.exception and not at.success and not at.get("toast")
    assert any(item.value == "Index disponible" for item in at.caption)
    assert any(
        item.value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
        for item in at.caption
    )
    info["status"] = {
        "status": "FAILED",
        "error": "Corpus non vide, table 'rag_profile_1_reindex_internal' vide",
    }
    at.run()
    assert any("Réindexation échouée" in item.value for item in at.error)
    visible = " ".join(
        item.value for group in (at.caption, at.error, at.info) for item in group
    )
    assert "rag_profile_1_reindex_internal" not in visible
    assert any(
        item.value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
        for item in at.caption
    )
    info["indexed"] = False
    info["last_success_at"] = None
    at.run()
    assert any(item.value == "Aucun index disponible." for item in at.caption)
    assert not any("Dernière indexation" in item.value for item in at.caption)


def test_documents_shared_and_own_status_follow_displayed_corpus(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def info(profil, **kwargs):
        own_second = profil == "2" and kwargs.get("scope") == "own"
        return {
            "initialized": True,
            "indexed": True,
            "dirty": not own_second,
            "last_success_at": "2026-07-12T16:02:00Z"
            if own_second
            else "2026-11-12T17:02:00Z",
            "status": {"status": "SUCCESS"},
        }

    monkeypatch.setattr(api_client, "get_corpus_info", info)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [{"name": "nested/unindexed.md", "size": 8}],
            "shared": profil == "2" and kwargs.get("scope") != "own",
        },
    )
    changed = Mock()
    reindex = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception and not at.success
    assert at.dataframe[0].value["name"].tolist() == ["nested/unindexed.md"]
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert any(item.value == "Index disponible" for item in at.caption)
    assert any("12/11/2026 à 18:02" in item.value for item in at.caption)
    at.button(key="rag_manage_own_button_2").click().run()
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any("Documents modifiés" in item.value for item in at.caption)
    assert any("12/07/2026 à 18:02" in item.value for item in at.caption)
    assert not any("12/11/2026" in item.value for item in at.caption)
    at.selectbox(key="folder_select_2").set_value("nested").run()
    at.button(key="btn_reindex_2").click().run()
    reindex.assert_called_once_with("2", scope="own")
    at.button(key="rag_manage_own_button_2").click().run()
    assert any("12/11/2026 à 18:02" in item.value for item in at.caption)
    assert not any("12/07/2026" in item.value for item in at.caption)
    assert not any(button.key == "btn_reindex_2" for button in at.button)
    changed.assert_not_called()


def test_documents_own_corpus_mutation_and_reindex_stay_on_own_scope(
    document_upload_page, profile_data, monkeypatch
):
    # Chat uses profile 2's corpus while profile 1 manages its own: the upload,
    # the reindex trigger and the status polling must all stay on scope="own".
    at, upload = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        },
    )
    reindex = Mock()
    outcome = {"status": "FAILED", "error": "Indexing failed"}
    status = Mock(return_value=outcome)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.run()
    at.button(key="rag_manage_own_button_1").click().run()
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1_own").set_value(
        [("guide.txt", b"Guide", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1_own").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "guide.txt", b"Guide", scope="own")
    at.button(key="btn_reindex_1").click().run()
    reindex.assert_called_once_with("1", scope="own")
    status.assert_called_once_with("1", scope="own")
    reindex_state = at.session_state["rag_reindex"]
    assert reindex_state["1_own"]["last_status"] == outcome
    assert not reindex_state["1_own"]["polling"]
    assert reindex_state["1"]["last_status"] is None


def test_documents_external_owner_change_drops_previous_corpus_polling(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    at.session_state["rag_reindex"]["1"].update(
        polling=True, last_status={"status": "FAILED", "error": "old corpus error"}
    )
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    status = Mock()
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *a, **k: {
            "owner_profile_id": 2,
            "initialized": True,
            "indexed": False,
            "last_success_at": None,
            "status": {"status": "IDLE"},
        },
    )
    monkeypatch.setattr(
        api_client, "list_documents", lambda *a, **k: {"documents": [], "shared": True}
    )
    at.run()
    assert not at.exception and not at.error and not at.success
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    assert not at.session_state["rag_reindex"]["1"]["polling"]
    assert any(item.value == "Aucun index disponible." for item in at.caption)
    assert not any("Dernière indexation" in item.value for item in at.caption)
    status.assert_not_called()


@pytest.mark.parametrize("shape", ["top", "nested", "finished"])
def test_documents_last_success_is_restored_from_api_in_new_session(
    document_upload_page, monkeypatch, shape
):
    at, _ = document_upload_page
    timestamp = "2026-11-12T17:02:12.345678Z"
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "status": {"status": "SUCCESS"},
    }
    if shape == "top":
        info["last_success_at"] = timestamp
    elif shape == "nested":
        info["status"]["last_success_at"] = timestamp
    else:
        info["status"].update(finished_at=timestamp, new_table="published")
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    status = Mock()
    trigger = Mock()
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)
    expected = (
        ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    for page in (
        at,
        AppTest.from_file(
            Path(__file__).parent.parent / "streamlit_app.py", default_timeout=10
        ),
    ):
        if page is not at:
            page.run()
            page.text_input[0].set_value("ui-test-token")
            page.button[0].click().run()
            page.switch_page("ui/pages/documents.py").run()
        else:
            page.run()
        assert not page.exception and not page.error and not page.success
        assert page.container(key="rag_reindex_controls_1").caption[0].value == expected
        assert page.button(key="btn_reindex_1")
        assert [item.value for item in page.caption].count(expected) == 1
        page.run()
        assert page.container(key="rag_reindex_controls_1").caption[0].value == expected
        assert not page.get("toast")
    status.assert_not_called()
    trigger.assert_not_called()


def test_documents_completion_refresh_keeps_success_beside_reindex_button(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": False,
        "dirty": None,
        "last_success_at": None,
        "status": {"status": "IDLE"},
    }
    timestamp = "2026-11-12T17:02:00Z"

    def finish(profil, **kwargs):
        info.update(
            indexed=True,
            dirty=False,
            last_success_at=timestamp,
            status={
                "status": "SUCCESS",
                "finished_at": timestamp,
                "last_success_at": timestamp,
            },
        )
        return deepcopy(info["status"])

    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    status = Mock(side_effect=finish)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.session_state["rag_reindex"]["1"]["polling"] = True
    at.session_state["rag_upload_notices"] = {
        "1": {"messages": ["Obsolete upload reminder"], "last_success_at": None},
        "2": {"messages": ["Other corpus reminder"], "last_success_at": None},
    }
    at.run()
    expected = (
        ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    assert not at.exception and not at.error and not at.success
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected
    assert at.get("toast")
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any("Aucun index disponible" in item.value for item in at.caption)
    assert not any("réindexation nécessaire" in item.value for item in at.caption)
    assert "1" not in at.session_state["rag_upload_notices"]
    assert "2" in at.session_state["rag_upload_notices"]
    status.assert_called_once_with("1")
    at.run()
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected
    assert not at.get("toast") and not at.success
    status.assert_called_once()


@pytest.mark.parametrize("phase", ["RUNNING", "FAILED", "IDLE"])
def test_documents_previous_success_remains_visible_for_current_api_phase(
    document_upload_page, monkeypatch, phase
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": True,
        "last_success_at": "2026-11-12T17:02:00Z",
        "status": {
            "status": phase,
            "finished_at": "2026-11-13T12:00:00Z" if phase == "FAILED" else None,
        },
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda *a, **k: {
            **deepcopy(info["status"]),
            "last_success_at": info["last_success_at"],
        },
    )
    at.run()
    assert not at.exception and not at.success
    footer = at.container(key="rag_reindex_controls_1")
    assert (
        footer.caption[0].value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    assert not any("13/11/2026" in item.value for item in at.caption)
    if phase == "FAILED":
        assert any("Réindexation échouée" in item.value for item in footer.error)
    if phase != "RUNNING":
        assert any(item.value == "Index disponible" for item in at.caption)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("phase", ["SUCCESS", "FAILED"])
def test_documents_index_label_tracks_published_index_without_permanent_reminder(
    document_upload_page, monkeypatch, indexed, phase
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": indexed,
        "dirty": True,
        "status": {"status": phase},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception
    assert any(
        item.value == ("Index disponible" if indexed else "Aucun index disponible.")
        for item in at.caption
    )
    assert not any(
        "réindexation nécessaire" in item.value.lower() for item in at.caption
    )
    assert sum(item.value == "Index disponible" for item in at.caption) == int(indexed)


def test_documents_upload_reminder_is_discarded_if_indexed_before_next_visit(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    at.session_state["rag_upload_notices"] = {
        "1": {
            "messages": ["Old upload reminder"],
            "last_success_at": "2026-11-12T17:02:00Z",
        },
        "2": {"messages": ["Other corpus reminder"], "last_success_at": None},
    }
    at.session_state["rag_notices"] = {"1": "Folder created"}
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": "2026-11-13T12:00:00Z",
        "status": {"status": "SUCCESS"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception
    assert [item.value for item in at.success] == ["Folder created"]
    assert "1" not in at.session_state["rag_upload_notices"]
    assert "2" in at.session_state["rag_upload_notices"]
    assert any(
        "Dernière indexation réussie : 13/11/2026 à 13:00" in item.value
        for item in at.caption
    )
    at.run()
    assert not at.success


def test_configuration_preserves_reranker_draft_until_disabled(
    configuration_page, monkeypatch
):
    at, _, _, _, _, _ = configuration_page
    settings = {
        "enabled": False,
        "model": "bge-reranker",
        "top_n": 7,
        "retrieval_k": 10,
    }

    def patch(profile, changes):
        assert profile == 1
        settings.update(changes)
        return settings.copy()

    save = Mock(side_effect=patch)
    monkeypatch.setattr(api_client, "save_reranker_configuration", save)
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: ["qwen3-reranker"])
    del at.session_state["rag_model_catalog"]
    at.run()
    assert not any(button.key == "rag_reranker_1_save" for button in at.button)
    at.toggle(key="rag_reranker_1_enabled").set_value(True).run()
    assert at.toggle(key="rag_reranker_1_enabled").value
    assert at.button(key="rag_reranker_1_save").disabled
    assert at.button(key="rag_reranker_1_save").proto.type == "primary"

    selector = at.selectbox(key="rag_reranker_1_model")
    assert selector.options == ["bge-reranker", "qwen3-reranker"]
    selector.set_value("qwen3-reranker").run()
    assert not at.button(key="rag_reranker_1_save").disabled
    at.selectbox(key="rag_reranker_1_model").set_value("bge-reranker").run()
    assert at.button(key="rag_reranker_1_save").disabled
    at.selectbox(key="rag_reranker_1_model").set_value("qwen3-reranker").run()
    at.text_input(key="rag_reranker_1_top_n").set_value("8").run()

    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.selectbox(key="rag_reranker_1_model").value == "qwen3-reranker"
    assert at.text_input(key="rag_reranker_1_top_n").value == "8"
    at.toggle(key="rag_reranker_1_enabled").set_value(False).run()
    assert not at.toggle(key="rag_reranker_1_enabled").value
    assert not any(widget.key == "rag_reranker_1_model" for widget in at.selectbox)
    assert not any(widget.key == "rag_reranker_1_top_n" for widget in at.text_input)
    assert not any(button.key == "rag_reranker_1_save" for button in at.button)
    assert 1 not in at.session_state["config_reranker_drafts"]

    at.toggle(key="rag_reranker_1_enabled").set_value(True).run()
    assert at.selectbox(key="rag_reranker_1_model").value == "bge-reranker"
    assert at.text_input(key="rag_reranker_1_top_n").value == "7"
    assert at.button(key="rag_reranker_1_save").disabled
    field = at.text_input(key="rag_reranker_1_top_n")
    field.set_value("").run()
    assert at.button(key="rag_reranker_1_save").disabled
    field.set_value("11").run()
    assert at.button(key="rag_reranker_1_save").disabled
    field.set_value("9").run()
    at.button(key="rag_reranker_1_top_n_-1").click().run()
    assert at.text_input(key="rag_reranker_1_top_n").value == "8"
    at.button(key="rag_reranker_1_save").click().run()
    assert at.button(key="rag_reranker_1_save").disabled
    assert save.call_args_list == [
        call(1, {"enabled": True}),
        call(1, {"enabled": False}),
        call(1, {"enabled": True}),
        call(1, {"top_n": 8}),
    ]


@pytest.mark.parametrize("applied", [False, True])
def test_configuration_reconciles_toggle_after_lost_response(
    configuration_page, monkeypatch, applied
):
    at, _, _, _, _, _ = configuration_page
    settings = {"enabled": True, "model": "bge-reranker", "top_n": 7, "retrieval_k": 10}

    def lose_response(profile, changes):
        if applied:
            settings.update(changes)
        raise httpx.ReadTimeout("Response lost")

    save = Mock(side_effect=lose_response)
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    monkeypatch.setattr(api_client, "save_reranker_configuration", save)
    at.toggle(key="rag_reranker_1_enabled").set_value(False).run()

    assert at.toggle(key="rag_reranker_1_enabled").value is not applied
    assert bool(at.error) is not applied
    save.assert_called_once_with(1, {"enabled": False})


def test_documents_reports_embedding_detection_failure(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    status = {
        "status": "FAILED",
        "error_code": "embedding_detection_failed",
        "error": "Impossible de détecter la dimension du modèle d’embedding « modèle ».",
    }
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *args, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": status,
        },
    )
    at.run()
    assert any(status["error"] in error.value for error in at.error)


def test_documents_submit_embedding_for_the_corpus(document_upload_page, monkeypatch):
    at, _ = document_upload_page
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: ["new-embedder"])
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *_args, **_kwargs: {
            "owner_profile_id": 1,
            "initialized": True,
            "indexed": True,
            "active_embedding": {"model": "current", "dimensions": 8},
            "next_embedding": {"model": "pending"},
            "status": {"status": "IDLE"},
        },
    )
    trigger = Mock(side_effect=api_client.ApiError(503, "Unavailable"))
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)

    at.run()
    assert any(
        "Index actif · current · 8 dimensions" == item.value for item in at.caption
    )
    selector = at.selectbox(key="rag_embedding_model_1")
    assert selector.options == ["pending", "new-embedder"]
    assert selector.value == "pending"
    selector.set_value("new-embedder").run()
    assert "rag_embedding_dimensions_1" not in [
        widget.key for widget in at.number_input
    ]
    at.button(key="btn_reindex_1").click().run()
    trigger.assert_called_once_with("1", embedding_model="new-embedder")


def test_configuration_shows_message_without_a_reranker_model(
    configuration_page, monkeypatch
):
    at, _, _, _, _, _ = configuration_page
    settings = {"enabled": False, "model": "", "top_n": 7, "retrieval_k": 10}
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    catalog = Mock()
    monkeypatch.setattr(api_client, "list_rag_models", catalog)

    at.run()

    assert not at.exception
    assert any(
        item.value == "Aucun modèle de reranking disponible." for item in at.caption
    )
    assert not any(
        (widget.key or "").startswith("rag_reranker_") for widget in at.toggle
    )
    catalog.assert_not_called()


@pytest.fixture
def public_page_editor(app, monkeypatch):
    from core.public_page import initial_page

    def mount_text_area(label, *, key, height, on_change, args, max_chars):
        st.text_area(
            label,
            key=key,
            height=height,
            on_change=on_change,
            args=args,
            max_chars=max_chars,
        )

    monkeypatch.setattr("ui.components.live_text_area.live_text_area", mount_text_area)
    page = {
        "name": "Assistant initial",
        "tagline": "",
        "institution": "",
        "color": "#0073aa",
        "font_family": "Lato",
        "logo": "",
        "logo_height": 60,
        "favicon": "",
        "blocks": [],
        "require_terms": True,
        "terms": {"title": "CGU", "text": "Conditions."},
        "footer_note": "",
        "footer_links": [{"label": "Contact", "url": "https://example.org"}],
    }
    defaults = initial_page(
        {
            "BOT_NAME": "Chatbot par défaut",
            "BOT_TAGLINE": "Un service expérimental",
            "BOT_INSTITUTION": "Université",
            "BOT_PRIMARY_COLOR": "#0073aa",
            "BOT_LOGO": "",
            "BOT_FAVICON": "",
        }
    ).model_dump()
    backend = {
        "template": "index.j2",
        "images": [],
        "revision": 0,
        "page": page,
        "defaults": defaults,
    }

    def save(draft, revision):
        if revision != backend["revision"]:
            raise api_client.ApiError(409, "La page a été publiée ailleurs.")
        backend["page"] = deepcopy(draft)
        backend["revision"] += 1
        return {"page": deepcopy(draft), "revision": backend["revision"]}

    preview = Mock(return_value="<p>Aperçu</p>")
    publish = Mock(side_effect=save)
    read = Mock(side_effect=lambda: deepcopy(backend))
    monkeypatch.setattr(api_client, "get_public_page", read)
    monkeypatch.setattr(api_client, "preview_public_page", preview)
    monkeypatch.setattr(api_client, "publish_public_page", publish)
    monkeypatch.setattr(api_client, "verify_token", lambda _: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/appearance.py").run()
    assert not at.exception
    return SimpleNamespace(
        at=at, backend=backend, preview=preview, publish=publish, read=read
    )


def test_public_page_editor_previews_and_publishes_draft(public_page_editor):
    at = public_page_editor.at
    page = deepcopy(public_page_editor.backend["page"])
    preview = public_page_editor.preview
    publish = public_page_editor.publish
    assert next(button for button in at.button if button.label == "Publier").disabled
    preview.assert_called_once()
    assert preview.call_args.kwargs["section"] == "header"
    assert all(button.label != "Réessayer l’aperçu" for button in at.button)
    at.run()
    preview.assert_called_once()
    next(
        widget for widget in at.selectbox if widget.label == "Police de caractères"
    ).select("Luciole").run()
    assert preview.call_args.args[0]["font_family"] == "Luciole"
    next(
        widget for widget in at.number_input if widget.label == "Hauteur du logo (px)"
    ).set_value(100).run()
    assert preview.call_args.args[0]["logo_height"] == 100
    at.session_state["public_page_editor_tab"] = "Pied de page"
    at.run()
    assert preview.call_args.kwargs["section"] == "footer"

    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Nouveau nom").run()
    next(
        button for button in at.button if button.label == "Ajouter un bloc"
    ).click().run()
    next(
        widget for widget in at.text_area if widget.label == "Texte du bloc"
    ).set_value("**Bonjour**").run()
    assert preview.call_args.args[0]["blocks"] == [{"title": "", "text": "**Bonjour**"}]
    next(
        widget for widget in at.text_area if widget.label == "Texte des CGU"
    ).set_value("Conditions mises à jour.").run()
    assert preview.call_args.args[0]["terms"]["text"] == "Conditions mises à jour."
    publish.assert_not_called()

    assert all(button.label != "Ajouter un lien" for button in at.button)
    assert not at.segmented_control
    assert preview.call_args.args[0]["footer_links"] == page["footer_links"]
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert publish.call_args.args[0]["name"] == "Nouveau nom"
    assert publish.call_args.args[0]["font_family"] == "Luciole"
    assert publish.call_args.args[0]["logo_height"] == 100
    assert publish.call_args.args[1] == 0
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert at.success
    at.run()
    assert not at.success
    publish.assert_called_once()


@pytest.mark.parametrize("revision", [0, 3])
def test_public_page_editor_dirty_state_and_reload(public_page_editor, revision):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = revision
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    original_name = backend["page"]["name"]
    name = next(widget for widget in at.text_input if widget.label == "Nom du chatbot")
    name.set_value("Brouillon").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value(original_name).run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    next(
        button for button in at.button if button.label == "Ajouter un bloc"
    ).click().run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button for button in at.button if button.label == "Supprimer le bloc"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    next(
        widget for widget in at.text_area if widget.label == "Texte des CGU"
    ).set_value("Conditions modifiées.").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert at.session_state["public_page_editor"]["revision"] == revision
    assert (
        next(widget for widget in at.text_area if widget.label == "Texte des CGU").value
        == backend["page"]["terms"]["text"]
    )
    public_page_editor.publish.assert_not_called()
    assert not at.exception


def test_public_page_editor_restores_defaults_only_in_draft(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = 7
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon abandonné").run()
    published = deepcopy(backend)
    old_prefix = at.session_state["public_page_editor"]["widget_prefix"]
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    assert not at.exception
    editor = at.session_state["public_page_editor"]
    assert editor["published"] == published["page"]
    assert editor["revision"] == 7
    assert editor["widget_prefix"] != old_prefix
    assert backend == published
    assert (
        next(
            widget for widget in at.text_input if widget.label == "Nom du chatbot"
        ).value
        == backend["defaults"]["name"]
    )
    assert public_page_editor.preview.call_args.args[0] == backend["defaults"]
    public_page_editor.publish.assert_not_called()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(button for button in at.button if button.label == "Publier").click().run()
    public_page_editor.publish.assert_called_once_with(backend["defaults"], 7)
    assert backend["page"] == backend["defaults"]
    assert next(button for button in at.button if button.label == "Publier").disabled


def test_public_page_editor_restoring_published_defaults_is_clean(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["page"] = deepcopy(backend["defaults"])
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Autre nom").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    assert not at.exception
    assert next(button for button in at.button if button.label == "Publier").disabled
    public_page_editor.publish.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [api_client.ApiError(422, "Configuration invalide."), httpx.ConnectError("HS")],
)
def test_public_page_editor_publish_failure_keeps_draft_for_retry(
    public_page_editor, error
):
    at = public_page_editor.at
    publish = public_page_editor.publish
    save = publish.side_effect
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon à conserver").run()
    draft = deepcopy(at.session_state["public_page_editor"]["draft"])
    published = deepcopy(public_page_editor.backend)
    publish.side_effect = error
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert at.error
    assert at.session_state["public_page_editor"]["draft"] == draft
    assert at.session_state["public_page_editor"]["revision"] == 0
    assert public_page_editor.backend == published
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    publish.side_effect = save
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.error
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert public_page_editor.backend["page"]["name"] == "Brouillon à conserver"
    assert publish.call_count == 2


def test_public_page_editor_restore_preserves_revision_conflicts(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = 1
    backend["page"]["name"] = "Version publiée ailleurs"
    published = deepcopy(backend)
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert any("publiée ailleurs" in message.value for message in at.error)
    assert backend == published
    assert at.session_state["public_page_editor"]["revision"] == 0
    assert public_page_editor.preview.call_args.args[0] == backend["defaults"]
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ("Rétablir les paramètres par défaut", "Restauration impossible"),
        ("Recharger la version publiée", "Impossible de charger l’apparence publique"),
    ],
)
def test_public_page_editor_load_failure_preserves_draft(
    public_page_editor, action, message
):
    at = public_page_editor.at
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon à conserver").run()
    editor = deepcopy(at.session_state["public_page_editor"])
    public_page_editor.read.side_effect = httpx.ConnectError("HS")
    next(button for button in at.button if button.label == action).click().run()
    assert not at.exception
    assert any(message in error.value for error in at.error)
    assert at.session_state["public_page_editor"] == editor
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    public_page_editor.publish.assert_not_called()


def test_public_page_editor_can_retry_failed_preview(public_page_editor):
    at = public_page_editor.at
    preview = public_page_editor.preview
    preview.side_effect = [httpx.ConnectError("HS"), "<p>Aperçu rétabli</p>"]
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon").run()
    assert any("Aperçu indisponible" in info.value for info in at.info)
    next(
        button for button in at.button if button.label == "Réessayer l’aperçu"
    ).click().run()
    assert not at.exception
    assert preview.call_args.args[0]["name"] == "Brouillon"
    assert (
        at.session_state["public_page_editor"]["preview_html"]
        == "<p>Aperçu rétabli</p>"
    )
    assert all(button.label != "Réessayer l’aperçu" for button in at.button)


def test_navigation_hides_appearance_for_other_templates(app, monkeypatch):
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, False))
    monkeypatch.setattr(api_client, "verify_token", lambda _: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()

    assert not at.exception
    with pytest.raises(ValueError, match="registered"):
        at.switch_page("ui/pages/appearance.py")


def test_appearance_page_loads_without_backend_modules():
    """La page Apparence ne doit charger ni core.public_page ni db.config_store.

    Exécutée dans un sous-processus isolé : la session de tests principale
    importe ces modules pour d'autres tests, ce qui masquerait toute fuite.
    Les appels HTTP sont simulés au niveau du client ui.api_client.
    """
    script = """
import sys
from streamlit.testing.v1 import AppTest
from ui import api_client

page = {
    "name": "Assistant", "tagline": "", "institution": "", "color": "#0073aa",
    "font_family": "Lato", "logo": "", "logo_height": 60, "favicon": "",
    "blocks": [], "require_terms": True,
    "terms": {"title": "CGU", "text": "Conditions."},
    "footer_note": "", "footer_links": [],
}
api_client.verify_token = lambda token: True
api_client.list_logs = lambda: {"logs": [], "total_files": 0}
api_client.get_backend_capabilities = lambda: (True, True)
api_client.get_public_page = lambda: {
    "template": "index.j2", "images": [], "revision": 0,
    "page": dict(page), "defaults": dict(page),
}
at = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
at.text_input[0].set_value("ui-test-token")
at.button[0].click().run()
at.switch_page("ui/pages/appearance.py").run()
assert not at.exception, at.exception
leaks = [name for name in sys.modules
         if name in {"core.public_page", "db.config_store"}]
assert not leaks, f"Modules backend importes par la page Apparence: {leaks}"
print("ISOLATION OK")
"""
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ISOLATION OK" in result.stdout
