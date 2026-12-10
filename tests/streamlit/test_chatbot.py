import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client
from ui import chat_jobs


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
    other = AppTest.from_file(Path(__file__).parents[2] / "streamlit_app.py")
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
