import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client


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
