import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import httpx
import pytest

from utils import api_client


@pytest.fixture
def client_factory(monkeypatch):
    monkeypatch.setattr(
        api_client.st, "session_state", {"admin_token": "ui-test-token"}
    )
    with ExitStack() as stack:

        def create(handler):
            client = stack.enter_context(
                httpx.Client(
                    base_url="http://backend.test",
                    transport=httpx.MockTransport(handler),
                )
            )
            monkeypatch.setattr(api_client, "_get_client", lambda: client)
            return client

        yield create


def test_config_requests_use_session_auth_and_partial_json(client_factory):
    saved = {
        "MODEL": "primary",
        "MODEL_2": "secondary",
        "RAG_SYSTEM_PROMPT": "Premier prompt",
        "RAG_SYSTEM_PROMPT_2": "Second prompt",
    }
    changes = {"MODEL_2": "", "RAG_SYSTEM_PROMPT_2": "  Été\n\t日本語  "}
    requests = []

    def handle(request):
        requests.append(request)
        assert request.url.path == "/api/admin/config"
        if request.method == "PATCH":
            assert json.loads(request.content) == changes
            saved.update(changes)
        return httpx.Response(200, json=saved)

    client_factory(handle)

    assert api_client.get_config() == saved
    api_client.st.session_state["admin_token"] = "another-session-token"
    assert api_client.update_config(changes) == saved
    assert [request.method for request in requests] == ["GET", "PATCH"]
    assert requests[0].headers["Authorization"] == "Bearer ui-test-token"
    assert requests[1].headers["Authorization"] == "Bearer another-session-token"


def test_model_catalog_uses_only_backend_admin_auth(client_factory):
    def handle(request):
        assert request.url.path == "/api/admin/config/models"
        assert request.headers["Authorization"] == "Bearer ui-test-token"
        assert request.method == "GET"
        return httpx.Response(200, json={"models": ["gateway-model"]})

    client_factory(handle)
    assert api_client.list_chat_models() == ["gateway-model"]


@pytest.mark.parametrize("status", [401, 502, 503])
def test_model_catalog_preserves_backend_failure(client_factory, status):
    client_factory(
        lambda request: httpx.Response(status, json={"detail": "Unavailable"})
    )
    with pytest.raises(api_client.ApiError) as error:
        api_client.list_chat_models()
    assert error.value.status_code == status


@pytest.mark.parametrize(
    "operation",
    [api_client.get_config, lambda: api_client.update_config({"MODEL": "new"})],
)
@pytest.mark.parametrize("status", [401, 422, 503, 500])
def test_config_requests_preserve_api_errors(client_factory, operation, status):
    client_factory(
        lambda request: httpx.Response(status, json={"detail": "Test error"})
    )

    with pytest.raises(api_client.ApiError) as error:
        operation()

    assert error.value.status_code == status
    assert error.value.detail == "Test error"


@pytest.mark.parametrize(
    "operation",
    [api_client.get_config, lambda: api_client.update_config({"MODEL": "new"})],
)
def test_config_requests_preserve_network_errors(client_factory, operation):
    def handle(request):
        raise httpx.ConnectError("offline", request=request)

    client_factory(handle)

    with pytest.raises(httpx.ConnectError):
        operation()


@pytest.mark.parametrize(
    "operation",
    [api_client.get_config, lambda: api_client.update_config({"MODEL": "new"})],
)
def test_config_requests_require_a_session_token(client_factory, operation):
    requests = []
    client_factory(lambda request: requests.append(request))
    api_client.st.session_state["admin_token"] = None

    with pytest.raises(api_client.ApiError) as error:
        operation()

    assert error.value.status_code == 401
    assert requests == []


def test_empty_config_patch_is_not_sent(client_factory):
    requests = []
    client_factory(lambda request: requests.append(request))

    with pytest.raises(api_client.ApiError) as error:
        api_client.update_config({})

    assert error.value.status_code == 422
    assert requests == []


def test_verify_token_non_ascii(client_factory):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(401, json={"detail": "Invalid admin token."})

    client_factory(handle)

    assert api_client.verify_token("tëst-tôken") is False
    assert len(requests) == 1
    assert requests[0].headers["Authorization"] == "Bearer tëst-tôken"


@pytest.mark.parametrize(
    ("mode", "editable"), [(False, None), (True, False), (False, True)]
)
def test_get_backend_capabilities_uses_authenticated_backend_state(
    client_factory, mode, editable
):
    requests = []

    def handle(request):
        requests.append(request)
        assert request.method == "GET"
        assert request.url.path == "/api/admin/verify"
        assert request.headers["Authorization"] == "Bearer ui-test-token"
        state = {"status": "ok", "rag_mode": mode}
        if editable is not None:
            state["public_page_editable"] = editable
        return httpx.Response(200, json=state)

    client_factory(handle)
    assert api_client.get_backend_capabilities() == (mode, bool(editable))
    assert len(requests) == 1


@pytest.mark.parametrize("status", [401, 500, 503])
def test_get_backend_capabilities_preserves_http_errors(client_factory, status):
    client_factory(
        lambda request: httpx.Response(status, json={"detail": "Test error"})
    )
    with pytest.raises(api_client.ApiError) as error:
        api_client.get_backend_capabilities()
    assert error.value.status_code == status


@pytest.mark.parametrize(
    "body", ["{}", "null", '{"rag_mode": "false"}', '{"rag_mode": 1}', "invalid"]
)
def test_get_backend_capabilities_rejects_invalid_state(client_factory, body):
    client_factory(lambda request: httpx.Response(200, content=body))
    with pytest.raises(api_client.ApiError) as error:
        api_client.get_backend_capabilities()
    assert error.value.status_code == 502


def test_get_backend_capabilities_requires_session_auth(client_factory):
    requests = []
    client_factory(lambda request: requests.append(request))
    api_client.st.session_state["admin_token"] = None
    with pytest.raises(api_client.ApiError) as error:
        api_client.get_backend_capabilities()
    assert error.value.status_code == 401
    assert requests == []


@pytest.mark.parametrize("profile", ["1", "2", "17"])
def test_send_chat_uses_existing_contract_and_separate_tokens(
    client_factory, monkeypatch, profile
):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")
    messages = [
        {"role": "user", "content": "Première question"},
        {"role": "assistant", "content": "Première réponse"},
        {"role": "user", "content": "  Et ensuite ?\n日本語  "},
    ]
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path == "/api/admin/verify":
            assert request.method == "GET"
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.path == "/api/chat"
        assert request.method == "POST"
        assert request.url.params["type"] == profile
        assert request.headers["Authorization"] == "Bearer chat-test-key"
        assert json.loads(request.content) == {"messages": messages, "stream": False}
        assert request.extensions["timeout"]["read"] == 300.0
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "  Réponse\nÉté  "}}]}
        )

    client_factory(handle)

    assert api_client.send_chat(messages, profile) == "  Réponse\nÉté  "
    assert len(requests) == 2
    assert messages[-1]["content"] == "  Et ensuite ?\n日本語  "


def test_prepared_chat_captures_auth_before_leaving_ui_thread(
    client_factory, monkeypatch
):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path == "/api/admin/verify":
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            return httpx.Response(200, json={"status": "ok"})
        assert request.headers["Authorization"] == "Bearer chat-test-key"
        assert json.loads(request.content)["question_id"] == "benchmark-1"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Réponse"}}]}
        )

    client_factory(handle)
    work = api_client.prepare_chat(
        [{"role": "user", "content": "Question"}], "2", "benchmark-1"
    )

    def no_session_access():
        raise AssertionError("Workers must not read Streamlit session state")

    monkeypatch.setattr(api_client, "_headers", no_session_access)
    monkeypatch.setattr(api_client, "_get_client", no_session_access)
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(work).result(timeout=2) == "Réponse"
    assert len(requests) == 2


@pytest.mark.parametrize("missing", ["admin", "chat"])
def test_send_chat_requires_auth_and_chat_configuration(
    client_factory, monkeypatch, missing
):
    requests = []
    client_factory(lambda request: requests.append(request))
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")
    if missing == "admin":
        api_client.st.session_state["admin_token"] = None
    else:
        monkeypatch.delenv("CHATBOT_ACCESS_KEY")

    with pytest.raises(api_client.ApiError) as error:
        api_client.send_chat([{"role": "user", "content": "Question"}])

    assert error.value.status_code == (401 if missing == "admin" else 503)
    assert requests == []


@pytest.mark.parametrize("status", [401, 403, 500, 502, 503])
@pytest.mark.parametrize("error_path", ["/api/admin/verify", "/api/chat"])
def test_send_chat_preserves_http_errors(
    client_factory, monkeypatch, status, error_path
):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path == error_path:
            return httpx.Response(status, json={"detail": "Test error"})
        return httpx.Response(200, json={"status": "ok"})

    client_factory(handle)

    with pytest.raises(api_client.ApiError) as error:
        api_client.send_chat([{"role": "user", "content": "Question"}])

    assert error.value.status_code == status
    assert len(requests) == (1 if error_path == "/api/admin/verify" else 2)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": " \n"}}]},
    ],
)
def test_send_chat_rejects_invalid_replies(client_factory, monkeypatch, payload):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")
    client_factory(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(api_client.ApiError) as error:
        api_client.send_chat([{"role": "user", "content": "Question"}])

    assert error.value.status_code == 502


def test_send_chat_rejects_non_json_reply(client_factory, monkeypatch):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")

    def handle(request):
        return (
            httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/api/admin/verify"
            else httpx.Response(200, text="not JSON")
        )

    client_factory(handle)

    with pytest.raises(api_client.ApiError) as error:
        api_client.send_chat([{"role": "user", "content": "Question"}])

    assert error.value.status_code == 502


def test_send_chat_preserves_timeouts(client_factory, monkeypatch):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "chat-test-key")

    def handle(request):
        if request.url.path == "/api/admin/verify":
            return httpx.Response(200, json={"status": "ok"})
        raise httpx.ReadTimeout("timeout", request=request)

    client_factory(handle)

    with pytest.raises(httpx.ReadTimeout):
        api_client.send_chat([{"role": "user", "content": "Question"}])


def test_profile_requests_use_existing_transport_auth_and_contracts(client_factory):
    calls = []

    def handle(request):
        calls.append(
            (
                request.method,
                request.url.path,
                json.loads(request.content) if request.content else None,
            )
        )
        assert request.headers["Authorization"] == "Bearer ui-test-token"
        return httpx.Response(
            201 if request.method == "POST" else 200, json={"result": "saved"}
        )

    client_factory(handle)
    assert api_client.list_profiles() == {"result": "saved"}
    assert api_client.list_profile_slots() == {"result": "saved"}
    assert api_client.assign_profile_slot(
        3, {"expected_profile_id": None, "profile_id": 17}
    ) == {"result": "saved"}
    api_client.create_profile("  Campus 日本語  ")
    api_client.create_profile("Copy", 17)
    api_client.update_profile(
        17, {"label": "New", "system_prompt": "  Été\r\n日本語  "}
    )
    api_client.set_active_profiles([1, 17])
    assert calls == [
        ("GET", "/api/admin/profiles", None),
        ("GET", "/api/admin/profiles/slots", None),
        (
            "PUT",
            "/api/admin/profiles/slots/3",
            {"expected_profile_id": None, "profile_id": 17},
        ),
        ("POST", "/api/admin/profiles", {"label": "  Campus 日本語  "}),
        ("POST", "/api/admin/profiles", {"label": "Copy", "source_profile_id": 17}),
        (
            "PATCH",
            "/api/admin/profiles/17",
            {"label": "New", "system_prompt": "  Été\r\n日本語  "},
        ),
        ("PUT", "/api/admin/profiles/active", {"profile_ids": [1, 17]}),
    ]


PROFILE_OPERATIONS = [
    api_client.list_profiles,
    api_client.list_profile_slots,
    lambda: api_client.assign_profile_slot(
        3, {"expected_profile_id": None, "profile_id": 17}
    ),
    lambda: api_client.create_profile("New"),
    lambda: api_client.update_profile(17, {"model": "new"}),
    lambda: api_client.set_active_profiles([1, 17]),
]


@pytest.mark.parametrize("operation", PROFILE_OPERATIONS)
@pytest.mark.parametrize("status", [401, 404, 409, 422, 500, 503])
def test_profile_requests_preserve_http_errors(client_factory, operation, status):
    client_factory(
        lambda request: httpx.Response(status, json={"detail": "Test error"})
    )
    with pytest.raises(api_client.ApiError) as error:
        operation()
    assert error.value.status_code == status


@pytest.mark.parametrize("operation", PROFILE_OPERATIONS)
def test_profile_requests_require_admin_session(client_factory, operation):
    calls = []
    client_factory(lambda request: calls.append(request))
    api_client.st.session_state["admin_token"] = None
    with pytest.raises(api_client.ApiError) as error:
        operation()
    assert error.value.status_code == 401
    assert calls == []


@pytest.mark.parametrize("operation", PROFILE_OPERATIONS)
def test_profile_requests_preserve_network_errors(client_factory, operation):
    def handle(request):
        raise httpx.ConnectError("offline", request=request)

    client_factory(handle)
    with pytest.raises(httpx.ConnectError):
        operation()


def test_empty_profile_patch_is_not_sent(client_factory):
    calls = []
    client_factory(lambda request: calls.append(request))
    with pytest.raises(api_client.ApiError) as error:
        api_client.update_profile(17, {})
    assert error.value.status_code == 422
    assert calls == []


@pytest.mark.parametrize(
    "operation,method,path",
    [
        (
            lambda: api_client.list_documents("2", scope="own"),
            "GET",
            "/api/admin/rag/2/documents",
        ),
        (
            lambda: api_client.add_document("2", "guide.txt", b"Original", scope="own"),
            "POST",
            "/api/admin/rag/2/documents",
        ),
        (
            lambda: api_client.replace_document(
                "2", "old.txt", "new.txt", b"New", scope="own"
            ),
            "PUT",
            "/api/admin/rag/2/documents",
        ),
        (
            lambda: api_client.delete_document("2", "guide.txt", scope="own"),
            "DELETE",
            "/api/admin/rag/2/documents",
        ),
        (
            lambda: api_client.move_document("2", "old.txt", "new.txt", scope="own"),
            "POST",
            "/api/admin/rag/2/documents/move",
        ),
        (
            lambda: api_client.create_folder("2", "empty", scope="own"),
            "POST",
            "/api/admin/rag/2/folders",
        ),
        (
            lambda: api_client.delete_folder("2", "empty", scope="own"),
            "DELETE",
            "/api/admin/rag/2/folders",
        ),
        (
            lambda: api_client.trigger_reindex("2", scope="own"),
            "POST",
            "/api/admin/rag/2/reindex",
        ),
        (
            lambda: api_client.get_reindex_status("2", scope="own"),
            "GET",
            "/api/admin/rag/2/reindex/status",
        ),
        (
            lambda: api_client.get_corpus_info("2", scope="own"),
            "GET",
            "/api/admin/rag/2/corpus",
        ),
    ],
)
def test_own_corpus_requests_preserve_scope_and_admin_auth(
    client_factory, operation, method, path
):
    def handle(request):
        assert request.method == method
        assert request.url.path == path
        assert request.url.params["scope"] == "own"
        assert request.headers["Authorization"] == "Bearer ui-test-token"
        return httpx.Response(200, json={"ok": True})

    client_factory(handle)
    assert operation() == {"ok": True}


@pytest.mark.parametrize(
    "operation,method,path,body",
    [
        (api_client.list_corpora, "GET", "/api/admin/rag/corpora", None),
        (
            lambda: api_client.initialize_corpus("2"),
            "POST",
            "/api/admin/rag/2/corpus",
            None,
        ),
        (
            lambda: api_client.rename_corpus("2", "Own corpus"),
            "PATCH",
            "/api/admin/rag/2/corpus",
            {"display_name": "Own corpus"},
        ),
        (
            lambda: api_client.copy_corpus("2", 1, "Independent copy"),
            "POST",
            "/api/admin/rag/2/corpus/copy",
            {"source_owner_id": 1, "display_name": "Independent copy"},
        ),
    ],
)
def test_corpus_management_requests(client_factory, operation, method, path, body):
    def handle(request):
        assert request.method == method
        assert request.url.path == path
        assert request.headers["Authorization"] == "Bearer ui-test-token"
        if body is not None:
            assert json.loads(request.content) == body
        return httpx.Response(200, json={"ok": True})

    client_factory(handle)
    assert operation() == {"ok": True}
