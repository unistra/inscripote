import sqlite3
from contextlib import closing
from functools import partial

import pytest
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import StrictStr

from db import config_store
from main import app
from api.routes.config_admin import config_admin_router

client = TestClient(app)


@pytest.fixture
def gateway_catalog(monkeypatch):
    import api.routes.config_admin as router

    monkeypatch.setenv("API_URL", "https://gateway.test/prefix/v1/chat/completions")
    monkeypatch.setenv("API_KEY", "gateway-private-key")
    async_client = httpx.AsyncClient
    requests = []

    def install(handler):
        def handle(request):
            requests.append(request)
            assert request.headers["Authorization"] == "Bearer gateway-private-key"
            return handler(request)

        monkeypatch.setattr(
            router.httpx,
            "AsyncClient",
            lambda **kwargs: async_client(
                **kwargs, transport=httpx.MockTransport(handle), trust_env=False
            ),
        )
        return requests

    return install


def test_model_catalog_filters_modes_and_never_returns_gateway_metadata(
    admin_headers, gateway_catalog
):
    items = [
        {"model_name": "chat-b", "model_info": {"mode": "chat"}},
        {"model_name": "chat-a", "model_info": {"mode": " CHAT "}},
        {"model_name": "chat-b", "model_info": {"mode": "chat"}},
        {"model_name": "embedding", "model_info": {"mode": "embedding"}},
        {"model_name": "reranker", "mode": "rerank"},
        {"model_name": "completion-only", "mode": "completion"},
        {"model_name": "responses-only", "mode": "responses"},
        {"model_name": "speech", "model_info": {"mode": "audio_transcription"}},
        {"model_name": "unknown", "model_info": {}},
        {
            "model_name": "vllm",
            "model_info": {"mode": None, "litellm_provider": "hosted_vllm"},
        },
        {"model_name": "limits", "model_info": {"max_output_tokens": 100}},
        {"model_name": "chat-a", "litellm_params": {"api_key": "gateway-private-key"}},
        {"model_name": None},
        "invalid entry",
    ]
    requests = gateway_catalog(
        lambda request: httpx.Response(200, json={"data": items})
    )
    response = client.get("/api/admin/config/models", headers=admin_headers)
    assert response.status_code == 200
    assert response.json() == {"models": ["chat-a", "chat-b", "limits", "vllm"]}
    assert requests[0].url.path == "/prefix/v1/model/info"
    assert len(requests) == 1
    assert "gateway-private-key" not in response.text
    assert "litellm_params" not in response.text


@pytest.mark.parametrize("first", [403, 404, 503, "timeout", "invalid-json", "empty"])
def test_model_catalog_falls_back_to_openai_model_names(
    admin_headers, gateway_catalog, first
):
    def handle(request):
        if request.url.path.endswith("/model/info"):
            if first == "timeout":
                raise httpx.ReadTimeout("private diagnostic")
            if first == "invalid-json":
                return httpx.Response(200, content=b"not json")
            if first == "empty":
                return httpx.Response(200, json={"data": []})
            return httpx.Response(first)
        assert request.url.path == "/prefix/v1/models"
        return httpx.Response(
            200, json={"data": [{"id": "model-z"}, {"id": "model-a"}]}
        )

    requests = gateway_catalog(handle)
    response = client.get("/api/admin/config/models", headers=admin_headers)
    assert response.status_code == 200
    assert response.json() == {"models": ["model-a", "model-z"]}
    assert len(requests) == 2


def test_model_catalog_gateway_errors_do_not_expose_secrets(
    admin_headers, gateway_catalog
):
    gateway_catalog(
        lambda request: httpx.Response(403, json={"detail": "gateway-private-key"})
    )
    response = client.get("/api/admin/config/models", headers=admin_headers)
    assert response.status_code == 502
    assert response.json() == {"detail": "Gateway model catalog unavailable."}


@pytest.mark.parametrize(
    "authorization", [None, "Bearer wrong-token", "Bearer separate-chat-token"]
)
def test_model_catalog_requires_admin_before_contacting_gateway(
    admin_headers, gateway_catalog, authorization
):
    requests = gateway_catalog(
        lambda request: pytest.fail("Unauthenticated Gateway call")
    )
    headers = {"Authorization": authorization} if authorization else {}
    response = client.get("/api/admin/config/models", headers=headers)
    assert response.status_code == 401
    assert not requests


@pytest.mark.parametrize("setting", ["API_KEY", "API_URL"])
def test_model_catalog_missing_configuration_skips_gateway(
    admin_headers, gateway_catalog, monkeypatch, setting
):
    requests = gateway_catalog(lambda request: pytest.fail("Unconfigured Gateway call"))
    monkeypatch.delenv(setting)
    response = client.get("/api/admin/config/models", headers=admin_headers)
    assert response.status_code == 503
    assert not requests


@pytest.fixture
def admin_headers(monkeypatch):
    monkeypatch.setenv("ADMIN_API_TOKEN", "configuration-admin-token")
    return {"Authorization": "Bearer configuration-admin-token"}


def test_get_config_returns_only_saved_settings(admin_headers, monkeypatch):
    saved = config_store.get_config()
    monkeypatch.setenv("MODEL", "ignored-environment-model")
    monkeypatch.setenv("API_KEY", "private-test-api-key")

    response = client.get("/api/admin/config", headers=admin_headers)

    assert response.status_code == 200
    assert response.json() == saved
    assert "private-test-api-key" not in response.text
    assert "configuration-admin-token" not in response.text


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize(
    "authorization", [None, "Bearer wrong-token", "Basic token", "Bearer "]
)
def test_config_requires_admin(admin_headers, method, authorization):
    initial = config_store.get_config()
    headers = {} if authorization is None else {"Authorization": authorization}

    response = client.request(
        method, "/api/admin/config", headers=headers, json={"MODEL": "unauthorized"}
    )

    assert response.status_code == 401
    assert config_store.get_config() == initial
    assert "configuration-admin-token" not in response.text


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_chat_access_key_is_not_an_admin_token(admin_headers, monkeypatch, method):
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "separate-chat-token")

    response = client.request(
        method,
        "/api/admin/config",
        headers={"Authorization": "Bearer separate-chat-token"},
        json={"MODEL": "unauthorized"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "changes",
    [
        {"MODEL": "new-primary"},
        {"MODEL_2": "new-secondary"},
        {"MODEL_2": ""},
        {"RAG_SYSTEM_PROMPT": ""},
        {"RAG_SYSTEM_PROMPT": " \t\n"},
        {"RAG_SYSTEM_PROMPT_2": ""},
        {"RAG_SYSTEM_PROMPT_2": "  Été\n\tPrompt 'quoted'  "},
        {
            "MODEL": "primary",
            "MODEL_2": "secondary",
            "RAG_SYSTEM_PROMPT": "Premier prompt",
            "RAG_SYSTEM_PROMPT_2": "Second prompt",
        },
    ],
)
def test_patch_config_preserves_other_settings(admin_headers, config_db, changes):
    initial = config_store.get_config()

    response = client.patch("/api/admin/config", headers=admin_headers, json=changes)

    assert response.status_code == 200
    assert response.json() == {**initial, **changes}
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT id, model, system_prompt FROM profiles ORDER BY id"
        ).fetchall() == [
            (1, response.json()["MODEL"], response.json()["RAG_SYSTEM_PROMPT"]),
            (2, response.json()["MODEL_2"], response.json()["RAG_SYSTEM_PROMPT_2"]),
        ]
    assert (
        client.get("/api/admin/config", headers=admin_headers).json() == response.json()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"MODEL": ""},
        {"MODEL": " \t\n"},
        {"MODEL_2": " \t\n"},
        {"MODEL": "valid", "UNKNOWN": "private-rejected-value"},
        {"MODEL": "valid", "API_KEY": "private-rejected-value"},
        {"ADMIN_API_TOKEN": "private-rejected-value"},
        {"CHATBOT_ACCESS_KEY": "private-rejected-value"},
        {"CONFIG_DB_PATH": "private-rejected-value"},
    ],
)
def test_patch_config_rejects_invalid_changes_atomically(admin_headers, changes):
    initial = config_store.get_config()

    response = client.patch("/api/admin/config", headers=admin_headers, json=changes)

    assert response.status_code == 422
    assert config_store.get_config() == initial
    assert "private-rejected-value" not in response.text


@pytest.mark.parametrize(
    "key", ["MODEL", "MODEL_2", "RAG_SYSTEM_PROMPT", "RAG_SYSTEM_PROMPT_2"]
)
@pytest.mark.parametrize("value", [None, 12, True, [], {}])
def test_patch_config_requires_strict_strings(admin_headers, key, value):
    initial = config_store.get_config()

    response = client.patch(
        "/api/admin/config", headers=admin_headers, json={key: value}
    )

    assert response.status_code == 422
    assert config_store.get_config() == initial
    for error in response.json()["detail"]:
        assert set(error) == {"loc", "type", "msg"}
        assert error["loc"] == ["body", key]
        assert error["type"] == "string_type"
        assert error["msg"] == "Input should be a valid string"


@pytest.mark.parametrize("body", ["null", "[]", '"text"', "{invalid json"])
def test_patch_config_requires_a_json_object(admin_headers, body):
    initial = config_store.get_config()

    response = client.patch(
        "/api/admin/config",
        headers={**admin_headers, "Content-Type": "application/json"},
        content=body,
    )

    assert response.status_code == 422
    assert config_store.get_config() == initial


@pytest.mark.parametrize(
    "payload,field,error_type",
    [
        ({"MODEL": {"token": "sensitive-submitted-value"}}, "MODEL", "string_type"),
        ({"MODEL_2": ["sensitive-submitted-value"]}, "MODEL_2", "string_type"),
        (
            {"RAG_SYSTEM_PROMPT": {"nested": {"token": "sensitive-submitted-value"}}},
            "RAG_SYSTEM_PROMPT",
            "string_type",
        ),
        (
            {"RAG_SYSTEM_PROMPT_2": [{"API_KEY": "sensitive-submitted-value"}]},
            "RAG_SYSTEM_PROMPT_2",
            "string_type",
        ),
        (
            {"ADMIN_API_TOKEN": {"value": "sensitive-submitted-value"}},
            "ADMIN_API_TOKEN",
            "string_type",
        ),
        ([{"MODEL": "sensitive-submitted-value"}], None, "dict_type"),
        ("sensitive-submitted-value", None, "dict_type"),
    ],
)
def test_patch_validation_does_not_echo_sensitive_inputs(
    admin_headers, payload, field, error_type
):
    initial = config_store.get_config()

    response = client.patch("/api/admin/config", headers=admin_headers, json=payload)

    assert response.status_code == 422
    assert "sensitive-submitted-value" not in response.text
    errors = response.json()["detail"]
    assert len(errors) == 1
    assert set(errors[0]) == {"loc", "type", "msg"}
    assert errors[0]["loc"] == (["body", field] if field else ["body"])
    assert errors[0]["type"] == error_type
    assert errors[0]["msg"]
    assert config_store.get_config() == initial


def test_invalid_json_does_not_echo_sensitive_input(admin_headers):
    response = client.patch(
        "/api/admin/config",
        headers={**admin_headers, "Content-Type": "application/json"},
        content='{"MODEL": "sensitive-submitted-value"',
    )

    assert response.status_code == 422
    assert "sensitive-submitted-value" not in response.text
    error = response.json()["detail"][0]
    assert set(error) == {"loc", "type", "msg"}
    assert error["loc"][0] == "body"
    assert error["type"] == "json_invalid"
    assert error["msg"] == "JSON decode error"


def test_other_routes_keep_default_validation_errors(admin_headers):
    other_app = FastAPI()
    other_app.include_router(config_admin_router)

    @other_app.post("/other")
    async def other_route(body: dict[str, StrictStr]):
        return body

    other_client = TestClient(other_app)
    payload = {"MODEL": {"nested": "value"}}
    response = other_client.post("/other", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["input"] == {"nested": "value"}

    config_response = other_client.patch(
        "/api/admin/config", headers=admin_headers, json=payload
    )
    assert config_response.status_code == 422
    assert "input" not in config_response.json()["detail"][0]


def test_patch_config_rolls_back_storage_failure(admin_headers, config_db):
    initial = config_store.get_config()
    with closing(sqlite3.connect(config_db)) as connection:
        connection.execute(
            "CREATE TRIGGER reject_prompt BEFORE UPDATE OF system_prompt ON profiles "
            "WHEN NEW.id = 1 "
            "BEGIN SELECT RAISE(ABORT, 'private SQLite diagnostic'); END"
        )

    response = client.patch(
        "/api/admin/config",
        headers=admin_headers,
        json={"MODEL": "new-model", "RAG_SYSTEM_PROMPT": "new-prompt"},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert config_store.get_config() == initial


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize(
    "state", ["absent", "deleted", "empty-file", "missing-table", "empty-table"]
)
def test_config_recovers_absent_storage(
    admin_headers, config_db, monkeypatch, tmp_path, method, state
):
    initial = {
        "MODEL": "environment-primary",
        "MODEL_2": "environment-secondary",
        "RAG_SYSTEM_PROMPT": "environment-prompt",
        "RAG_SYSTEM_PROMPT_2": "environment-prompt-2",
    }
    for key, value in initial.items():
        monkeypatch.setenv(key, value)
    db_path = config_db
    if state == "absent":
        db_path = tmp_path / "new-directory" / "missing.sqlite3"
    elif state in ("deleted", "empty-file"):
        db_path.unlink()
        if state == "empty-file":
            db_path.touch()
    else:
        with closing(sqlite3.connect(db_path)) as connection, connection:
            connection.execute(
                "DROP TABLE profiles"
                if state == "missing-table"
                else "DELETE FROM profiles"
            )
    monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))

    response = client.request(
        method, "/api/admin/config", headers=admin_headers, json={"MODEL": "new-model"}
    )

    expected = initial if method == "GET" else {**initial, "MODEL": "new-model"}
    assert response.status_code == 200
    assert response.json() == expected
    assert db_path.is_file()
    assert config_store.get_config(db_path) == expected
    if method == "PATCH":
        with closing(sqlite3.connect(db_path)) as connection:
            assert connection.execute(
                "SELECT model FROM profiles WHERE id = 1"
            ).fetchone() == ("new-model",)


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_config_rejects_inconsistent_storage(admin_headers, config_db, method):
    initial_model = config_store.get_config()["MODEL"]
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            "UPDATE profiles SET system_prompt = ? WHERE id = 2",
            (b"private stored value",),
        )

    response = client.request(
        method, "/api/admin/config", headers=admin_headers, json={"MODEL": "new-model"}
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "private stored value" not in response.text
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT model FROM profiles WHERE id = 1"
        ).fetchone() == (initial_model,)


@pytest.mark.parametrize("value", ["new-secondary", ""])
def test_config_missing_key_falls_back_and_can_be_saved(
    admin_headers, config_db, monkeypatch, value
):
    initial = config_store.get_config()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("UPDATE profiles SET model = NULL WHERE id = 2")
    monkeypatch.setenv("MODEL_2", "environment-secondary")

    response = client.get("/api/admin/config", headers=admin_headers)
    assert response.status_code == 200
    assert response.json() == {**initial, "MODEL_2": "environment-secondary"}
    response = client.patch(
        "/api/admin/config",
        headers=admin_headers,
        json={"MODEL_2": value, "RAG_SYSTEM_PROMPT": "  Été\r\n次  "},
    )
    expected = {**initial, "MODEL_2": value, "RAG_SYSTEM_PROMPT": "  Été\r\n次  "}
    assert response.status_code == 200
    assert response.json() == expected
    monkeypatch.setenv("MODEL_2", "changed-environment")
    assert config_store.get_config(config_db) == expected
    assert client.get("/api/admin/config", headers=admin_headers).json() == expected
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT model FROM profiles WHERE id = 2"
        ).fetchone() == (value,)


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize("state", ["corrupt", "incompatible", "inaccessible"])
def test_config_storage_failures_are_not_hidden(
    admin_headers, monkeypatch, tmp_path, method, state
):
    db_path = tmp_path / "broken.sqlite3"
    if state == "corrupt":
        db_path.write_bytes(b"private corrupt database content")
    elif state == "incompatible":
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute("CREATE TABLE configuration (key TEXT, value TEXT)")
            connection.execute(
                "INSERT INTO configuration VALUES (?, ?)",
                ("MODEL", "private stored value"),
            )
            connection.commit()
    else:
        db_path.mkdir()
    before = db_path.read_bytes() if db_path.is_file() else None
    monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))

    response = client.request(
        method, "/api/admin/config", headers=admin_headers, json={"MODEL": "new-model"}
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert str(db_path) not in response.text
    if before is not None:
        assert db_path.read_bytes() == before
    else:
        assert db_path.is_dir()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_locked_config_database_returns_503(
    admin_headers, config_db, monkeypatch, method
):
    initial = config_store.get_config()
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0.01))
    with closing(sqlite3.connect(config_db)) as locked:
        locked.execute("BEGIN EXCLUSIVE")
        try:
            response = client.request(
                method,
                "/api/admin/config",
                headers=admin_headers,
                json={"MODEL": "new-model"},
            )
        finally:
            locked.rollback()

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Configuration storage temporarily unavailable."
    }
    assert config_store.get_config() == initial


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("embedding", ["bge-m3", "nomic"]), ("rerank", ["bge-reranker"])],
)
def test_rag_catalog_uses_gateway_base_and_explicit_modes(
    admin_headers, gateway_catalog, monkeypatch, mode, expected
):
    monkeypatch.setenv("API_BASE", "https://rag.test/prefix")
    entries = [
        {
            "model_name": "nomic",
            "model_info": {"mode": "embedding", "output_vector_size": 768},
        },
        {"id": "bge-m3", "mode": "embedding"},
        {"id": "bge-m3", "mode": "embedding"},
        {"model_name": "bge-reranker", "model_info": {"mode": "rerank"}},
        {"id": "unclassified"},
        {"id": "chat-only", "mode": "chat"},
    ]
    requests = gateway_catalog(lambda _: httpx.Response(200, json={"data": entries}))

    response = client.get(
        "/api/admin/config/rag-models", headers=admin_headers, params={"mode": mode}
    )

    assert response.status_code == 200
    assert response.json() == {"models": expected}
    assert [str(request.url) for request in requests] == [
        "https://rag.test/prefix/model/info"
    ]


def test_rag_catalog_uses_models_fallback_without_including_unclassified_names(
    admin_headers, gateway_catalog, monkeypatch
):
    monkeypatch.setenv("API_BASE", "https://rag.test/prefix/v1/")

    def respond(request):
        if request.url.path.endswith("/model/info"):
            return httpx.Response(403)
        return httpx.Response(
            200,
            json={"data": [{"id": "legacy"}, {"id": "ranker", "mode": "rerank"}]},
        )

    requests = gateway_catalog(respond)
    response = client.get(
        "/api/admin/config/rag-models?mode=rerank", headers=admin_headers
    )

    assert response.json() == {"models": ["ranker"]}
    assert [request.url.path for request in requests] == [
        "/prefix/v1/model/info",
        "/prefix/v1/models",
    ]
