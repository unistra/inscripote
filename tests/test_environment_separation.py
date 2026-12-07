"""Compose checks and client tests with a simulated backend; no Docker isolation proof."""

import importlib.util
import json
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import httpx
import pytest
import yaml
from dotenv import dotenv_values

from db import config_store

ROOT = Path(__file__).resolve().parent.parent
SERVICE_PAIRS = [("streamlit", "chatbot")]
STORAGE_KEYS = [
    "CONFIG_DB_PATH",
    "LANCEDB_PATH",
    "RAG_DOCS_DIR",
    "RAG_DOCS_DIR_2",
    "LOG_DIR",
]


@pytest.fixture
def compose():
    # Parse the YAML only: never resolve the real env_file with Docker Compose.
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


@pytest.fixture
def shared_environment(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CONFIG_DB_PATH=./config/config.sqlite3\n"
        "LANCEDB_PATH=./lancedb\n"
        "RAG_DOCS_DIR=./documents\n"
        "RAG_DOCS_DIR_2=\n"
        "LOG_DIR=./logs\n"
        "FASTAPI_URL=http://unused.invalid:9999\n"
        "CHATBOT_PROXY_URL=http://127.0.0.1:8000/api/chat\n",
        encoding="utf-8",
    )
    return dict(dotenv_values(env_file, interpolate=False))


def _environment(compose, service_name, shared):
    """Merge the simulated common env_file and the current Compose overrides."""
    service = compose["services"][service_name]
    assert service["env_file"] == [".env"], "Update the simulated env_file fixture."
    overrides = service.get("environment", {})
    if isinstance(overrides, list):
        overrides = dict(entry.split("=", 1) for entry in overrides)
    return {**shared, **overrides}


@pytest.mark.parametrize("streamlit_service,backend", SERVICE_PAIRS)
def test_compose_streamlit_targets_its_backend(
    compose, shared_environment, streamlit_service, backend
):
    """Static wiring check, without starting either service."""
    environment = _environment(compose, streamlit_service, shared_environment)
    url = urlsplit(environment["FASTAPI_URL"])

    assert url.scheme == "http"
    assert url.hostname == backend
    assert url.port == int(compose["services"][backend]["ports"][0].split(":")[-1])
    assert backend in compose["services"][streamlit_service]["depends_on"]


@pytest.mark.parametrize("key", STORAGE_KEYS)
def test_compose_storage_paths_use_named_volumes(compose, shared_environment, key):
    """Static persistence check with a secondary corpus enabled."""
    shared = {**shared_environment, "RAG_DOCS_DIR_2": "./documents2"}
    environment = _environment(compose, "chatbot", shared)
    path = PurePosixPath("/app") / environment[key]
    mounts = [
        source
        for source, target in (
            mount.split(":", 1) for mount in compose["services"]["chatbot"]["volumes"]
        )
        if path.is_relative_to(PurePosixPath(target))
    ]
    assert len(mounts) == 1, f"chatbot: {key}={path} needs one persistent mount"
    assert mounts[0] in compose["volumes"], f"{key}={path} uses an undeclared volume"


@pytest.mark.parametrize("streamlit_service,backend", SERVICE_PAIRS)
@pytest.mark.parametrize("secondary_corpus", ["", "./documents2"])
def test_compose_secondary_profile_agrees_between_ui_and_backend(
    compose, shared_environment, streamlit_service, backend, secondary_corpus
):
    """Static check of the flag used by Documents RAG to display profile 2."""
    shared = {**shared_environment, "RAG_DOCS_DIR_2": secondary_corpus}
    ui = _environment(compose, streamlit_service, shared)
    api = _environment(compose, backend, shared)

    assert bool(ui["RAG_DOCS_DIR_2"]) == bool(api["RAG_DOCS_DIR_2"]), (
        f"{streamlit_service} and {backend} disagree on secondary corpus availability"
    )


@pytest.mark.parametrize("backend", ["chatbot"])
def test_compose_local_widget_routes_to_its_backend(
    compose, shared_environment, backend
):
    """Static browser URL check for the simulated localhost deployment."""
    environment = _environment(compose, backend, shared_environment)
    url = urlsplit(environment["CHATBOT_PROXY_URL"])
    published_port = int(compose["services"][backend]["ports"][0].split(":")[-2])

    assert url.path == "/api/chat"
    assert not url.netloc or (
        url.hostname in ("localhost", "127.0.0.1") and url.port == published_port
    ), f"{backend}: widget URL {url.geturl()} does not target port {published_port}"


def _load_client_module(monkeypatch, service, environment):
    # Separate imports model separate Streamlit processes and their URL snapshots.
    monkeypatch.setenv("FASTAPI_URL", environment["FASTAPI_URL"])
    name = "_environment_api_client_" + service.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, ROOT / "utils/api_client.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_client_routes_all_operations_to_its_simulated_backend(
    compose, shared_environment, monkeypatch, tmp_path
):
    """Exercise real client URL resolution and SQLite; the HTTP backend is simulated."""
    service, backend = SERVICE_PAIRS[0]
    monkeypatch.setenv("CHATBOT_ACCESS_KEY", "simulated-chat-key")
    monkeypatch.setenv("CHATBOT_PROXY_URL", shared_environment["CHATBOT_PROXY_URL"])
    for key, value in {
        "MODEL": "seed-model",
        "MODEL_2": "",
        "RAG_SYSTEM_PROMPT": "",
        "RAG_SYSTEM_PROMPT_2": "",
    }.items():
        monkeypatch.setenv(key, value)
    database = tmp_path / f"{backend}.sqlite3"
    config_store.initialize_database(database)
    module = _load_client_module(
        monkeypatch, service, _environment(compose, service, shared_environment)
    )
    monkeypatch.setattr(
        module.st, "session_state", {"admin_token": "simulated-admin-token"}
    )
    requests = []

    def handle(request):
        host = request.url.host
        path = request.url.path
        requests.append((host, request.method, path))
        assert host == backend, f"Unexpected backend: {host}"
        expected_token = (
            "simulated-chat-key" if path == "/api/chat" else "simulated-admin-token"
        )
        assert request.headers["Authorization"] == f"Bearer {expected_token}"
        if path == "/api/admin/config":
            if request.method == "PATCH":
                data = config_store.update_configs(
                    json.loads(request.content), database
                )
            else:
                data = config_store.get_config(database)
            return httpx.Response(200, json=data)
        if path == "/api/chat":
            return httpx.Response(
                200, json={"choices": [{"message": {"content": host}}]}
            )
        if path.endswith("/download"):
            return httpx.Response(200, content=host.encode())
        return httpx.Response(200, json={"backend": host})

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda self, request: transport.handle_request(request),
    )
    client = module._get_client()
    try:
        expected_url = _environment(compose, service, shared_environment)["FASTAPI_URL"]
        assert str(client.base_url).rstrip("/") == expected_url.rstrip("/")
        assert module._get_client() is client
        assert module.verify_token("simulated-admin-token")
        assert module.list_logs() == {"backend": backend}
        assert module.download_log("2026-01-01") == backend.encode()
        for profile in ("1", "2"):
            prefix = f"/api/admin/rag/{profile}"
            operations = [
                (
                    "GET",
                    prefix + "/documents",
                    lambda: module.list_documents(profile),
                ),
                (
                    "POST",
                    prefix + "/documents",
                    lambda: module.add_document(profile, "a.txt", b"a"),
                ),
                (
                    "PUT",
                    prefix + "/documents",
                    lambda: module.replace_document(profile, "a.txt", "b.txt", b"b"),
                ),
                (
                    "DELETE",
                    prefix + "/documents",
                    lambda: module.delete_document(profile, "b.txt"),
                ),
                (
                    "POST",
                    prefix + "/reindex",
                    lambda: module.trigger_reindex(profile),
                ),
                (
                    "GET",
                    prefix + "/reindex/status",
                    lambda: module.get_reindex_status(profile),
                ),
            ]
            for method, path, operation in operations:
                start = len(requests)
                assert operation() == {"backend": backend}
                assert requests[start:] == [(backend, method, path)]
            assert (
                module.send_chat([{"role": "user", "content": "Question"}], profile)
                == backend
            )
            assert requests[-2:] == [
                (backend, "GET", "/api/admin/verify"),
                (backend, "POST", "/api/chat"),
            ]
        result = module.update_config({"MODEL": backend + "-model"})
        assert result == module.get_config()
        assert result["MODEL"] == backend + "-model"
        assert module.get_config()["MODEL"] == backend + "-model"
        assert config_store.get_config(database)["MODEL"] == backend + "-model"
    finally:
        client.close()
        module._get_client.clear()
