import importlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import dotenv
import pytest
from fastapi.testclient import TestClient

import core.rag
from db import config_store


@pytest.mark.parametrize("rag_enabled", [False, True])
@pytest.mark.parametrize("maximum", [None, 1, 2, 5])
def test_startup_seeds_sqlite_after_dotenv_before_rag(
    tmp_path, monkeypatch, rag_enabled, maximum
):
    db_path = tmp_path / "startup" / "config.sqlite3"
    events = []
    initial = {
        "MODEL": "dotenv-model-1",
        "MODEL_2": "dotenv-model-2",
        "RAG_SYSTEM_PROMPT": "dotenv-prompt-1",
        "RAG_SYSTEM_PROMPT_2": "dotenv-prompt-2",
    }
    environment = {
        **initial,
        "API_BASE": "http://test.local",
        "RAG_EMBEDDING_MODEL": "test-embedding",
    }
    monkeypatch.setenv("ADMIN_API_TOKEN", "startup-admin-token")

    def load_dotenv():
        events.append("dotenv")
        monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))
        monkeypatch.setenv("RAG_MODE", str(rag_enabled).lower())
        monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path / "docs1"))
        monkeypatch.setenv("RAG_DOCS_DIR_2", str(tmp_path / "docs2"))
        if maximum is None:
            monkeypatch.delenv("MAX_PROFILES", raising=False)
        else:
            monkeypatch.setenv("MAX_PROFILES", str(maximum))
        for key, value in environment.items():
            monkeypatch.setenv(key, value)

    initialize = config_store.initialize_database

    def initialize_database(**kwargs):
        events.append("sqlite")
        initialize(**kwargs)
        assert config_store.get_config() == initial

    def recover(profil):
        events.append(f"recover-{profil}")

    def bootstrap(profil, docs_dir):
        assert config_store.get_config() == initial
        events.append(f"bootstrap-{profil}")

    def cleanup(profil):
        events.append(f"cleanup-{profil}")

    def process_pending():
        events.append("process-pending")

    def preload():
        assert config_store.get_config() == initial
        events.append("preload")

    monkeypatch.setattr(dotenv, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config_store, "initialize_database", initialize_database)
    if rag_enabled:
        # Pré-importe la chaîne réelle (api.routes.rag_admin → core.rag.*)
        # avant les stubs, pour que le runpy ci-dessous ne dépende pas de
        # l'ordre de collecte des fichiers de tests.
        importlib.import_module("api.routes.rag_admin")
    # La ré-exécution de main importe les sous-modules core.rag.* : stubber
    # les attributs du paquet (les from-imports les consultent en premier)
    # ET les entrées sys.modules (imports directs du sous-module), pour que
    # les imports réels faits pendant la collecte ne fuient pas dans le run.
    search_stub = SimpleNamespace(
        RAG_DOCS_DIR="docs1", RAG_DOCS_DIR_2="docs2", preload=preload
    )
    index_stub = SimpleNamespace(
        bootstrap_if_needed=bootstrap,
        cleanup_old_tables=cleanup,
        process_pending_deletions=process_pending,
        LANCEDB_PATH=str(tmp_path / "lancedb"),
    )
    admin_stub = SimpleNamespace(recover_orphaned_status=recover)
    monkeypatch.setattr(core.rag, "search", search_stub, raising=False)
    monkeypatch.setattr(core.rag, "index", index_stub, raising=False)
    monkeypatch.setattr(core.rag, "admin", admin_stub, raising=False)
    monkeypatch.setitem(sys.modules, "core.rag.search", search_stub)
    monkeypatch.setitem(sys.modules, "core.rag.index", index_stub)
    monkeypatch.setitem(sys.modules, "core.rag.admin", admin_stub)
    expected = ["dotenv", "sqlite"]
    if rag_enabled:
        expected += [
            "recover-1",
            "recover-2",
            "bootstrap-1",
            *([] if maximum == 1 else ["bootstrap-2"]),
            "process-pending",
            "cleanup-1",
            "cleanup-2",
            "preload",
        ]
    main_path = Path(__file__).parent.parent / "main.py"

    namespace = runpy.run_path(str(main_path))

    assert events == expected
    assert db_path.is_file()
    paths = {route.path for route in namespace["app"].routes}
    rag_paths = {
        "/api/admin/rag/{profil}/documents",
        "/api/admin/rag/{profil}/documents/{filename}",
        "/api/admin/rag/{profil}/documents/move",
        "/api/admin/rag/{profil}/folders",
        "/api/admin/rag/{profil}/reindex",
        "/api/admin/rag/{profil}/reindex/status",
        "/api/admin/rag/corpora",
        "/api/admin/rag/{profil}/corpus",
        "/api/admin/rag/{profil}/corpus/copy",
    }
    assert {path for path in paths if path.startswith("/api/admin/rag")} == (
        rag_paths if rag_enabled else set()
    )
    assert "/api/admin/config" in paths
    assert "/api/chat" in paths
    client = TestClient(namespace["app"])
    response = client.get(
        "/api/admin/verify",
        headers={"Authorization": "Bearer startup-admin-token"},
    )
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "rag_mode": rag_enabled,
        "public_page_editable": namespace["INDEX_TEMPLATE_FILE"] == "index.j2",
    }
    headers = {"Authorization": "Bearer startup-admin-token"}
    state = client.get("/api/admin/profiles/slots", headers=headers).json()
    active = [1] if maximum == 1 else [1, 2]
    capacity = 2 if maximum is None else maximum
    assert state["max_profiles"] == capacity
    assert state["required_profile_ids"] == active
    assert [p["id"] for p in state["profiles"] if p["is_active"]] == active
    assert [s["profile_id"] for s in state["slots"]] == (
        active + [None] * (capacity - len(active))
    )
    assert len(state["profiles"]) == 2
    if maximum == 1:
        response = client.post(
            "/api/chat?type=2",
            headers={"Authorization": f"Bearer {namespace['CHATBOT_ACCESS_KEY']}"},
            json={"messages": [{"role": "user", "content": "Question"}]},
        )
        assert response.status_code == 404

    environment.update({key: "changed-environment" for key in environment})
    events.clear()

    runpy.run_path(str(main_path))

    assert events == expected
    assert config_store.get_config() == initial
    assert client.get("/api/admin/profiles/slots", headers=headers).json() == state


def test_capacity_changes_survive_process_restarts_without_losing_settings(tmp_path):
    script = """
import json
import os
from dataclasses import asdict
import dotenv
dotenv.load_dotenv = lambda: False
import main
from db import config_store

if os.environ.get('CREATE_PROFILE'):
    config_store.update_configs({'MODEL': 'saved-primary', 'MODEL_2': 'saved-secondary'})
    profile = config_store.create_profile('Saved dynamic profile', source_profile_id=2)
    config_store.assign_profile_slot(3, None, profile_id=profile.id)
print(json.dumps({
    'profiles': [asdict(p) for p in config_store.list_profiles()],
    'slots': [asdict(s) for s in config_store.get_profile_slots()[1]],
    'config': config_store.get_config(),
}))
"""
    environment = {
        "API_KEY": "restart-dummy-key",
        "API_URL": "https://unused.invalid/chat/completions",
        "CHATBOT_ACCESS_KEY": "restart-chat-key",
        "ADMIN_API_TOKEN": "restart-admin-key",
        "INDEX_TEMPLATE_FILE": "inscripote.j2",
        "RAG_MODE": "false",
        "CONFIG_DB_PATH": str(tmp_path / "config.sqlite3"),
        "RAG_DOCS_DIR": str(tmp_path / "documents"),
        "LANCEDB_PATH": str(tmp_path / "indexes"),
        "LOG_DIR": str(tmp_path / "logs"),
        "MODEL": "environment-primary",
        "MODEL_2": "environment-secondary",
    }

    def restart(maximum, *, create=False):
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parent.parent,
            env={
                **environment,
                "MAX_PROFILES": str(maximum),
                **({"CREATE_PROFILE": "true"} if create else {}),
            },
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)

    saved = restart(4, create=True)
    reduced = restart(1)
    assert [p["id"] for p in reduced["profiles"] if p["is_active"]] == [1]
    assert reduced["config"] == saved["config"]
    assert reduced["profiles"] == [
        {**profile, "is_active": profile["id"] == 1} for profile in saved["profiles"]
    ]
    assert restart(1) == reduced
    restored = restart(4)
    assert restored["config"] == saved["config"]
    assert restored["profiles"] == [
        {**profile, "is_active": profile["id"] in (1, 2)}
        for profile in saved["profiles"]
    ]
    assert [slot["profile_id"] for slot in restored["slots"]] == [1, 2, None, None]
    assert not (tmp_path / "documents").exists()
    assert not (tmp_path / "indexes").exists()


def test_disabled_rag_starts_without_rag_imports_or_resources(tmp_path):
    script = """
import importlib.abc
import os
import sys
from pathlib import Path
import dotenv

dotenv.load_dotenv = lambda: False

class NoRagImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname.split('.')[0] in {'agno', 'lancedb', 'cohere'}
            or fullname == 'core.rag'
            or fullname.startswith('core.rag.')
            or fullname == 'api.routes.rag_admin'
        ):
            raise AssertionError(f'Unexpected RAG import: {fullname}')

sys.meta_path.insert(0, NoRagImports())
import main
from fastapi.testclient import TestClient

assert main.RAG_MODE is False
assert not any(route.path.startswith('/api/admin/rag') for route in main.app.routes)
with TestClient(main.app) as client:
    for token in (None, 'wrong-token'):
        headers = {} if token is None else {'Authorization': f'Bearer {token}'}
        response = client.get('/api/admin/verify', headers=headers)
        assert response.status_code == 401
        assert 'rag_mode' not in response.json()
    headers = {'Authorization': 'Bearer isolated-admin-token'}
    assert client.get('/api/admin/verify', headers=headers).json() == {'status': 'ok', 'rag_mode': False, 'public_page_editable': main.INDEX_TEMPLATE_FILE == 'index.j2'}
    for method, path in (
        ('GET', '/api/admin/rag/1/documents'),
        ('POST', '/api/admin/rag/1/documents'),
        ('PUT', '/api/admin/rag/1/documents'),
        ('DELETE', '/api/admin/rag/1/documents'),
        ('POST', '/api/admin/rag/1/reindex'),
        ('GET', '/api/admin/rag/1/reindex/status'),
    ):
        assert client.request(method, path, headers=headers).status_code == 404
    response = client.get('/api/admin/config', headers=headers)
    assert response.status_code == 200
    saved = response.json()
    response = client.patch('/api/admin/config', headers=headers, json={'MODEL': 'proxy-model'})
    assert response.status_code == 200
    assert response.json() == {**saved, 'MODEL': 'proxy-model'}
    response = client.post('/api/admin/profiles', headers=headers, json={'label': 'Inactive RAG profile'})
    assert response.status_code == 201
    profile_id = response.json()['id']
    response = client.patch(f'/api/admin/profiles/{profile_id}', headers=headers, json={'rag_context_profile_id': profile_id})
    assert response.status_code == 200
    assert response.json()['rag_context_profile_id'] == profile_id
    assert client.get(f'/api/admin/rag/{profile_id}/documents', headers=headers).status_code == 404
assert not Path(os.environ['RAG_DOCS_DIR']).exists()
assert not Path(os.environ['LANCEDB_PATH']).exists()
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parent.parent,
        env={
            "RAG_MODE": "false",
            "API_KEY": "isolated-llm-key",
            "MODEL": "isolated-chat-model",
            "API_URL": "https://llm.invalid/chat/completions",
            "CHATBOT_ACCESS_KEY": "isolated-chat-key",
            "ADMIN_API_TOKEN": "isolated-admin-token",
            "INDEX_TEMPLATE_FILE": "inscripote.j2",
            "CONFIG_DB_PATH": str(tmp_path / "config.sqlite3"),
            "RAG_DOCS_DIR": str(tmp_path / "documents"),
            "LANCEDB_PATH": str(tmp_path / "lancedb"),
            "RAG_EMBEDDING_DIMENSIONS": "unused-invalid-value",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_startup_loads_env_file_before_module_initialization(tmp_path):
    # Isolated startup: the required values exist only in a .env file that
    # main.py's own load_dotenv() call must read, before the settings check
    # and the core.rag module-level reads. The wrapper only redirects the
    # discovery path to the temporary file (the repository .env stays
    # untouched) and never loads anything by itself; cwd stays at the repo
    # root for the relative static/ lookups.
    repo_root = Path(__file__).resolve().parent.parent
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            (
                "API_KEY=file-llm-key",
                "API_URL=https://file.local/chat/completions",
                "API_BASE=http://file-gateway.local",
                "CHATBOT_ACCESS_KEY=file-chat-key",
                "ADMIN_API_TOKEN=file-admin-token",
                "INDEX_TEMPLATE_FILE=inscripote.j2",
                "MODEL=file-model",
                "RAG_MODE=true",
                "RAG_EMBEDDING_MODEL=file-embedding",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    script = f"""
import os
import runpy
import sys

sys.path.insert(0, {str(repo_root)!r})
for name in (
    "API_KEY",
    "API_URL",
    "API_BASE",
    "CHATBOT_ACCESS_KEY",
    "ADMIN_API_TOKEN",
    "RAG_MODE",
    "PYTHON_DOTENV_DISABLED",
):
    assert name not in os.environ, name + " inherited from the parent environment"

import dotenv

_real_load_dotenv = dotenv.load_dotenv


def _redirected_load_dotenv(*args, **kwargs):
    return _real_load_dotenv(dotenv_path={str(env_file)!r}, *args, **kwargs)


dotenv.load_dotenv = _redirected_load_dotenv

namespace = runpy.run_path({str(repo_root / "main.py")!r})

assert namespace["RAG_MODE"] is True
assert namespace["CHATBOT_ACCESS_KEY"] == "file-chat-key"
import core.rag.index as rag_index

assert rag_index.API_KEY == "file-llm-key"
assert rag_index.API_BASE == "http://file-gateway.local"
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env={
            "CONFIG_DB_PATH": str(tmp_path / "config.sqlite3"),
            "RAG_DOCS_DIR": str(tmp_path / "documents"),
            "RAG_DOCS_DIR_2": str(tmp_path / "documents2"),
            "LANCEDB_PATH": str(tmp_path / "lancedb"),
            "LOG_DIR": str(tmp_path / "logs"),
            "MAX_PROFILES": "2",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("environment", "missing"),
    [
        ({"MODEL": " "}, "MODEL"),
        ({"MODEL": "chat", "RAG_MODE": "true", "API_BASE": " "}, "API_BASE"),
        ({"MODEL": "chat", "RAG_MODE": "true"}, "RAG_EMBEDDING_MODEL"),
    ],
)
def test_startup_rejects_missing_settings_without_saving_them(
    tmp_path, monkeypatch, environment, missing
):
    db_path = tmp_path / "fresh.sqlite3"
    monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))
    monkeypatch.setenv("API_BASE", "http://test.local")
    for name in ("RAG_EMBEDDING_MODEL", "RAG_RERANKER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError, match=missing):
        runpy.run_path(str(Path(__file__).parent.parent / "main.py"))

    monkeypatch.setenv("MODEL", "corrected-chat")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "corrected-embedding")
    monkeypatch.setenv("RAG_RERANKER_MODEL", "corrected-reranker")
    config_store.initialize_database(validate_startup=True)
    assert config_store.get_config()["MODEL"] == "corrected-chat"


def test_proxy_install_can_configure_its_first_embedding_model_later(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CONFIG_DB_PATH", str(tmp_path / "proxy.sqlite3"))
    monkeypatch.setenv("MODEL", "initial-chat")
    monkeypatch.delenv("MODEL_2", raising=False)
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("RAG_RERANKER_MODEL", raising=False)
    config_store.initialize_database(validate_startup=True)
    config_store.update_config("MODEL", "saved-chat")

    monkeypatch.delenv("MODEL")
    monkeypatch.setenv("RAG_MODE", "true")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "first-embedding")
    config_store.initialize_database(validate_startup=True)
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "other-embedding")
    config_store.initialize_database(validate_startup=True)

    from core.profiles import resolve_chat_profile

    assert resolve_chat_profile("2").model == "saved-chat"
    assert config_store.get_embedding_settings().model == "first-embedding"
    assert not config_store.get_profile(1).reranker.enabled
    assert config_store.get_profile(1).reranker.model == ""


@pytest.mark.parametrize(
    ("configured", "expected"), [(None, "index.j2"), ("inscripote.j2", "inscripote.j2")]
)
def test_startup_selects_default_or_explicit_public_template(
    monkeypatch, configured, expected
):
    if configured is None:
        monkeypatch.delenv("INDEX_TEMPLATE_FILE", raising=False)
    else:
        monkeypatch.setenv("INDEX_TEMPLATE_FILE", configured)

    namespace = runpy.run_path(str(Path(__file__).parent.parent / "main.py"))
    assert namespace["INDEX_TEMPLATE_FILE"] == expected
    with TestClient(namespace["app"]) as client:
        response = client.get(
            "/api/admin/verify",
            headers={"Authorization": f"Bearer {os.environ['ADMIN_API_TOKEN']}"},
        )
    assert response.json()["public_page_editable"] is (expected == "index.j2")


@pytest.mark.parametrize("filename", ["", "missing.j2", "static/index.j2"])
def test_startup_rejects_invalid_public_template(monkeypatch, filename):
    monkeypatch.setenv("INDEX_TEMPLATE_FILE", filename)

    with pytest.raises(RuntimeError, match="INDEX_TEMPLATE_FILE"):
        runpy.run_path(str(Path(__file__).parent.parent / "main.py"))
