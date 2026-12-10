import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from db import config_store

# Dummy values so `main` imports without a .env file (CI has none).
os.environ.setdefault("API_KEY", "test-api-key")
os.environ.setdefault("API_URL", "http://test.local/api/chat")
os.environ.setdefault("MODEL", "test-model")
os.environ.setdefault("API_BASE", "http://test.local")
os.environ.setdefault("RAG_EMBEDDING_MODEL", "test-embedding")
os.environ.setdefault("CHATBOT_ACCESS_KEY", "test-access-key")
os.environ.setdefault("ADMIN_API_TOKEN", "test-admin-token")
os.environ.setdefault("INDEX_TEMPLATE_FILE", "inscripote.j2")
os.environ.setdefault("RAG_MODE", "false")
# Keep tests hermetic: the rewriting path has dedicated tests and would
# otherwise hit the LLM-fallback branch in the context-injection tests.
os.environ.setdefault("RAG_REWRITE_QUERY", "false")


def pytest_configure(config):
    # Collection imports main before fixtures run, so isolate its startup too.
    directory = TemporaryDirectory(prefix="chatbot-tests-")
    config.add_cleanup(directory.cleanup)
    os.environ["CONFIG_DB_PATH"] = str(Path(directory.name) / "startup.sqlite3")
    os.environ["LOG_DIR"] = str(Path(directory.name) / "logs")
    os.environ["RAG_MODE"] = "false"
    os.environ["MAX_PROFILES"] = "2"
    os.environ["LANCEDB_PATH"] = str(Path(directory.name) / "indexes")
    os.environ["RAG_DOCS_DIR"] = str(Path(directory.name) / "documents")
    os.environ["RAG_DOCS_DIR_2"] = ""
    dotenv_patch = patch("dotenv.load_dotenv", return_value=False)
    dotenv_patch.start()
    config.add_cleanup(dotenv_patch.stop)


@pytest.fixture(autouse=True)
def config_db(tmp_path, monkeypatch):
    db_path = tmp_path / "config.sqlite3"
    monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path / "documents"))
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    monkeypatch.setenv("LANCEDB_PATH", str(tmp_path / "indexes"))
    config_store.initialize_database()
    return db_path


@pytest.fixture
def corpus_paths(config_db):
    """Configure a test deployment explicitly; runtime environment no longer moves corpora."""
    import sqlite3
    from contextlib import closing

    def configure(docs1=None, docs2=None, storage=None):
        with closing(sqlite3.connect(config_db)) as connection, connection:
            for owner, directory in ((1, docs1), (2, docs2)):
                if directory is not None:
                    connection.execute(
                        "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = ?",
                        (str(Path(directory).absolute()), owner),
                    )
            if storage is not None:
                connection.execute(
                    "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 2",
                    (str(Path(storage).absolute() / "documents" / "2"),),
                )
                for (identity,) in connection.execute(
                    "SELECT id FROM profiles WHERE id > 2"
                ).fetchall():
                    connection.execute(
                        "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = ?",
                        (
                            str(Path(storage).absolute() / "documents" / str(identity)),
                            identity,
                        ),
                    )
            if docs2 is not None:
                connection.execute(
                    "UPDATE profiles SET rag_context_profile_id = 2 WHERE id = 2"
                )
        return None

    return configure


@pytest.fixture
def llm_clients():
    import asyncio

    import httpx

    clients = []
    close = httpx.AsyncClient.aclose
    yield clients
    for instance in clients:
        if not instance.is_closed:
            asyncio.run(close(instance))


@pytest.fixture
def strict_llm_transport(monkeypatch, llm_clients):
    # Imports différés : `main` ne doit être importé qu'après l'isolation de
    # pytest_configure, et uniquement si un test demande ce transport.
    import json
    from unittest.mock import AsyncMock

    import httpx

    import main
    from core import chat as core_chat

    monkeypatch.setattr(
        main.chat_settings, "api_url", "https://llm.invalid/v1/chat/completions"
    )
    monkeypatch.setattr(main.chat_settings, "api_key", "llm-only-test-key")
    # Les deux sources doivent rester cohérentes : la page rend la clé globale,
    # la route valide la clé des settings.
    monkeypatch.setattr(main, "CHATBOT_ACCESS_KEY", "chat-only-test-key")
    monkeypatch.setattr(main.chat_settings, "access_key", "chat-only-test-key")
    async_client = httpx.AsyncClient

    def install(expected_payload, response):
        requests = []

        def handle(request):
            requests.append(request)
            assert request.method == "POST"
            assert str(request.url) == "https://llm.invalid/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer llm-only-test-key"
            assert request.headers["Content-Type"] == "application/json"
            assert json.loads(request.content) == expected_payload
            if isinstance(response, BaseException):
                raise response
            if callable(response):
                return response(request)
            return response

        def create_client(*args, **kwargs):
            instance = async_client(
                *args,
                **kwargs,
                transport=httpx.MockTransport(handle),
                trust_env=False,
            )
            instance.aclose = AsyncMock(wraps=instance.aclose)
            llm_clients.append(instance)
            return instance

        monkeypatch.setattr(core_chat.httpx, "AsyncClient", create_client)
        return requests

    return install


@pytest.fixture
def reset_rag_state(monkeypatch):
    """Remet à zéro les quatre objets de coordination process-wide de core.rag.

    Renvoie un callable à appeler à l'endroit exact du montage concerné ; les
    variantes propres à un scénario (compteurs d'usage, différé de nettoyage,
    chemins) restent des setattr explicites à côté de l'appel. Imports
    différés : ce conftest est chargé avant pytest_configure, qui isole
    l'environnement (voir plus haut) ; core.rag lit des variables d'environnement.
    """
    import asyncio

    from core.rag import admin as rag_admin
    from core.rag import index as rag_index

    def reset():
        monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
        monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
        monkeypatch.setattr(rag_admin, "_reindex_locks", {})
        monkeypatch.setattr(rag_admin, "_corpus_locks", {})

    return reset
