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
