"""Environment setup and status-polling helpers shared by the RAG reindex tests."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI

from core.rag import admin as rag_admin
from core.rag import index as rag_index
from api.routes.rag_admin import admin_rag_router
from db.connection import database_path


def make_rag_app() -> FastAPI:
    """Mount the RAG admin router on a fresh app; workers.py keeps its own copy
    because the runpy child process only resolves imports from the repo root."""
    app = FastAPI()
    app.include_router(admin_rag_router)
    return app


def _setup(tmp_path, monkeypatch, docs_dir_2=""):
    docs1 = tmp_path / "docs1"
    docs1.mkdir()
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", docs_dir_2)
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    monkeypatch.setenv("LANCEDB_PATH", str(lancedb_dir))
    with (
        closing(sqlite3.connect(database_path(None))) as connection,
        connection,
    ):
        connection.execute(
            "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 1",
            (str(docs1),),
        )
        connection.execute(
            "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 2",
            (docs_dir_2 or str(lancedb_dir / "documents" / "2"),),
        )
        connection.execute(
            "UPDATE profiles SET rag_context_profile_id = ? WHERE id = 2",
            (2 if docs_dir_2 else 1,),
        )
    return docs1, lancedb_dir


def _wait_status(profil: str, lancedb_dir: Path, target: str, timeout=10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status_file = lancedb_dir / f"reindex_status_{profil}.json"
        if status_file.exists():
            with open(status_file, "r") as f:
                status = json.load(f)
            if status["status"] == target:
                return status
        time.sleep(0.1)
    raise TimeoutError(f"Status did not reach {target} within {timeout}s")


def _wait_task_done(profil: str, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if profil not in rag_admin._reindex_tasks:
            return
        time.sleep(0.1)
    raise TimeoutError(f"Reindex for profile {profil} did not finish within {timeout}s")
