import asyncio
import asyncio.runners as asyncio_runners
import hashlib
import json
import logging
import os
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path
from contextlib import closing
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import lancedb
import httpx
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.rag import search as rag
from core.rag import admin as rag_admin
from core.rag import documents as rag_documents
from core.rag import index as rag_index
from db import config_store
from db.connection import database_path
import main
from core import chat_logs
from main import app
from api.routes.rag_admin import admin_rag_router

rag_app = FastAPI()
rag_app.include_router(admin_rag_router)
client = TestClient(rag_app)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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


@pytest.fixture
def local_rag(tmp_path, monkeypatch):
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    docs1, _ = _setup(tmp_path, monkeypatch, str(docs2))
    for directory, campus in ((docs1, "alpha"), (docs2, "beta")):
        for index in range(3):
            (directory / f"guide_{index}.txt").write_text(
                f"Inscription campus {campus}, procédure {index}.", encoding="utf-8"
            )

    monkeypatch.delenv("LANCEDB_API_KEY", raising=False)
    monkeypatch.setenv("AGNO_TELEMETRY", "false")
    monkeypatch.setattr(rag, "RAG_DOCS_DIR", str(docs1))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    monkeypatch.setattr(rag, "API_URL", "https://chat.invalid/v1/chat/completions")
    monkeypatch.setattr(rag, "API_KEY", "rag-test-key")
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag_index, "API_BASE", "https://gateway.invalid")
    monkeypatch.setattr(rag_index, "API_KEY", "rag-test-key")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setenv("RAG_RERANKER_MODEL", "test-reranker")
    monkeypatch.setenv("RAG_RERANKER_TOP_N", "2")
    with (
        closing(sqlite3.connect(database_path(None))) as connection,
        connection,
    ):
        connection.execute(
            "UPDATE rag_search_settings SET embedding_model = ?, embedding_dimensions = ?",
            ("test-embeddings", 8),
        )
        settings = (True, "test-reranker", 2, 10)
        connection.execute(
            "UPDATE rag_search_settings SET reranker_enabled = ?, reranker_model = ?, reranker_top_n = ?, retrieval_k = ?",
            settings,
        )
        connection.execute(
            "UPDATE profile_reranking SET enabled = ?, model = ?, top_n = ?, retrieval_k = ?",
            settings,
        )
    config_store.update_configs(
        {
            "MODEL": "model-alpha",
            "MODEL_2": "model-beta",
            "RAG_SYSTEM_PROMPT": "Prompt alpha\nInscription.",
            "RAG_SYSTEM_PROMPT_2": "Prompt beta\nInscription.",
        }
    )

    requests = []

    def handle(request):
        assert request.method == "POST"
        assert request.url.host == "gateway.invalid"
        assert request.headers["authorization"] == "Bearer rag-test-key"
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path == "/embeddings":
            assert body["model"] in {
                "test-embeddings",
                "alternate-embeddings",
                "empty-embeddings",
            }
            assert "dimensions" not in body
            if body["model"] == "empty-embeddings":
                assert body["input"] == "Validation"
                return {
                    "object": "list",
                    "model": body["model"],
                    "data": [],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            width = 6 if body["model"] == "alternate-embeddings" else 8
            texts = body["input"]
            if isinstance(texts, str):
                texts = [texts]
            assert texts and all(isinstance(text, str) for text in texts)
            return {
                "object": "list",
                "model": "test-embeddings",
                "data": [
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": [
                            value / 255
                            for value in hashlib.sha256(text.encode()).digest()[:width]
                        ],
                    }
                    for index, text in enumerate(texts)
                ],
                "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
            }
        assert request.url.path == "/v1/rerank"
        assert body["model"] == "test-reranker"
        assert body["documents"]
        return {
            "id": "test-rerank",
            "results": [
                {"index": index, "relevance_score": 1 - rank / 10}
                for rank, index in enumerate(reversed(range(len(body["documents"]))))
            ],
        }

    # OpenAI uses httpx2; Cohere uses httpx. Intercept both SDKs at the wire boundary.
    for http_module in (httpx, httpx2):
        transport = http_module.MockTransport(
            lambda request, module=http_module: module.Response(
                200, json=handle(request)
            )
        )

        def handle_sync(self, request, transport=transport):
            return transport.handle_request(request)

        async def handle_async(self, request, transport=transport):
            return await transport.handle_async_request(request)

        monkeypatch.setattr(http_module.HTTPTransport, "handle_request", handle_sync)
        monkeypatch.setattr(
            http_module.AsyncHTTPTransport, "handle_async_request", handle_async
        )
    return docs1, docs2, requests


@pytest.fixture
def dynamic_corpora(local_rag, monkeypatch):
    """Build real independent and shared corpora beyond the historical IDs."""
    docs1, docs2, _ = local_rag
    monkeypatch.setenv("MAX_PROFILES", "5")
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_index, "_in_use_counts", {})
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_corpus_locks", {})
    owner = config_store.create_profile("Gamma")
    config_store.update_profile(owner.id, {"rag_context_profile_id": owner.id})
    shared = config_store.create_profile("Gamma copy", source_profile_id=owner.id)
    independent = config_store.create_profile("Delta")
    config_store.update_profile(
        independent.id, {"rag_context_profile_id": independent.id}
    )
    config_store.set_active_profiles([1, 2, owner.id, shared.id, independent.id])
    for profile, campus in ((owner, "gamma"), (independent, "delta")):
        directory = Path(rag_index.LANCEDB_PATH) / "documents" / str(profile.id)
        directory.mkdir(parents=True)
        (directory / "guide.txt").write_text(
            f"Inscription campus {campus}, procédure propre.", encoding="utf-8"
        )
        rag_index.bootstrap_if_needed(str(profile.id), str(directory))
    return SimpleNamespace(
        owner=owner, shared=shared, independent=independent, docs1=docs1, docs2=docs2
    )


async def _reindex_dynamic(corpora, profile):
    """Run the real background task to completion with a bounded wait."""
    result = await rag_admin.trigger_reindex(
        str(profile.id), str(corpora.docs1), str(corpora.docs2)
    )
    await asyncio.wait_for(rag_admin._reindex_tasks[str(profile.id)], 10)
    assert rag_admin._read_status(str(profile.id))["status"] == "SUCCESS"
    return result["table"]


def test_dynamic_shared_reader_survives_concurrent_reindexes_and_expired_purge(
    dynamic_corpora, monkeypatch
):
    corpora = dynamic_corpora
    agent, original = rag.get_agent(str(corpora.shared.id))
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    conn = lancedb.connect(rag_index.LANCEDB_PATH)

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def rewrite(**kwargs):
            entered.set()
            await release.wait()
            return SimpleNamespace(content="Inscription campus gamma")

        monkeypatch.setattr(agent.model, "ainvoke", rewrite)
        reader = asyncio.create_task(
            rag.inject_context_with_docs(
                [
                    {"role": "user", "content": "Inscription"},
                    {"role": "assistant", "content": "Quel campus ?"},
                    {"role": "user", "content": "gamma"},
                ],
                str(corpora.shared.id),
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert rag_index.is_table_in_use(original)
            await asyncio.gather(
                _reindex_dynamic(corpora, corpora.owner),
                _reindex_dynamic(corpora, corpora.independent),
            )
            current = await _reindex_dynamic(corpora, corpora.owner)
            pending = rag_index._load_pending_deletes()
            assert original in pending
            rag_index._write_pending_deletes_atomic(
                {name: time.time() - 61 for name in pending}
            )
            for _ in range(2):
                await asyncio.to_thread(rag_index.process_pending_deletions)
                assert original in conn.list_tables().tables
            release.set()
            messages, _, _ = await asyncio.wait_for(reader, 5)
            assert "campus gamma" in messages[-1]["content"]
            assert "campus delta" not in messages[-1]["content"]
            assert rag.RAG_NO_DOCS_MESSAGE not in messages[-1]["content"]
            assert not rag_index.is_table_in_use(original)
            await asyncio.to_thread(rag_index.process_pending_deletions)
            assert original not in conn.list_tables().tables
            assert rag.get_agent(str(corpora.shared.id))[1] == current
            assert conn.open_table(current).count_rows() == 1
            assert (
                conn.open_table(
                    rag_index.get_active_table(str(corpora.independent.id))
                ).count_rows()
                == 1
            )
        finally:
            release.set()
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        assert not rag_index.in_use_tables()

    asyncio.run(scenario())


def test_purge_protects_first_dynamic_reindex_without_pointer(dynamic_corpora):
    profile = config_store.create_profile("First ingestion")
    table = f"rag_profile_{profile.id}_reindex_running"
    orphan = f"rag_profile_{dynamic_corpora.owner.id}_reindex_orphan"
    active = rag_index.get_active_table(str(dynamic_corpora.owner.id))
    conn = lancedb.connect(rag_index.LANCEDB_PATH)
    for name in (table, orphan):
        conn.create_table(name, data=[{"id": "1", "vector": [0.0]}])
    assert str(profile.id) not in rag_index._read_pointer()
    rag_admin._write_status(str(profile.id), {"status": "RUNNING", "new_table": table})
    rag_index._write_pending_deletes_atomic(
        {name: time.time() - 61 for name in (table, orphan, active)}
    )
    rag_index.process_pending_deletions()
    assert {table, active} <= set(conn.list_tables().tables)
    assert orphan not in conn.list_tables().tables
    assert rag_index._load_pending_deletes() == {}


def test_dynamic_cleanup_cancellation_preserves_task_lock_and_pointer(
    dynamic_corpora, monkeypatch
):
    corpora = dynamic_corpora
    identity = str(corpora.owner.id)
    directory = Path(rag_index.LANCEDB_PATH) / "documents" / identity
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    cleanup = rag_index.cleanup_old_tables

    def blocked_cleanup(profil):
        if profil == identity:
            entered.set()
            assert release.wait(10)
        cleanup(profil)
        finished.set()

    monkeypatch.setattr(rag_index, "cleanup_old_tables", blocked_cleanup)

    async def scenario():
        result = await rag_admin.trigger_reindex(
            identity, str(corpora.docs1), str(corpora.docs2)
        )
        task = rag_admin._reindex_tasks[identity]
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done()
                assert rag_admin._reindex_tasks[identity] is task
                assert rag_admin._corpus_lock(directory).locked()
                assert rag_index.get_active_table(identity) == result["table"]
                assert rag_admin._read_status(identity)["status"] == "SUCCESS"
        finally:
            release.set()
            await asyncio.wait_for(task, 5)
        assert finished.is_set()
        assert identity not in rag_admin._reindex_tasks
        assert not rag_admin._corpus_lock(directory).locked()

    asyncio.run(scenario())


@pytest.mark.parametrize("rag_enabled", [False, True])
@pytest.mark.parametrize("corpus", ["absent", "empty", "populated"])
def test_real_startup_creates_stores_preserves_values_and_allows_later_reindex(
    local_rag, tmp_path, monkeypatch, rag_enabled, corpus
):
    """Exercise the merged startup with real stores and only SDK HTTP stubbed."""
    root = tmp_path / "fresh"
    database = root / "config" / "config.sqlite3"
    indexes = root / "lancedb"
    docs1, docs2 = root / "documents", root / "documents2"
    for directory in (docs1, docs2):
        if corpus != "absent":
            directory.mkdir(parents=True)
        if corpus == "populated":
            (directory / "guide.txt").write_text("Inscription université initiale.")
    monkeypatch.setenv("CONFIG_DB_PATH", str(database))
    monkeypatch.setenv("RAG_MODE", str(rag_enabled).lower())
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setenv("MODEL", "first-model")
    monkeypatch.setenv("MODEL_2", "second-model")
    monkeypatch.setattr(rag, "RAG_DOCS_DIR", str(docs1))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(indexes))
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_corpus_locks", {})
    assert not database.exists()
    assert not indexes.exists()
    main_path = main.__file__
    assert main_path is not None
    runpy.run_path(main_path)
    assert database.is_file()
    profiles, slots = config_store.get_profile_slots()
    assert [profile.id for profile in profiles if profile.is_active] == [1, 2]
    assert [slot.profile_id for slot in slots] == [1, 2]
    assert config_store.get_config()["MODEL"] == "first-model"
    pointer = rag_index._read_pointer() if rag_enabled else {}
    if rag_enabled:
        assert indexes.is_dir()
        assert set(pointer) == ({"1", "2"} if corpus == "populated" else set())
        for entry in pointer.values():
            assert rag_index._table_row_count(entry["table"]) == (
                1 if corpus == "populated" else 0
            )
    else:
        assert not indexes.exists()
    statuses = {}
    for identity in ("1", "2"):
        status = rag_admin._read_status(identity)
        if rag_enabled and corpus == "populated":
            assert status["status"] == "SUCCESS"
            assert status["last_success_at"] == status["finished_at"]
            assert status["last_success_at"]
            assert status["indexed_table"] == pointer[identity]["table"]
            assert status["indexed_fingerprint"] == rag_index.corpus_fingerprint(
                str(docs1 if identity == "1" else docs2)
            )
        else:
            assert not status.get("last_success_at")
        statuses[identity] = status
    config_store.update_configs({"MODEL": "persisted-model", "MODEL_2": ""})
    saved = config_store.list_profiles()
    monkeypatch.setenv("MODEL", "ignored-environment")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "ignored-embedding")
    monkeypatch.setenv("RAG_RERANKER_TOP_N", "15")
    runpy.run_path(main_path)
    assert config_store.get_embedding_settings() == ("test-embeddings", 1024)
    assert config_store.get_reranker_settings() == (False, "test-reranker", 2, 10)
    assert config_store.list_profiles() == saved
    assert config_store.get_profile_slots()[1] == slots
    assert config_store.get_config()["MODEL_2"] == ""
    assert {
        identity: rag_admin._read_status(identity) for identity in statuses
    } == statuses
    if not rag_enabled:
        assert not indexes.exists()
        return
    assert rag_index._read_pointer() == pointer
    rag_documents.add_document(
        "1", str(docs1), str(docs2), "added.txt", iter([b"Inscription tardive."])
    )

    async def reindex():
        result = await rag_admin.trigger_reindex("1", str(docs1), str(docs2))
        await asyncio.wait_for(rag_admin._reindex_tasks["1"], 10)
        assert rag_admin._read_status("1")["status"] == "SUCCESS"
        return result["table"]

    table = asyncio.run(reindex())
    assert rag_index.get_active_table("1") == table
    assert rag_index._table_row_count(table) == (2 if corpus == "populated" else 1)


@pytest.mark.parametrize("owner_id", [1, 3])
def test_startup_records_shared_corpus_success_once_and_preserves_it_on_restart(
    local_rag, monkeypatch, owner_id
):
    docs1, docs2, requests = local_rag
    monkeypatch.setenv("RAG_MODE", "true")
    if owner_id == 3:
        monkeypatch.setenv("MAX_PROFILES", "3")
        owner = config_store.create_profile("Dynamic owner")
        assert owner.id == owner_id
        config_store.update_profile(owner_id, {"rag_context_profile_id": owner_id})
        config_store.set_active_profiles([1, 2, owner_id])
    for identity in (1, 2):
        config_store.update_profile(identity, {"rag_context_profile_id": owner_id})
    directory = Path(config_store.get_corpus(owner_id).docs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    nested = directory / "parent" / "child"
    nested.mkdir(parents=True)
    (nested / "guide.md").write_text("# Guide\n\nInscription initiale.")
    main_path = main.__file__
    assert main_path is not None
    with patch.object(
        rag_index, "bootstrap_if_needed", wraps=rag_index.bootstrap_if_needed
    ) as bootstrap:
        runpy.run_path(main_path)
    bootstrap.assert_called_once_with(str(owner_id), str(directory))
    status_file = rag_admin._status_file_path(str(owner_id))
    saved = status_file.read_bytes()
    status = rag_admin._read_status(str(owner_id))
    assert status["status"] == "SUCCESS"
    assert status["last_success_at"] == status["finished_at"]
    assert status["last_success_at"]
    assert status["indexed_table"] == rag_index.get_active_table(str(owner_id))
    assert status["indexed_fingerprint"] == rag_index.corpus_fingerprint(str(directory))
    for identity in ("1", "2"):
        info = rag_admin.corpus_info(identity, str(docs1), str(docs2))
        assert info["owner_profile_id"] == owner_id
        assert info["last_success_at"] == status["last_success_at"]
        assert info["dirty"] is False
        assert info["status"] == status
    if owner_id != 1:
        own = rag_admin.corpus_info("1", str(docs1), str(docs2), own=True)
        assert own["last_success_at"] is None and not own["indexed"]
    (nested / "added.md").write_text("# Document ajouté après indexation")
    previous_requests = list(requests)
    with patch.object(rag_index, "build_index") as build:
        runpy.run_path(main_path)
    build.assert_not_called()
    assert requests == previous_requests
    assert status_file.read_bytes() == saved
    info = rag_admin.corpus_info("2", str(docs1), str(docs2))
    assert info["dirty"] is True
    assert info["last_success_at"] == status["last_success_at"]
    assert (
        rag_admin.get_reindex_status("2", str(docs1), str(docs2))["last_success_at"]
        == status["last_success_at"]
    )


@pytest.mark.parametrize("with_pointer", [False, True])
@pytest.mark.parametrize("with_success_date", [False, True])
def test_startup_reuses_existing_index_without_inventing_or_overwriting_success_date(
    tmp_path, monkeypatch, with_pointer, with_success_date
):
    docs1, indexes = _setup(tmp_path, monkeypatch)
    (docs1 / "guide.md").write_text("# Existing document")
    lancedb.connect(str(indexes)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    if with_pointer:
        rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})
    status_file = rag_admin._status_file_path("1")
    saved = None
    if with_success_date:
        date = "2026-07-12T16:02:00+00:00"
        rag_admin._write_status(
            "1",
            {
                "status": "SUCCESS",
                "new_table": "rag_profile_1",
                "finished_at": date,
                "last_success_at": date,
                "indexed_table": "rag_profile_1",
                "indexed_fingerprint": rag_index.corpus_fingerprint(str(docs1)),
            },
        )
        saved = status_file.read_bytes()
    monkeypatch.setenv("RAG_MODE", "true")
    main_path = main.__file__
    assert main_path is not None
    with (
        patch.object(rag_index, "build_index") as build,
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag, "preload"),
    ):
        runpy.run_path(main_path)
        runpy.run_path(main_path)
    build.assert_not_called()
    assert rag_index.get_active_table("1") == "rag_profile_1"
    if saved is None:
        assert not status_file.exists()
        assert rag_admin.corpus_info("1", str(docs1), "")["last_success_at"] is None
    else:
        assert status_file.read_bytes() == saved
        assert rag_admin.corpus_info("2", str(docs1), "")["last_success_at"] == date


@pytest.mark.parametrize("failed_step", ["build_index", "validate_new_table"])
def test_startup_failed_initial_index_does_not_record_success(
    tmp_path, monkeypatch, failed_step
):
    docs1, _ = _setup(tmp_path, monkeypatch)
    (docs1 / "guide.md").write_text("# Document")
    monkeypatch.setenv("RAG_MODE", "true")
    main_path = main.__file__
    assert main_path is not None
    with (
        patch.object(rag_index, "build_index") as build,
        patch.object(rag_index, "validate_new_table") as validate,
        patch.object(rag, "preload"),
    ):
        (
            build if failed_step == "build_index" else validate
        ).side_effect = RuntimeError("Simulated initial indexing failure")
        runpy.run_path(main_path)
    assert not rag_admin._status_file_path("1").exists()
    assert not rag_index._read_pointer()


@pytest.mark.parametrize(
    "secondary_corpus,secondary_model",
    [(False, "model-beta"), (True, "model-beta"), (True, "")],
    ids=["shared-corpus", "separate-corpora", "secondary-model-fallback"],
)
def test_real_rag_profiles(local_rag, monkeypatch, secondary_corpus, secondary_model):
    docs1, docs2, requests = local_rag
    if not secondary_corpus:
        monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
        config_store.update_profile(2, {"rag_context_profile_id": 1})
    config_store.update_config("MODEL_2", secondary_model)
    rag_index.bootstrap_if_needed("1", str(docs1))
    if secondary_corpus:
        rag_index.bootstrap_if_needed("2", str(docs2))

    for model_type in ("1", "2"):
        profile = "2" if model_type == "2" and secondary_corpus else "1"
        table_name = f"rag_profile_{profile}"
        agent, table_name = rag.get_agent(model_type)
        assert isinstance(agent, rag.Agent)
        assert isinstance(agent.model, rag.OpenAIChat)
        assert agent.model.id == (
            secondary_model or "model-alpha" if model_type == "2" else "model-alpha"
        )
        assert agent.model.api_key == "rag-test-key"
        assert agent.model.base_url == "https://chat.invalid/v1"
        knowledge = agent.knowledge
        assert isinstance(knowledge, rag_index.Knowledge)
        database = knowledge.vector_db
        assert isinstance(database, rag_index.LanceDb)
        assert database.uri == rag_index.LANCEDB_PATH
        assert database.table_name == table_name
        assert database.table is not None
        assert database.table.count_rows() == 3
        assert database.search_type is rag_index.SearchType.hybrid
        assert isinstance(database.embedder, rag_index.OpenAIEmbedder)
        assert database.embedder.id == "test-embeddings"
        assert database.embedder.dimensions == database.dimensions == 8
        assert database.table.schema.field("vector").type.list_size == 8
        assert database.embedder.base_url == "https://gateway.invalid"
        assert database.embedder.api_key == "rag-test-key"
        assert isinstance(database.reranker, rag_index.CohereReranker)
        assert database.reranker.model == "test-reranker"
        assert database.reranker.top_n == 2

        messages = [{"role": "user", "content": "Inscription"}]
        result, final_docs, candidate_count = asyncio.run(
            rag.inject_context_with_docs(messages, model_type)
        )
        assert candidate_count == 3
        assert len(final_docs) == 2
        assert all(
            doc.meta_data["source_path"].startswith("guide_") for doc in final_docs
        )
        assert result[0] == {
            "role": "system",
            "content": f"Prompt {'beta' if model_type == '2' else 'alpha'}\nInscription.",
        }
        assert messages == [{"role": "user", "content": "Inscription"}]
        assert requests[-1][0] == "/v1/rerank"
        rerank_body = requests[-1][1]
        assert rerank_body["query"] == "Inscription"
        assert len(rerank_body["documents"]) == 3
        corpus = docs2 if profile == "2" else docs1
        assert set(rerank_body["documents"]) == {
            path.read_text(encoding="utf-8") for path in corpus.glob("*.txt")
        }
        expected_docs = list(reversed(rerank_body["documents"]))[:2]
        references = "\n\n".join(
            f"[{index}] {doc}" for index, doc in enumerate(expected_docs, 1)
        )
        assert result[-1] == {
            "role": "user",
            "content": (
                f"Inscription\n\n{rag.RAG_CONTEXT_HEADER}\n"
                f"<references>\n{references}\n</references>"
            ),
        }
        assert database.fts_index_exists
        assert rag.get_agent(model_type)[0] is agent

    assert rag.get_agent("1")[0] is not rag.get_agent("2")[0]
    assert set(lancedb.connect(rag_index.LANCEDB_PATH).list_tables().tables) == (
        {"rag_profile_1", "rag_profile_2"} if secondary_corpus else {"rag_profile_1"}
    )
    embedded_texts = [
        text
        for path, body in requests
        if path == "/embeddings"
        for text in (
            [body["input"]] if isinstance(body["input"], str) else body["input"]
        )
    ]
    expected_corpora = (docs1, docs2) if secondary_corpus else (docs1,)
    assert embedded_texts.count("validation") == len(expected_corpora)
    assert embedded_texts.count("Validation") == len(expected_corpora)
    assert set(embedded_texts) == {"Inscription", "validation", "Validation"} | {
        path.read_text(encoding="utf-8")
        for directory in expected_corpora
        for path in directory.glob("*.txt")
    }


def test_real_rag_active_table_switch(local_rag, tmp_path):
    docs1, docs2, _ = local_rag
    rag_index.bootstrap_if_needed("1", str(docs1))
    rag_index.bootstrap_if_needed("2", str(docs2))
    first, _ = rag.get_agent("1")
    secondary, _ = rag.get_agent("2")
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    content = "Inscription campus gamma, nouvelle procédure."
    (replacement / "guide.txt").write_text(content, encoding="utf-8")
    new_table = "rag_profile_1_reindex_test"
    rag_index.build_index(new_table, str(replacement))
    rag_index.validate_new_table(new_table, str(replacement))
    assert rag.get_agent("1")[0] is first

    asyncio.run(rag_index.update_pointer("1", new_table))
    current, current_table = rag.get_agent("1")
    assert current is not first
    assert current_table == new_table
    current_knowledge = current.knowledge
    assert isinstance(current_knowledge, rag_index.Knowledge)
    current_database = current_knowledge.vector_db
    assert isinstance(current_database, rag_index.LanceDb)
    assert current_database.table_name == new_table
    assert rag.get_agent("2")[0] is secondary
    assert rag_index.get_active_table("2") == "rag_profile_2"
    messages, _, _ = asyncio.run(
        rag.inject_context_with_docs([{"role": "user", "content": "Inscription"}], "1")
    )
    assert f"[1] {content}" in messages[-1]["content"]
    assert "campus alpha" not in messages[-1]["content"]
    assert "campus beta" not in messages[-1]["content"]
    first_knowledge = first.knowledge
    assert isinstance(first_knowledge, rag_index.Knowledge)
    first_database = first_knowledge.vector_db
    assert isinstance(first_database, rag_index.LanceDb)
    assert first_database.table is not None
    assert first_database.table.count_rows() == 3
    previous_results = first_knowledge.search("Inscription")
    assert previous_results
    assert all("campus alpha" in doc.content for doc in previous_results)


def test_real_dynamic_rag_shares_documents_and_reindexes_one_context(
    local_rag, monkeypatch
):
    from core.rag.contexts import resolve_profile_context

    docs1, docs2, requests = local_rag
    monkeypatch.setenv("MAX_PROFILES", "4")
    owner = config_store.create_profile("Gamma")
    owner = config_store.update_profile(
        owner.id,
        {
            "model": "model-gamma",
            "system_prompt": "  Prompt gamma\r\n日本語  ",
            "rag_context_profile_id": owner.id,
        },
    )
    copied = config_store.create_profile("Gamma copy", source_profile_id=owner.id)
    copied = config_store.update_profile(
        copied.id,
        {
            "model": "model-copy",
            "system_prompt": "Copy prompt",
        },
    )
    config_store.set_active_profiles([1, 2, owner.id, copied.id])
    context = resolve_profile_context(
        str(owner.id), str(docs1), str(docs2), rag_index.LANCEDB_PATH
    )
    context.docs_dir.mkdir(parents=True)
    for index in range(3):
        (context.docs_dir / f"gamma_{index}.txt").write_text(
            f"Inscription campus gamma, procédure {index}.", encoding="utf-8"
        )
    rag_index.bootstrap_if_needed(context.id, str(context.docs_dir))
    old_table = f"rag_profile_{owner.id}"
    first_agents = {}
    for profile in (owner, copied):
        agent, table = rag.get_agent(str(profile.id))
        first_agents[profile.id] = agent
        assert isinstance(agent.model, rag.OpenAIChat)
        assert agent.model.id == profile.model
        knowledge = agent.knowledge
        assert isinstance(knowledge, rag_index.Knowledge)
        database = knowledge.vector_db
        assert isinstance(database, rag_index.LanceDb)
        assert database.table_name == old_table
        assert table == old_table
        assert database.search_type is rag_index.SearchType.hybrid
        assert database.table is not None
        assert database.table.count_rows() == 3
        assert (
            str(owner.id),
            old_table,
            profile.model,
            profile.reranker,
        ) in rag._profiles
        messages, _, _ = asyncio.run(
            rag.inject_context_with_docs(
                [{"role": "user", "content": "Inscription campus gamma"}],
                str(profile.id),
            )
        )
        assert messages[0] == {"role": "system", "content": profile.system_prompt}
        assert "campus gamma" in messages[-1]["content"]
        assert "campus alpha" not in messages[-1]["content"]
        assert "campus beta" not in messages[-1]["content"]
    assert [entry.name for entry in context.docs_dir.parent.iterdir()] == [
        str(owner.id)
    ]
    assert len(list(docs1.glob("*.txt"))) == len(list(docs2.glob("*.txt"))) == 3
    assert any(path == "/embeddings" for path, _ in requests)
    assert any(path == "/v1/rerank" for path, _ in requests)
    (context.docs_dir / "new.txt").write_text(
        "Nouvelle procédure campus gamma.", encoding="utf-8"
    )

    async def reindex():
        response = await rag_admin.trigger_reindex(
            str(owner.id), str(docs1), str(docs2)
        )
        await rag_admin.wait_for_reindex_tasks()
        return response

    response = asyncio.run(reindex())
    assert (
        rag_admin.get_reindex_status(str(owner.id), str(docs1), str(docs2))["status"]
        == "SUCCESS"
    )
    assert (
        rag_admin.get_reindex_status(str(copied.id), str(docs1), str(docs2))[
            "new_table"
        ]
        == response["table"]
    )
    assert rag_index._read_pointer() == {str(owner.id): {"table": response["table"]}}
    assert rag_index._table_row_count(old_table) == 3
    assert rag_index._table_row_count(response["table"]) == 4
    for profile in (owner, copied):
        agent, table = rag.get_agent(str(profile.id))
        assert agent is not first_agents[profile.id]
        assert isinstance(agent.model, rag.OpenAIChat)
        assert agent.model.id == profile.model
        assert table == response["table"]
        knowledge = agent.knowledge
        assert isinstance(knowledge, rag_index.Knowledge)
        database = knowledge.vector_db
        assert isinstance(database, rag_index.LanceDb)
        assert database.table_name == response["table"]
        assert database.table is not None
        assert database.table.count_rows() == 4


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


# --- Pointer ---


def test_read_pointer_defaults(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    pointer = rag_index._read_pointer()
    assert pointer == {}


def test_read_pointer_reads_file(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text(json.dumps({"1": {"table": "custom_table"}}))
    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "custom_table"
    assert "2" not in pointer


def test_write_pointer_atomic(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic({"1": {"table": "t1"}, "2": {"table": "t2"}})
    pointer_file = lancedb_dir / "active_index.json"
    assert pointer_file.exists()
    with open(pointer_file) as f:
        data = json.load(f)
    assert data == {"1": {"table": "t1"}, "2": {"table": "t2"}}


def test_update_pointer_async(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    async def run():
        await rag_index.update_pointer("1", "new_table")

    asyncio.run(run())
    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "new_table"
    assert "2" not in pointer


def test_get_active_table(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )
    assert rag_index.get_active_table("1") == "rag_profile_1"
    assert rag_index.get_active_table("2") == "rag_profile_2"


def test_get_active_table_no_pointer_entry(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})
    with pytest.raises(rag_index.NoPointerEntryError, match="no pointer entry"):
        rag_index.get_active_table("2")


# --- get_agent with pointer ---


def test_get_agent_uses_pointer_table(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    calls = []

    def fake_build(model_id, table_name, reranker):
        calls.append((model_id, table_name))
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", fake_build)

    agent, table = rag.get_agent("")
    assert agent == "agent-rag_profile_1"
    assert table == "rag_profile_1"
    assert calls == [(config_store.get_config()["MODEL"], "rag_profile_1")]


def test_get_agent_after_pointer_switch(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    lancedb.connect(str(lancedb_dir)).create_table(
        "new_table", data=[{"vector": [0.0], "id": "2"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    calls = []

    def fake_build(model_id, table_name, reranker):
        calls.append(table_name)
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", fake_build)

    agent1, table1 = rag.get_agent("")
    assert agent1 == "agent-rag_profile_1"
    assert table1 == "rag_profile_1"

    rag_index._write_pointer_atomic(
        {"1": {"table": "new_table"}, "2": {"table": "rag_profile_2"}}
    )

    agent2, table2 = rag.get_agent("")
    assert agent2 == "agent-new_table"
    assert table2 == "new_table"
    assert calls == ["rag_profile_1", "new_table"]


def test_get_agent_missing_table_raises(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    with pytest.raises(RuntimeError, match="does not exist"):
        rag.get_agent("")[0]


# --- build_index ---


def test_build_index_creates_table(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(docs1))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        mock_knowledge.return_value.insert.assert_called_once_with(
            path=str(docs1 / "a.txt"), metadata={"source_path": "a.txt"}
        )


def test_build_index_includes_subdirectories(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "a.txt").write_text("subdir content")

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(docs1))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        assert mock_knowledge.return_value.insert.call_count == 2
        called_paths = {
            call.kwargs["path"]
            for call in mock_knowledge.return_value.insert.call_args_list
        }
        assert str(docs1 / "a.txt") in called_paths
        assert str(subdir / "a.txt") in called_paths
        assert {
            call.kwargs["metadata"]["source_path"]
            for call in mock_knowledge.return_value.insert.call_args_list
        } == {"a.txt", "sousdossier/a.txt"}


def test_build_index_no_docs_dir(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(tmp_path / "nonexistent"))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        mock_knowledge.return_value.insert.assert_not_called()


def test_build_index_rejects_symlink_to_external_file(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    external = tmp_path / "external.txt"
    external.write_text("external content")
    (docs1 / "link.txt").symlink_to(external)

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()

        with pytest.raises(rag_index.ContextUnavailableError, match="symbolic links"):
            rag_index.build_index("test_table", str(docs1))
        mock_knowledge.assert_not_called()


def test_build_index_rejects_symlink_to_internal_file(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    (docs1 / "link.txt").symlink_to(docs1 / "a.txt")

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()

        with pytest.raises(rag_index.ContextUnavailableError, match="symbolic links"):
            rag_index.build_index("test_table", str(docs1))
        mock_knowledge.assert_not_called()


# --- validate_new_table ---


def test_validate_table_empty_corpus(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_nonempty_corpus_empty_table(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    with pytest.raises(RuntimeError, match="aucun segment indexé"):
        rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_missing(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="does not exist"):
        rag_index.validate_new_table("nonexistent", str(docs1))


def test_count_corpus_files_includes_subdirectories(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "b.txt").write_text("subdir content")
    (subdir / "c.md").write_text("markdown")

    assert rag_index._count_corpus_files(str(docs1)) == 3


def test_validate_table_with_subdirectory_corpus(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "b.txt").write_text("subdir content")

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    with pytest.raises(RuntimeError, match="aucun segment indexé"):
        rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_with_data(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "t1", data=[{"vector": [0.0], "id": "1", "payload": "{}"}]
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.search = MagicMock(return_value=[])
        rag_index.validate_new_table("t1", str(docs1))
        mock_knowledge.return_value.search.assert_called_once_with(
            query="validation", max_results=1
        )


# --- Recovery ---


def test_recover_orphaned_running_not_active(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1_reindex_abc", data=[{"vector": [0.0], "id": "2"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "started_at": "2026-01-01T00:00:00",
                "finished_at": None,
                "error": None,
                "new_table": "rag_profile_1_reindex_abc",
            }
        )
    )

    rag_admin.recover_orphaned_status("1")

    with open(status_file) as f:
        status = json.load(f)
    assert status["status"] == "FAILED"
    assert status["error"] == "Interrupted by restart"
    conn = lancedb.connect(str(lancedb_dir))
    assert "rag_profile_1_reindex_abc" not in conn.list_tables().tables
    assert "rag_profile_1" in conn.list_tables().tables


def test_recover_orphaned_running_is_active(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1_reindex_abc", data=[{"vector": [0.0], "id": "1"}]
    )

    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1_reindex_abc"}, "2": {"table": "rag_profile_2"}}
    )

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "started_at": "2026-01-01T00:00:00",
                "finished_at": None,
                "error": None,
                "new_table": "rag_profile_1_reindex_abc",
            }
        )
    )

    rag_admin.recover_orphaned_status("1")

    with open(status_file) as f:
        status = json.load(f)
    assert status["status"] == "SUCCESS"
    conn = lancedb.connect(str(lancedb_dir))
    assert "rag_profile_1_reindex_abc" in conn.list_tables().tables


def test_recover_no_status_file(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_admin.recover_orphaned_status("1")


def test_startup_with_corrupt_status_and_due_cleanup_preserves_index(
    local_rag, monkeypatch
):
    docs1, _, _ = local_rag
    config_store.update_profile(2, {"rag_context_profile_id": 1})
    table = rag_index.bootstrap_if_needed("1", str(docs1))
    status = Path(rag_index.LANCEDB_PATH) / "reindex_status_1.json"
    status.write_text("[]")
    pending = {"rag_profile_1_reindex_unverified": 0}
    rag_index._write_pending_deletes_atomic(pending)
    monkeypatch.setenv("RAG_MODE", "true")
    assert main.__file__ is not None
    runpy.run_path(main.__file__)
    assert rag_index.get_active_table("1") == table
    assert rag_index._table_exists(table)
    assert status.read_text() == "[]"
    assert rag_index._load_pending_deletes() == pending


def test_recover_idle_status(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "IDLE",
                "started_at": None,
                "finished_at": None,
                "error": None,
                "new_table": None,
            }
        )
    )

    rag_admin.recover_orphaned_status("1")

    with open(status_file) as f:
        status = json.load(f)
    assert status["status"] == "IDLE"


# --- Bootstrap ---


def test_bootstrap_fresh_install(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("1", str(docs1))

        mock_build.assert_called_once_with("rag_profile_1", str(docs1))
        validate.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == "rag_profile_1"


def test_bootstrap_pointer_exists_no_index(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


def test_bootstrap_table_exists_no_pointer(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )

    rag_index._write_index_json(
        rag_index._embedding_path("rag_profile_1"),
        config_store.get_embedding_settings(),
    )

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()
        validate.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == "rag_profile_1"


def test_bootstrap_pointer_exists_table_missing(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


# --- Bootstrap — pointeur vers table personnalisée ---


def test_bootstrap_pointer_to_custom_reindex_table(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1_reindex_abc", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_abc"}})

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()

    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "rag_profile_1_reindex_abc"


# --- Bootstrap — fichier pointeur invalide ---


def test_bootstrap_pointer_file_invalid_json(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text("{invalid json")

    with patch.object(rag_index, "build_index") as mock_build:
        with pytest.raises(RuntimeError, match="invalid or unreadable"):
            rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


def test_bootstrap_pointer_entry_malformed(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"invalid": "value"}})

    with patch.object(rag_index, "build_index") as mock_build:
        with pytest.raises(RuntimeError, match="malformed"):
            rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


# --- Profil 2 — pas de repli silencieux ---


def test_profile2_distinct_no_silent_fallback(tmp_path, monkeypatch):
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    (docs2 / "guide.txt").write_text("Document")
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2=str(docs2))
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    with pytest.raises(rag_index.NoPointerEntryError, match="no pointer entry"):
        rag_index.get_active_table("2")


# --- Profil 2 — conservation des références ---


def test_profile2_bootstrap_preserves_profile1_reference(tmp_path, monkeypatch):
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    (docs2 / "guide.txt").write_text("Document")
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2=str(docs2))
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_xyz"}})

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("2", str(docs2))
        mock_build.assert_called_once_with("rag_profile_2", str(docs2))
        validate.assert_called_once_with("rag_profile_2", str(docs2))

    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "rag_profile_1_reindex_xyz"
    assert pointer["2"]["table"] == "rag_profile_2"


# --- Test de bout en bout simulé ---


def test_bootstrap_end_to_end_simulated(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2="./docs2")
    (docs1 / "a.txt").write_text("hello1")
    (tmp_path / "docs2").mkdir()
    (tmp_path / "docs2" / "b.txt").write_text("hello2")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        # Bootstrap profil 1
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer == {"1": {"table": "rag_profile_1"}}

        # Bootstrap profil 2
        mock_build.reset_mock()
        rag_index.bootstrap_if_needed("2", str(tmp_path / "docs2"))
        mock_build.assert_called_once_with("rag_profile_2", str(tmp_path / "docs2"))
        pointer = rag_index._read_pointer()
        assert pointer == {
            "1": {"table": "rag_profile_1"},
            "2": {"table": "rag_profile_2"},
        }

        # Simuler un redémarrage : bootstrap à nouveau
        mock_build.reset_mock()
        rag_index.bootstrap_if_needed("1", str(docs1))
        rag_index.bootstrap_if_needed("2", str(tmp_path / "docs2"))
        mock_build.assert_not_called()
        assert validate.call_count == 2
        pointer = rag_index._read_pointer()
        assert pointer == {
            "1": {"table": "rag_profile_1"},
            "2": {"table": "rag_profile_2"},
        }


# --- Routes: POST /reindex ---


def test_reindex_no_auth(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.post("/api/admin/rag/1/reindex")
    assert response.status_code == 401


def test_reindex_unknown_profile(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.post("/api/admin/rag/3/reindex", headers=AUTH)
    assert response.status_code == 404


def test_reindex_shared_profile(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.post("/api/admin/rag/2/reindex", headers=AUTH)
    assert response.status_code == 403


def test_reindex_success(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as mock_validate,
        patch.object(rag_index, "cleanup_old_tables"),
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "RUNNING"
        assert "table" in data
        table_name = data["table"]
        assert table_name.startswith("rag_profile_1_reindex_")

        _wait_task_done("1")
        mock_build.assert_called_once_with(table_name, str(docs1))
        mock_validate.assert_called_once_with(table_name, str(docs1))

        status = _wait_status("1", lancedb_dir, "SUCCESS")
        assert status["new_table"] == table_name
        assert status["error"] is None

        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == table_name


def test_reindex_conflict(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    status_file = lancedb_dir / "reindex_status_1.json"
    lancedb_dir.mkdir(exist_ok=True)
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "started_at": "2026-01-01T00:00:00",
                "finished_at": None,
                "error": None,
                "new_table": "rag_profile_1_reindex_test",
            }
        )
    )

    response = client.post("/api/admin/rag/1/reindex", headers=AUTH)
    assert response.status_code == 409


def test_reindex_failure(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    def fail_build(table_name, docs_dir):
        raise RuntimeError("embedding service down")

    with (
        patch.object(rag_index, "build_index", side_effect=fail_build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "cleanup_old_tables") as mock_cleanup,
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        _wait_task_done("1")

        status = _wait_status("1", lancedb_dir, "FAILED")
        assert "embedding service down" in status["error"]
        assert status["new_table"] == table_name

        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == "rag_profile_1"
        # cleanup_old_tables n'est pas appelé en cas d'échec
        mock_cleanup.assert_not_called()


# --- Réindexation : première initialisation ---


def test_reindex_first_initialization_no_pointer(tmp_path, monkeypatch):
    """Première réindexation d'un profil jamais initialisé (pas de pointeur)."""
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as mock_validate,
        patch.object(rag_index, "cleanup_old_tables"),
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]
        assert table_name.startswith("rag_profile_1_reindex_")

        _wait_task_done("1")

        # build_index et validate_new_table doivent avoir été appelés
        mock_build.assert_called_once_with(table_name, str(docs1))
        mock_validate.assert_called_once_with(table_name, str(docs1))

        # Le statut doit être SUCCESS
        status = _wait_status("1", lancedb_dir, "SUCCESS")
        assert status["new_table"] == table_name
        assert status["error"] is None

        # Le pointeur doit contenir la nouvelle table
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == table_name


def test_reindex_table_active_missing(tmp_path, monkeypatch):
    """Réindexation quand l'entrée de pointeur existe mais la table active a disparu."""
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    # Le pointeur référence une table qui n'existe pas
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_disappeared"}})

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as mock_validate,
        patch.object(rag_index, "cleanup_old_tables"),
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        _wait_task_done("1")

        mock_build.assert_called_once_with(table_name, str(docs1))
        mock_validate.assert_called_once_with(table_name, str(docs1))

        # Le statut doit être SUCCESS
        status = _wait_status("1", lancedb_dir, "SUCCESS")
        assert status["new_table"] == table_name
        assert status["error"] is None

        # Le pointeur doit avoir été mis à jour vers la nouvelle table
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == table_name


def test_reindex_pointer_invalid(tmp_path, monkeypatch):
    """Réindexation quand le pointeur est invalide (JSON corrompu)."""
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    # Le pointeur est corrompu
    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text("{invalid json")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as mock_validate,
        patch.object(rag_index, "cleanup_old_tables") as mock_cleanup,
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        _wait_task_done("1")

        # build_index et validate_new_table doivent avoir été appelés
        mock_build.assert_called_once_with(table_name, str(docs1))
        mock_validate.assert_called_once_with(table_name, str(docs1))

        # Le statut doit être FAILED (car update_pointer échoue)
        status = _wait_status("1", lancedb_dir, "FAILED")
        assert "invalid or unreadable" in status["error"]
        assert status["new_table"] == table_name
        # cleanup_old_tables n'est pas appelé en cas d'échec
        mock_cleanup.assert_not_called()


# --- Routes: GET /reindex/status ---


def test_status_idle(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/1/reindex/status", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "IDLE"
    assert data["shared"] is False


def test_status_shared_profile(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/2/reindex/status", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["shared"] is True


def test_status_unknown_profile(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/3/reindex/status", headers=AUTH)
    assert response.status_code == 404


def test_status_no_auth(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/1/reindex/status")
    assert response.status_code == 401


def test_status_after_success(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "cleanup_old_tables"),
        TestClient(rag_app) as ctx_client,
    ):
        ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        _wait_task_done("1")

    response = client.get("/api/admin/rag/1/reindex/status", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert data["finished_at"] is not None
    assert data["error"] is None


# --- Concurrent reindex ---


def test_reindex_conflict_while_running(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb_dir.mkdir(exist_ok=True)
    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "started_at": "2026-01-01T00:00:00",
                "finished_at": None,
                "error": None,
                "new_table": "rag_profile_1_reindex_test",
            }
        )
    )

    response = client.post("/api/admin/rag/1/reindex", headers=AUTH)
    assert response.status_code == 409


def test_two_profiles_simultaneous(tmp_path, monkeypatch, corpus_paths):
    docs1 = tmp_path / "docs1"
    docs1.mkdir()
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    corpus_paths(docs1=docs1, docs2=docs2)
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    (docs1 / "a.txt").write_text("hello1")
    (docs2 / "b.txt").write_text("hello2")

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        TestClient(rag_app) as ctx_client,
    ):
        r1 = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        r2 = ctx_client.post("/api/admin/rag/2/reindex", headers=AUTH)
        assert r1.status_code == 202
        assert r2.status_code == 202
        table1 = r1.json()["table"]
        table2 = r2.json()["table"]

        _wait_task_done("1")
        _wait_task_done("2")

        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == table1
        assert pointer["2"]["table"] == table2


# --- Profile 2 independent ---


def test_reindex_profile2_independent(tmp_path, monkeypatch, corpus_paths):
    docs1 = tmp_path / "docs1"
    docs1.mkdir()
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    corpus_paths(docs1=docs1, docs2=docs2)
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    (docs2 / "b.txt").write_text("hello2")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()) as mock_pointer,
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/2/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]
        assert table_name.startswith("rag_profile_2_reindex_")

        _wait_task_done("2")
        mock_build.assert_called_once_with(table_name, str(docs2))
        mock_pointer.assert_awaited_once_with("2", table_name)


# --- Non-regression ---


def test_chat_proxy_still_works():
    response = TestClient(app).post("/api/chat")
    assert response.status_code == 401


def test_crud_still_works(tmp_path, monkeypatch):
    from io import BytesIO

    docs1, _ = _setup(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("test.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 201
    assert (docs1 / "test.txt").read_text() == "content"


# --- C3 : Tests déterministes des opérations concurrentes ---


def test_reindex_returns_202_immediately(tmp_path, monkeypatch):
    """HTTP 202 arrives while ingestion is still blocked, regardless of CPU load."""
    docs1, _ = _setup(tmp_path, monkeypatch)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def build(table, docs):
        started.set()
        try:
            assert release.wait(10)
        finally:
            finished.set()

    with (
        patch.object(rag_index, "build_index", side_effect=build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        TestClient(rag_app) as scoped,
    ):
        try:
            response = scoped.post("/api/admin/rag/1/reindex", headers=AUTH)
            assert response.status_code == 202
            assert response.json()["status"] == "RUNNING"
            assert started.wait(5)
            assert not finished.is_set()
            assert not rag_admin._reindex_tasks["1"].done()
        finally:
            release.set()
            _wait_task_done("1")
    assert finished.is_set()


def test_reindex_blocks_document_mutations(tmp_path, monkeypatch):
    """A4 : Les mutations documentaires sont bloquées pendant la réindexation."""
    from io import BytesIO

    docs1, _ = _setup(tmp_path, monkeypatch)

    # Créer un document avant la réindexation
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("existing.txt", BytesIO(b"existing"), "text/plain")},
    )
    assert response.status_code == 201

    ingestion_started, ingestion_release = threading.Event(), threading.Event()

    def controlled_build(table, docs):
        ingestion_started.set()
        assert ingestion_release.wait(10)

    loops = []

    with (
        patch.object(rag_index, "build_index", side_effect=controlled_build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
    ):

        async def scenario():
            loops.append(asyncio.get_running_loop())
            result = await rag_admin.trigger_reindex("1", str(docs1), "")
            assert result["status"] == "RUNNING"
            task = rag_admin._reindex_tasks["1"]
            try:
                assert await asyncio.to_thread(ingestion_started.wait, 5)

                corpus_lock = rag_admin._corpus_lock(docs1)
                assert corpus_lock.locked()

                with pytest.raises(rag_admin.ConflictError):
                    rag_documents.add_document(
                        "1", str(docs1), "", "new.txt", BytesIO(b"new")
                    )

                with pytest.raises(rag_admin.ConflictError):
                    rag_documents.replace_document(
                        "1",
                        str(docs1),
                        "",
                        "existing.txt",
                        "existing.txt",
                        BytesIO(b"replaced"),
                    )

                with pytest.raises(rag_admin.ConflictError):
                    rag_documents.delete_document("1", str(docs1), "", "existing.txt")

                response = client.get("/api/admin/rag/1/documents", headers=AUTH)
                assert response.status_code == 200
                assert len(response.json()["documents"]) == 1
            finally:
                ingestion_release.set()
                await asyncio.wait_for(task, 10)

        asyncio.run(scenario())
    assert loops[0].is_closed()
    assert not asyncio.all_tasks(loops[0])


def test_reindex_allows_mutations_after_completion(tmp_path, monkeypatch):
    """A4 : Les mutations sont autorisées après la fin de la réindexation."""
    from io import BytesIO

    docs1, _ = _setup(tmp_path, monkeypatch)

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        TestClient(rag_app) as scoped,
    ):
        try:
            response = scoped.post("/api/admin/rag/1/reindex", headers=AUTH)
            assert response.status_code == 202
            _wait_task_done("1")

            response = scoped.post(
                "/api/admin/rag/1/documents",
                headers=AUTH,
                files={"file": ("after.txt", BytesIO(b"after"), "text/plain")},
            )
            assert response.status_code == 201
        finally:
            _wait_task_done("1")


def test_reindex_never_deletes_active_table(tmp_path, monkeypatch):
    """A3 : Ne jamais supprimer une table devenue active."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "drop_table") as mock_drop,
        patch.object(rag_index, "cleanup_old_tables") as mock_cleanup,
        TestClient(rag_app) as ctx_client,
    ):
        # Déclencher la réindexation
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        # Attendre la fin
        _wait_task_done("1")

        # drop_table n'est pas appelé avec la table active
        for call in mock_drop.call_args_list:
            assert call.args[0] != table_name
        # cleanup_old_tables a été appelé
        mock_cleanup.assert_called_once_with("1")


def test_reindex_no_cleanup_during_ingestion(tmp_path, monkeypatch):
    """A3 : Éviter tout nettoyage pendant qu'un thread construit encore une table."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    # Simuler une longue ingestion
    def slow_build(table, docs):
        time.sleep(0.5)

    with (
        patch.object(rag_index, "build_index", side_effect=slow_build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "drop_table") as mock_drop,
        patch.object(rag_index, "cleanup_old_tables"),
        TestClient(rag_app) as ctx_client,
    ):
        # Déclencher la réindexation
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202

        # Pendant l'ingestion, drop_table n'est pas appelé
        time.sleep(0.1)
        mock_drop.assert_not_called()

        # Attendre la fin
        _wait_task_done("1")


@pytest.mark.parametrize("task_fails", [False, True], ids=["success", "failure"])
def test_shutdown_waits_for_reindex_tasks(monkeypatch, caplog, task_fails):
    monkeypatch.setattr(main, "RAG_MODE", True)
    monkeypatch.setattr(main, "admin", rag_admin, raising=False)
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    error = RuntimeError("simulated reindex failure")

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        shutdown_received = asyncio.Event()
        incoming = asyncio.Queue()
        outgoing = asyncio.Queue()

        async def reindex():
            started.set()
            try:
                await release.wait()
                if task_fails:
                    raise error
            finally:
                rag_admin._reindex_tasks.pop("1", None)

        async def receive():
            message = await incoming.get()
            if message["type"] == "lifespan.shutdown":
                shutdown_received.set()
            return message

        scope = {
            "type": "lifespan",
            "asgi": {"version": "3.0", "spec_version": "2.0"},
            "state": {},
        }
        lifecycle = asyncio.create_task(app(scope, receive, outgoing.put))
        tasks = [lifecycle]
        try:
            incoming.put_nowait({"type": "lifespan.startup"})
            assert await asyncio.wait_for(outgoing.get(), timeout=5) == {
                "type": "lifespan.startup.complete"
            }
            task = asyncio.create_task(reindex())
            tasks.append(task)
            rag_admin._reindex_tasks["1"] = task
            await asyncio.wait_for(started.wait(), timeout=5)

            incoming.put_nowait({"type": "lifespan.shutdown"})
            await asyncio.wait_for(shutdown_received.wait(), timeout=5)
            assert not task.done()
            assert not lifecycle.done()
            assert outgoing.empty(), "Shutdown completed before reindexation finished"

            release.set()
            assert await asyncio.wait_for(outgoing.get(), timeout=5) == {
                "type": "lifespan.shutdown.complete"
            }
            # Check completion before awaiting any worker ourselves.
            assert task.done()
            assert not task.cancelled()
            assert task.exception() is (error if task_fails else None)
            assert rag_admin._reindex_tasks == {}
            await asyncio.wait_for(lifecycle, timeout=5)
        finally:
            release.set()
            if not lifecycle.done():
                lifecycle.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())

    assert caplog.record_tuples == (
        [
            (
                "root",
                logging.ERROR,
                "[RAG] Reindex profile 1: error on shutdown: simulated reindex failure",
            )
        ]
        if task_fails
        else []
    )


def _cancel_queued_ingestion_worker(docs_dir: str, lancedb_path: str) -> None:
    """Exercise queued cancellation in a process the parent can time out safely."""
    from concurrent.futures import ThreadPoolExecutor

    rag_index.LANCEDB_PATH = lancedb_path
    release = threading.Event()
    corpus_lock = threading.Lock()
    corpus_lock.acquire()

    async def scenario():
        loop = asyncio.get_running_loop()
        queued = asyncio.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            loop.set_default_executor(executor)
            blocker = executor.submit(release.wait, 10)
            original_submit = executor.submit

            def submit(*args, **kwargs):
                future = original_submit(*args, **kwargs)
                queued.set()
                return future

            with (
                patch.object(executor, "submit", side_effect=submit),
                patch.object(rag_index, "build_index") as build,
                patch.object(rag_index, "validate_new_table") as validate,
                patch.object(rag_index, "drop_table") as drop,
                patch.object(rag_index, "update_pointer", new=AsyncMock()) as publish,
            ):
                task = asyncio.create_task(
                    rag_admin._run_reindex("1", docs_dir, "queued_table", corpus_lock)
                )
                rag_admin._reindex_tasks["1"] = task
                try:
                    await asyncio.wait_for(queued.wait(), timeout=5)
                    build.assert_not_called()
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    assert corpus_lock.locked()
                    build.assert_not_called()

                    release.set()
                    done, _ = await asyncio.wait([task], timeout=5)
                    assert task in done, "Queued ingestion cancellation did not finish"
                    assert task.cancelled()
                    assert not corpus_lock.locked()
                    assert "1" not in rag_admin._reindex_tasks
                    build.assert_called_once_with("queued_table", docs_dir)
                    validate.assert_called_once_with("queued_table", docs_dir)
                    drop.assert_called_once_with("queued_table")
                    publish.assert_not_called()
                finally:
                    release.set()
                    blocker.result(timeout=5)

    asyncio.run(scenario())


def _run_reindex_worker(worker: str, *args: str) -> None:
    # A regression must fail within a deadline, even if asyncio shutdown hangs.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys\n"
            "runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])\n",
            str(Path(__file__).resolve()),
            worker,
            *args,
        ],
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cancelled_reindex_queued_ingestion_finishes(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    rag_index._write_pointer_atomic({"1": {"table": "previous_table"}})
    _run_reindex_worker("_cancel_queued_ingestion_worker", str(docs1), str(lancedb_dir))
    assert rag_index.get_active_table("1") == "previous_table"
    status = rag_admin._read_status("1")
    assert status["status"] == "FAILED"
    assert status["error"] == "Cancelled"


def _portal_shutdown_worker(docs_dir: str, lancedb_path: str, phase: str) -> None:
    """Close the real portal while ingestion or cleanup is queued in its pool."""
    from concurrent.futures import ThreadPoolExecutor

    rag_index.LANCEDB_PATH = lancedb_path
    queued, release = threading.Event(), threading.Event()
    corpus_lock = rag_admin._corpus_lock(Path(docs_dir))
    original_submit = asyncio.BaseEventLoop.run_in_executor
    original_cancel = getattr(asyncio_runners, "_cancel_all_tasks")
    shutdowns = []

    def check_guard(*args):
        assert corpus_lock.locked()

    with (
        patch.object(rag_index, "build_index", side_effect=check_guard) as build,
        patch.object(rag_index, "validate_new_table") as validate,
        patch.object(
            rag_index, "cleanup_old_tables", side_effect=check_guard
        ) as cleanup,
        patch.object(rag_index, "drop_table") as drop,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):

        def submit(loop, pool, function, *args):
            arguments = getattr(function, "args", ())
            operation = arguments[0] if arguments else None
            target = (
                getattr(operation, "__name__", "") == "_ingest"
                if phase == "ingestion"
                else operation is cleanup
            )
            if target:
                loop.set_default_executor(executor)
                executor.submit(release.wait, 10)
            future = original_submit(loop, pool, function, *args)
            if target:
                queued.set()
            return future

        def cancel_all(loop):
            shutdowns.append(True)
            # Let executor cancellation callbacks run before releasing its queue.
            loop.call_soon(loop.call_soon, release.set)
            return original_cancel(loop)

        with (
            patch.object(asyncio.BaseEventLoop, "run_in_executor", submit),
            patch.object(asyncio_runners, "_cancel_all_tasks", cancel_all),
            TestClient(rag_app) as scoped,
        ):
            response = scoped.post("/api/admin/rag/1/reindex", headers=AUTH)
            assert response.status_code == 202
            assert queued.wait(5)
            assert corpus_lock.locked()
            if phase == "ingestion":
                build.assert_not_called()
            else:
                cleanup.assert_not_called()

        assert shutdowns
        assert release.is_set()
        assert not corpus_lock.locked()
        assert "1" not in rag_admin._reindex_tasks
        build.assert_called_once_with(response.json()["table"], docs_dir)
        validate.assert_called_once_with(response.json()["table"], docs_dir)
        if phase == "ingestion":
            cleanup.assert_not_called()
            drop.assert_called_once_with(response.json()["table"])
        else:
            cleanup.assert_called_once_with("1")
            drop.assert_not_called()


@pytest.mark.parametrize("phase", ["ingestion", "cleanup"])
def test_portal_shutdown_finishes_queued_worker(tmp_path, monkeypatch, phase):
    docs, storage = _setup(tmp_path, monkeypatch)
    rag_index._write_pointer_atomic({"1": {"table": "previous_table"}})
    _run_reindex_worker("_portal_shutdown_worker", str(docs), str(storage), phase)
    status = rag_admin._read_status("1")
    if phase == "ingestion":
        assert status["status"] == "FAILED"
        assert status["error"] == "Cancelled"
        assert rag_index.get_active_table("1") == "previous_table"
    else:
        assert status["status"] == "SUCCESS"
        assert status["last_success_at"]
        assert rag_index.get_active_table("1") == status["indexed_table"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_global_cancellation_waits_for_running_cleanup(
    tmp_path, monkeypatch, cleanup_fails
):
    docs, _ = _setup(tmp_path, monkeypatch)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def cleanup(profile):
        started.set()
        try:
            assert release.wait(5)
            if cleanup_fails:
                raise RuntimeError("cleanup failed")
        finally:
            finished.set()

    async def publish(profile, table):
        rag_index._write_pointer_atomic({profile: {"table": table}})

    monkeypatch.setattr(rag_index, "build_index", lambda *args: None)
    monkeypatch.setattr(rag_index, "validate_new_table", lambda *args: None)
    monkeypatch.setattr(rag_index, "update_pointer", publish)
    monkeypatch.setattr(rag_index, "cleanup_old_tables", cleanup)

    async def scenario():
        lock = rag_admin._corpus_lock(docs)
        lock.acquire()
        task = asyncio.create_task(rag_admin._run_reindex("1", str(docs), "new", lock))
        rag_admin._reindex_tasks["1"] = task
        tasks = []
        try:
            assert await asyncio.to_thread(started.wait, 5)
            tasks = list(asyncio.all_tasks() - {asyncio.current_task()})
            for pending in tasks:
                pending.cancel()
            done, _ = await asyncio.wait(tasks, timeout=1)
            assert task not in done
            assert lock.locked()
            assert not finished.is_set()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
        assert finished.is_set()
        assert not lock.locked()
        assert "1" not in rag_admin._reindex_tasks
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    assert rag_admin._read_status("1")["status"] == "SUCCESS"
    assert rag_index.get_active_table("1") == "new"


def test_cancelled_reindex_waits_for_ingestion(tmp_path, monkeypatch):
    """A3 : Une réindexation annulée attend la fin du thread d'ingestion."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    # Simuler une ingestion longue
    ingestion_done = threading.Event()

    def slow_build(table, docs):
        time.sleep(1.0)
        ingestion_done.set()

    with (
        patch.object(rag_index, "build_index", side_effect=slow_build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "drop_table") as mock_drop,
        patch.object(rag_index, "cleanup_old_tables") as mock_cleanup,
        TestClient(rag_app) as ctx_client,
    ):
        # Déclencher la réindexation
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        # Attendre un peu pour que l'ingestion soit en cours
        time.sleep(0.5)

        # Annuler la tâche
        task = rag_admin._reindex_tasks.get("1")
        if task:
            task.cancel()

        # Attendre que l'ingestion soit terminée
        ingestion_done.wait(timeout=5.0)

        # Attendre que la tâche soit terminée
        _wait_task_done("1", timeout=10.0)

        # drop_table n'a pas été appelé (la table n'est pas active)
        # ou a été appelé avec la bonne table
        if mock_drop.called:
            mock_drop.assert_called_once_with(table_name)
        # cleanup_old_tables n'est pas appelé en cas d'annulation
        mock_cleanup.assert_not_called()


def test_cancelled_during_cleanup_keeps_success_status(tmp_path, monkeypatch):
    """Une annulation pendant le cleanup ne doit pas écraser le statut SUCCESS.

    Le pointeur a déjà été basculé avec succès avant le nettoyage : le statut
    reste SUCCESS même si la tâche de réindexation est annulée pendant
    cleanup_old_tables.
    """
    docs1, _ = _setup(tmp_path, monkeypatch)

    cleanup_started = threading.Event()
    cleanup_release = threading.Event()

    def blocking_cleanup(profil):
        cleanup_started.set()
        cleanup_release.wait(timeout=10.0)

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "cleanup_old_tables", side_effect=blocking_cleanup),
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202
        table_name = response.json()["table"]

        # Attendre que le nettoyage soit effectivement en cours (le pointeur
        # est déjà basculé, le statut est déjà SUCCESS).
        assert cleanup_started.wait(timeout=10.0)

        task = rag_admin._reindex_tasks.get("1")
        assert task is not None
        task.cancel()

        # Libérer le nettoyage bloqué pour que la tâche puisse se terminer.
        cleanup_release.set()
        _wait_task_done("1")

        status = rag_admin.get_reindex_status("1", str(docs1), "")
        assert status["status"] == "SUCCESS"
        assert status["new_table"] == table_name
        assert status["error"] is None


def test_cancelled_cleanup_does_not_release_lock_prematurely(tmp_path, monkeypatch):
    """Annuler une tâche pendant un cleanup_old_tables bloqué ne libère pas
    prématurément le verrou de corpus : on vérifie le verrou pendant que le
    thread de nettoyage continue, puis sa libération après la fin."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    cleanup_started = threading.Event()
    cleanup_release = threading.Event()
    cleanup_done = threading.Event()

    def blocking_cleanup(profil):
        cleanup_started.set()
        cleanup_release.wait(timeout=10.0)
        cleanup_done.set()

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "drop_table"),
        patch.object(rag_index, "cleanup_old_tables", side_effect=blocking_cleanup),
        TestClient(rag_app) as ctx_client,
    ):
        response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
        assert response.status_code == 202

        # Attendre que le nettoyage soit effectivement en cours.
        assert cleanup_started.wait(timeout=10.0)

        task = rag_admin._reindex_tasks.get("1")
        assert task is not None
        task.cancel()

        # Pendant que le thread de nettoyage continue (bloqué), le verrou de
        # corpus doit rester acquis.
        corpus_lock = rag_admin._corpus_lock(docs1)
        assert corpus_lock.locked(), (
            "Le verrou de corpus a été libéré avant la fin du nettoyage"
        )

        # Libérer le nettoyage : la tâche doit attendre sa fin avant de
        # libérer le verrou.
        cleanup_release.set()
        assert cleanup_done.wait(timeout=10.0)
        _wait_task_done("1", timeout=10.0)

        # Après la fin effective du nettoyage, le verrou est libéré.
        assert not corpus_lock.locked()


# --- Cleanup old tables ---


def test_cleanup_old_tables_keeps_active_and_previous(tmp_path, monkeypatch):
    """Garde la table active et la plus récente, programme la suppression des autres."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    # Simuler des mtimes différents : prev est la plus récente
    import os
    import time as time_mod

    base = time_mod.time()
    os.utime(lancedb_dir / "rag_profile_1.lance", (base - 300, base - 300))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old1.lance", (base - 200, base - 200))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (base - 100, base - 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_prev.lance", (base, base))

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # Les tables ne sont pas supprimées immédiatement
    remaining = set(conn.list_tables().tables)
    assert remaining == {
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    }

    # Les tables à supprimer sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old1" in pending
    assert "rag_profile_1_reindex_old2" in pending
    assert "rag_profile_1_reindex_prev" not in pending


def test_cleanup_old_tables_single_table(tmp_path, monkeypatch):
    """Une seule table (active) : rien n'est supprimé."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}


def test_cleanup_old_tables_no_pointer(tmp_path, monkeypatch):
    """Pas de pointeur : pas d'exception, rien n'est supprimé."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])

    # Pas de pointeur écrit
    rag_index.cleanup_old_tables("1")

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}


def test_cleanup_old_tables_schedules_deletion(tmp_path, monkeypatch):
    """cleanup_old_tables programme la suppression au lieu de supprimer immédiatement."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    import os
    import time as time_mod

    base = time_mod.time()
    os.utime(lancedb_dir / "rag_profile_1.lance", (base - 300, base - 300))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old1.lance", (base - 200, base - 200))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (base - 100, base - 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_prev.lance", (base, base))

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # Les tables ne sont pas supprimées immédiatement
    remaining = set(conn.list_tables().tables)
    assert remaining == {
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_prev",
    }

    # Les tables à supprimer sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old1" in pending
    assert "rag_profile_1_reindex_old2" in pending
    assert "rag_profile_1_reindex_prev" not in pending


def test_process_pending_deletions_after_delay(tmp_path, monkeypatch):
    """process_pending_deletions supprime les tables après le délai."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée il y a 61 secondes
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1"}

    # Le fichier pending_deletes.json est vide
    pending = rag_index._load_pending_deletes()
    assert pending == {}


def test_process_pending_deletions_before_delay(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas avant le délai."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée il y a 30 secondes (délai = 60s)
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 30}
    )

    rag_index.process_pending_deletions()

    # La table est toujours là
    remaining = set(conn.list_tables().tables)
    assert remaining == {"rag_profile_1", "rag_profile_1_reindex_old"}

    # Le fichier pending_deletes.json contient toujours la table
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_process_pending_deletions_missing_table(tmp_path, monkeypatch):
    """process_pending_deletions gère une table déjà supprimée."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])

    # Simuler une suppression programmée pour une table qui n'existe plus
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_gone": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # Pas d'exception, le fichier est vide
    pending = rag_index._load_pending_deletes()
    assert pending == {}


def test_process_pending_deletions_skips_active_table(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas une table qui est devenue active.

    La table active est retirée des suppressions programmées (elle ne doit
    plus y figurer) et reste présente dans LanceDB.
    """
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Le pointeur référence la table "old" (elle est devenue active)
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old"}})

    # Simuler une suppression programmée il y a 61 secondes
    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # La table active n'est pas supprimée
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining

    # La table active est retirée des suppressions programmées
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" not in pending


def test_cleanup_old_tables_excludes_reindexing_table(tmp_path, monkeypatch):
    """cleanup_old_tables n'exclut pas la table en cours de reindexation."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    for name in (
        "rag_profile_1",
        "rag_profile_1_reindex_old1",
        "rag_profile_1_reindex_old2",
        "rag_profile_1_reindex_reindexing",
    ):
        conn.create_table(name, data=[{"vector": [0.0], "id": "1"}])

    # Simuler une reindexation en cours
    import json

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "new_table": "rag_profile_1_reindex_reindexing",
            }
        )
    )

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    rag_index.cleanup_old_tables("1")

    # La table en reindexation n'est pas programmée pour suppression
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_reindexing" not in pending
    # La table active n'est pas programmée pour suppression
    assert "rag_profile_1" not in pending
    # Une des anciennes tables est programmée pour suppression (l'autre est conservée)
    assert (
        "rag_profile_1_reindex_old1" in pending
        or "rag_profile_1_reindex_old2" in pending
    )


def test_schedule_table_deletion_concurrent(tmp_path, monkeypatch):
    """_schedule_table_deletion est thread-safe : deux threads en parallèle."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    import threading

    barrier = threading.Barrier(2)

    def schedule(table_name):
        barrier.wait()
        rag_index._schedule_table_deletion(table_name)

    t1 = threading.Thread(target=schedule, args=("table_a",))
    t2 = threading.Thread(target=schedule, args=("table_b",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Les deux tables sont dans pending_deletes.json
    pending = rag_index._load_pending_deletes()
    assert "table_a" in pending
    assert "table_b" in pending


# --- Registre des tables en cours d'utilisation (point 1) ---


def test_table_in_use_context_manager_success(tmp_path, monkeypatch):
    """Le compteur d'utilisation est libéré après un succès."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    assert not rag_index.is_table_in_use("t1")
    with rag_index.table_in_use("t1"):
        assert rag_index.is_table_in_use("t1")
        assert rag_index.in_use_tables() == {"t1"}
    assert not rag_index.is_table_in_use("t1")
    assert rag_index.in_use_tables() == set()


def test_table_in_use_context_manager_exception(tmp_path, monkeypatch):
    """Le compteur d'utilisation est libéré après une exception."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    with pytest.raises(RuntimeError, match="boom"):
        with rag_index.table_in_use("t1"):
            assert rag_index.is_table_in_use("t1")
            raise RuntimeError("boom")
    assert not rag_index.is_table_in_use("t1")


def test_table_in_use_context_manager_nested(tmp_path, monkeypatch):
    """Le compteur est incrémenté/décrémenté de façon équilibrée (imbriquement)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    with rag_index.table_in_use("t1"):
        assert rag_index.is_table_in_use("t1")
        with rag_index.table_in_use("t1"):
            assert rag_index.is_table_in_use("t1")
        # Le premier niveau est toujours actif
        assert rag_index.is_table_in_use("t1")
    assert not rag_index.is_table_in_use("t1")


def test_blocked_search_protects_table_from_reindex_and_cleanup(tmp_path, monkeypatch):
    """Une recherche RAG bloquée conserve une table comme "utilisée" : deux
    réindexations/nettoyages ne peuvent pas la supprimer. Elle devient
    supprimable après la fin de la recherche."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    # La table "old" est programmée pour suppression depuis 61 s.
    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # Simuler une recherche bloquée qui utilise la table "old".
    with rag_index.table_in_use("rag_profile_1_reindex_old"):
        # Un nettoyage ne programme pas la table en cours d'utilisation.
        rag_index.cleanup_old_tables("1")
        pending = rag_index._load_pending_deletes()
        assert "rag_profile_1_reindex_old" not in pending

        # Le traitement des suppressions différées ne la supprime pas.
        rag_index.process_pending_deletions()
        remaining = set(conn.list_tables().tables)
        assert "rag_profile_1_reindex_old" in remaining
        # Elle est retirée des suppressions programmées (comportement sûr).
        pending = rag_index._load_pending_deletes()
        assert "rag_profile_1_reindex_old" not in pending

    # Après la fin de la recherche, la table n'est plus protégée.
    assert not rag_index.is_table_in_use("rag_profile_1_reindex_old")
    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )
    rag_index.process_pending_deletions()
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" not in remaining


def test_process_pending_deletions_invalid_pointer_deletes_nothing(
    tmp_path, monkeypatch
):
    """Si le pointeur est invalide, aucune table n'est supprimée."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])

    # Pointeur corrompu.
    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text("{invalid json")

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    # Aucune table n'est supprimée.
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    # La table reste programmée (elle sera réévaluée au prochain passage).
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_process_pending_deletions_skips_reindexing_table(tmp_path, monkeypatch):
    """process_pending_deletions ne supprime pas une table en réindexation."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table(
        "rag_profile_1_reindex_running", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    status_file = lancedb_dir / "reindex_status_1.json"
    status_file.write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "new_table": "rag_profile_1_reindex_running",
            }
        )
    )

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_running": time_mod.time() - 61}
    )

    rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_running" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_running" not in pending


def test_cleanup_reconciles_pending_deletes(tmp_path, monkeypatch):
    """Une table déjà dans pending_deletes.json puis ajoutée à keep est retirée
    des suppressions programmées (opération de réconciliation)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old2", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    # Les deux anciennes tables sont déjà programmées pour suppression.
    rag_index._write_pending_deletes_atomic(
        {
            "rag_profile_1_reindex_old1": time_mod.time() - 61,
            "rag_profile_1_reindex_old2": time_mod.time() - 61,
        }
    )

    # Le pointeur est basculé vers old1 : elle devient active (keep).
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old1"}})

    # Les créations peuvent partager le même mtime sur ce système de fichiers.
    os.utime(lancedb_dir / "rag_profile_1.lance", (100, 100))
    os.utime(lancedb_dir / "rag_profile_1_reindex_old2.lance", (200, 200))

    rag_index.cleanup_old_tables("1")

    pending = rag_index._load_pending_deletes()
    # old1 est devenue active : retirée des suppressions programmées.
    assert "rag_profile_1_reindex_old1" not in pending
    # old2 est la plus récente des autres : conservée, retirée des suppressions.
    assert "rag_profile_1_reindex_old2" not in pending
    # rag_profile_1 (l'ancienne active) n'est plus active ni la plus récente :
    # elle est programmée pour suppression.
    assert "rag_profile_1" in pending


def _multiproc_pending_deletes_worker(lancedb_path: str, table_name: str) -> None:
    """Schedule a table deletion in a fresh process using the test directory."""
    import os as _os

    _os.environ["LANCEDB_PATH"] = lancedb_path
    from core.rag import index as _rag_index

    _rag_index.LANCEDB_PATH = lancedb_path
    _rag_index._schedule_table_deletion(table_name)


def test_pending_deletes_two_processes_no_loss_no_corruption(tmp_path, monkeypatch):
    """Deux processus distincts modifient simultanément pending_deletes.json
    sans perte d'entrée ni JSON corrompu (verrou interprocessus flock)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    import multiprocessing as mp

    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    ctx = mp.get_context("spawn")
    tables = [f"proc_table_{i}" for i in range(4)]
    with ctx.Pool(4) as pool:
        pool.starmap_async(
            _multiproc_pending_deletes_worker,
            [(str(lancedb_dir), t) for t in tables],
        ).get(timeout=30)

    pending = rag_index._load_pending_deletes()
    # Aucune entrée perdue, JSON valide.
    for t in tables:
        assert t in pending
    # Le fichier est un JSON valide (déjà prouvé par _load_pending_deletes).
    with open(lancedb_dir / "pending_deletes.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict)
    for t in tables:
        assert t in data


def test_process_pending_deletions_revalidates_before_drop(tmp_path, monkeypatch):
    """Le nettoyage revalide l'état juste avant drop_table : une table qui
    devient active (ou en cours d'utilisation) entre le calcul de to_delete et
    le drop n'est pas supprimée (limitation de la fenêtre TOCTOU)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    # Pointeur initial : rag_profile_1 est active, "old" n'est pas active.
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # Le pointeur est basculé vers "old" juste avant le drop : la revalidation
    # (qui lit le pointeur au moment du traitement) doit voir la table comme
    # active et ne pas la supprimer.
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_old"}})

    rag_index.process_pending_deletions()

    # La table est devenue active : elle n'est pas supprimée.
    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" not in pending


def test_process_pending_deletions_revalidates_in_use_before_drop(
    tmp_path, monkeypatch
):
    """Une table en cours d'utilisation au moment du drop n'est pas supprimée
    (revalidation immédiate)."""
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    conn = lancedb.connect(str(lancedb_dir))
    conn.create_table("rag_profile_1", data=[{"vector": [0.0], "id": "1"}])
    conn.create_table("rag_profile_1_reindex_old", data=[{"vector": [0.0], "id": "1"}])
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    import time as time_mod

    rag_index._write_pending_deletes_atomic(
        {"rag_profile_1_reindex_old": time_mod.time() - 61}
    )

    # La table est marquée comme utilisée (recherche en cours) au moment du
    # traitement.
    with rag_index.table_in_use("rag_profile_1_reindex_old"):
        rag_index.process_pending_deletions()

    remaining = set(conn.list_tables().tables)
    assert "rag_profile_1_reindex_old" in remaining
    pending = rag_index._load_pending_deletes()
    assert "rag_profile_1_reindex_old" in pending


def test_repeated_cleanup_cancellation_keeps_corpus_locked(tmp_path, monkeypatch):
    docs, _ = _setup(tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def cleanup(profil):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(rag_index, "build_index", lambda *args: None)
    monkeypatch.setattr(rag_index, "validate_new_table", lambda *args: None)
    monkeypatch.setattr(rag_index, "cleanup_old_tables", cleanup)
    monkeypatch.setattr(rag_index, "update_pointer", AsyncMock())

    async def scenario():
        lock = rag_admin._corpus_lock(docs)
        lock.acquire()
        task = asyncio.create_task(rag_admin._run_reindex("1", str(docs), "new", lock))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(5):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert lock.locked()
                assert not task.done()
        finally:
            release.set()
            await asyncio.wait_for(task, 5)
        assert not lock.locked()

    asyncio.run(scenario())


def test_busy_pending_table_is_deleted_after_release(tmp_path, monkeypatch):
    _, directory = _setup(tmp_path, monkeypatch)
    conn = lancedb.connect(str(directory))
    name = "rag_profile_1_reindex_old"
    conn.create_table(name, data=[{"id": "1", "vector": [0.0]}])
    rag_index._write_pending_deletes_atomic({name: time.time() - 61})
    with rag_index.table_in_use(name):
        rag_index.process_pending_deletions()
        assert name in rag_index._load_pending_deletes()
        assert name in conn.list_tables().tables
    rag_index.process_pending_deletions()
    assert name not in conn.list_tables().tables
    assert name not in rag_index._load_pending_deletes()


def test_deletion_excludes_new_reservation_until_drop_finishes(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    name = "rag_profile_1_reindex_old"
    rag_index._write_pending_deletes_atomic({name: time.time() - 61})
    attempted = threading.Event()
    reserved = threading.Event()
    threads = []

    def reserve():
        attempted.set()
        with rag_index.table_selection():
            reserved.set()

    def drop(table):
        assert table == name
        thread = threading.Thread(target=reserve)
        threads.append(thread)
        thread.start()
        assert attempted.wait(2)
        assert not reserved.wait(0.05)

    conn = MagicMock()
    conn.list_tables.return_value.tables = [name]
    conn.drop_table.side_effect = drop
    monkeypatch.setattr(rag_index.lancedb, "connect", lambda *args: conn)
    try:
        rag_index.process_pending_deletions()
    finally:
        for thread in threads:
            thread.join(timeout=2)
    assert reserved.is_set()
    conn.drop_table.assert_called_once_with(name)


def test_real_documentary_copy_builds_independent_index(local_rag, monkeypatch):
    """Exercise actual document copying and LanceDB with only SDK HTTP intercepted."""
    docs1, docs2, requests = local_rag
    (docs1 / "nested/empty").mkdir(parents=True)
    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_corpus_locks", {})
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    target = config_store.create_profile("Independent copy")
    target_directory = Path(config_store.get_corpus(target.id).docs_dir)
    rag_index.bootstrap_if_needed("1", str(docs1))
    original_pointer = rag_index.get_active_table("1")

    async def copy():
        response = await rag_admin.copy_corpus(
            str(target.id), str(docs1), str(docs2), 1, "Copied originals"
        )
        assert response["status"] == "RUNNING"
        await asyncio.wait_for(rag_admin._reindex_tasks[str(target.id)], 10)

    asyncio.run(copy())
    assert rag_admin._read_status(str(target.id))["status"] == "SUCCESS"
    assert config_store.get_profile(target.id).rag_context_profile_id is None
    assert config_store.get_corpus(target.id).display_name == "Copied originals"
    assert (target_directory / "nested/empty").is_dir()
    assert (target_directory / "guide_0.txt").read_bytes() == (
        docs1 / "guide_0.txt"
    ).read_bytes()
    assert not (target_directory / "guide_0.txt").samefile(docs1 / "guide_0.txt")
    copied_pointer = rag_index.get_active_table(str(target.id))
    assert copied_pointer != original_pointer
    assert rag_index.get_active_table("1") == original_pointer
    assert rag_index._table_row_count(copied_pointer) == 3
    assert rag_index._table_row_count(original_pointer) == 3
    config_store.update_profile(
        target.id,
        {
            "rag_context_profile_id": target.id,
            "model": "copy-model",
            "system_prompt": "Independent prompt",
        },
    )
    config_store.set_active_profiles([1, 2, target.id])
    messages, _, _ = asyncio.run(
        rag.inject_context_with_docs(
            [{"role": "user", "content": "Inscription"}], str(target.id)
        )
    )
    assert messages[0] == {"role": "system", "content": "Independent prompt"}
    assert "campus alpha" in messages[-1]["content"]
    assert requests[-1][0] == "/v1/rerank"
    rag_documents.replace_document(
        str(target.id),
        str(docs1),
        str(docs2),
        "guide_0.txt",
        "guide_0.txt",
        iter([b"Edited copy"]),
        own=True,
    )
    assert (target_directory / "guide_0.txt").read_bytes() == b"Edited copy"
    assert b"campus alpha" in (docs1 / "guide_0.txt").read_bytes()


def test_nested_markdown_ingestion_with_real_agno_and_mocked_services(local_rag):
    docs1, _, requests = local_rag
    for existing in docs1.glob("*.txt"):
        existing.unlink()
    for path, content in (
        ("guide.md", "# Inscription\n\nProcédure générale."),
        ("campus/guide.md", "# Campus\n\nAccueil et inscriptions."),
        ("campus/etrangers/visa.md", "# Visa\n\nDocuments nécessaires."),
        ("campus/etrangers/aide.md", "Sans titre, une procédure en Markdown."),
    ):
        target = docs1 / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    rag_index.build_index("markdown_probe", str(docs1))
    rag_index.validate_new_table("markdown_probe", str(docs1))
    assert rag_index._table_row_count("markdown_probe") >= 4
    assert any(path == "/embeddings" for path, _ in requests)


@pytest.mark.parametrize("reranking", [False, True])
@pytest.mark.parametrize("documentary_header", [False, True])
def test_source_url_survives_chunks_shared_retrieval_and_csv(
    local_rag, tmp_path, monkeypatch, reranking, documentary_header
):
    from agno.knowledge.reader.markdown_reader import MarkdownReader
    from core.profiles import resolve_chat_profile

    docs1, _, requests = local_rag
    path = docs1 / "campus" / "guide.md"
    path.parent.mkdir()
    url = "https://inscriptions.unistra.fr/calendrier?année=2026"
    header = f'---\nsource_url: "{url}"\ntitle: Guide\n---\n'
    if documentary_header:
        header = (
            '---\n\ndocument_id: "doc_calendrier_001"\n'
            f'source_url: "{url}"\n'
            'title: "Calendrier des inscriptions"\n'
            'institution: "Université de Strasbourg"\nlanguage: "fr"\n'
            'category:\n\n  - "inscription"\n  - "calendrier"\n'
            'target_audience:\n  - "étudiants"\nacademic_year: "2026-2027"\n'
            "updated_at: 2026-12-03\noptional_field: null\n\n---\n\n"
        )
    path.write_text(
        header
        + "Inscription campus alpha, première procédure. " * 100
        + "Inscription campus alpha, seconde procédure. " * 100,
        encoding="utf-8",
    )
    original_chunks = MarkdownReader().read(path)
    assert len(original_chunks) > 1
    for profile_id in (1, 2):
        config_store.save_profile_reranker(
            profile_id, (reranking, "test-reranker", 10, 10)
        )
    config_store.update_profile(2, {"rag_context_profile_id": 1})
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    rag_index.bootstrap_if_needed("1", str(docs1))

    table = lancedb.connect(rag_index.LANCEDB_PATH).open_table("rag_profile_1")
    payloads = [json.loads(row["payload"]) for row in table.to_arrow().to_pylist()]
    persisted = tmp_path / "persisted_payloads.json"
    # A fresh interpreter reads the published table without the ingestion objects.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, lancedb\n"
            "from pathlib import Path\n"
            "table = lancedb.connect(sys.argv[1]).open_table(sys.argv[2])\n"
            "rows = table.to_arrow().select(['payload']).to_pylist()\n"
            "Path(sys.argv[3]).write_text(json.dumps(rows), encoding='utf-8')\n",
            rag_index.LANCEDB_PATH,
            "rag_profile_1",
            str(persisted),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=30,
    )
    assert [
        json.loads(row["payload"])
        for row in json.loads(persisted.read_text(encoding="utf-8"))
    ] == payloads
    stored = [
        item
        for item in payloads
        if item["meta_data"]["source_path"] == "campus/guide.md"
    ]
    assert len(stored) == len(original_chunks)
    for original in original_chunks:
        item = next(item for item in stored if item["content"] == original.content)
        assert item["meta_data"]["source_url"] == url
        for key, value in original.meta_data.items():
            assert item["meta_data"][key] == value

    for profile in ("1", "2"):
        selected = resolve_chat_profile(profile)
        log = chat_logs.ChatLog(
            request_id=f"request-{profile}",
            question="Inscription",
            answer="Réponse complète.",
            profile_id=profile,
            model=selected.model,
            rag_mode=True,
        )
        messages = asyncio.run(
            main.chat_service.inject_rag_context(
                [{"role": "user", "content": log.question}], selected, log, profile
            )
        )
        assert len(log.retrieved_contexts) == len(payloads)
        for context, source in zip(
            log.retrieved_contexts, log.retrieved_sources, strict=True
        ):
            payload = next(item for item in payloads if item["content"] == context)
            metadata = payload["meta_data"]
            assert source == {
                "source": metadata["source_path"],
                "source_url": metadata.get("source_url"),
                "page": metadata.get("page"),
                "chunk": metadata.get("chunk"),
            }
        references = "\n\n".join(
            f"[{index}] {context}"
            for index, context in enumerate(log.retrieved_contexts, 1)
        )
        assert f"<references>\n{references}\n</references>" in messages[-1]["content"]
        if reranking:
            assert requests[-1][0] == "/v1/rerank"
            assert log.retrieved_contexts == list(
                reversed(requests[-1][1]["documents"])
            )
        else:
            assert not any(endpoint == "/v1/rerank" for endpoint, _ in requests)
        chat_logs.log_to_csv(log)

    csv_path = next((tmp_path / "logs").glob("*.csv"))
    rows = chat_logs.read_rich_rows(csv_path)
    assert len(rows) == 2
    for row in rows:
        record = dict(zip(chat_logs.RICH_LOG_COLUMNS, row, strict=True))
        contexts = json.loads(record["retrieved_contexts"])
        sources = json.loads(record["retrieved_sources"])
        assert len(contexts) == len(sources) == len(payloads)
        for context, source in zip(contexts, sources, strict=True):
            assert source["source_url"] == (
                url if context in {doc.content for doc in original_chunks} else None
            )


def test_pdf_reader_content_and_page_metadata_are_preserved(local_rag):
    from agno.knowledge.reader.pdf_reader import PDFReader
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    docs1, _, _ = local_rag
    path = docs1 / "guide.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    )
                }
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 72 720 Td (Inscription PDF https://body.example) Tj ET"
    )
    page[NameObject("/Contents")] = stream
    writer.write(path)
    original = PDFReader().read(path)
    assert original
    assert original[0].meta_data["page"] == 1
    rag_index.build_index("pdf_metadata", str(docs1))
    table = lancedb.connect(rag_index.LANCEDB_PATH).open_table("pdf_metadata")
    payloads = [json.loads(row["payload"]) for row in table.to_arrow().to_pylist()]
    stored = [
        item for item in payloads if item["meta_data"]["source_path"] == "guide.pdf"
    ]
    assert len(stored) == len(original)
    for doc in original:
        item = next(item for item in stored if item["content"] == doc.content)
        assert "source_url" not in item["meta_data"]
        for key, value in doc.meta_data.items():
            assert item["meta_data"][key] == value


def test_existing_index_gains_source_url_only_after_reindex(local_rag, monkeypatch):
    docs1, _, _ = local_rag
    path = docs1 / "guide.md"
    path.write_text(
        "---\nsource_url: https://example.org\n---\nInscription, guide existant.",
        encoding="utf-8",
    )
    with monkeypatch.context() as legacy:
        legacy.setattr(
            rag_index,
            "_document_metadata",
            lambda path, relative: {"source_path": relative},
        )
        rag_index.bootstrap_if_needed("1", str(docs1))
    rag_index.bootstrap_if_needed("1", str(docs1))
    agent, table = rag.get_agent("1")
    assert table == "rag_profile_1"
    assert isinstance(agent.knowledge, rag_index.Knowledge)
    legacy_docs = agent.knowledge.search("Inscription", max_results=10)
    assert legacy_docs
    assert all("source_url" not in doc.meta_data for doc in legacy_docs)

    rag_index.build_index("with_source_urls", str(docs1))
    rag_index.validate_new_table("with_source_urls", str(docs1))
    asyncio.run(rag_index.update_pointer("1", "with_source_urls"))
    agent, table = rag.get_agent("1")
    assert table == "with_source_urls"
    assert isinstance(agent.knowledge, rag_index.Knowledge)
    updated = agent.knowledge.search("Inscription", max_results=10)
    assert any(
        doc.meta_data.get("source_url") == "https://example.org" for doc in updated
    )
    assert rag_index._table_exists("rag_profile_1")


@pytest.mark.parametrize("failure", ["embedding", "vector", "reader"])
def test_failed_ingestion_keeps_published_index_and_last_success(
    local_rag, monkeypatch, failure
):
    docs1, docs2, _ = local_rag
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_delayed_pending_deletions", AsyncMock())

    async def reindex():
        result = await rag_admin.trigger_reindex("1", str(docs1), str(docs2))
        await asyncio.wait_for(rag_admin._reindex_tasks["1"], 10)
        return result["table"]

    old_table = asyncio.run(reindex())
    first = rag_admin.corpus_info("1", str(docs1), str(docs2))
    assert first["status"]["status"] == "SUCCESS"
    assert first["last_success_at"]
    assert first["dirty"] is False
    target = docs1 / "campus/etrangers/new.md"
    target.parent.mkdir(parents=True)
    target.write_text("# Inscription\n\nNouveau document.", encoding="utf-8")
    with monkeypatch.context() as failed:
        if failure == "embedding":
            failed.setattr(
                rag_index.OpenAIEmbedder,
                "get_embedding_and_usage",
                lambda *a, **k: ([], None),
            )
        elif failure == "vector":

            def fail_write(*args, **kwargs):
                raise ValueError("Simulated vector storage error")

            failed.setattr(rag_index.LanceDb, "upsert", fail_write)
        else:
            from agno.knowledge.reader.markdown_reader import MarkdownReader

            failed.setattr(MarkdownReader, "read", lambda *a, **k: [])
        failed_table = asyncio.run(reindex())
    info = rag_admin.corpus_info("1", str(docs1), str(docs2))
    assert info["status"]["status"] == "FAILED"
    assert info["last_success_at"] == first["last_success_at"]
    assert info["dirty"] is True and info["indexed"] is True
    assert rag_index.get_active_table("1") == old_table
    assert rag_index._table_exists(old_table)
    assert not rag_index._table_exists(failed_table)
    assert "Échec de l'indexation de '" in info["status"]["error"]
    if failure == "reader":
        assert "campus/etrangers/new.md" in info["status"]["error"]
    results = rag_index._build_knowledge(old_table).search(
        "Inscription campus alpha", max_results=1
    )
    assert results and "alpha" in results[0].content


def test_embedding_changes_publish_per_corpus_and_preserve_previous_index(
    local_rag, monkeypatch
):
    docs1, docs2, requests = local_rag
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_delayed_pending_deletions", AsyncMock())
    rag_index.bootstrap_if_needed("1", str(docs1))
    rag_index.bootstrap_if_needed("2", str(docs2))

    async def reindex(model):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=rag_app), base_url="http://admin.test"
        ) as admin:
            response = await admin.post(
                "/api/admin/rag/1/reindex",
                headers=AUTH,
                json={"model": model},
            )
        assert response.status_code == 202
        await asyncio.wait_for(rag_admin._reindex_tasks["1"], 10)
        return response.json()["table"]

    invalid = client.post(
        "/api/admin/rag/1/reindex",
        headers=AUTH,
        json={"model": "alternate-embeddings", "dimensions": 9},
    )
    assert invalid.status_code == 422

    published = asyncio.run(reindex("alternate-embeddings"))
    assert rag_index.get_active_table("1") == published
    config_store.initialize_database()
    assert config_store.get_embedding_settings(1) == ("alternate-embeddings", 6)
    for profile, expected_model in (
        ("1", "alternate-embeddings"),
        ("2", "test-embeddings"),
    ):
        knowledge = rag.get_agent(profile)[0].knowledge
        assert isinstance(knowledge, rag_index.Knowledge)
        database = knowledge.vector_db
        assert isinstance(database, rag_index.LanceDb)
        assert isinstance(database.embedder, rag_index.OpenAIEmbedder)
        assert database.embedder.id == expected_model

    requests.clear()
    failed = asyncio.run(reindex("empty-embeddings"))
    assert [(path, body["input"]) for path, body in requests] == [
        ("/embeddings", "Validation")
    ]
    info = rag_admin.corpus_info("1", str(docs1), str(docs2))
    assert info["status"]["status"] == "FAILED"
    assert info["status"]["error_code"] == "embedding_detection_failed"
    assert "aucun vecteur d’essai" in info["status"]["error"]
    assert info["active_embedding"] == {
        "model": "alternate-embeddings",
        "dimensions": 6,
    }
    assert info["next_embedding"] == {"model": "alternate-embeddings"}
    assert rag_index.get_active_table("1") == published
    assert not rag_index._table_exists(failed)
    knowledge = rag.get_agent("1")[0].knowledge
    assert isinstance(knowledge, rag_index.Knowledge)
    database = knowledge.vector_db
    assert isinstance(database, rag_index.LanceDb)
    assert isinstance(database.embedder, rag_index.OpenAIEmbedder)
    assert database.embedder.dimensions == 6


def test_admin_reranker_toggle_rebuilds_cached_agent_without_reindex(local_rag):
    docs1, _, requests = local_rag
    table = rag_index.bootstrap_if_needed("1", str(docs1))
    config_store.update_profile(
        2, {"model": "model-alpha", "rag_context_profile_id": 1}
    )
    original, _ = rag.get_agent("1")
    assert rag.get_agent("2") == (original, table)
    admin = TestClient(app)
    endpoint = "/api/admin/profiles/1/reranker"
    assert admin.get(endpoint).status_code == 401
    saved = {"enabled": False, "model": "test-reranker", "top_n": 2, "retrieval_k": 10}
    assert (
        admin.put(endpoint, headers=AUTH, json={**saved, "top_n": 0}).status_code == 422
    )
    assert (
        admin.put(
            endpoint,
            headers=AUTH,
            json={**saved, "enabled": True, "top_n": 15, "retrieval_k": 10},
        ).status_code
        == 422
    )
    assert admin.put(endpoint, headers=AUTH, json=saved).json() == saved
    config_store.initialize_database()
    assert admin.get(endpoint, headers=AUTH).json() == saved

    agent, current_table = rag.get_agent("1")
    assert current_table == table
    assert agent is not original
    assert rag.get_agent("2") == (original, table)
    knowledge = agent.knowledge
    assert isinstance(knowledge, rag_index.Knowledge)
    assert knowledge.max_results == 10
    database = knowledge.vector_db
    assert isinstance(database, rag_index.LanceDb)
    assert database.reranker is None
    requests.clear()
    messages, _, _ = asyncio.run(
        rag.inject_context_with_docs([{"role": "user", "content": "Inscription"}], "1")
    )
    assert "<references>" in messages[-1]["content"]
    assert [path for path, _ in requests] == ["/embeddings"]


def test_candidate_counts_are_isolated_between_concurrent_searches(monkeypatch):
    barrier = threading.Barrier(2)

    def rerank(_self, _query, documents):
        barrier.wait(timeout=5)
        return documents

    monkeypatch.setattr(rag_index.CohereReranker, "rerank", rerank)
    reranker = rag_index._CountingReranker(top_n=1)

    async def search(count):
        candidates = [rag_index.Document(content=str(i)) for i in range(count)]
        with rag_index.capture_reranking_candidates() as counts:
            final = await asyncio.to_thread(reranker.rerank, "query", candidates)
        return counts, len(final)

    async def concurrent_searches():
        return await asyncio.gather(search(2), search(5))

    assert asyncio.run(concurrent_searches()) == [([2], 1), ([5], 1)]


def test_active_index_without_metadata_is_unavailable_even_when_cached(local_rag):
    docs1, _, _ = local_rag
    table = rag_index.bootstrap_if_needed("1", str(docs1))
    assert table is not None
    rag.get_agent("1")
    rag_index._embedding_path(table).unlink()

    with pytest.raises(rag_index.IndexEmbeddingMetadataError, match="Réindexez"):
        rag.get_agent("1")
    info = rag_admin.corpus_info("1", str(docs1), "")
    assert info["indexed"]
    assert info["active_embedding"] is None
    assert "Réindexez" in info["embedding_error"]


def test_reindex_does_not_call_reranker(local_rag, monkeypatch):
    """build_index and validate_new_table must not invoke the reranker."""
    docs1, _, requests = local_rag
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_delayed_pending_deletions", AsyncMock())
    config_store.save_profile_reranker(
        1, config_store.RerankerSettings(True, "test-reranker", 2, 10)
    )

    async def reindex():
        result = await rag_admin.trigger_reindex("1", str(docs1), str(docs1))
        await asyncio.wait_for(rag_admin._reindex_tasks["1"], 10)
        return result

    result = asyncio.run(reindex())
    assert result["status"] == "RUNNING"
    status = rag_admin.corpus_info("1", str(docs1), str(docs1))
    assert status["status"]["status"] == "SUCCESS"
    rerank_calls = [path for path, _ in requests if path == "/v1/rerank"]
    assert rerank_calls == []


def test_retrieval_k_candidates_and_top_n_truncation(local_rag, monkeypatch):
    """retrieval_k controls candidates sent to reranker; top_n truncates results."""
    docs1, _, requests = local_rag
    for f in docs1.iterdir():
        f.unlink()
    for i in range(16):
        (docs1 / f"doc_{i:02d}.txt").write_text(
            f"Document unique numéro {i} sur les procédures d'inscription.",
            encoding="utf-8",
        )
    rag_index.bootstrap_if_needed("1", str(docs1))
    config_store.save_profile_reranker(
        1, config_store.RerankerSettings(True, "test-reranker", 4, 15)
    )
    agent, _ = rag.get_agent("1")
    knowledge = agent.knowledge
    assert isinstance(knowledge, rag_index.Knowledge)
    assert knowledge.max_results == 15
    database = knowledge.vector_db
    assert isinstance(database, rag_index.LanceDb)
    assert isinstance(database.reranker, rag_index.CohereReranker)
    assert database.reranker.top_n == 4

    requests.clear()
    messages, _, _ = asyncio.run(
        rag.inject_context_with_docs([{"role": "user", "content": "Inscription"}], "1")
    )
    rerank_calls = [body for path, body in requests if path == "/v1/rerank"]
    assert len(rerank_calls) == 1
    assert len(rerank_calls[0]["documents"]) == 15

    # Mock returns reversed(range(15)) = [14, 13, ..., 0] with scores 1.0, 0.9, ...
    # Reranker truncates to top_n=4: indices 14, 13, 12, 11.
    refs = messages[-1]["content"].split("<references>")[1].split("</references>")[0]
    ref_lines = [line for line in refs.strip().split("\n") if line.startswith("[")]
    assert len(ref_lines) == 4
    expected_docs = [rerank_calls[0]["documents"][idx] for idx in [14, 13, 12, 11]]
    for line, doc in zip(ref_lines, expected_docs):
        assert doc in line
