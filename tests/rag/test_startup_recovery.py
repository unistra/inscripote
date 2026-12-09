import asyncio
import json
import runpy
from pathlib import Path
from unittest.mock import patch
import lancedb
import pytest
from core.rag import search as rag
from core.rag import admin as rag_admin
from core.rag import documents as rag_documents
from core.rag import index as rag_index
from db import config_store
import main

from harness import _setup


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
