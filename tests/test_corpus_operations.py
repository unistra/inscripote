"""Permanent ownership, API scopes and recoverable copies using temporary data."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from db import config_store as store
from core.rag import admin as rag_admin
from core.rag import index as rag_index
from core.profiles import resolve_chat_profile
from core.rag.contexts import resolve_profile_context
from api.routes.profiles_admin import profiles_admin_router
from api.routes.rag_admin import admin_rag_router


@pytest.fixture
def corpora_api(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "4")
    monkeypatch.setenv("ADMIN_API_TOKEN", "corpus-test-token")
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(config_db.parent / "indexes"))
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_corpus_locks", {})
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_delayed_pending_deletions", _no_cleanup)
    app = FastAPI()
    app.include_router(profiles_admin_router)
    app.include_router(admin_rag_router)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, headers={"Authorization": "Bearer corpus-test-token"}
        )
        assert client.portal is not None
        client.portal.call(rag_admin.wait_for_reindex_tasks)


async def _no_cleanup():
    return


def _request(api, method, path, **kwargs):
    return api.client.request(
        method, "/api/admin/" + path, headers=api.headers, **kwargs
    )


def _wait(api):
    assert api.client.portal is not None
    api.client.portal.call(rag_admin.wait_for_reindex_tasks)


def _documents(owner):
    path = Path(store.get_corpus(owner).docs_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_crossed_contexts_use_per_profile_settings(corpora_api):
    store.update_profile(
        1, {"model": "alpha", "system_prompt": "Prompt A", "rag_context_profile_id": 2}
    )
    store.update_profile(
        2, {"model": "beta", "system_prompt": "Prompt B", "rag_context_profile_id": 1}
    )
    third = store.create_profile("Third", source_profile_id=1)
    for pid, owner, model, prompt in [
        (1, 2, "alpha", "Prompt A"),
        (2, 1, "beta", "Prompt B"),
    ]:
        selected = resolve_chat_profile(str(pid))
        assert selected.rag_context_available
        assert selected.rag_config["RAG_CONTEXT_ID"] == str(owner)
        assert selected.model == model
        assert selected.rag_config["RAG_SYSTEM_PROMPT"] == prompt
        context = resolve_profile_context(str(pid), "", "", rag_index.LANCEDB_PATH)
        assert context.id == str(owner)
    store.update_profile(1, {"rag_context_profile_id": 1})
    assert store.get_profile(third.id).rag_context_profile_id == 2
    store.set_profile_active(third.id, True)
    assert (
        _request(
            corpora_api,
            "PATCH",
            "profiles/2",
            json={"rag_context_profile_id": third.id},
        ).status_code
        == 200
    )


@pytest.mark.parametrize("maximum", [1, 2, 4])
def test_api_only_accepts_shared_corpora_of_active_owners(
    corpora_api, monkeypatch, maximum
):
    owner = store.create_profile("Optional owner")
    inactive = store.create_profile("Inactive owner")
    monkeypatch.setenv("MAX_PROFILES", str(maximum))
    store.initialize_database()
    if maximum > 2:
        store.set_profile_active(owner.id, True)
    with (
        patch.object(rag_index, "build_index") as build,
        patch.object(rag_index, "update_pointer") as publish,
        patch.object(rag_admin, "copy_corpus") as copy,
    ):
        for target in (2, owner.id, inactive.id):
            before = store.get_profile(1)
            response = _request(
                corpora_api,
                "PATCH",
                "profiles/1",
                json={"rag_context_profile_id": target, "model": f"model-{target}"},
            )
            if store.get_profile(target).is_active:
                assert response.status_code == 200
                assert store.get_profile(1).rag_context_profile_id == target
            else:
                assert response.status_code == 409
                assert store.get_profile(1) == before
        build.assert_not_called()
        publish.assert_not_called()
        copy.assert_not_called()
    assert (
        _request(
            corpora_api,
            "PATCH",
            f"profiles/{inactive.id}",
            json={"rag_context_profile_id": inactive.id},
        ).status_code
        == 200
    )
    assert (
        _request(
            corpora_api, "GET", f"rag/{inactive.id}/documents?scope=own"
        ).status_code
        == 200
    )
    if maximum >= 2:
        assert (
            _request(
                corpora_api,
                "PATCH",
                "profiles/2",
                json={"rag_context_profile_id": 1},
            ).status_code
            == 200
        )


def test_slot_api_rejects_inactive_or_displaced_shared_owner(corpora_api):
    owner = store.create_profile("Owner")
    borrower = store.create_profile("Borrower")
    before = store.list_profiles()
    response = _request(
        corpora_api,
        "PUT",
        "profiles/slots/4",
        json={
            "expected_profile_id": None,
            "profile_id": borrower.id,
            "changes": {"rag_context_profile_id": owner.id},
        },
    )
    assert response.status_code == 409
    assert store.list_profiles() == before
    store.assign_profile_slot(3, None, profile_id=owner.id)
    before = store.list_profiles()
    response = _request(
        corpora_api,
        "PUT",
        "profiles/slots/3",
        json={
            "expected_profile_id": owner.id,
            "create": {"label": "Replacement"},
            "changes": {"rag_context_profile_id": owner.id},
        },
    )
    assert response.status_code == 409
    assert store.list_profiles() == before
    assert store.get_profile_slots()[1][2].profile_id == owner.id
    response = _request(
        corpora_api,
        "PUT",
        "profiles/slots/4",
        json={
            "expected_profile_id": None,
            "profile_id": borrower.id,
            "changes": {"rag_context_profile_id": owner.id},
        },
    )
    assert response.status_code == 200
    assert store.get_profile(borrower.id).rag_context_profile_id == owner.id


def test_shared_selection_after_capacity_changes_preserves_corpus_data(
    corpora_api, monkeypatch
):
    import lancedb

    owner = store.create_profile("Corpus owner")
    store.set_profile_active(owner.id, True)
    document = _documents(owner.id) / "guide.md"
    document.write_text("Original corpus")
    table = f"rag_profile_{owner.id}"
    database = lancedb.connect(rag_index.LANCEDB_PATH)
    database.create_table(table, data=[{"id": "original", "vector": [0.0]}])
    asyncio.run(rag_index.update_pointer(str(owner.id), table))
    assert (
        _request(
            corpora_api,
            "PATCH",
            "profiles/1",
            json={"rag_context_profile_id": owner.id},
        ).status_code
        == 200
    )
    corpus = store.get_corpus(owner.id)
    monkeypatch.setenv("MAX_PROFILES", "1")
    store.initialize_database()
    assert not store.get_profile(owner.id).is_active
    assert store.get_profile(1).rag_context_profile_id == owner.id
    assert (
        _request(
            corpora_api,
            "PATCH",
            "profiles/1",
            json={"rag_context_profile_id": owner.id},
        ).status_code
        == 409
    )
    assert (
        _request(
            corpora_api, "PATCH", "profiles/1", json={"model": "updated-model"}
        ).status_code
        == 200
    )
    assert store.get_profile(1).rag_context_profile_id == owner.id
    monkeypatch.setenv("MAX_PROFILES", "4")
    store.initialize_database()
    assert (
        _request(
            corpora_api,
            "PATCH",
            "profiles/1",
            json={"rag_context_profile_id": owner.id},
        ).status_code
        == 409
    )
    assert (
        _request(
            corpora_api,
            "PUT",
            "profiles/slots/3",
            json={"expected_profile_id": None, "profile_id": owner.id},
        ).status_code
        == 200
    )
    assert (
        _request(
            corpora_api,
            "PATCH",
            "profiles/1",
            json={"rag_context_profile_id": owner.id},
        ).status_code
        == 200
    )
    assert store.get_corpus(owner.id) == corpus
    assert document.read_text() == "Original corpus"
    assert rag_index.get_active_table(str(owner.id)) == table
    assert database.open_table(table).count_rows() == 1


def test_inactive_corpus_remains_available_for_document_copy(corpora_api):
    owner = store.create_profile("Inactive source")
    _documents(owner.id).joinpath("guide.md").write_text("Original document")
    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "cleanup_old_tables"),
    ):
        response = _request(
            corpora_api,
            "POST",
            "rag/2/corpus/copy",
            json={"source_owner_id": owner.id},
        )
        assert response.status_code == 202
        _wait(corpora_api)
    assert not store.get_profile(owner.id).is_active
    assert _documents(2).joinpath("guide.md").read_text() == "Original document"
    assert rag_admin._read_status("2")["status"] == "SUCCESS"


def test_owner_can_edit_own_corpus_while_borrowing(corpora_api):
    store.update_profile(1, {"rag_context_profile_id": 2})
    _documents(2).joinpath("source.txt").write_text("Source")
    response = _request(corpora_api, "GET", "rag/1/documents")
    assert response.json()["shared"] is True
    assert (
        _request(
            corpora_api, "POST", "rag/1/documents", files={"file": ("no.txt", b"No")}
        ).status_code
        == 403
    )
    assert _request(corpora_api, "POST", "rag/1/reindex").status_code == 403
    assert (
        _request(
            corpora_api,
            "POST",
            "rag/1/documents?scope=own",
            files={"file": ("yes.txt", b"Yes")},
        ).status_code
        == 201
    )
    assert _documents(1).joinpath("yes.txt").read_bytes() == b"Yes"
    assert _documents(2).joinpath("source.txt").read_text() == "Source"
    assert (
        _request(corpora_api, "GET", "rag/1/documents?scope=invalid").status_code == 422
    )
    assert (
        _request(
            corpora_api, "PATCH", "rag/1/corpus", json={"display_name": "Own name"}
        ).status_code
        == 200
    )
    assert store.get_corpus(2).display_name != "Own name"
    assert corpora_api.client.get("/api/admin/rag/corpora").status_code == 401


def test_empty_initialization_and_copy_never_index(corpora_api):
    assert _request(corpora_api, "POST", "rag/2/corpus").status_code == 201
    with patch.object(rag_index, "build_index") as build:
        response = _request(
            corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
        )
        assert response.status_code == 202
        _wait(corpora_api)
        build.assert_not_called()
    assert store.get_profile(2).rag_context_profile_id == 1
    assert rag_admin._read_status("2")["status"] == "SUCCESS"


@pytest.mark.parametrize("fails", [False, True])
def test_copy_keeps_documents_and_selection_if_index_fails(corpora_api, fails):
    source = _documents(1)
    (source / "nested/empty").mkdir(parents=True)
    (source / "nested/guide.txt").write_text("Original")
    asyncio.run(rag_index.update_pointer("1", "source-table"))
    with (
        patch.object(
            rag_index,
            "build_index",
            side_effect=RuntimeError("Index failed") if fails else None,
        ),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "cleanup_old_tables"),
    ):
        response = _request(
            corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
        )
        assert response.status_code == 202
        _wait(corpora_api)
    target = _documents(2)
    assert (target / "nested/guide.txt").read_text() == "Original"
    assert not (target / "nested/guide.txt").samefile(source / "nested/guide.txt")
    assert (target / "nested/empty").is_dir()
    assert (source / "nested/guide.txt").read_text() == "Original"
    assert rag_index.get_active_table("1") == "source-table"
    assert store.get_profile(2).rag_context_profile_id == 1
    assert (
        store.get_corpus(2).display_name
        == f"Copie de {store.get_corpus(1).display_name}"
    )
    assert rag_admin._read_status("2")["status"] == ("FAILED" if fails else "SUCCESS")
    if fails:
        with (
            patch.object(rag_index, "build_index"),
            patch.object(rag_index, "validate_new_table"),
            patch.object(rag_index, "cleanup_old_tables"),
        ):
            assert (
                _request(corpora_api, "POST", "rag/2/reindex?scope=own").status_code
                == 202
            )
            _wait(corpora_api)
        assert rag_admin._read_status("2")["status"] == "SUCCESS"
    assert (
        _request(
            corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
        ).status_code
        == 409
    )


def test_copy_locks_source_only_until_snapshot_completed(corpora_api):
    _documents(1).joinpath("guide.txt").write_text("Original")
    copying, release_copy, indexing, release_index = (
        threading.Event() for _ in range(4)
    )
    original = rag_admin._copy_documents

    def copy(source, staging):
        copying.set()
        assert release_copy.wait(5)
        original(source, staging)

    def index(*args):
        indexing.set()
        assert release_index.wait(5)

    with (
        patch.object(rag_admin, "_copy_documents", side_effect=copy),
        patch.object(rag_index, "build_index", side_effect=index),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "cleanup_old_tables"),
    ):
        try:
            assert (
                _request(
                    corpora_api,
                    "POST",
                    "rag/2/corpus/copy",
                    json={"source_owner_id": 1},
                ).status_code
                == 202
            )
            assert copying.wait(2)
            assert _request(corpora_api, "GET", "rag/1/documents").status_code == 200
            assert (
                _request(
                    corpora_api, "POST", "rag/1/folders", json={"path": "blocked"}
                ).status_code
                == 409
            )
            assert (
                _request(corpora_api, "GET", "rag/2/documents?scope=own").status_code
                == 409
            )
            release_copy.set()
            assert indexing.wait(2)
            assert (
                _request(
                    corpora_api, "POST", "rag/1/folders", json={"path": "allowed"}
                ).status_code
                == 201
            )
        finally:
            release_copy.set()
            release_index.set()
        _wait(corpora_api)


def test_interrupted_installation_recovers_without_overwriting(corpora_api):
    import uuid

    token = str(uuid.uuid4())
    staging = rag_admin._staging_directory("2", token)
    (staging / "nested/empty").mkdir(parents=True)
    (staging / "nested/guide.txt").write_text("Snapshot")
    rag_admin._write_status(
        "2",
        {
            "status": "RUNNING",
            "operation": "copy",
            "phase": "INSTALLING",
            "copy_token": token,
            "display_name": "Recovered",
            "new_table": None,
        },
    )
    rag_admin.recover_orphaned_status("2")
    assert _documents(2).joinpath("nested/guide.txt").read_text() == "Snapshot"
    assert _documents(2).joinpath("nested/empty").is_dir()
    assert not staging.exists()
    assert rag_admin._read_status("2")["phase"] == "INDEXING"
    assert store.get_corpus(2).display_name == "Recovered"


def test_failed_snapshot_exposes_no_partial_documents(corpora_api):
    source = _documents(1)
    (source / "guide.txt").write_text("Original")

    def fail(source, staging):
        staging.mkdir(parents=True)
        (staging / "partial.txt").write_text("Partial")
        raise OSError("Simulated copy failure")

    with patch.object(rag_admin, "_copy_documents", side_effect=fail):
        assert (
            _request(
                corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
            ).status_code
            == 202
        )
        _wait(corpora_api)
    assert list(_documents(2).iterdir()) == []
    assert (source / "guide.txt").read_text() == "Original"
    assert store.get_profile(2).rag_context_profile_id == 1
    assert rag_admin._read_status("2")["phase"] == "COPY_FAILED"


def test_cancelled_copy_keeps_source_locked_until_worker_stops(corpora_api):
    entered, release = threading.Event(), threading.Event()
    original = rag_admin._copy_documents

    def blocked(source, staging):
        entered.set()
        assert release.wait(5)
        original(source, staging)

    with patch.object(rag_admin, "_copy_documents", side_effect=blocked):
        try:
            assert (
                _request(
                    corpora_api,
                    "POST",
                    "rag/2/corpus/copy",
                    json={"source_owner_id": 1},
                ).status_code
                == 202
            )
            assert entered.wait(2)
            assert corpora_api.client.portal is not None
            corpora_api.client.portal.call(
                lambda: rag_admin._reindex_tasks["2"].cancel()
            )
            assert (
                _request(
                    corpora_api, "POST", "rag/1/folders", json={"path": "blocked"}
                ).status_code
                == 409
            )
        finally:
            release.set()
        _wait(corpora_api)
    assert not rag_admin._corpus_lock(_documents(1)).locked()
    assert not rag_admin._corpus_lock(_documents(2)).locked()
    assert list(_documents(2).iterdir()) == []


def test_recovery_refuses_unrelated_destination_files(corpora_api):
    import uuid

    token = str(uuid.uuid4())
    staging = rag_admin._staging_directory("2", token)
    staging.mkdir(parents=True)
    (staging / "guide.txt").write_text("Snapshot")
    destination = _documents(2)
    (destination / "guide.txt").write_text("Pre-existing data")
    status = {
        "status": "RUNNING",
        "operation": "copy",
        "phase": "INSTALLING",
        "copy_token": token,
        "display_name": "Recovered",
        "new_table": None,
    }
    rag_admin._write_status("2", status)
    with pytest.raises(rag_admin.ConflictError):
        rag_admin.recover_orphaned_status("2")
    assert (destination / "guide.txt").read_text() == "Pre-existing data"
    assert (staging / "guide.txt").read_text() == "Snapshot"
    assert _request(corpora_api, "GET", "rag/2/documents?scope=own").status_code == 409


def test_startup_isolates_interrupted_copy_collision(corpora_api, monkeypatch):
    import runpy
    import uuid

    import main
    from core.rag import search as rag

    store.update_profile(2, {"rag_context_profile_id": 2})
    destination = _documents(1)
    (destination / "guide.md").write_text("Existing document")
    _documents(2).joinpath("healthy.md").write_text("Healthy corpus")
    token = str(uuid.uuid4())
    staging = rag_admin._staging_directory("1", token)
    staging.mkdir()
    (staging / "guide.md").write_text("Copy snapshot")
    rag_admin._write_status(
        "1",
        {
            "status": "RUNNING",
            "operation": "copy",
            "phase": "INSTALLING",
            "copy_token": token,
            "display_name": "Interrupted copy",
            "new_table": None,
        },
    )
    monkeypatch.setenv("RAG_MODE", "true")
    assert main.__file__ is not None
    with (
        patch.object(rag_index, "bootstrap_if_needed", return_value=None) as bootstrap,
        patch.object(rag_index, "process_pending_deletions"),
        patch.object(rag_index, "cleanup_old_tables") as cleanup,
        patch.object(rag, "preload"),
    ):
        namespace = runpy.run_path(main.__file__)
    bootstrap.assert_called_once_with("2", str(_documents(2)))
    cleanup.assert_called_once_with("2")
    with TestClient(namespace["app"]) as client:
        assert (
            client.get(
                "/api/admin/rag/1/documents", headers=corpora_api.headers
            ).status_code
            == 409
        )
        healthy = client.get("/api/admin/rag/2/documents", headers=corpora_api.headers)
        assert healthy.status_code == 200
        assert healthy.json()["documents"][0]["name"] == "healthy.md"
        status = client.get(
            "/api/admin/rag/1/reindex/status", headers=corpora_api.headers
        ).json()
        assert status["status"] == "FAILED"
        assert status["error"]
    assert (destination / "guide.md").read_text() == "Existing document"
    assert (staging / "guide.md").read_text() == "Copy snapshot"


@pytest.mark.parametrize("abrupt_stop", [False, True])
def test_recovery_after_pointer_publication_restores_index_metadata(
    corpora_api, monkeypatch, abrupt_stop
):
    docs = _documents(1)
    guide = docs / "guide.md"
    guide.write_text("Published document")
    old_date = "2026-11-12T17:02:00+00:00"
    asyncio.run(rag_index.update_pointer("1", "old-index"))
    rag_admin._write_status(
        "1",
        {
            "status": "SUCCESS",
            "new_table": "old-index",
            "finished_at": old_date,
            "last_success_at": old_date,
            "indexed_table": "old-index",
            "indexed_fingerprint": "old-fingerprint",
        },
    )
    fingerprint = rag_index.corpus_fingerprint(str(docs))
    update_pointer = rag_index.update_pointer
    interrupted_status = {}

    async def publish_then_interrupt(identity, table):
        await update_pointer(identity, table)
        interrupted_status.update(rag_admin._read_status(identity))
        raise asyncio.CancelledError

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", publish_then_interrupt),
    ):
        response = _request(corpora_api, "POST", "rag/1/reindex")
        assert response.status_code == 202
        _wait(corpora_api)
    table = response.json()["table"]
    assert rag_index.get_active_table("1") == table
    assert rag_admin._read_status("1")["status"] == "SUCCESS"
    if abrupt_stop:
        # A process crash cannot run the cancellation handler's final status write.
        rag_admin._write_status("1", interrupted_status)
    success_date = rag_admin._read_status("1").get("last_success_at")
    guide.write_text("Changed after publication, before restart")
    rag_admin.recover_orphaned_status("1")
    monkeypatch.setattr(rag_index, "_table_exists", lambda name: True)
    info = _request(corpora_api, "GET", "rag/1/corpus").json()
    assert info["status"]["status"] == "SUCCESS"
    assert info["status"]["indexed_table"] == table
    assert info["status"]["indexed_fingerprint"] == fingerprint
    assert info["dirty"] is True
    assert info["last_success_at"] == (None if abrupt_stop else success_date)
    if abrupt_stop:
        assert info["status"]["finished_at"] is None
    else:
        assert success_date and success_date != old_date
    saved = rag_admin._read_status("1")
    rag_admin.recover_orphaned_status("1")
    assert rag_admin._read_status("1") == saved


@pytest.mark.parametrize("recorded_table", ["old-index", "published-index"])
def test_recovery_keeps_only_metadata_known_for_the_published_table(
    corpora_api, recorded_table
):
    date = "2026-11-12T17:02:00+00:00"
    asyncio.run(rag_index.update_pointer("1", "published-index"))
    rag_admin._write_status(
        "1",
        {
            "status": "RUNNING",
            "new_table": "published-index",
            "finished_at": None,
            "last_success_at": date,
            "indexed_table": recorded_table,
            "indexed_fingerprint": "recorded-fingerprint",
        },
    )
    with patch.object(rag_index, "corpus_fingerprint") as scan:
        rag_admin.recover_orphaned_status("1")
        scan.assert_not_called()
    status = rag_admin._read_status("1")
    assert status["indexed_table"] == "published-index"
    assert status["last_success_at"] == (
        date if recorded_table == "published-index" else None
    )
    assert status["indexed_fingerprint"] == (
        "recorded-fingerprint" if recorded_table == "published-index" else None
    )


@pytest.mark.parametrize("endpoint", ["corpus", "reindex/status"])
def test_status_survives_document_disappearing_during_fingerprint(
    corpora_api, monkeypatch, endpoint
):
    docs = _documents(1)
    target = docs / "guide.md"
    target.write_text("Original document")
    asyncio.run(rag_index.update_pointer("1", "published-index"))
    monkeypatch.setattr(rag_index, "_table_exists", lambda name: True)
    rag_admin._write_status(
        "1",
        {
            "status": "SUCCESS",
            "indexed_table": "published-index",
            "indexed_fingerprint": rag_index.corpus_fingerprint(str(docs)),
            "last_success_at": "2026-11-12T17:02:00+00:00",
        },
    )
    saved = rag_admin._read_status("1")
    corpus_files = rag_index.corpus_files

    def delete_after_enumeration(directory):
        files = corpus_files(directory)
        target.unlink()
        return files

    with monkeypatch.context() as concurrent:
        concurrent.setattr(rag_index, "corpus_files", delete_after_enumeration)
        response = _request(corpora_api, "GET", f"rag/1/{endpoint}")
    assert response.status_code == 200
    assert response.json()["dirty"] is None
    assert rag_admin._read_status("1") == saved
    refreshed = _request(corpora_api, "GET", f"rag/1/{endpoint}")
    assert refreshed.status_code == 200
    assert refreshed.json()["dirty"] is True


def test_reindex_does_not_publish_an_incomplete_fingerprint(corpora_api):
    docs = _documents(1)
    target = docs / "guide.md"
    target.write_text("Document removed during fingerprinting")
    asyncio.run(rag_index.update_pointer("1", "published-index"))
    last_success = "2026-11-12T17:02:00+00:00"
    fingerprint = rag_index.corpus_fingerprint(str(docs))
    rag_admin._write_status(
        "1",
        {
            "status": "SUCCESS",
            "last_success_at": last_success,
            "indexed_table": "published-index",
            "indexed_fingerprint": fingerprint,
        },
    )
    corpus_files = rag_index.corpus_files

    def delete_after_enumeration(directory):
        files = corpus_files(directory)
        target.unlink()
        return files

    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "drop_table"),
        patch.object(rag_index, "corpus_files", delete_after_enumeration),
        patch.object(rag_index, "update_pointer") as publish,
    ):
        response = _request(corpora_api, "POST", "rag/1/reindex")
        assert response.status_code == 202
        _wait(corpora_api)
        publish.assert_not_called()
    assert rag_index.get_active_table("1") == "published-index"
    status = rag_admin._read_status("1")
    assert status["status"] == "FAILED"
    assert status["last_success_at"] == last_success
    assert status["indexed_table"] == "published-index"
    assert status["indexed_fingerprint"] == fingerprint


def test_empty_bootstrap_never_creates_index(corpora_api):
    with patch.object(rag_index, "build_index") as build:
        rag_index.bootstrap_if_needed("2", str(_documents(2)))
        build.assert_not_called()
    with pytest.raises(rag_index.NoPointerEntryError):
        rag_index.get_active_table("2")


def test_snapshot_blocks_all_mutations_but_keeps_rag_search_available(
    corpora_api, monkeypatch
):
    from core.rag import search as rag
    from unittest.mock import Mock

    source = _documents(1)
    (source / "guide.txt").write_text("Original")
    (source / "empty").mkdir()
    asyncio.run(rag_index.update_pointer("1", "published-source"))
    entered, release = threading.Event(), threading.Event()
    original = rag_admin._copy_documents

    def blocked(source, staging):
        entered.set()
        assert release.wait(5)
        original(source, staging)

    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    agent = SimpleNamespace(
        knowledge=SimpleNamespace(
            search=Mock(return_value=[SimpleNamespace(content="Published reference")])
        )
    )
    with (
        patch.object(rag_admin, "_copy_documents", side_effect=blocked),
        patch.object(rag, "_build_profile_no_index", return_value=agent),
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "cleanup_old_tables"),
    ):
        try:
            assert (
                _request(
                    corpora_api,
                    "POST",
                    "rag/2/corpus/copy",
                    json={"source_owner_id": 1},
                ).status_code
                == 202
            )
            assert entered.wait(2)
            messages, _, _ = asyncio.run(
                rag.inject_context_with_docs(
                    [{"role": "user", "content": "Question"}], "1"
                )
            )
            assert "Published reference" in messages[-1]["content"]
            for method, suffix, kwargs in [
                ("POST", "documents", {"files": {"file": ("new.txt", b"No")}}),
                (
                    "PUT",
                    "documents?path=guide.txt",
                    {"files": {"file": ("guide.txt", b"No")}},
                ),
                ("DELETE", "documents?path=guide.txt", {}),
                (
                    "POST",
                    "documents/move",
                    {"json": {"from": "guide.txt", "to": "moved.txt"}},
                ),
                ("POST", "folders", {"json": {"path": "new"}}),
                ("DELETE", "folders?path=empty", {}),
                ("POST", "reindex", {}),
            ]:
                assert (
                    _request(
                        corpora_api, method, "rag/1/" + suffix, **kwargs
                    ).status_code
                    == 409
                )
            assert (source / "guide.txt").read_text() == "Original"
        finally:
            release.set()
        _wait(corpora_api)


def test_corpus_change_preserves_inflight_snapshot_and_agents(corpora_api, monkeypatch):
    from core.rag import search as rag
    from unittest.mock import Mock

    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    store.update_profile(1, {"model": "own-model", "system_prompt": "Own prompt"})

    async def scenario():
        entered, release = threading.Event(), threading.Event()

        def search(query):
            entered.set()
            assert release.wait(5)
            return [SimpleNamespace(content="Old corpus")]

        old_agent = SimpleNamespace(knowledge=SimpleNamespace(search=search))
        new_agent = SimpleNamespace(
            knowledge=SimpleNamespace(
                search=Mock(return_value=[SimpleNamespace(content="New corpus")])
            )
        )
        with (
            patch.object(
                rag_index,
                "get_active_table",
                side_effect=lambda owner: "table-" + owner,
            ),
            patch.object(rag_index, "_table_exists", return_value=True),
            patch.object(
                rag, "_build_profile_no_index", side_effect=[old_agent, new_agent]
            ),
        ):
            selected = resolve_chat_profile("1")
            assert selected.rag_type is not None
            task = asyncio.create_task(
                rag.inject_context_with_docs(
                    [{"role": "user", "content": "Question"}],
                    selected.rag_type,
                    selected.rag_config,
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                assert rag_index.is_table_in_use("table-1")
                store.update_profile(1, {"rag_context_profile_id": 2})
                fresh, _, _ = await rag.inject_context_with_docs(
                    [{"role": "user", "content": "Question"}], "1"
                )
                assert "New corpus" in fresh[-1]["content"]
                assert fresh[0]["content"] == "Own prompt"
                assert (
                    rag._profiles[
                        ("1", "table-1", "own-model", store.get_reranker_settings())
                    ]
                    is old_agent
                )
            finally:
                release.set()
                previous, _, _ = await task
            assert "Old corpus" in previous[-1]["content"]
            assert not rag_index.is_table_in_use("table-1")

    asyncio.run(scenario())


def test_failed_first_index_cleanup_protects_all_pointers_and_readers(corpora_api):
    with patch.object(rag_index, "drop_table") as drop:
        asyncio.run(rag_admin._cleanup_temp_table("2", "failed-first-index"))
        drop.assert_called_once_with("failed-first-index")
        drop.reset_mock()
        asyncio.run(rag_index.update_pointer("1", "published-elsewhere"))
        asyncio.run(rag_admin._cleanup_temp_table("2", "published-elsewhere"))
        with rag_index.table_in_use("reserved-index"):
            asyncio.run(rag_admin._cleanup_temp_table("2", "reserved-index"))
        drop.assert_not_called()


def test_incomplete_copy_refuses_mutations_after_worker_has_stopped(corpora_api):
    import uuid

    token = str(uuid.uuid4())
    staging = rag_admin._staging_directory("2", token)
    staging.mkdir(parents=True)
    (staging / "guide.txt").write_text("Snapshot")
    rag_admin._write_status(
        "2",
        {
            "operation": "copy",
            "status": "FAILED",
            "phase": "INSTALLING",
            "copy_token": token,
        },
    )
    assert (
        _request(
            corpora_api,
            "POST",
            "rag/2/documents?scope=own",
            files={"file": ("new.txt", b"No")},
        ).status_code
        == 409
    )
    assert _request(corpora_api, "POST", "rag/2/reindex?scope=own").status_code == 409
    assert (staging / "guide.txt").read_text() == "Snapshot"


@pytest.mark.parametrize(
    "body,status",
    [
        ({"source_owner_id": True}, 422),
        ({"source_owner_id": 0}, 422),
        ({"source_owner_id": 999}, 404),
        ({"source_owner_id": 2}, 409),
        ({"source_owner_id": 1, "display_name": "  "}, 400),
        ({"source_owner_id": 1, "docs_dir": "/untrusted"}, 422),
    ],
)
def test_copy_validation_cannot_change_destination(corpora_api, body, status):
    before = store.list_profiles()
    assert (
        _request(corpora_api, "POST", "rag/2/corpus/copy", json=body).status_code
        == status
    )
    assert store.list_profiles() == before
    assert not Path(store.get_corpus(2).docs_dir).exists()


def test_source_links_are_rejected_before_installation(corpora_api, tmp_path):
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("Untouched")
    _documents(1).joinpath("guide.txt").symlink_to(unrelated)
    assert (
        _request(
            corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
        ).status_code
        == 202
    )
    _wait(corpora_api)
    assert rag_admin._read_status("2")["status"] == "FAILED"
    assert list(_documents(2).iterdir()) == []
    assert unrelated.read_text() == "Untouched"


def test_copy_does_not_confuse_owner_ids_with_common_prefixes(corpora_api):
    unrelated = Path(rag_index.LANCEDB_PATH) / "rag_profile_20.lance"
    unrelated.mkdir(parents=True)
    (unrelated / "retained").write_text("Unrelated index")
    assert (
        _request(
            corpora_api, "POST", "rag/2/corpus/copy", json={"source_owner_id": 1}
        ).status_code
        == 202
    )
    _wait(corpora_api)
    assert rag_admin._read_status("2")["status"] == "SUCCESS"
    assert (unrelated / "retained").read_text() == "Unrelated index"


@pytest.mark.parametrize("operation", ["document", "populated-folder", "empty-folder"])
def test_deletions_preserve_published_vectors_and_only_document_removals_mark_dirty(
    corpora_api, operation
):
    import lancedb

    docs = _documents(1)
    (docs / "nested/child").mkdir(parents=True)
    (docs / "empty/child").mkdir(parents=True)
    paths = ["root.md", "nested/one.md", "nested/child/two.txt"]
    for name in paths:
        (docs / name).write_text(f"Original document {name}")
    table_name = "rag_profile_1"
    database = lancedb.connect(rag_index.LANCEDB_PATH)
    database.create_table(
        table_name,
        data=[
            {"id": name, "vector": [float(index)]} for index, name in enumerate(paths)
        ],
    )
    asyncio.run(rag_index.update_pointer("1", table_name))
    date = "2026-11-12T17:02:00+00:00"
    rag_admin._write_status(
        "1",
        {
            "status": "SUCCESS",
            "last_success_at": date,
            "indexed_table": table_name,
            "indexed_fingerprint": rag_index.corpus_fingerprint(str(docs)),
        },
    )
    before_rows = database.open_table(table_name).to_arrow().to_pylist()
    before_pointer = rag_index._read_pointer()
    before_status = rag_admin._status_file_path("1").read_bytes()
    with (
        patch.object(rag_admin, "trigger_reindex") as reindex,
        patch.object(rag_index, "build_index") as build,
        patch.object(rag_index, "update_pointer") as publish,
    ):
        if operation == "document":
            path = "nested/one.md"
            response = _request(
                corpora_api, "DELETE", "rag/1/documents", params={"path": path}
            )
        else:
            path = "nested" if operation == "populated-folder" else "empty"
            response = _request(
                corpora_api, "DELETE", "rag/1/folders", params={"path": path}
            )
        assert response.status_code == 200
        reindex.assert_not_called()
        build.assert_not_called()
        publish.assert_not_called()
    assert not (docs / path).exists()
    assert (docs / "root.md").is_file()
    assert database.open_table(table_name).to_arrow().to_pylist() == before_rows
    assert rag_index._read_pointer() == before_pointer
    assert rag_admin._status_file_path("1").read_bytes() == before_status
    assert not rag_admin._reindex_tasks
    info = _request(corpora_api, "GET", "rag/1/corpus").json()
    assert info["indexed"] is True
    assert info["dirty"] is (operation != "empty-folder")
    assert info["last_success_at"] == date


@pytest.mark.parametrize(
    "operation", ["add", "replace", "delete", "move", "delete_folder"]
)
def test_document_changes_mark_only_owner_index_dirty_and_shared_list_stays_live(
    corpora_api, monkeypatch, operation
):
    api = corpora_api
    store.update_profile(1, {"rag_context_profile_id": 1})
    store.update_profile(2, {"rag_context_profile_id": 1})
    docs = _documents(1)
    (docs / "nested").mkdir()
    (docs / "nested/guide.md").write_text(
        "# Original\n\nInscription.", encoding="utf-8"
    )
    _documents(2).joinpath("own.md").write_text("# Autre corpus", encoding="utf-8")
    monkeypatch.setattr(
        rag_index, "get_active_table", lambda identity: f"published_{identity}"
    )
    monkeypatch.setattr(rag_index, "_table_exists", lambda table: True)
    dates = {1: "2026-11-12T17:02:00+00:00", 2: "2026-11-11T10:00:00+00:00"}
    for owner in (1, 2):
        rag_admin._write_status(
            str(owner),
            {
                "status": "SUCCESS",
                "last_success_at": dates[owner],
                "indexed_table": f"published_{owner}",
                "indexed_fingerprint": rag_index.corpus_fingerprint(
                    str(_documents(owner))
                ),
            },
        )
    before = _request(api, "GET", "rag/2/corpus").json()
    assert before["dirty"] is False and before["shared"] is True
    if operation == "add":
        response = _request(
            api,
            "POST",
            "rag/1/documents",
            files={"file": ("nested/deeper/new.MD", b"# Nouveau")},
        )
        assert response.status_code == 201
    elif operation == "replace":
        response = _request(
            api,
            "PUT",
            "rag/1/documents?path=nested/guide.md",
            files={"file": ("guide.md", b"# Texte remplace")},
        )
        assert response.status_code == 200
    elif operation == "delete":
        assert (
            _request(api, "DELETE", "rag/1/documents?path=nested/guide.md").status_code
            == 200
        )
    elif operation == "move":
        assert (
            _request(
                api,
                "POST",
                "rag/1/documents/move",
                json={"from": "nested/guide.md", "to": "guide.md"},
            ).status_code
            == 200
        )
    else:
        assert _request(api, "DELETE", "rag/1/folders?path=nested").status_code == 200
    owner_info = _request(api, "GET", "rag/1/corpus").json()
    shared_info = _request(api, "GET", "rag/2/corpus").json()
    assert owner_info["dirty"] is True and shared_info["dirty"] is True
    assert owner_info["last_success_at"] == shared_info["last_success_at"] == dates[1]
    independent = _request(api, "GET", "rag/2/corpus?scope=own").json()
    assert independent["dirty"] is False and independent["last_success_at"] == dates[2]
    owner_files = _request(api, "GET", "rag/1/documents").json()["documents"]
    borrowed = _request(api, "GET", "rag/2/documents").json()
    assert borrowed["shared"] is True and borrowed["documents"] == owner_files
    if operation == "add":
        assert any(
            item["name"] == "nested/deeper/new.MD" for item in borrowed["documents"]
        )
    assert (
        _request(
            api, "POST", "rag/2/documents", files={"file": ("no.md", b"# No")}
        ).status_code
        == 403
    )
    assert _request(api, "POST", "rag/2/reindex").status_code == 403
