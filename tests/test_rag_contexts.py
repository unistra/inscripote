import asyncio
import runpy
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from db import config_store as store
import main
from core.rag import search as rag
from core.rag import admin as rag_admin
from core.rag import index as rag_index
from core.profiles import resolve_chat_profile
from core.rag.contexts import resolve_profile_context
from api.routes.profiles_admin import profiles_admin_router
from api.routes.rag_admin import admin_rag_router


@pytest.fixture
def corpora(tmp_path, monkeypatch, corpus_paths):
    docs = tmp_path / "historical"
    docs.mkdir()
    indexes = tmp_path / "indexes"
    corpus_paths(docs1=docs, storage=indexes)
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs))
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    monkeypatch.setenv("MAX_PROFILES", "5")
    monkeypatch.setenv("ADMIN_API_TOKEN", "rag-contexts-admin-test-token")
    monkeypatch.setattr(rag, "RAG_DOCS_DIR", str(docs))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "_profile_locks", {})
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(indexes))
    monkeypatch.setattr(rag_index, "_pointer_lock", asyncio.Lock())
    monkeypatch.setattr(rag_admin, "_reindex_tasks", {})
    monkeypatch.setattr(rag_admin, "_reindex_locks", {})
    monkeypatch.setattr(rag_admin, "_corpus_locks", {})
    monkeypatch.setattr(main, "RAG_MODE", True)
    monkeypatch.setattr(main, "admin", rag_admin, raising=False)
    app = FastAPI(lifespan=main.lifespan)
    app.include_router(admin_rag_router)
    app.include_router(profiles_admin_router)
    with TestClient(app) as client:
        yield SimpleNamespace(
            docs=docs,
            indexes=indexes,
            client=client,
            headers={"Authorization": "Bearer rag-contexts-admin-test-token"},
        )


def _own_profile(corpora):
    response = corpora.client.post(
        "/api/admin/profiles", headers=corpora.headers, json={"label": "Own corpus"}
    )
    assert response.status_code == 201
    profile_id = response.json()["id"]
    response = corpora.client.patch(
        f"/api/admin/profiles/{profile_id}",
        headers=corpora.headers,
        json={"rag_context_profile_id": profile_id},
    )
    assert response.status_code == 200
    return store.get_profile(profile_id)


def test_own_and_shared_corpora_have_stable_persistent_locations(corpora):
    own = _own_profile(corpora)
    copied = store.create_profile("Shared", source_profile_id=own.id)
    directory = corpora.indexes / "documents" / str(own.id)
    response = corpora.client.post(
        f"/api/admin/rag/{own.id}/documents",
        headers=corpora.headers,
        files={"file": ("guide.txt", b"Private campus corpus")},
    )
    assert response.status_code == 201
    assert (directory / "guide.txt").read_bytes() == b"Private campus corpus"
    assert list(corpora.docs.iterdir()) == []
    store.initialize_database()
    for profile, shared in ((own, False), (copied, True)):
        context = resolve_profile_context(
            str(profile.id), str(corpora.docs), "", str(corpora.indexes)
        )
        assert context.docs_dir == directory
        assert context.id == str(own.id)
        assert context.shared is shared
        response = corpora.client.get(
            f"/api/admin/rag/{profile.id}/documents", headers=corpora.headers
        )
        assert response.json() == {
            "documents": [{"name": "guide.txt", "size": 21, "is_dir": False}],
            "shared": shared,
        }
    assert not (corpora.indexes / "documents" / str(copied.id)).exists()


def test_dynamic_folders_replace_move_and_shared_read_only(corpora):
    own = _own_profile(corpora)
    shared = store.create_profile("Shared folders", source_profile_id=own.id)
    base = f"/api/admin/rag/{own.id}"
    shared_base = f"/api/admin/rag/{shared.id}"
    directory = corpora.indexes / "documents" / str(own.id)
    response = corpora.client.post(
        base + "/folders", headers=corpora.headers, json={"path": "faq/empty"}
    )
    assert response.status_code == 201
    assert {
        entry["name"]
        for entry in corpora.client.get(
            base + "/documents", headers=corpora.headers
        ).json()["documents"]
    } == {"faq", "faq/empty"}
    for name in ("faq/guide.pdf", "other/guide.pdf"):
        response = corpora.client.post(
            base + "/documents",
            headers=corpora.headers,
            files={"file": (name, b"Original")},
        )
        assert response.status_code == 201
    response = corpora.client.put(
        base + "/documents",
        headers=corpora.headers,
        params={"path": "faq/guide.pdf"},
        files={"file": ("different.txt", b"New content")},
    )
    assert response.status_code == 200
    assert (directory / "faq/different.txt").read_bytes() == b"New content"
    assert not (directory / "different.txt").exists()
    assert (directory / "other/guide.pdf").read_bytes() == b"Original"
    response = corpora.client.post(
        base + "/documents/move",
        headers=corpora.headers,
        json={"from": "faq/different.txt", "to": "different.txt"},
    )
    assert response.status_code == 200
    assert (directory / "different.txt").read_bytes() == b"New content"
    for method, path, kwargs in (
        ("post", "/folders", {"json": {"path": "forbidden"}}),
        ("delete", "/folders", {"params": {"path": "faq/empty"}}),
        (
            "post",
            "/documents/move",
            {"json": {"from": "different.txt", "to": "moved.txt"}},
        ),
    ):
        response = getattr(corpora.client, method)(
            shared_base + path, headers=corpora.headers, **kwargs
        )
        assert response.status_code == 403
    response = corpora.client.delete(
        base + "/folders", headers=corpora.headers, params={"path": "faq/empty"}
    )
    assert response.status_code == 200
    assert not (directory / "faq/empty").exists()


@pytest.mark.parametrize("operation", ["upload", "replace", "delete", "reindex"])
def test_shared_context_is_read_only_from_borrowing_profile(corpora, operation):
    own = _own_profile(corpora)
    directory = corpora.indexes / "documents" / str(own.id)
    directory.mkdir(parents=True)
    (directory / "guide.txt").write_bytes(b"Original")
    copied = store.create_profile("Shared", source_profile_id=own.id)
    base = f"/api/admin/rag/{copied.id}"
    if operation == "upload":
        response = corpora.client.post(
            base + "/documents",
            headers=corpora.headers,
            files={"file": ("new.txt", b"New")},
        )
    elif operation == "replace":
        response = corpora.client.put(
            base + "/documents/guide.txt",
            headers=corpora.headers,
            files={"file": ("guide.txt", b"New")},
        )
    elif operation == "delete":
        response = corpora.client.delete(
            base + "/documents/guide.txt", headers=corpora.headers
        )
    else:
        response = corpora.client.post(base + "/reindex", headers=corpora.headers)
    assert response.status_code == 403
    assert (directory / "guide.txt").read_bytes() == b"Original"
    assert sorted(p.name for p in directory.iterdir()) == ["guide.txt"]


def test_context_association_update_does_not_redirect_borrowers(corpora):
    own = _own_profile(corpora)
    shared = store.create_profile("Shared", source_profile_id=own.id)
    response = corpora.client.patch(
        f"/api/admin/profiles/{own.id}",
        headers=corpora.headers,
        json={"model": "must-rollback", "rag_context_profile_id": 1},
    )
    assert response.status_code == 200
    assert store.get_profile(own.id).model == "must-rollback"
    assert store.get_profile(shared.id).rag_context_profile_id == own.id
    initial = store.get_profile(own.id)
    response = corpora.client.patch(
        f"/api/admin/profiles/{shared.id}",
        headers=corpora.headers,
        json={"rag_context_profile_id": None},
    )
    assert response.status_code == 200
    assert response.json()["rag_context_profile_id"] is None
    assert store.get_profile(own.id) == initial


@pytest.mark.parametrize(
    "payload",
    [
        {"rag_context_profile_id": "../../etc"},
        {"rag_context_profile_id": True},
        {"rag_context_profile_id": 0},
        {"docs_dir": "/etc"},
        {"rag_context_profile_id": 999},
    ],
)
def test_api_cannot_configure_arbitrary_paths(corpora, payload):
    own = _own_profile(corpora)
    initial = store.get_profile(own.id)
    response = corpora.client.patch(
        f"/api/admin/profiles/{own.id}",
        headers=corpora.headers,
        json=payload,
    )
    assert response.status_code == (
        404 if payload.get("rag_context_profile_id") == 999 else 422
    )
    assert store.get_profile(own.id) == initial
    assert not corpora.indexes.exists()


@pytest.mark.parametrize("level", ["root", "corpus"])
def test_managed_corpus_symlinks_cannot_access_another_directory(
    corpora, tmp_path, level
):
    own = _own_profile(corpora)
    outside = tmp_path / "unrelated-data"
    outside.mkdir()
    (outside / "private.txt").write_bytes(b"Private test content")
    root = corpora.indexes / "documents"
    root.parent.mkdir()
    if level == "root":
        root.symlink_to(outside, target_is_directory=True)
    else:
        root.mkdir()
        (root / str(own.id)).symlink_to(outside, target_is_directory=True)
    for method, suffix, files in (
        ("GET", "/documents", None),
        ("POST", "/documents", {"file": ("new.txt", b"New")}),
        ("POST", "/reindex", None),
    ):
        response = corpora.client.request(
            method,
            f"/api/admin/rag/{own.id}" + suffix,
            headers=corpora.headers,
            files=files,
        )
        assert response.status_code == 503
        assert "Private test content" not in response.text
        assert str(outside) not in response.text
    assert sorted(p.name for p in outside.iterdir()) == ["private.txt"]


def test_dynamic_corpus_cannot_be_nested_in_a_historical_corpus(corpora, monkeypatch):
    own = _own_profile(corpora)
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(corpora.docs / "indexes"))
    response = corpora.client.get(
        f"/api/admin/rag/{own.id}/documents", headers=corpora.headers
    )
    assert response.status_code == 200
    # Moving index storage does not relocate the permanent document directory.
    assert store.get_corpus(own.id).docs_dir == str(
        corpora.indexes / "documents" / str(own.id)
    )
    assert (
        corpora.client.get(
            "/api/admin/rag/1/documents", headers=corpora.headers
        ).status_code
        == 503
    )
    assert list(corpora.docs.iterdir()) == []


def test_pointer_accepts_dynamic_contexts_and_rejects_paths(corpora):
    own = _own_profile(corpora)
    asyncio.run(rag_index.update_pointer(str(own.id), f"rag_profile_{own.id}"))
    asyncio.run(rag_index.update_pointer("1", "historical-index"))
    assert rag_index._read_pointer() == {
        str(own.id): {"table": f"rag_profile_{own.id}"},
        "1": {"table": "historical-index"},
    }
    with pytest.raises(ValueError):
        asyncio.run(rag_index.update_pointer("../outside", "invalid"))
    rag_index._write_pointer_atomic({"../outside": {"table": "invalid"}})
    with pytest.raises(RuntimeError, match="context ID"):
        rag_index._read_pointer()


def test_preload_initializes_active_dynamic_profiles_and_continues_after_failure(
    corpora, caplog
):
    own = _own_profile(corpora)
    shared = store.create_profile("Shared", source_profile_id=own.id)
    unavailable = store.create_profile("No context")
    store.set_active_profiles([1, 2, own.id, shared.id, unavailable.id])
    rag_index._write_pointer_atomic(
        {"1": {"table": "primary"}, str(own.id): {"table": "dynamic"}}
    )
    calls = []

    def build(model, table, reranker):
        calls.append((model, table))
        return object()

    with (
        patch.object(rag, "_build_profile_no_index", side_effect=build),
        patch.object(rag_index, "_table_exists", return_value=True),
    ):
        rag.preload()
    assert calls == [
        (store.get_profile(1).model, "primary"),
        (store.get_profile(1).model, "dynamic"),
    ]
    assert f"Preload failed for profile {unavailable.id}" in caplog.text
    assert set(key[0] for key in rag._profiles) == {"1", str(own.id)}


def test_cached_agent_cannot_hide_a_missing_table(corpora):
    own = _own_profile(corpora)
    store.set_active_profiles([1, 2, own.id])
    asyncio.run(rag_index.update_pointer(str(own.id), "missing-table"))
    rag._profiles[
        (
            str(own.id),
            "missing-table",
            store.get_profile(1).model,
            store.get_reranker_settings(),
        )
    ] = rag.Agent()
    with pytest.raises(rag.ContextUnavailableError, match="unavailable"):
        rag.get_agent(str(own.id))


@pytest.mark.parametrize("existing_table", [False, True])
def test_failed_bootstrap_does_not_publish_a_pointer(corpora, existing_table):
    own = _own_profile(corpora)
    directory = corpora.indexes / "documents" / str(own.id)
    directory.mkdir(parents=True)
    (directory / "guide.txt").write_bytes(b"Document")
    rag_index._write_index_json(
        rag_index._embedding_path(f"rag_profile_{own.id}"),
        rag_index.config_store.get_embedding_settings(),
    )
    with (
        patch.object(rag_index, "build_index"),
        patch.object(rag_index, "_table_exists", return_value=existing_table),
        patch.object(
            rag_index,
            "validate_new_table",
            side_effect=RuntimeError("Incomplete index"),
        ) as validate,
    ):
        with pytest.raises(RuntimeError, match="Incomplete index"):
            rag_index.bootstrap_if_needed(str(own.id), str(directory))
    validate.assert_called_once_with(f"rag_profile_{own.id}", str(directory))
    assert rag_index._read_pointer() == {}


def test_orphaned_dynamic_reindex_without_pointer_is_recovered(corpora):
    own = _own_profile(corpora)
    table = f"rag_profile_{own.id}_reindex_interrupted"
    rag_admin._write_status(str(own.id), {"status": "RUNNING", "new_table": table})
    with patch.object(rag_index, "drop_table") as drop:
        rag_admin.recover_orphaned_status(str(own.id))
    assert rag_admin._read_status(str(own.id))["status"] == "FAILED"
    drop.assert_called_once_with(table)


@pytest.mark.parametrize("bootstrap_fails", [False, True])
def test_startup_bootstraps_unique_active_contexts_and_recovers_inactive_ones(
    corpora, monkeypatch, bootstrap_fails
):
    own = _own_profile(corpora)
    shared = store.create_profile("Shared", source_profile_id=own.id)
    inactive = store.create_profile("Inactive")
    store.update_profile(inactive.id, {"rag_context_profile_id": inactive.id})
    store.set_active_profiles([1, 2, shared.id])
    monkeypatch.setenv("RAG_MODE", "true")

    def bootstrap(identity, directory):
        if bootstrap_fails and identity == str(own.id):
            raise RuntimeError("Simulated bootstrap failure")

    bootstrap_mock = MagicMock(side_effect=bootstrap)
    recover_mock = MagicMock()
    preload_mock = MagicMock()
    monkeypatch.setattr(rag_index, "bootstrap_if_needed", bootstrap_mock)
    monkeypatch.setattr(rag_admin, "recover_orphaned_status", recover_mock)
    monkeypatch.setattr(rag, "preload", preload_mock)
    # Main imports modules normally; filesystem and HTTP boundaries remain stubbed.
    namespace = runpy.run_path(str(Path(main.__file__).resolve()))
    assert recover_mock.call_args_list == [
        call(str(profile.id)) for profile in store.list_profiles()
    ]
    assert bootstrap_mock.call_args_list == [
        call("1", str(corpora.docs)),
        call(str(own.id), str(corpora.indexes / "documents" / str(own.id))),
    ]
    preload_mock.assert_called_once_with()
    if bootstrap_fails:
        with patch("core.chat.httpx.AsyncClient") as upstream:
            response = TestClient(namespace["app"]).post(
                f"/api/chat?type={shared.id}",
                headers={"Authorization": f"Bearer {main.CHATBOT_ACCESS_KEY}"},
                json={"messages": [{"role": "user", "content": "Question"}]},
            )
        assert response.status_code == 503
        upstream.assert_not_called()


def _status(corpora, profile_id, expected):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = corpora.client.get(
            f"/api/admin/rag/{profile_id}/reindex/status", headers=corpora.headers
        )
        assert response.status_code == 200
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(0.01)
    pytest.fail(f"Reindex status did not reach {expected}")


@pytest.mark.parametrize("fails", [False, True])
def test_dynamic_reindex_uses_own_context_lock_status_and_pointer(corpora, fails):
    own = _own_profile(corpora)
    shared = store.create_profile("Shared", source_profile_id=own.id)
    directory = corpora.indexes / "documents" / str(own.id)
    directory.mkdir(parents=True)
    (directory / "guide.txt").write_bytes(b"Original")
    old = f"rag_profile_{own.id}"
    asyncio.run(rag_index.update_pointer(str(own.id), old))
    started, release = threading.Event(), threading.Event()

    def build(table, docs_dir):
        assert docs_dir == str(directory)
        assert table.startswith(f"rag_profile_{own.id}_reindex_")
        started.set()
        assert release.wait(5)
        if fails:
            raise RuntimeError("Simulated ingestion failure")

    with (
        patch.object(rag_index, "build_index", side_effect=build),
        patch.object(rag_index, "validate_new_table") as validate,
        patch.object(rag_index, "drop_table") as drop,
    ):
        try:
            response = corpora.client.post(
                f"/api/admin/rag/{own.id}/reindex", headers=corpora.headers
            )
            assert response.status_code == 202
            assert started.wait(2)
            active = _status(corpora, shared.id, "RUNNING")
            assert active["shared"] is True
            assert (
                corpora.client.delete(
                    f"/api/admin/rag/{own.id}/documents/guide.txt",
                    headers=corpora.headers,
                ).status_code
                == 409
            )
            assert (
                corpora.client.post(
                    f"/api/admin/rag/{own.id}/reindex", headers=corpora.headers
                ).status_code
                == 409
            )
            assert rag_index.get_active_table(str(own.id)) == old
        finally:
            release.set()
        final = _status(corpora, own.id, "FAILED" if fails else "SUCCESS")
        # SUCCESS publishes the index before the protected cleanup releases the corpus.
        assert corpora.client.portal is not None
        corpora.client.portal.call(rag_admin.wait_for_reindex_tasks)
        if fails:
            assert rag_index.get_active_table(str(own.id)) == old
            validate.assert_not_called()
            drop.assert_called_once_with(response.json()["table"])
        else:
            assert rag_index.get_active_table(str(own.id)) == response.json()["table"]
            validate.assert_called_once_with(response.json()["table"], str(directory))
            drop.assert_not_called()
        assert final["new_table"] == response.json()["table"]
    assert (
        corpora.client.delete(
            f"/api/admin/rag/{own.id}/documents/guide.txt", headers=corpora.headers
        ).status_code
        == 200
    )


def test_ingestion_refuses_symlinked_files_before_constructing_readers(
    corpora, tmp_path
):
    own = _own_profile(corpora)
    directory = corpora.indexes / "documents" / str(own.id)
    directory.mkdir(parents=True)
    outside = tmp_path / "unrelated.txt"
    outside.write_bytes(b"Unrelated test content")
    (directory / "guide.txt").symlink_to(outside)
    with patch.object(rag_index, "_build_knowledge") as knowledge:
        response = corpora.client.post(
            f"/api/admin/rag/{own.id}/reindex", headers=corpora.headers
        )
        assert response.status_code == 202
        _status(corpora, own.id, "FAILED")
        knowledge.assert_not_called()
    assert outside.read_bytes() == b"Unrelated test content"


def test_persisted_context_ignores_environment_changes(corpora, monkeypatch, config_db):
    before = store.get_config()
    copied_before = store.create_profile("Original alias", source_profile_id=2)
    assert copied_before.rag_context_profile_id == 1
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(corpora.docs.parent / "second"))
    assert store.get_profile(2).rag_context_profile_id == 1
    copied_after = store.create_profile("Distinct", source_profile_id=2)
    assert copied_after.rag_context_profile_id == 1
    assert store.get_profile(copied_before.id).rag_context_profile_id == 1
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    store.set_active_profiles([1, 2, copied_after.id])
    selected = resolve_chat_profile(str(copied_after.id))
    assert selected.rag_context_available
    assert store.get_config() == before
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT rag_context_profile_id FROM profiles WHERE id = 2"
        ).fetchone() == (1,)
