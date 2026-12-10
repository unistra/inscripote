import asyncio
import json
import os
import threading
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from core.rag import admin as rag_admin
from core.rag import documents as rag_documents
from core.rag import index as rag_index

from harness import _setup, _wait_status, _wait_task_done, make_rag_app

rag_app = make_rag_app()
client = TestClient(rag_app)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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


# --- Deterministic concurrency ---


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
    """Les mutations documentaires sont bloquées pendant la réindexation."""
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
    """Les mutations sont autorisées après la fin de la réindexation."""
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
    """Ne jamais supprimer une table devenue active."""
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
    """Éviter tout nettoyage pendant qu'un thread construit encore une table."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    # Simuler une ingestion longue, libérée par le test
    started = threading.Event()
    release = threading.Event()

    def slow_build(table, docs):
        started.set()
        assert release.wait(timeout=10.0), (
            "L'ingestion n'a pas été libérée par le test dans le délai imparti"
        )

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

        try:
            # Pendant que le worker est bloqué, drop_table n'est pas appelé
            assert started.wait(timeout=10.0), "L'ingestion n'a pas démarré"
            mock_drop.assert_not_called()
        finally:
            release.set()

        # Attendre la fin
        _wait_task_done("1")
