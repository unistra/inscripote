import asyncio
import logging
import os
import threading
import time
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from core.rag import admin as rag_admin
from core.rag import index as rag_index
import main
from main import app

from harness import _setup, _wait_task_done, make_rag_app
from workers import _run_reindex_worker

rag_app = make_rag_app()
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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


def test_cancelled_reindex_queued_ingestion_finishes(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    rag_index._write_pointer_atomic({"1": {"table": "previous_table"}})
    _run_reindex_worker("_cancel_queued_ingestion_worker", str(docs1), str(lancedb_dir))
    assert rag_index.get_active_table("1") == "previous_table"
    status = rag_admin._read_status("1")
    assert status["status"] == "FAILED"
    assert status["error"] == "Cancelled"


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
    """Une réindexation annulée attend la fin du thread d'ingestion."""
    docs1, _ = _setup(tmp_path, monkeypatch)

    # Simuler une ingestion longue, libérée par le test
    started = threading.Event()
    release = threading.Event()

    def slow_build(table, docs):
        started.set()
        assert release.wait(timeout=10.0), (
            "L'ingestion n'a pas été libérée par le test dans le délai imparti"
        )

    # Signal levé quand la tâche annonce l'attente de la fin d'ingestion
    wait_reached = threading.Event()

    class _IngestionWaitSignal(logging.Handler):
        def emit(self, record):
            if "waiting for ingestion thread" in record.getMessage():
                wait_reached.set()

    with (
        patch.object(rag_index, "build_index", side_effect=slow_build),
        patch.object(rag_index, "validate_new_table"),
        patch.object(rag_index, "update_pointer", new=AsyncMock()),
        patch.object(rag_index, "drop_table") as mock_drop,
        patch.object(rag_index, "cleanup_old_tables") as mock_cleanup,
        TestClient(rag_app) as ctx_client,
    ):
        handler = _IngestionWaitSignal()
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            # Déclencher la réindexation
            response = ctx_client.post("/api/admin/rag/1/reindex", headers=AUTH)
            assert response.status_code == 202
            table_name = response.json()["table"]

            # Attendre que l'ingestion soit en cours
            assert started.wait(timeout=10.0), "L'ingestion n'a pas démarré"

            # Annuler la tâche via le portail, sur la boucle qui la pilote
            task = rag_admin._reindex_tasks.get("1")
            assert task is not None
            ctx_client.portal.call(task.cancel)

            # Fenêtre bornée : tant que l'ingestion est bloquée, rien ne doit
            # se produire — ni nettoyage, ni annonce d'annulation, ni fin.
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if (
                    mock_drop.called
                    or wait_reached.is_set()
                    or ctx_client.portal.call(lambda: task.done())
                ):
                    break
                time.sleep(0.01)

            assert not wait_reached.is_set(), (
                "La tâche a annoncé l'attente de l'ingestion avant sa fin"
            )
            assert not ctx_client.portal.call(lambda: task.done()), (
                "La tâche s'est terminée avant la fin de l'ingestion"
            )
            mock_drop.assert_not_called()
        finally:
            release.set()

        # Après libération : la tâche se termine et l'annonce d'attente n'est
        # émise qu'ensuite — le handler reste installé jusqu'ici.
        try:
            _wait_task_done("1", timeout=10.0)
            assert wait_reached.is_set(), (
                "La tâche annulée n'a pas annoncé l'attente de l'ingestion"
            )
        finally:
            root.removeHandler(handler)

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
