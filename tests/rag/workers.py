"""Subprocess workers for the reindexation cancellation tests.

Launched by path through ``runpy`` in a child process whose only import root is
the repository root: this module must not import test modules, ``main`` or
``harness``.
"""

import asyncio
import asyncio.runners as asyncio_runners
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.rag_admin import admin_rag_router
from core.rag import admin as rag_admin
from core.rag import index as rag_index

rag_app = FastAPI()
rag_app.include_router(admin_rag_router)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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
