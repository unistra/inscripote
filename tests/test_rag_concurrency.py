import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

from db import config_store
from core.rag import search as rag
from core.rag import documents as rag_documents
from core.rag import index as rag_index
from api.routes.rag_admin import admin_rag_router


@pytest.fixture
def cached_agents(monkeypatch):
    settings = config_store.RerankerSettings(False, "", 1, 10)
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "_MAX_CACHED_PROFILES", 2)
    monkeypatch.setattr(
        rag,
        "_resolve_profile",
        lambda profile, config: (profile, config["MODEL"], "unused"),
    )
    monkeypatch.setattr(
        rag_index, "get_active_table", lambda profile: f"table_{profile}"
    )
    monkeypatch.setattr(rag_index, "_table_exists", lambda table: True)
    monkeypatch.setattr(
        rag_index, "table_embedding_settings", lambda table: ("embedding", 8)
    )
    monkeypatch.setattr(config_store, "get_reranker_settings", lambda: settings)
    build = Mock(
        side_effect=lambda *args: SimpleNamespace(
            knowledge=SimpleNamespace(search=lambda query: []), close=Mock()
        )
    )
    monkeypatch.setattr(rag, "_build_profile_no_index", build)
    return build


def test_agent_cache_is_lru_and_does_not_close_evicted_agents(cached_agents):
    first, _ = rag.get_agent("1", {"MODEL": "first"})
    second, _ = rag.get_agent("2", {"MODEL": "second"})
    assert rag.get_agent("1", {"MODEL": "first"})[0] is first
    third, _ = rag.get_agent("1", {"MODEL": "third"})
    assert len(rag._profiles) == 2
    assert list(rag._profiles.values()) == [first, third]
    second.close.assert_not_called()
    for version in range(10):
        rag.get_agent("1", {"MODEL": f"version-{version}"})
        assert len(rag._profiles) == 2
    first.close.assert_not_called()


@pytest.mark.parametrize("changed", ["table", "model", "reranker"])
def test_cache_remains_bounded_across_reindexes_and_settings(
    cached_agents, monkeypatch, changed
):
    table = ["published"]
    monkeypatch.setattr(rag_index, "get_active_table", lambda profile: table[0])
    for version in range(10):
        if changed == "table":
            table[0] = f"published_{version}"
        config = {"MODEL": str(version) if changed == "model" else "model"}
        if changed == "reranker":
            config.update(
                RAG_RERANKER_ENABLED="1",
                RAG_RERANKER_MODEL=f"reranker-{version}",
                RAG_RERANKER_TOP_N="1",
                RAG_RETRIEVAL_K="10",
            )
        rag.get_agent("1", config)
        assert len(rag._profiles) <= 2
    assert cached_agents.call_count == 10


def test_concurrent_agent_construction_is_shared(cached_agents):
    with ThreadPoolExecutor(max_workers=4) as executor:
        agents = list(
            executor.map(lambda _: rag.get_agent("1", {"MODEL": "model"})[0], range(8))
        )
    assert all(agent is agents[0] for agent in agents)
    cached_agents.assert_called_once()


def test_cancelled_search_keeps_reservation_after_cache_eviction(
    cached_agents, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    config = {"MODEL": "old", "RAG_CONTEXT_ID": "1", "RAG_SYSTEM_PROMPT": ""}
    agent, table = rag.get_agent("1", config)

    def search(query):
        entered.set()
        assert release.wait(5)
        return []

    agent.knowledge.search = search

    async def scenario():
        task = asyncio.create_task(
            rag.inject_context_with_docs(
                [{"role": "user", "content": "Question"}], "1", config
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            for version in range(4):
                rag.get_agent("1", {**config, "MODEL": str(version)})
            assert agent not in rag._profiles.values()
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
            assert rag_index.is_table_in_use(table)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not rag_index.is_table_in_use(table)
        agent.close.assert_not_called()

    asyncio.run(scenario())


def test_slow_document_io_does_not_block_independent_request(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    app = FastAPI()
    app.include_router(admin_rag_router)

    @app.get("/probe")
    async def probe():
        return {"ok": True}

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {"documents": [], "shared": False}

    monkeypatch.setattr(rag_documents, "list_documents", slow)

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            import os

            task = asyncio.create_task(
                client.get(
                    "/api/admin/rag/1/documents",
                    headers={
                        "Authorization": f"Bearer {os.environ['ADMIN_API_TOKEN']}"
                    },
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                response = await asyncio.wait_for(client.get("/probe"), 1)
                assert response.json() == {"ok": True}
            finally:
                release.set()
            assert (await task).status_code == 200

    asyncio.run(scenario())
