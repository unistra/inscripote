import hashlib
import json
import sqlite3
from contextlib import closing

import httpx
import httpx2
import pytest


@pytest.fixture
def local_rag(tmp_path, monkeypatch):
    # Imports différés : ce conftest est chargé avant pytest_configure, qui
    # isole l'environnement (voir tests/conftest.py) ; core.rag lit des
    # variables d'environnement au niveau du module.
    from harness import _setup
    from db import config_store
    from db.connection import database_path
    from core.rag import index as rag_index
    from core.rag import search as rag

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
