import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import lancedb
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from core.rag import search as rag
from core.rag import admin as rag_admin
from core.rag import documents as rag_documents
from core.rag import index as rag_index
from db import config_store
import main
from core import chat_logs
from main import app
from api.routes.rag_admin import admin_rag_router


rag_app = FastAPI()
rag_app.include_router(admin_rag_router)
client = TestClient(rag_app)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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
