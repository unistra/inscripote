import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import lancedb
import pytest

from core.rag import search as rag
from core.rag import index as rag_index
from db import config_store
from core.rag.search import (
    _build_profile_no_index,
    _chat_base_url,
    _rewrite_query,
    get_agent,
    inject_context_with_docs,
    preload,
    system_prompt_for,
)


def test_chat_base_url_strips_completions_suffix(monkeypatch):
    monkeypatch.setattr(rag, "API_URL", "http://gw/v1/chat/completions")
    assert _chat_base_url() == "http://gw/v1"


def test_chat_base_url_strips_trailing_slash(monkeypatch):
    monkeypatch.setattr(rag, "API_URL", "http://gw/v1/chat/completions/")
    assert _chat_base_url() == "http://gw/v1"


def test_chat_base_url_keeps_other_paths(monkeypatch):
    monkeypatch.setattr(rag, "API_URL", "http://gw/api/chat")
    assert _chat_base_url() == "http://gw/api/chat"


def test_chat_base_url_empty(monkeypatch):
    monkeypatch.setattr(rag, "API_URL", None)
    assert _chat_base_url() == ""


def test_system_prompt_for_profile_2(monkeypatch):
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "./documents2")
    config_store.update_config("RAG_SYSTEM_PROMPT", "Prompt 1")
    config_store.update_config("RAG_SYSTEM_PROMPT_2", "Prompt 2")
    assert system_prompt_for("2") == "Prompt 2"
    assert system_prompt_for("") == "Prompt 1"
    assert system_prompt_for("1") == "Prompt 1"


def test_system_prompt_for_shared_corpus_keeps_own_prompt(monkeypatch):
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
    config_store.update_config("RAG_SYSTEM_PROMPT", "Prompt 1")
    config_store.update_config("RAG_SYSTEM_PROMPT_2", "Own prompt")
    assert system_prompt_for("2") == "Own prompt"


def test_table_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path))
    assert rag_index._table_exists("t") is False  # table inexistante
    conn = lancedb.connect(str(tmp_path))
    conn.create_table("t", data=[{"a": 1}, {"a": 2}])
    assert rag_index._table_exists("t") is True  # table avec des lignes


def test_get_agent_builds_and_caches_profiles(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "./documents2")
    config_store.update_profile(
        2, {"rag_context_profile_id": 2, "model": "secondary-model"}
    )
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_2", data=[{"vector": [0.0], "id": "2"}]
    )
    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )

    for table in ("rag_profile_1", "rag_profile_2"):
        rag_index._write_index_json(
            rag_index._embedding_path(table), config_store.get_embedding_settings()
        )

    calls = []

    def build(model_id, table_name, reranker):
        calls.append((model_id, table_name))
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", build)

    profile_1, table_1 = get_agent("")
    assert profile_1 == "agent-rag_profile_1"
    assert table_1 == "rag_profile_1"
    assert get_agent("1")[0] is profile_1
    assert get_agent("") is not None

    profile_2, table_2 = get_agent("2")
    assert profile_2 == "agent-rag_profile_2"
    assert table_2 == "rag_profile_2"
    assert get_agent("2")[0] is profile_2

    assert calls == [
        (config_store.get_config()["MODEL"], "rag_profile_1"),
        (config_store.get_config()["MODEL_2"], "rag_profile_2"),
    ]


def test_get_agent_type2_falls_back_to_profile_1(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    calls = []

    def build(model_id, table_name, reranker):
        calls.append(table_name)
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", build)

    agent, table = get_agent("2")
    assert agent == "agent-rag_profile_1"
    assert table == "rag_profile_1"
    assert calls == ["rag_profile_1"]


@pytest.mark.parametrize(
    "model_type,docs_dir_2,model_key,prompt_key,profil",
    [
        ("1", "", "MODEL", "RAG_SYSTEM_PROMPT", "1"),
        ("2", "./documents2", "MODEL_2", "RAG_SYSTEM_PROMPT_2", "2"),
        ("2", "", "MODEL_2", "RAG_SYSTEM_PROMPT_2", "1"),
    ],
)
def test_model_and_prompt_changes_do_not_reindex(
    monkeypatch, model_type, docs_dir_2, model_key, prompt_key, profil
):
    rag._profiles.clear()
    config_store.update_profile(2, {"rag_context_profile_id": 2 if docs_dir_2 else 1})
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", docs_dir_2)
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    monkeypatch.setattr(rag, "Agent", SimpleNamespace)
    monkeypatch.setattr(rag_index, "get_active_table", lambda profile: "active_table")
    monkeypatch.setattr(rag_index, "_table_exists", lambda table: True)
    monkeypatch.setattr(
        rag_index,
        "table_embedding_settings",
        lambda _: config_store.get_embedding_settings(),
    )
    knowledge = MagicMock()
    knowledge.search = MagicMock(return_value=[])
    monkeypatch.setattr(
        rag_index, "_build_knowledge", lambda table, **kwargs: knowledge
    )

    with (
        patch.object(rag_index, "build_index") as build_index,
        patch.object(rag_index, "bootstrap_if_needed") as bootstrap,
    ):
        config_store.update_config(model_key, "model-v1")
        config_store.update_config(prompt_key, "prompt-v1")
        first, _ = get_agent(model_type)
        assert first.model is not None
        assert first.model.id == "model-v1"

        config_store.update_config(model_key, "model-v2")
        second, _ = get_agent(model_type)
        assert second is not first
        assert second.model is not None
        assert second.model.id == "model-v2"
        assert get_agent(model_type)[0] is second
        assert (
            profil,
            "active_table",
            "model-v2",
            config_store.get_profile(int(model_type)).reranker,
        ) in rag._profiles

        config_store.update_config(prompt_key, "prompt-v2")
        assert get_agent(model_type)[0] is second
        messages, _, _ = asyncio.run(
            inject_context_with_docs(
                [{"role": "user", "content": "Question"}], model_type
            )
        )
        assert messages[0] == {"role": "system", "content": "prompt-v2"}

        build_index.assert_not_called()
        bootstrap.assert_not_called()
        knowledge.insert.assert_not_called()
        knowledge.vector_db.create.assert_not_called()


@pytest.fixture
def preload_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path / "lancedb"))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", str(tmp_path / "docs2"))
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag_index, "_table_exists", lambda table: True)
    config_store.update_profile(2, {"rag_context_profile_id": 2})
    config_store.update_configs(
        {"MODEL": "primary-model", "MODEL_2": "secondary-model"}
    )
    rag_index._write_pointer_atomic(
        {"1": {"table": "active_primary"}, "2": {"table": "active_secondary"}}
    )


@pytest.mark.parametrize(
    "secondary_corpus,secondary_model,expected_secondary_model",
    [
        (False, "secondary-model", "secondary-model"),
        (True, "secondary-model", "secondary-model"),
        (True, "", "primary-model"),
    ],
    ids=["shared-corpus", "separate-corpora", "secondary-model-fallback"],
)
def test_preload_initializes_expected_profiles(
    preload_profiles,
    monkeypatch,
    caplog,
    secondary_corpus,
    secondary_model,
    expected_secondary_model,
):
    if not secondary_corpus:
        monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
        config_store.update_profile(2, {"rag_context_profile_id": 1})
    config_store.update_config("MODEL_2", secondary_model)
    primary, secondary = object(), object()
    reranker = config_store.get_reranker_settings()
    expected_calls = [call("primary-model", "active_primary", reranker)]
    expected_cache = {("1", "active_primary", "primary-model", reranker): primary}
    context = "2" if secondary_corpus else "1"
    table = "active_secondary" if secondary_corpus else "active_primary"
    expected_calls.append(call(expected_secondary_model, table, reranker))
    expected_cache[(context, table, expected_secondary_model, reranker)] = secondary

    with (
        patch.object(rag, "get_agent", wraps=rag.get_agent) as load,
        patch.object(
            rag,
            "_build_profile_no_index",
            autospec=True,
            side_effect=[primary, secondary],
        ) as build,
        caplog.at_level(logging.ERROR),
    ):
        preload()

    assert load.call_args_list == [call("1"), call("2")]
    assert build.call_args_list == expected_calls
    assert rag._profiles == expected_cache
    assert caplog.record_tuples == []


@pytest.mark.parametrize("failed_profile", ["1", "2"])
def test_preload_logs_error_and_initializes_other_profile(
    preload_profiles,
    caplog,
    failed_profile,
):
    primary, secondary = object(), object()
    error = RuntimeError("profile unavailable")
    reranker = config_store.get_reranker_settings()
    results = [error, secondary] if failed_profile == "1" else [primary, error]
    expected_cache = (
        {("2", "active_secondary", "secondary-model", reranker): secondary}
        if failed_profile == "1"
        else {("1", "active_primary", "primary-model", reranker): primary}
    )

    with (
        patch.object(rag, "get_agent", wraps=rag.get_agent) as load,
        patch.object(
            rag, "_build_profile_no_index", autospec=True, side_effect=results
        ) as build,
        caplog.at_level(logging.ERROR),
    ):
        preload()

    assert load.call_args_list == [call("1"), call("2")]
    reranker = config_store.get_reranker_settings()
    assert build.call_args_list == [
        call("primary-model", "active_primary", reranker),
        call("secondary-model", "active_secondary", reranker),
    ]
    assert rag._profiles == expected_cache
    # The error detail lives in the traceback: logging.exception keeps it.
    records = caplog.records
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert (
        records[0].getMessage() == f"[RAG] Preload failed for profile {failed_profile}"
    )
    assert records[0].exc_info is not None


def _agent_with_docs(docs):
    agent = MagicMock()
    agent.knowledge.search = MagicMock(return_value=docs)
    return agent, "test_table"


def test_inject_context_with_docs_and_system_prompt(monkeypatch):
    docs = [SimpleNamespace(content="Doc A"), SimpleNamespace(content="Doc B")]
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: _agent_with_docs(docs))
    config_store.update_config("RAG_SYSTEM_PROMPT", "Prompt sys")

    messages, _, _ = asyncio.run(
        inject_context_with_docs([{"role": "user", "content": "Ma question"}], "")
    )

    assert messages[0] == {"role": "system", "content": "Prompt sys"}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith("Ma question")
    assert "[1] Doc A" in messages[1]["content"]
    assert "[2] Doc B" in messages[1]["content"]
    assert "<references>" in messages[1]["content"]


def test_inject_context_without_docs(monkeypatch):
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: _agent_with_docs([]))
    config_store.update_config("RAG_SYSTEM_PROMPT", "")

    messages, _, _ = asyncio.run(
        inject_context_with_docs([{"role": "user", "content": "Q"}], "")
    )

    assert len(messages) == 1  # prompt vide -> pas de message system
    assert "(aucun document trouvé pour cette question)" in messages[0]["content"]


def _history_messages():
    return [
        {"role": "user", "content": "Les dates d'inscription L2 ?"},
        {"role": "assistant", "content": "Le 15 septembre."},
        {"role": "user", "content": "Et pour le master ?"},
    ]


def test_rewrite_query_disabled_returns_raw(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    agent = MagicMock()
    agent.model.ainvoke = AsyncMock()

    result = asyncio.run(_rewrite_query(agent, _history_messages()))

    assert result == "Et pour le master ?"
    agent.model.ainvoke.assert_not_awaited()


def test_rewrite_query_sends_history_and_returns_rewrite(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    agent = MagicMock()
    agent.model.ainvoke = AsyncMock(
        return_value=SimpleNamespace(content="Question autonome")
    )

    result = asyncio.run(_rewrite_query(agent, _history_messages()))

    assert result == "Question autonome"
    agent.model.ainvoke.assert_awaited_once()
    invocation = agent.model.ainvoke.await_args
    assert invocation is not None
    sent = invocation.kwargs["messages"]
    assert sent[0].content == rag.RAG_REWRITE_SYSTEM_PROMPT
    assert [m.content for m in sent[1:]] == [
        "Les dates d'inscription L2 ?",
        "Le 15 septembre.",
        "Et pour le master ?",
    ]


def test_rewrite_query_falls_back_on_error(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    agent = MagicMock()
    agent.model.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))

    result = asyncio.run(_rewrite_query(agent, _history_messages()))

    assert result == "Et pour le master ?"


def test_rewrite_query_falls_back_on_empty_rewrite(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    agent = MagicMock()
    agent.model.ainvoke = AsyncMock(return_value=SimpleNamespace(content="   "))

    result = asyncio.run(_rewrite_query(agent, _history_messages()))

    assert result == "Et pour le master ?"


def test_rewrite_query_falls_back_with_short_history(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    agent = MagicMock()
    agent.model.ainvoke = AsyncMock()

    result = asyncio.run(_rewrite_query(agent, [{"role": "user", "content": "Q"}]))

    assert result == "Q"
    agent.model.ainvoke.assert_not_awaited()


def test_inject_context_searches_with_rewritten_query(monkeypatch):
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", True)
    config_store.update_config("RAG_SYSTEM_PROMPT", "")
    agent, table = _agent_with_docs([])
    agent.model.ainvoke = AsyncMock(
        return_value=SimpleNamespace(content="Question autonome")
    )
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: (agent, table))

    asyncio.run(inject_context_with_docs(_history_messages(), ""))

    assert agent.knowledge.search.call_args.args[0] == "Question autonome"


def test_inject_context_uses_configured_context_texts(monkeypatch):
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: _agent_with_docs([]))
    config_store.update_config("RAG_SYSTEM_PROMPT", "")
    monkeypatch.setattr(rag, "RAG_CONTEXT_HEADER", "Sources :")
    monkeypatch.setattr(rag, "RAG_NO_DOCS_MESSAGE", "(nothing found)")

    messages, _, _ = asyncio.run(
        inject_context_with_docs([{"role": "user", "content": "Q"}], "")
    )

    assert "Sources :" in messages[0]["content"]
    assert "(nothing found)" in messages[0]["content"]


def test_inject_context_keeps_existing_system_message(monkeypatch):
    monkeypatch.setattr(
        rag,
        "get_agent",
        lambda mt, config: _agent_with_docs([SimpleNamespace(content="D")]),
    )
    config_store.update_config("RAG_SYSTEM_PROMPT", "Prompt sys")

    messages = [
        {"role": "system", "content": "Déjà là"},
        {"role": "user", "content": "Q"},
    ]
    augmented, _, _ = asyncio.run(inject_context_with_docs(messages, ""))

    systems = [m for m in augmented if m.get("role") == "system"]
    assert systems == [{"role": "system", "content": "Déjà là"}]
    assert len(augmented) == 2


def test_inject_context_skips_non_dict_last_message(monkeypatch):
    agent, table = _agent_with_docs([])
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: (agent, table))
    config_store.update_config("RAG_SYSTEM_PROMPT", "")

    messages = [{"role": "user", "content": "Q"}, "pas un dict"]
    augmented, _, _ = asyncio.run(inject_context_with_docs(messages, ""))

    assert agent.knowledge.search.call_count == 0
    assert augmented[-1] == "pas un dict"


def test_inject_context_uses_profile_2_prompt(monkeypatch):
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: _agent_with_docs([]))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "./documents2")
    config_store.update_config("RAG_SYSTEM_PROMPT", "Prompt 1")
    config_store.update_config("RAG_SYSTEM_PROMPT_2", "Prompt 2")

    messages, _, _ = asyncio.run(
        inject_context_with_docs([{"role": "user", "content": "Q"}], "2")
    )
    assert messages[0] == {"role": "system", "content": "Prompt 2"}


def test_build_profile_no_index_raises_on_missing_table(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    with pytest.raises(RuntimeError, match="does not exist"):
        _build_profile_no_index(
            "model-x", "rag_profile_1", config_store.get_reranker_settings()
        )


def test_build_profile_no_index_returns_agent(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )

    with patch.object(rag, "_build_agent") as mock_build:
        mock_build.return_value = "agent"
        agent = _build_profile_no_index(
            "model-x", "rag_profile_1", config_store.get_reranker_settings()
        )
        assert agent == "agent"
        mock_build.assert_called_once_with(
            "model-x", "rag_profile_1", config_store.get_reranker_settings()
        )


def test_inject_context_reserves_table_during_rewrite(monkeypatch):
    agent, table = _agent_with_docs([])
    monkeypatch.setattr(rag, "get_agent", lambda mt, config: (agent, table))

    async def rewrite(*args):
        assert rag_index.is_table_in_use(table)
        await asyncio.sleep(0)
        assert rag_index.is_table_in_use(table)
        return "Question"

    monkeypatch.setattr(rag, "_rewrite_query", rewrite)
    asyncio.run(inject_context_with_docs([{"role": "user", "content": "Q"}], ""))
    assert not rag_index.is_table_in_use(table)


def test_reranker_follows_saved_profile_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_DB_PATH", str(tmp_path / "reranker-startup.sqlite3"))
    monkeypatch.setenv("RAG_MODE", "true")
    monkeypatch.setenv("RAG_RERANKER_MODEL", "deployment-reranker")
    config_store.initialize_database(validate_startup=True)
    initial = config_store.get_profile(1).reranker
    assert not initial.enabled
    assert initial.model == "deployment-reranker"
    saved = config_store.save_profile_reranker(1, (True, "custom-reranker", None, None))
    monkeypatch.setattr(rag_index, "get_active_table", lambda _: "active-table")
    monkeypatch.setattr(rag_index, "_table_exists", lambda _: True)
    monkeypatch.setattr(rag_index, "table_embedding_settings", lambda _: None)
    monkeypatch.setattr(
        rag, "_build_profile_no_index", lambda _, __, settings: settings
    )
    monkeypatch.setattr(rag, "_profiles", {})
    assert get_agent("1")[0] == saved

    disabled = config_store.save_profile_reranker(1, (False, None, None, None))
    assert get_agent("1")[0] == disabled
    assert disabled.model == saved.model
