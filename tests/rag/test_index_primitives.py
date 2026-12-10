import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import lancedb
import pytest
from core.rag import search as rag
from core.rag import index as rag_index
from db import config_store

from harness import _setup


# --- Pointer ---


def test_read_pointer_defaults(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    pointer = rag_index._read_pointer()
    assert pointer == {}


def test_read_pointer_reads_file(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text(json.dumps({"1": {"table": "custom_table"}}))
    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "custom_table"
    assert "2" not in pointer


def test_write_pointer_atomic(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic({"1": {"table": "t1"}, "2": {"table": "t2"}})
    pointer_file = lancedb_dir / "active_index.json"
    assert pointer_file.exists()
    with open(pointer_file) as f:
        data = json.load(f)
    assert data == {"1": {"table": "t1"}, "2": {"table": "t2"}}


def test_update_pointer_async(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))

    async def run():
        await rag_index.update_pointer("1", "new_table")

    asyncio.run(run())
    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "new_table"
    assert "2" not in pointer


def test_get_active_table(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )
    assert rag_index.get_active_table("1") == "rag_profile_1"
    assert rag_index.get_active_table("2") == "rag_profile_2"


def test_get_active_table_no_pointer_entry(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})
    with pytest.raises(rag_index.NoPointerEntryError, match="no pointer entry"):
        rag_index.get_active_table("2")


# --- get_agent with pointer ---


def test_get_agent_uses_pointer_table(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    calls = []

    def fake_build(model_id, table_name, reranker):
        calls.append((model_id, table_name))
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", fake_build)

    agent, table = rag.get_agent("")
    assert agent == "agent-rag_profile_1"
    assert table == "rag_profile_1"
    assert calls == [(config_store.get_config()["MODEL"], "rag_profile_1")]


def test_get_agent_after_pointer_switch(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    lancedb.connect(str(lancedb_dir)).create_table(
        "new_table", data=[{"vector": [0.0], "id": "2"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    calls = []

    def fake_build(model_id, table_name, reranker):
        calls.append(table_name)
        return f"agent-{table_name}"

    monkeypatch.setattr(rag, "_build_profile_no_index", fake_build)

    agent1, table1 = rag.get_agent("")
    assert agent1 == "agent-rag_profile_1"
    assert table1 == "rag_profile_1"

    rag_index._write_pointer_atomic(
        {"1": {"table": "new_table"}, "2": {"table": "rag_profile_2"}}
    )

    agent2, table2 = rag.get_agent("")
    assert agent2 == "agent-new_table"
    assert table2 == "new_table"
    assert calls == ["rag_profile_1", "new_table"]


def test_get_agent_missing_table_raises(tmp_path, monkeypatch):
    lancedb_dir = tmp_path / "lancedb"
    lancedb_dir.mkdir()
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(lancedb_dir))
    rag._profiles.clear()
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    with pytest.raises(RuntimeError, match="does not exist"):
        rag.get_agent("")[0]


# --- build_index ---


def test_build_index_creates_table(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(docs1))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        mock_knowledge.return_value.insert.assert_called_once_with(
            path=str(docs1 / "a.txt"), metadata={"source_path": "a.txt"}
        )


def test_build_index_includes_subdirectories(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "a.txt").write_text("subdir content")

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(docs1))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        assert mock_knowledge.return_value.insert.call_count == 2
        called_paths = {
            call.kwargs["path"]
            for call in mock_knowledge.return_value.insert.call_args_list
        }
        assert str(docs1 / "a.txt") in called_paths
        assert str(subdir / "a.txt") in called_paths
        assert {
            call.kwargs["metadata"]["source_path"]
            for call in mock_knowledge.return_value.insert.call_args_list
        } == {"a.txt", "sousdossier/a.txt"}


def test_build_index_no_docs_dir(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    monkeypatch.setattr(
        rag_index,
        "_detect_embedding_settings",
        lambda model: config_store.EmbeddingSettings(model, 8),
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()
        mock_knowledge.return_value.get_content.return_value = (
            [SimpleNamespace(status="completed", status_message=None)],
            1,
        )
        monkeypatch.setattr(
            rag_index, "_table_row_count", MagicMock(side_effect=range(20))
        )

        rag_index.build_index("test_table", str(tmp_path / "nonexistent"))

        mock_knowledge.return_value.vector_db.create.assert_called_once()
        mock_knowledge.return_value.insert.assert_not_called()


def test_build_index_rejects_symlink_to_external_file(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    external = tmp_path / "external.txt"
    external.write_text("external content")
    (docs1 / "link.txt").symlink_to(external)

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()

        with pytest.raises(rag_index.ContextUnavailableError, match="symbolic links"):
            rag_index.build_index("test_table", str(docs1))
        mock_knowledge.assert_not_called()


def test_build_index_rejects_symlink_to_internal_file(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello world")
    (docs1 / "link.txt").symlink_to(docs1 / "a.txt")

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.vector_db = MagicMock()
        mock_knowledge.return_value.insert = MagicMock()

        with pytest.raises(rag_index.ContextUnavailableError, match="symbolic links"):
            rag_index.build_index("test_table", str(docs1))
        mock_knowledge.assert_not_called()


# --- validate_new_table ---


def test_validate_table_empty_corpus(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_nonempty_corpus_empty_table(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    with pytest.raises(RuntimeError, match="aucun segment indexé"):
        rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_missing(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="does not exist"):
        rag_index.validate_new_table("nonexistent", str(docs1))


def test_count_corpus_files_includes_subdirectories(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "b.txt").write_text("subdir content")
    (subdir / "c.md").write_text("markdown")

    assert rag_index._count_corpus_files(str(docs1)) == 3


def test_validate_table_with_subdirectory_corpus(tmp_path, monkeypatch):
    import pyarrow as pa

    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    subdir = docs1 / "sousdossier"
    subdir.mkdir()
    (subdir / "b.txt").write_text("subdir content")

    schema = pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), 3)),
            pa.field("id", pa.string()),
            pa.field("payload", pa.string()),
            pa.field("user_id", pa.string(), nullable=True),
        ]
    )
    lancedb.connect(str(lancedb_dir)).create_table("t1", schema=schema)

    with pytest.raises(RuntimeError, match="aucun segment indexé"):
        rag_index.validate_new_table("t1", str(docs1))


def test_validate_table_with_data(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "t1", data=[{"vector": [0.0], "id": "1", "payload": "{}"}]
    )

    with patch.object(rag_index, "_build_knowledge") as mock_knowledge:
        mock_knowledge.return_value = MagicMock()
        mock_knowledge.return_value.search = MagicMock(return_value=[])
        rag_index.validate_new_table("t1", str(docs1))
        mock_knowledge.return_value.search.assert_called_once_with(
            query="validation", max_results=1
        )


# --- Bootstrap ---


def test_bootstrap_fresh_install(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("1", str(docs1))

        mock_build.assert_called_once_with("rag_profile_1", str(docs1))
        validate.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == "rag_profile_1"


def test_bootstrap_pointer_exists_no_index(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


def test_bootstrap_table_exists_no_pointer(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1", data=[{"vector": [0.0], "id": "1"}]
    )

    rag_index._write_index_json(
        rag_index._embedding_path("rag_profile_1"),
        config_store.get_embedding_settings(),
    )

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()
        validate.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer["1"]["table"] == "rag_profile_1"


def test_bootstrap_pointer_exists_table_missing(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)

    rag_index._write_pointer_atomic(
        {"1": {"table": "rag_profile_1"}, "2": {"table": "rag_profile_2"}}
    )

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


# --- Bootstrap — pointeur vers table personnalisée ---


def test_bootstrap_pointer_to_custom_reindex_table(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    lancedb.connect(str(lancedb_dir)).create_table(
        "rag_profile_1_reindex_abc", data=[{"vector": [0.0], "id": "1"}]
    )
    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_abc"}})

    with patch.object(rag_index, "build_index") as mock_build:
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()

    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "rag_profile_1_reindex_abc"


# --- Bootstrap — fichier pointeur invalide ---


def test_bootstrap_pointer_file_invalid_json(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    pointer_file = lancedb_dir / "active_index.json"
    pointer_file.write_text("{invalid json")

    with patch.object(rag_index, "build_index") as mock_build:
        with pytest.raises(RuntimeError, match="invalid or unreadable"):
            rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


def test_bootstrap_pointer_entry_malformed(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"invalid": "value"}})

    with patch.object(rag_index, "build_index") as mock_build:
        with pytest.raises(RuntimeError, match="malformed"):
            rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_not_called()


# --- Profil 2 — pas de repli silencieux ---


def test_profile2_distinct_no_silent_fallback(tmp_path, monkeypatch):
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    (docs2 / "guide.txt").write_text("Document")
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2=str(docs2))
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1"}})

    with pytest.raises(rag_index.NoPointerEntryError, match="no pointer entry"):
        rag_index.get_active_table("2")


# --- Profil 2 — conservation des références ---


def test_profile2_bootstrap_preserves_profile1_reference(tmp_path, monkeypatch):
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    (docs2 / "guide.txt").write_text("Document")
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2=str(docs2))
    (docs1 / "a.txt").write_text("hello")

    rag_index._write_pointer_atomic({"1": {"table": "rag_profile_1_reindex_xyz"}})

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        rag_index.bootstrap_if_needed("2", str(docs2))
        mock_build.assert_called_once_with("rag_profile_2", str(docs2))
        validate.assert_called_once_with("rag_profile_2", str(docs2))

    pointer = rag_index._read_pointer()
    assert pointer["1"]["table"] == "rag_profile_1_reindex_xyz"
    assert pointer["2"]["table"] == "rag_profile_2"


# --- Test de bout en bout simulé ---


def test_bootstrap_end_to_end_simulated(tmp_path, monkeypatch):
    docs1, lancedb_dir = _setup(tmp_path, monkeypatch, docs_dir_2="./docs2")
    (docs1 / "a.txt").write_text("hello1")
    (tmp_path / "docs2").mkdir()
    (tmp_path / "docs2" / "b.txt").write_text("hello2")

    with (
        patch.object(rag_index, "build_index") as mock_build,
        patch.object(rag_index, "validate_new_table") as validate,
    ):
        # Bootstrap profil 1
        rag_index.bootstrap_if_needed("1", str(docs1))
        mock_build.assert_called_once_with("rag_profile_1", str(docs1))
        pointer = rag_index._read_pointer()
        assert pointer == {"1": {"table": "rag_profile_1"}}

        # Bootstrap profil 2
        mock_build.reset_mock()
        rag_index.bootstrap_if_needed("2", str(tmp_path / "docs2"))
        mock_build.assert_called_once_with("rag_profile_2", str(tmp_path / "docs2"))
        pointer = rag_index._read_pointer()
        assert pointer == {
            "1": {"table": "rag_profile_1"},
            "2": {"table": "rag_profile_2"},
        }

        # Simuler un redémarrage : bootstrap à nouveau
        mock_build.reset_mock()
        rag_index.bootstrap_if_needed("1", str(docs1))
        rag_index.bootstrap_if_needed("2", str(tmp_path / "docs2"))
        mock_build.assert_not_called()
        assert validate.call_count == 2
        pointer = rag_index._read_pointer()
        assert pointer == {
            "1": {"table": "rag_profile_1"},
            "2": {"table": "rag_profile_2"},
        }
