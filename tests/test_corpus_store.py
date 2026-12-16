"""Corpus registry migration and independent configuration, using temporary SQLite."""

import sqlite3
from contextlib import closing

import pytest

from db import config_store as store


@pytest.mark.parametrize("secondary", [None, "", "Own prompt"])
def test_fresh_prompts_are_snapshots(tmp_path, monkeypatch, secondary):
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Primary prompt")
    if secondary is None:
        monkeypatch.delenv("RAG_SYSTEM_PROMPT_2", raising=False)
    else:
        monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", secondary)
    path = tmp_path / "fresh.sqlite3"
    store.initialize_database(path)
    assert store.get_profile(2, path).system_prompt == (secondary or "Primary prompt")
    store.update_profile(2, {"system_prompt": "", "model": "own-model"}, path)
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Changed primary")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "Changed secondary")
    store.initialize_database(path)
    assert store.get_profile(2, path).system_prompt == ""
    assert store.get_profile(2, path).model == "own-model"
    assert store.get_profile(1, path).system_prompt == "Primary prompt"


@pytest.mark.parametrize("version", [1, 2])
def test_migrate_schema_preserves_all_existing_values(config_db, version):
    store.update_profile(2, {"system_prompt": "", "rag_context_profile_id": 2})
    before = store.list_profiles()
    slots = store.get_profile_slots()[1]
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DROP TABLE rag_corpora")
        connection.execute(f"PRAGMA user_version = {version}")
    store.initialize_database()
    store.initialize_database()
    assert store.list_profiles() == before
    assert store.get_profile_slots()[1] == slots
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (3,)


def test_crossed_associations_and_corpus_names_persist(monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "4")
    third = store.create_profile("Third")
    assert third.model == third.system_prompt == ""
    assert third.rag_context_profile_id is None
    store.update_profile(1, {"rag_context_profile_id": 2})
    store.update_profile(2, {"rag_context_profile_id": 1})
    store.update_profile(third.id, {"rag_context_profile_id": 2})
    original = store.get_corpus(2)
    store.rename_corpus(2, "Independent corpus")
    monkeypatch.setenv("RAG_DOCS_DIR_2", "/different-location")
    store.initialize_database()
    assert store.get_corpus(2).docs_dir == original.docs_dir
    assert store.get_corpus(2).display_name == "Independent corpus"
    assert store.get_profile(1).rag_context_profile_id == 2
    assert store.get_profile(third.id).rag_context_profile_id == 2
    copy = store.create_profile("Copy", source_profile_id=2)
    assert copy.rag_context_profile_id == 1
    assert store.get_corpus(copy.id).owner_profile_id == copy.id


def test_version_three_migration_failure_rolls_back_schema_and_values(
    config_db, monkeypatch
):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DROP TABLE rag_corpora")
        connection.execute("DROP TABLE profile_slots")
        connection.execute("PRAGMA user_version = 1")
        profiles = connection.execute("SELECT * FROM profiles ORDER BY id").fetchall()
    connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_authorizer(
            lambda action, name, value, *rest: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_PRAGMA
            and name == "user_version"
            and value == "3"
            else sqlite3.SQLITE_OK
        )
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.DatabaseError):
            store.initialize_database()
    with closing(connect(config_db)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (1,)
        assert (
            connection.execute("SELECT * FROM profiles ORDER BY id").fetchall()
            == profiles
        )
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name IN ('profile_slots', 'rag_corpora')"
            ).fetchall()
            == []
        )
