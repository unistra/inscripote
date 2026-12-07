import sqlite3
from contextlib import closing
from typing import cast

import pytest

from db.config_store import (
    get_config,
    initialize_database,
    update_config,
    update_configs,
)


@pytest.fixture
def initial_config(monkeypatch):
    values = {
        "MODEL": "model-one",
        "MODEL_2": "model-two",
        "RAG_SYSTEM_PROMPT": "Premier prompt avec des accents : éàù.",
        "RAG_SYSTEM_PROMPT_2": "Second prompt\nsur deux lignes.",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return values


def test_initialize_from_environment(tmp_path, initial_config):
    db_path = tmp_path / "config" / "configuration.sqlite3"

    initialize_database(db_path)

    assert db_path.is_file()
    assert get_config(db_path) == initial_config


def test_initialize_with_defaults(tmp_path, monkeypatch):
    for key in ("MODEL", "MODEL_2", "RAG_SYSTEM_PROMPT", "RAG_SYSTEM_PROMPT_2"):
        monkeypatch.delenv(key, raising=False)
    db_path = tmp_path / "configuration.sqlite3"

    initialize_database(db_path)

    assert get_config(db_path) == {
        "MODEL": "",
        "MODEL_2": "",
        "RAG_SYSTEM_PROMPT": "",
        "RAG_SYSTEM_PROMPT_2": "",
    }


def test_persistence_after_reopening(tmp_path, initial_config):
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        saved = dict(connection.execute("SELECT key, value FROM configuration"))

    assert saved == initial_config
    assert get_config(db_path) == initial_config


@pytest.mark.parametrize(
    "key", ["MODEL", "MODEL_2", "RAG_SYSTEM_PROMPT", "RAG_SYSTEM_PROMPT_2"]
)
def test_update_preserves_other_values(tmp_path, initial_config, key):
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)
    value = "A quoted 'value'; DROP TABLE configuration; --\nÉté"

    update_config(key, value, db_path)

    assert get_config(db_path) == {**initial_config, key: value}


def test_reinitialization_does_not_overwrite_saved_values(
    tmp_path, monkeypatch, initial_config
):
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)
    update_config("MODEL", "saved-model", db_path)
    update_config("RAG_SYSTEM_PROMPT", "", db_path)
    for key in initial_config:
        monkeypatch.setenv(key, "changed-environment")

    initialize_database(db_path)

    assert get_config(db_path) == {
        **initial_config,
        "MODEL": "saved-model",
        "RAG_SYSTEM_PROMPT": "",
    }


@pytest.mark.parametrize("key", ["API_KEY", "ADMIN_API_TOKEN", "CHATBOT_ACCESS_KEY"])
def test_secrets_are_not_seeded_or_accepted(tmp_path, monkeypatch, initial_config, key):
    monkeypatch.setenv(key, "unused-test-secret")
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)

    with pytest.raises(ValueError, match="Unsupported configuration key"):
        update_config(key, "replacement", db_path)

    assert get_config(db_path) == initial_config


def test_unknown_key_is_rejected_before_creating_database(tmp_path):
    db_path = tmp_path / "configuration.sqlite3"

    with pytest.raises(ValueError, match="Unsupported configuration key"):
        update_config("UNKNOWN_SETTING", "value", db_path)

    assert not db_path.exists()


def test_non_string_value_is_rejected(tmp_path, initial_config):
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)

    with pytest.raises(TypeError, match="must be strings"):
        update_config("MODEL", cast(str, None), db_path)

    assert get_config(db_path) == initial_config


def test_environment_database_path(tmp_path, monkeypatch, initial_config):
    db_path = tmp_path / "mounted-config" / "configuration.sqlite3"
    monkeypatch.setenv("CONFIG_DB_PATH", str(db_path))

    initialize_database()

    assert get_config() == initial_config
    assert db_path.is_file()


def test_explicit_database_path_takes_precedence(tmp_path, monkeypatch, initial_config):
    ignored_path = tmp_path / "ignored.sqlite3"
    monkeypatch.setenv("CONFIG_DB_PATH", str(ignored_path))
    db_path = tmp_path / "explicit.sqlite3"

    initialize_database(db_path)

    assert get_config(db_path) == initial_config
    assert not ignored_path.exists()


def test_default_database_path(tmp_path, monkeypatch, initial_config):
    monkeypatch.delenv("CONFIG_DB_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    initialize_database()

    assert (tmp_path / "config" / "config.sqlite3").is_file()
    assert get_config() == initial_config


@pytest.mark.parametrize(
    "operation", [get_config, lambda path: update_config("MODEL", "new", path)]
)
def test_access_initializes_missing_database(tmp_path, initial_config, operation):
    db_path = tmp_path / "configuration.sqlite3"

    operation(db_path)

    expected = (
        initial_config
        if operation is get_config
        else {**initial_config, "MODEL": "new"}
    )
    assert db_path.is_file()
    assert get_config(db_path) == expected


def test_reinitialization_does_not_reseed_missing_values(
    tmp_path, monkeypatch, initial_config
):
    db_path = tmp_path / "configuration.sqlite3"
    initialize_database(db_path)
    with sqlite3.connect(db_path) as connection:
        connection.execute("UPDATE profiles SET model = NULL WHERE id = 1")
    monkeypatch.setenv("MODEL", "changed-environment")

    initialize_database(db_path)

    assert get_config(db_path) == {**initial_config, "MODEL": "changed-environment"}
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute(
            "SELECT model FROM profiles WHERE id = 1"
        ).fetchone() == (None,)
    update_config("MODEL", "new", db_path)
    assert get_config(db_path) == {**initial_config, "MODEL": "new"}


def test_update_configs_returns_persistent_snapshot(config_db):
    initial = get_config()
    changes = {"MODEL": "new-model", "RAG_SYSTEM_PROMPT": "  Été\nPrompt 'quoted'  "}

    result = update_configs(changes)

    assert result == {**initial, **changes}
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT id, model, system_prompt FROM profiles ORDER BY id"
        ).fetchall() == [
            (1, result["MODEL"], result["RAG_SYSTEM_PROMPT"]),
            (2, result["MODEL_2"], result["RAG_SYSTEM_PROMPT_2"]),
        ]
    assert get_config(config_db) == result


@pytest.mark.parametrize(
    "changes,error",
    [
        ({}, ValueError),
        ({"MODEL": "valid", "API_KEY": "forbidden"}, ValueError),
        ({"MODEL": "valid", "MODEL_2": None}, TypeError),
    ],
)
def test_update_configs_validates_before_opening_database(tmp_path, changes, error):
    db_path = tmp_path / "uninitialized.sqlite3"

    with pytest.raises(error):
        update_configs(changes, db_path)

    assert not db_path.exists()


@pytest.mark.parametrize("missing_model", [False, True])
def test_update_configs_rolls_back_on_sqlite_error(config_db, missing_model):
    initial = get_config()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        if missing_model:
            connection.execute("UPDATE profiles SET model = NULL WHERE id = 1")
        connection.execute(
            "CREATE TRIGGER reject_prompt BEFORE UPDATE OF system_prompt ON profiles "
            "WHEN NEW.id = 1 "
            "BEGIN SELECT RAISE(ABORT, 'blocked test update'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="blocked test update"):
        update_configs({"MODEL": "new-model", "RAG_SYSTEM_PROMPT": "new-prompt"})

    assert get_config() == initial
    if missing_model:
        with closing(sqlite3.connect(config_db)) as connection:
            assert connection.execute(
                "SELECT model FROM profiles WHERE id = 1"
            ).fetchone() == (None,)


def test_update_configs_rolls_back_missing_value_and_update(config_db):
    initial_model = get_config()["MODEL"]
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("UPDATE profiles SET model = NULL WHERE id = 2")
        connection.execute(
            "CREATE TRIGGER reject_secondary BEFORE UPDATE OF model ON profiles "
            "WHEN NEW.id = 2 "
            "BEGIN SELECT RAISE(ABORT, 'blocked test insert'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="blocked test insert"):
        update_configs({"MODEL": "new-model", "MODEL_2": "new-secondary"})

    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT model FROM profiles WHERE id = 1"
        ).fetchone() == (initial_model,)
        assert connection.execute(
            "SELECT model FROM profiles WHERE id = 2"
        ).fetchone() == (None,)


@pytest.mark.parametrize(
    "state", ["deleted", "empty-file", "missing-table", "empty-table"]
)
def test_read_recovers_absent_storage(config_db, initial_config, state):
    if state in ("deleted", "empty-file"):
        config_db.unlink()
        if state == "empty-file":
            config_db.touch()
    else:
        with closing(sqlite3.connect(config_db)) as connection, connection:
            connection.execute(
                "DROP TABLE profiles"
                if state == "missing-table"
                else "DELETE FROM profiles"
            )

    assert get_config() == initial_config
    initialize_database()
    assert get_config() == initial_config


def test_missing_keys_follow_environment_then_defaults(config_db, monkeypatch):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("UPDATE profiles SET model = NULL, system_prompt = NULL")
    monkeypatch.setenv("MODEL", "environment-model")
    monkeypatch.delenv("MODEL_2", raising=False)
    monkeypatch.delenv("RAG_SYSTEM_PROMPT", raising=False)
    monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "  Été\r\n次  ")

    assert get_config() == {
        "MODEL": "environment-model",
        "MODEL_2": "",
        "RAG_SYSTEM_PROMPT": "",
        "RAG_SYSTEM_PROMPT_2": "  Été\r\n次  ",
    }
    monkeypatch.setenv("MODEL", "changed-environment")
    assert get_config()["MODEL"] == "changed-environment"
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM profiles WHERE model IS NOT NULL OR system_prompt IS NOT NULL"
        ).fetchone() == (0,)


@pytest.mark.parametrize(
    "key", ["MODEL", "MODEL_2", "RAG_SYSTEM_PROMPT", "RAG_SYSTEM_PROMPT_2"]
)
@pytest.mark.parametrize("value", ["saved-value", ""])
def test_saved_values_override_environment(config_db, monkeypatch, key, value):
    update_config(key, value)
    monkeypatch.setenv(key, "environment-value")
    initialize_database()

    assert get_config()[key] == value


@pytest.mark.parametrize(
    "operation",
    [initialize_database, get_config, lambda path: update_config("MODEL", "new", path)],
)
def test_corrupt_database_is_not_replaced(tmp_path, operation):
    db_path = tmp_path / "corrupt.sqlite3"
    content = b"not a SQLite database"
    db_path.write_bytes(content)

    with pytest.raises(sqlite3.DatabaseError):
        operation(db_path)

    assert db_path.read_bytes() == content


@pytest.mark.parametrize(
    "operation",
    [initialize_database, get_config, lambda path: update_config("MODEL", "new", path)],
)
@pytest.mark.parametrize(
    "schema",
    [
        "CREATE TABLE configuration (key TEXT, value TEXT)",
        "CREATE TABLE configuration (key TEXT PRIMARY KEY NOT NULL, value BLOB NOT NULL)",
        "CREATE TABLE configuration (name TEXT, value TEXT)",
        "CREATE VIEW configuration AS SELECT 'MODEL' AS key, 'old' AS value",
    ],
)
def test_incompatible_schema_is_not_changed(tmp_path, operation, schema):
    db_path = tmp_path / "incompatible.sqlite3"
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(schema)
    before = db_path.read_bytes()

    with pytest.raises(RuntimeError, match="schema is incompatible"):
        operation(db_path)

    assert db_path.read_bytes() == before
