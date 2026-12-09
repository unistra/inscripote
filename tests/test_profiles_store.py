import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from db import config_store as store
from db.connection import connect_database, database_path


@pytest.fixture(autouse=True)
def profile_policy(monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "2")


def _legacy_database(path, values):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE configuration (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO configuration VALUES (?, ?)", values.items()
        )


@pytest.mark.parametrize("secondary_corpus", ["", "/unused/documents2"])
def test_migration_preserves_overrides_absences_and_archive(
    tmp_path, monkeypatch, secondary_corpus
):
    path = tmp_path / "legacy.sqlite3"
    saved = {
        "MODEL": "saved-model",
        "MODEL_2": "",
        "RAG_SYSTEM_PROMPT_2": "  Été\r\n日本語  ",
    }
    _legacy_database(path, saved)
    monkeypatch.setenv("MODEL", "ignored-environment")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "environment-prompt")
    monkeypatch.setenv("RAG_DOCS_DIR_2", secondary_corpus)
    monkeypatch.setenv("RAG_RERANKER_MODEL", "migration-reranker")
    monkeypatch.setenv("RAG_RERANKER_TOP_N", "4")
    monkeypatch.setenv("RAG_RETRIEVAL_K", "12")

    store.initialize_database(path)

    primary, secondary = store.list_profiles(path)
    reranker = store.RerankerSettings(False, "migration-reranker", 4, 12)
    assert primary == store.Profile(
        1, "Profil 1", "saved-model", "environment-prompt", 1, True, reranker
    )
    assert secondary == store.Profile(
        2,
        "Profil 2",
        "",
        saved["RAG_SYSTEM_PROMPT_2"],
        2 if secondary_corpus else 1,
        True,
        reranker,
    )
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (3,)
        assert dict(connection.execute("SELECT key, value FROM configuration")) == saved
        assert connection.execute(
            "SELECT system_prompt FROM profiles WHERE id = 1"
        ).fetchone() == ("environment-prompt",)
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "changed-environment")
    assert store.get_config(path) == {
        **saved,
        "RAG_SYSTEM_PROMPT": "environment-prompt",
    }


def test_migration_is_idempotent_and_both_interfaces_share_values(
    config_db, monkeypatch
):
    with closing(sqlite3.connect(config_db)) as connection:
        archive = dict(connection.execute("SELECT key, value FROM configuration"))
    initial_config = store.get_config()
    store.update_configs({"MODEL": "legacy-api", "RAG_SYSTEM_PROMPT_2": ""})
    assert store.get_profile(1).model == "legacy-api"
    store.update_profile(
        2,
        {
            "label": "Université été",
            "model": "profile-api",
            "system_prompt": "  \r\n  ",
        },
    )
    monkeypatch.setenv("MODEL", "ignored")
    before = store.list_profiles()

    store.initialize_database()
    store.initialize_database()

    assert store.list_profiles() == before
    assert store.get_config() == {
        **initial_config,
        "MODEL": "legacy-api",
        "MODEL_2": "profile-api",
        "RAG_SYSTEM_PROMPT_2": "  \r\n  ",
    }
    with closing(sqlite3.connect(config_db)) as connection:
        assert (
            dict(connection.execute("SELECT key, value FROM configuration")) == archive
        )


def test_migration_rolls_back_schema_data_and_version(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite3"
    saved = {"MODEL": "saved", "RAG_SYSTEM_PROMPT": "keep"}
    _legacy_database(path, saved)
    connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_authorizer(
            lambda action, name, value, *rest: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_PRAGMA
            and name == "user_version"
            and value == "1"
            else sqlite3.SQLITE_OK
        )
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.DatabaseError):
            store.initialize_database(path)

    with closing(connect(path)) as connection:
        assert dict(connection.execute("SELECT key, value FROM configuration")) == saved
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name = 'profiles'"
            ).fetchone()
            is None
        )


def test_future_schema_version_is_not_overwritten(config_db):
    with closing(sqlite3.connect(config_db)) as connection:
        connection.execute("PRAGMA user_version = 99")
    before = config_db.read_bytes()
    with pytest.raises(RuntimeError, match="version"):
        store.initialize_database()
    assert config_db.read_bytes() == before


def test_empty_profile_table_recovers_required_profiles_and_fallbacks(
    config_db, monkeypatch
):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DELETE FROM profiles")
    monkeypatch.setenv("MODEL", "environment-model")
    primary, secondary = store.list_profiles()
    assert primary.is_active and secondary.is_active
    assert primary.model == "environment-model"
    assert primary.rag_context_profile_id == 1
    assert secondary.rag_context_profile_id in (1, 2)


def test_empty_profile_creation_never_replaces_active_profiles(config_db):
    before = store.list_profiles()
    created = store.create_profile("Nouveau")

    assert created == store.Profile(
        3, "Nouveau", "", "", None, False, store.get_reranker_settings()
    )
    assert store.list_profiles() == [*before, created]
    assert store.list_profiles(active_only=True) == before
    store.initialize_database()
    assert store.list_profiles() == [*before, created]
    assert store.get_profile(3, config_db) == created
    assert store.create_profile("Autre").id == 4


def test_copy_snapshots_values_and_shares_context_without_touching_documents(
    config_db, tmp_path, monkeypatch
):
    docs = tmp_path / "documents"
    docs.mkdir()
    document = docs / "guide.txt"
    document.write_bytes(b"Original corpus\r\n")
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs))
    store.update_profile(
        1, {"model": "copied-model", "system_prompt": "  Été\r\n日本語  "}
    )
    source = store.get_profile(1)
    copied = store.create_profile("Copie", source_profile_id=1)

    assert copied == store.Profile(
        3, "Copie", source.model, source.system_prompt, 1, False, source.reranker
    )
    assert store.get_profile(1) == source
    store.update_profile(
        1, {"model": "changed-model", "system_prompt": "changed-prompt"}
    )
    assert store.get_profile(3) == copied
    assert document.read_bytes() == b"Original corpus\r\n"
    assert set(docs.iterdir()) == {document}
    assert {path.name for path in tmp_path.iterdir()} == {"config.sqlite3", "documents"}


def test_copy_uses_effective_fallback_and_accepts_inactive_source(
    config_db, monkeypatch
):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute(
            "UPDATE profiles SET model = NULL, system_prompt = NULL WHERE id = 2"
        )
    monkeypatch.setenv("MODEL_2", "fallback-model")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "fallback-prompt")
    monkeypatch.setenv("MAX_PROFILES", "1")
    store.initialize_database()
    copied = store.create_profile("Copie", source_profile_id=2)
    monkeypatch.setenv("MODEL_2", "changed-fallback")

    assert copied.model == "fallback-model"
    assert copied.system_prompt == "fallback-prompt"
    assert copied.rag_context_profile_id == store.get_profile(2).rag_context_profile_id
    assert not copied.is_active
    assert not store.get_profile(2).is_active


def test_explicit_replacement_and_deactivation_preserve_values(config_db, monkeypatch):
    copied = store.create_profile("Copie", source_profile_id=2)
    before = store.list_profiles()
    with pytest.raises(ValueError, match="MAX_PROFILES"):
        store.set_profile_active(copied.id, True)
    assert store.list_profiles() == before
    with pytest.raises(ValueError, match="Mandatory"):
        store.set_profile_active(2, False)
    assert store.list_profiles() == before

    monkeypatch.setenv("MAX_PROFILES", "3")
    store.set_active_profiles([1, 2, copied.id])
    store.initialize_database()
    assert [p.id for p in store.list_profiles(active_only=True)] == [1, 2, 3]
    store.set_profile_active(3, False)
    assert store.get_profile(3).model == copied.model
    assert store.get_profile(3).rag_context_profile_id == copied.rag_context_profile_id
    assert store.get_profile(2).model == before[1].model


def test_inactive_context_is_retained_and_mandatory_profiles_are_editable(
    config_db, monkeypatch
):
    monkeypatch.setenv("RAG_DOCS_DIR_2", "/unused/documents2")
    store.update_profile(2, {"rag_context_profile_id": 2})
    copied = store.create_profile("Copie", source_profile_id=2)
    monkeypatch.setenv("MAX_PROFILES", "1")
    store.initialize_database()
    assert copied.rag_context_profile_id == 2
    assert not store.get_profile(2).is_active
    updated = store.update_profile(
        1, {"label": "Modifiable", "model": "new-model", "system_prompt": ""}
    )
    assert updated.is_active
    assert store.get_config()["MODEL"] == "new-model"
    assert store.get_config()["RAG_SYSTEM_PROMPT"] == ""


def test_activation_rolls_back_all_changes_on_error(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    created = store.create_profile("Nouveau")
    before = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection:
        connection.execute(
            "CREATE TRIGGER refuse_activation BEFORE UPDATE OF is_active ON profiles "
            "WHEN NEW.id = 3 AND NEW.is_active = 1 "
            "BEGIN SELECT RAISE(ABORT, 'blocked activation'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="blocked activation"):
        store.set_active_profiles([1, 2, created.id])
    assert store.list_profiles() == before


def test_reducing_and_raising_capacity_preserves_saved_profiles(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    store.update_configs(
        {
            "MODEL": "saved-primary",
            "MODEL_2": "saved-secondary",
            "RAG_SYSTEM_PROMPT": "Primary prompt",
            "RAG_SYSTEM_PROMPT_2": "Secondary prompt",
        }
    )
    optional = store.create_profile("Saved profile", source_profile_id=2)
    store.update_profile(
        optional.id, {"model": "saved-model", "system_prompt": "Saved"}
    )
    store.set_profile_active(optional.id, True)
    before = store.list_profiles()
    corpora = store.list_corpora()
    values = store.get_config()
    store.initialize_database()
    assert [p.id for p in store.list_profiles(active_only=True)] == [1, 2, 3]
    monkeypatch.setenv("MAX_PROFILES", "1")
    for _ in range(2):
        store.initialize_database()
        assert [p.id for p in store.list_profiles(active_only=True)] == [1]
        assert store.get_config() == values
        assert store.list_corpora() == corpora
        for current, saved in zip(store.list_profiles(), before, strict=True):
            assert current == replace(saved, is_active=saved.id == 1)
    monkeypatch.setenv("MAX_PROFILES", "4")
    store.initialize_database()
    assert [p.id for p in store.list_profiles(active_only=True)] == [1, 2]
    assert store.get_profile(optional.id).model == "saved-model"
    store.assign_profile_slot(3, None, profile_id=optional.id)
    assert [p.id for p in store.list_profiles(active_only=True)] == [1, 2, 3]
    assert len(store.list_profiles()) == 3


@pytest.mark.parametrize("maximum", ["0", "-1", "bad", "", "1.5"])
def test_invalid_policy_rolls_back_new_database_schema(tmp_path, monkeypatch, maximum):
    path = tmp_path / "new.sqlite3"
    monkeypatch.setenv("MAX_PROFILES", maximum)
    with pytest.raises(ValueError):
        store.initialize_database(path)
    with closing(sqlite3.connect(path)) as connection:
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            == []
        )


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"API_KEY": "secret"}, ValueError),
        ({"is_active": False}, ValueError),
        ({"label": "  "}, ValueError),
        ({"model": None}, TypeError),
        ({"system_prompt": 4}, TypeError),
        ({"rag_context_profile_id": True}, ValueError),
    ],
)
def test_invalid_profile_changes_do_not_write(config_db, changes, error):
    before = store.list_profiles()
    with pytest.raises(error):
        store.update_profile(1, changes)
    assert store.list_profiles() == before


def test_unknown_profiles_and_invalid_contexts_do_not_change_storage(
    config_db, monkeypatch
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    empty = store.create_profile("Vide")
    before = store.list_profiles()
    for operation in (
        lambda: store.create_profile("Copie", source_profile_id=99),
        lambda: store.update_profile(99, {"model": "x"}),
        lambda: store.set_profile_active(99, True),
        lambda: store.set_active_profiles([1, 2, 99]),
        lambda: store.update_profile(1, {"rag_context_profile_id": 99}),
    ):
        with pytest.raises(KeyError):
            operation()
    assert store.list_profiles() == before
    store.set_profile_active(empty.id, True)
    store.update_profile(2, {"rag_context_profile_id": empty.id})
    store.update_profile(1, {"rag_context_profile_id": None})
    assert store.get_profile(2).rag_context_profile_id == empty.id


def test_database_constraints_and_stable_ids(config_db):
    created = store.create_profile("Vide")
    with closing(connect_database(config_db)) as connection, connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)
        for statement, parameters in (
            ("UPDATE profiles SET is_active = ? WHERE id = 3", (2,)),
            ("UPDATE profiles SET rag_context_profile_id = ? WHERE id = 3", (99,)),
            ("UPDATE profiles SET label = ? WHERE id = 3", ("",)),
            ("UPDATE profiles SET model = ? WHERE id = 3", (b"invalid",)),
        ):
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(statement, parameters)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM profiles WHERE id = ?", (created.id,))
        connection.execute(
            "DELETE FROM rag_corpora WHERE owner_profile_id = ?", (created.id,)
        )
        connection.execute("DELETE FROM profiles WHERE id = ?", (created.id,))
    assert store.create_profile("Autre").id > created.id


def test_concurrent_activation_cannot_exceed_limit(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    profiles = [store.create_profile(label) for label in ("A", "B")]
    barrier = threading.Barrier(2)

    def activate(profile):
        barrier.wait(timeout=5)
        try:
            store.set_profile_active(profile.id, True, config_db)
            return True
        except ValueError as error:
            assert "MAX_PROFILES" in str(error)
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(activate, profiles)) == [False, True]
    active = store.list_profiles(active_only=True)
    assert len(active) == 3
    assert [p.id for p in active[:2]] == [1, 2]


def test_profile_update_rolls_back_all_fields(config_db):
    before = store.get_profile(1)
    with closing(sqlite3.connect(config_db)) as connection:
        connection.execute(
            "CREATE TRIGGER reject_prompt BEFORE UPDATE OF system_prompt ON profiles "
            "BEGIN SELECT RAISE(ABORT, 'blocked prompt'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="blocked prompt"):
        store.update_profile(1, {"model": "new-model", "system_prompt": "new-prompt"})
    assert store.get_profile(1) == before


@pytest.mark.parametrize("source", [None, 1])
@pytest.mark.parametrize(
    "label", ["  CAMPUS   MÉDECINE ", "campus\tMédecine", "Campus\u00a0médecine"]
)
def test_profile_names_are_unique_including_inactive_profiles(config_db, source, label):
    original = store.create_profile("Campus médecine")
    before = store.list_profiles()
    with pytest.raises(store.ProfileNameConflictError):
        store.create_profile(label, source_profile_id=source)
    with pytest.raises(store.ProfileNameConflictError):
        store.update_profile(2, {"model": "must-roll-back", "label": label})
    store.initialize_database()
    assert store.list_profiles() == before
    assert not store.get_profile(original.id).is_active


def test_profile_can_keep_its_own_normalized_name(config_db):
    store.update_profile(1, {"label": "  Campus  Strasbourg "})
    updated = store.update_profile(1, {"label": "campus\tstrasbourg"})
    assert updated.label == "campus\tstrasbourg"
    assert store.get_profile(1).label == updated.label


def test_legacy_duplicate_names_are_preserved_and_can_be_resolved(config_db):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("UPDATE profiles SET label = ?", ("Ancien nom",))
    before = store.list_profiles()
    store.initialize_database()
    assert store.list_profiles() == before
    store.update_profile(1, {"model": "still-editable"})
    with pytest.raises(store.ProfileNameConflictError):
        store.update_profile(2, {"label": " ANCIEN  NOM "})
    store.update_profile(2, {"label": "Nouveau nom"})
    assert store.get_profile(1).label == "Ancien nom"
    assert store.get_profile(2).label == "Nouveau nom"


def test_concurrent_creation_cannot_store_equivalent_names(config_db):
    barrier = threading.Barrier(2)

    def create(label):
        barrier.wait(timeout=5)
        try:
            store.create_profile(label)
        except store.ProfileNameConflictError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(create, ["Campus  Été", " campus été "])) == [
            False,
            True,
        ]
    assert len(store.list_profiles()) == 3


def test_recovered_historical_profile_does_not_duplicate_an_existing_name(
    config_db, monkeypatch
):
    store.update_profile(2, {"label": "Saved secondary"})
    store.update_profile(1, {"label": "Profil 2"})
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DELETE FROM profile_slots WHERE profile_id = 2")
        connection.execute("DELETE FROM rag_corpora WHERE owner_profile_id = 2")
        connection.execute("DELETE FROM profiles WHERE id = 2")
    store.initialize_database()
    assert store.get_profile(1).label == "Profil 2"
    assert store.get_profile(2).label == "Profil 2 (2)"


def test_reranker_migration_copies_defaults_and_preserves_independent_profiles(
    monkeypatch,
):
    import sqlite3
    from contextlib import closing

    path = database_path(None)
    inactive = store.create_profile("Profil archivé")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER initialize_profile_reranking")
        connection.execute("DROP TABLE profile_reranking")
        connection.execute(
            "UPDATE rag_search_settings SET reranker_enabled = 0, reranker_model = 'migrated', reranker_top_n = 4"
        )

    store.initialize_database()
    migrated = store.RerankerSettings(False, "migrated", 4, 10)
    assert all(profile.reranker == migrated for profile in store.list_profiles())
    assert not store.get_profile(inactive.id).is_active

    changed = store.RerankerSettings(True, "profile-only", 9, 10)
    store.save_profile_reranker(inactive.id, changed)
    copied = store.create_profile("Profil copié", source_profile_id=inactive.id)
    blank = store.create_profile("Profil neuf")
    monkeypatch.setenv("RAG_RERANKER_MODEL", "ignored")
    store.initialize_database()

    assert store.get_profile(inactive.id).reranker == changed
    assert store.get_profile(copied.id).reranker == changed
    assert store.get_profile(blank.id).reranker == migrated
    assert store.get_profile(1).reranker == migrated


def test_retrieval_k_migration_uses_max_of_10_and_top_n(monkeypatch):
    """Existing profiles get retrieval_k = max(10, top_n) on migration."""
    path = database_path(None)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER IF EXISTS initialize_profile_reranking")
        connection.execute("ALTER TABLE rag_search_settings DROP COLUMN retrieval_k")
        connection.execute("ALTER TABLE profile_reranking DROP COLUMN retrieval_k")
        connection.execute(
            "UPDATE rag_search_settings SET reranker_top_n = 20 WHERE id = 1"
        )
        connection.execute(
            "UPDATE profile_reranking SET top_n = 20 WHERE profile_id = 1"
        )

    store.initialize_database()
    assert store.get_reranker_settings().retrieval_k == 20
    assert store.get_profile(1).reranker.retrieval_k == 20


class _BarrierConnection(sqlite3.Connection):
    """Synchronize concurrent connections at the first BEGIN IMMEDIATE."""

    barrier: threading.Barrier | None = None

    def execute(self, sql, *args, **kwargs):
        if sql.strip() == "BEGIN IMMEDIATE" and self.barrier is not None:
            self.barrier.wait(timeout=10)
        return super().execute(sql, *args, **kwargs)


def test_concurrent_retrieval_k_migration(config_db, monkeypatch):
    """Two connections racing on a missing retrieval_k column both succeed."""
    path = database_path(None)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER IF EXISTS initialize_profile_reranking")
        connection.execute("ALTER TABLE rag_search_settings DROP COLUMN retrieval_k")
        connection.execute("ALTER TABLE profile_reranking DROP COLUMN retrieval_k")
        connection.execute(
            "UPDATE rag_search_settings SET reranker_top_n = 20 WHERE id = 1"
        )
        connection.execute(
            "UPDATE profile_reranking SET top_n = 20 WHERE profile_id = 1"
        )

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def migrate():
        conn = _BarrierConnection(str(path))
        conn.barrier = barrier
        try:
            with closing(conn) as c, c:
                store._initialize_schema(c)
                store._ensure_required_profiles(c)
                store._sync_slots(c)
                store._ensure_corpora(c)
        except Exception as e:
            errors.append(e)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: migrate(), range(2)))

    assert not errors
    assert store.get_reranker_settings().retrieval_k == 20
    assert store.get_profile(1).reranker.retrieval_k == 20
    new_profile = store.create_profile("Profil test")
    assert store.get_profile(new_profile.id).reranker.retrieval_k == 20
