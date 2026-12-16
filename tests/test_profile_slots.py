"""Exercise persistent positions and atomic slot operations with real SQLite."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from db import config_store as store
import main


def positions(path=None):
    """Return the persisted display order, including genuinely empty positions."""
    return [slot.profile_id for slot in store.get_profile_slots(path)[1]]


def test_default_policy_is_loaded_from_environment(monkeypatch):
    monkeypatch.delenv("MAX_PROFILES", raising=False)
    assert store.get_activation_policy() == (2, {1, 2})
    monkeypatch.setenv("MAX_PROFILES", "3")
    assert store.get_activation_policy() == (3, {1, 2})
    monkeypatch.setenv("MAX_PROFILES", "1")
    assert store.get_activation_policy() == (1, {1})


@pytest.mark.parametrize("maximum", [None, 1, 2, 5])
def test_fresh_installation_only_activates_historical_profiles(
    tmp_path, monkeypatch, maximum
):
    if maximum is None:
        monkeypatch.delenv("MAX_PROFILES", raising=False)
    else:
        monkeypatch.setenv("MAX_PROFILES", str(maximum))
    capacity = 2 if maximum is None else maximum
    active = [1] if capacity == 1 else [1, 2]
    expected = active + [None] * (capacity - len(active))
    path = tmp_path / "fresh.sqlite3"
    store.initialize_database(path)
    assert positions(path) == expected
    assert [p.id for p in store.list_profiles(path)] == [1, 2]
    assert [p.id for p in store.list_profiles(path, active_only=True)] == active
    store.update_profile(
        1,
        {
            "label": "Université",
            "model": "campus",
            "system_prompt": "  Été\r\n日本語  ",
        },
        path,
    )
    for _ in range(2):
        store.initialize_database(path)
    assert positions(path) == expected
    assert store.get_profile(1, path).system_prompt == "  Été\r\n日本語  "


def test_version_one_migration_preserves_profiles_and_archive(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    store.update_configs({"MODEL_2": "", "RAG_SYSTEM_PROMPT": "  A\r\n日本語 "})
    saved = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        archive = connection.execute("SELECT * FROM configuration").fetchall()
        connection.execute("DROP TABLE profile_slots")
        connection.execute("PRAGMA user_version = 1")
    store.initialize_database()
    assert positions() == [1, 2, None]
    assert store.list_profiles() == saved
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute("SELECT * FROM configuration").fetchall() == archive
        assert connection.execute("PRAGMA user_version").fetchone() == (3,)


def test_slots_remain_stable_across_replacement_and_legacy_activation(
    config_db, monkeypatch
):
    monkeypatch.setenv("MAX_PROFILES", "4")
    _, slots = store.assign_profile_slot(4, None, label="Distant")
    distant = slots[3].profile_id
    assert positions() == [1, 2, None, distant]
    store.assign_profile_slot(3, None, label="Remplacement", source_profile_id=2)
    replacement = positions()[2]
    store.set_active_profiles([1, 2, distant, replacement])
    store.initialize_database()
    assert positions() == [1, 2, replacement, distant]
    store.assign_profile_slot(3, replacement, profile_id=None)
    assert positions() == [1, 2, None, distant]
    assert not store.get_profile(replacement).is_active


def test_capacity_reduction_retains_optional_profiles_in_slot_order(
    config_db, monkeypatch
):
    monkeypatch.setenv("MAX_PROFILES", "5")
    _, slots = store.assign_profile_slot(5, None, label="Created first")
    last = slots[4].profile_id
    assert last is not None
    _, slots = store.assign_profile_slot(3, None, label="Created second")
    first = slots[2].profile_id
    assert first is not None
    assert positions() == [1, 2, first, None, last]
    monkeypatch.setenv("MAX_PROFILES", "3")
    for _ in range(2):
        store.initialize_database()
        assert positions() == [1, 2, first]
        assert store.get_profile(first).is_active
        assert not store.get_profile(last).is_active
    monkeypatch.setenv("MAX_PROFILES", "5")
    store.initialize_database()
    assert positions() == [1, 2, first, None, None]
    store.assign_profile_slot(5, None, profile_id=last)
    assert positions() == [1, 2, first, None, last]


def test_slot_migration_rolls_back_on_failure(config_db, monkeypatch):
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DROP TABLE profile_slots")
        connection.execute("PRAGMA user_version = 1")
        before = connection.execute("SELECT * FROM profiles ORDER BY id").fetchall()
    connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_authorizer(
            lambda action, name, value, *rest: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_PRAGMA
            and name == "user_version"
            and value == "2"
            else sqlite3.SQLITE_OK
        )
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.DatabaseError):
            store.initialize_database()
    with closing(connect(config_db)) as connection:
        assert (
            connection.execute("SELECT * FROM profiles ORDER BY id").fetchall()
            == before
        )
        assert connection.execute("PRAGMA user_version").fetchone() == (1,)
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name = 'profile_slots'"
            ).fetchone()
            is None
        )


def test_migration_places_historical_profiles_before_optional_profiles(
    config_db, monkeypatch
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    optional = store.create_profile("Optional")
    store.set_profile_active(optional.id, True)
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DROP TABLE profile_slots")
        connection.execute("PRAGMA user_version = 1")
    store.initialize_database()
    assert positions() == [1, 2, optional.id]


@pytest.mark.parametrize("copy", [False, True])
def test_atomic_creation_and_copy_preserve_context_and_prompts(
    config_db, monkeypatch, copy
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    store.update_profile(1, {"system_prompt": "  Preserved\r\n日本語 "})
    profiles, slots = store.assign_profile_slot(
        3,
        None,
        label="Nouveau",
        source_profile_id=1 if copy else None,
        changes={"model": "new-model"},
    )
    created = next(p for p in profiles if p.id == slots[2].profile_id)
    assert created.is_active and created.label == "Nouveau"
    assert created.system_prompt == ("  Preserved\r\n日本語 " if copy else "")
    assert created.rag_context_profile_id == (1 if copy else None)
    store.initialize_database()
    assert store.get_profile(created.id) == created


def test_creation_and_slot_write_roll_back_together(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    before = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute(
            "CREATE TRIGGER fail_slot BEFORE INSERT ON profile_slots WHEN NEW.position = 3 BEGIN SELECT RAISE(ABORT, 'private diagnostic'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        store.assign_profile_slot(3, None, label="Must roll back", own_rag_context=True)
    assert store.list_profiles() == before
    assert positions() == [1, 2, None]


@pytest.mark.parametrize("position,expected", [(1, 1), (3, None), (2, None)])
def test_unavailable_or_stale_slots_do_not_create_profiles(
    config_db, position, expected
):
    before = store.list_profiles()
    with pytest.raises(ValueError):
        store.assign_profile_slot(position, expected, label="Forbidden")
    assert store.list_profiles() == before
    assert positions() == [1, 2]


def test_concurrent_creation_only_fills_a_free_slot_once(config_db, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    barrier = Barrier(2)

    def create(label):
        barrier.wait(timeout=5)
        try:
            store.assign_profile_slot(3, None, config_db, label=label)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(create, ["A", "B"])) == [False, True]
    assert len(store.list_profiles()) == 3
    assert len(store.list_profiles(active_only=True)) == 3


@pytest.mark.parametrize("token", [None, "wrong", "test-access-key"])
@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_slot_routes_require_admin(token, method):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with TestClient(main.app) as client:
        response = client.request(
            method,
            "/api/admin/profiles/slots" + ("/1" if method == "PUT" else ""),
            headers=headers,
            json={"expected_profile_id": 1, "profile_id": None}
            if method == "PUT"
            else None,
        )
    assert response.status_code == 401


def test_slot_api_preserves_existing_contracts_and_internal_chat_ids(
    config_db, monkeypatch
):
    monkeypatch.setenv("ADMIN_API_TOKEN", "slots-admin-token")
    monkeypatch.setenv("MAX_PROFILES", "3")
    headers = {"Authorization": "Bearer slots-admin-token"}
    with TestClient(main.app) as client:
        listing = client.get("/api/admin/profiles", headers=headers).json()
        assert set(listing) == {"profiles", "max_profiles", "required_profile_ids"}
        response = client.put(
            "/api/admin/profiles/slots/3",
            headers=headers,
            json={
                "expected_profile_id": None,
                "create": {"label": "Copie", "source_profile_id": 2},
                "changes": {
                    "model": "campus-model",
                    "retrieval_k": 16,
                    "system_prompt": "  Été\r\n日本語 ",
                },
                "own_rag_context": True,
            },
        )
        assert response.status_code == 200
        state = response.json()
        identity = state["slots"][2]["profile_id"]
        created = next(p for p in state["profiles"] if p["id"] == identity)
        expected = asdict(store.get_profile(identity))
        del expected["reranker"]
        expected["retrieval_k"] = 16
        assert created == expected
        assert created["rag_context_profile_id"] == identity
        assert created["system_prompt"] == "  Été\r\n日本語 "
        assert client.get("/api/admin/profiles/slots", headers=headers).json() == state
        assert (
            client.get("/api/admin/config", headers=headers).json()
            == store.get_config()
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"expected_profile_id": None, "create": {"label": "valid"}, "profile_id": 2},
        {
            "expected_profile_id": None,
            "create": {"label": "valid"},
            "changes": {"model": {"secret": "sensitive-test-value"}},
        },
        {"expected_profile_id": False, "profile_id": 2},
        {"profile_id": 2},
    ],
)
def test_slot_validation_does_not_echo_values_or_write(config_db, monkeypatch, payload):
    monkeypatch.setenv("ADMIN_API_TOKEN", "slots-admin-token")
    before = store.list_profiles()
    with TestClient(main.app) as client:
        response = client.put(
            "/api/admin/profiles/slots/1",
            headers={"Authorization": "Bearer slots-admin-token"},
            json=payload,
        )
    assert response.status_code == 422
    assert "sensitive-test-value" not in response.text
    assert store.list_profiles() == before


def test_slot_api_failure_is_generic_and_leaves_no_orphan(config_db, monkeypatch):
    monkeypatch.setenv("ADMIN_API_TOKEN", "slots-admin-token")
    monkeypatch.setenv("MAX_PROFILES", "3")
    before = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute(
            "CREATE TRIGGER fail_slot BEFORE INSERT ON profile_slots WHEN NEW.position = 3 BEGIN SELECT RAISE(ABORT, 'private diagnostic'); END"
        )
    with TestClient(main.app) as client:
        response = client.put(
            "/api/admin/profiles/slots/3",
            headers={"Authorization": "Bearer slots-admin-token"},
            json={"expected_profile_id": None, "create": {"label": "Must roll back"}},
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert store.list_profiles() == before


def test_locked_slot_storage_returns_503_without_writes(config_db, monkeypatch):
    monkeypatch.setenv("ADMIN_API_TOKEN", "slots-admin-token")
    monkeypatch.setenv("MAX_PROFILES", "3")
    before = store.list_profiles()
    connect = sqlite3.connect

    def fast_connect(*args, **kwargs):
        kwargs["timeout"] = 0.01
        return connect(*args, **kwargs)

    with closing(connect(config_db)) as locked:
        locked.execute("BEGIN EXCLUSIVE")
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", fast_connect)
            with TestClient(main.app) as client:
                response = client.put(
                    "/api/admin/profiles/slots/3",
                    headers={"Authorization": "Bearer slots-admin-token"},
                    json={"expected_profile_id": None, "create": {"label": "Blocked"}},
                )
        locked.rollback()
    assert response.status_code == 503
    assert store.list_profiles() == before


def test_incompatible_slot_schema_is_not_replaced(config_db):
    before = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        connection.execute("DROP TABLE profile_slots")
        connection.execute("CREATE TABLE profile_slots (unexpected TEXT)")
        connection.execute("INSERT INTO profile_slots VALUES ('preserve')")
    with pytest.raises(RuntimeError, match="schema"):
        store.get_profile_slots()
    with closing(sqlite3.connect(config_db)) as connection:
        assert connection.execute("SELECT * FROM profile_slots").fetchall() == [
            ("preserve",)
        ]
        assert connection.execute("SELECT id FROM profiles ORDER BY id").fetchall() == [
            (p.id,) for p in before
        ]
