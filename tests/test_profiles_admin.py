import sqlite3
from contextlib import closing
from dataclasses import asdict
from functools import partial

import pytest
from fastapi.testclient import TestClient

from db import config_store as store
from main import app

client = TestClient(app)
BASE = "/api/admin/profiles"


@pytest.fixture
def admin_headers(monkeypatch):
    monkeypatch.setenv("ADMIN_API_TOKEN", "profiles-admin-test-token")
    return {"Authorization": "Bearer profiles-admin-test-token"}


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("GET", BASE, None),
        ("POST", BASE, {"label": "Unauthorized"}),
        ("PATCH", f"{BASE}/1", {"model": "unauthorized"}),
        ("PUT", f"{BASE}/active", {"profile_ids": [1]}),
    ],
)
@pytest.mark.parametrize("token", [None, "wrong-token", "test-access-key"])
def test_profiles_require_admin(admin_headers, method, path, payload, token):
    initial = store.list_profiles()
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}

    response = client.request(method, path, headers=headers, json=payload)

    assert response.status_code == 401
    assert "profiles-admin-test-token" not in response.text
    assert store.list_profiles() == initial


def _public_profile(profile):
    values = asdict(profile)
    del values["reranker"]
    values["retrieval_k"] = profile.retrieval_k
    return values


def test_list_profiles_returns_settings_and_policy_only(admin_headers, monkeypatch):
    monkeypatch.setenv("API_KEY", "private-llm-test-token")
    response = client.get(BASE, headers=admin_headers)

    assert response.status_code == 200
    assert response.json() == {
        "profiles": [_public_profile(profile) for profile in store.list_profiles()],
        "max_profiles": 2,
        "required_profile_ids": [1, 2],
    }
    assert "private-llm-test-token" not in response.text
    assert "profiles-admin-test-token" not in response.text


def test_create_empty_and_copy_profiles_preserve_source(admin_headers, config_db):
    prompt = "  Première ligne\r\n日本語\n  "
    store.update_configs({"MODEL": "source-model", "RAG_SYSTEM_PROMPT": prompt})
    source = store.get_profile(1)

    empty = client.post(BASE, headers=admin_headers, json={"label": "Vide"})
    copied = client.post(
        BASE,
        headers=admin_headers,
        json={"label": "Copie", "source_profile_id": 1},
    )

    assert empty.status_code == copied.status_code == 201
    assert empty.json() == {
        "id": 3,
        "label": "Vide",
        "retrieval_k": store.get_profile(3).retrieval_k,
        "model": "",
        "system_prompt": "",
        "rag_context_profile_id": None,
        "is_active": False,
    }
    assert copied.json() == {
        **_public_profile(source),
        "id": 4,
        "label": "Copie",
        "is_active": False,
    }
    assert store.get_profile(1) == source
    store.initialize_database(config_db)
    assert _public_profile(store.get_profile(4, config_db)) == copied.json()


def test_explicit_activation_replaces_optional_profile_only(admin_headers, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    original = store.create_profile("Optional", source_profile_id=2)
    store.set_profile_active(original.id, True)
    profile = store.create_profile("Replacement", source_profile_id=original.id)

    response = client.put(
        f"{BASE}/active",
        headers=admin_headers,
        json={"profile_ids": [1, 2, profile.id]},
    )

    assert response.status_code == 200
    assert response.json()["required_profile_ids"] == [1, 2]
    assert {p["id"] for p in response.json()["profiles"] if p["is_active"]} == {
        1,
        2,
        profile.id,
    }
    assert store.get_profile(original.id).is_active is False
    assert store.get_profile(original.id).model == profile.model
    assert (
        store.get_profile(original.id).rag_context_profile_id
        == profile.rag_context_profile_id
    )


@pytest.mark.parametrize("active", [[1], [1, 2, 3], [1, 2, 999]])
def test_activation_policy_conflicts_leave_all_profiles_unchanged(
    admin_headers, active
):
    store.create_profile("Inactive")
    initial = store.list_profiles()

    response = client.put(
        f"{BASE}/active", headers=admin_headers, json={"profile_ids": active}
    )

    assert response.status_code == 409
    assert store.list_profiles() == initial


def test_unknown_activation_is_404_without_partial_changes(admin_headers, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    initial = store.list_profiles()
    response = client.put(
        f"{BASE}/active", headers=admin_headers, json={"profile_ids": [1, 2, 999]}
    )
    assert response.status_code == 404
    assert store.list_profiles() == initial


def test_profiles_and_legacy_configuration_are_one_storage(admin_headers, config_db):
    original = store.get_config()
    prompt = "  Été\r\n日本語\n  "
    response = client.patch(
        f"{BASE}/2",
        headers=admin_headers,
        json={"label": "Secondaire", "model": "", "system_prompt": prompt},
    )
    assert response.status_code == 200
    expected = {**original, "MODEL_2": "", "RAG_SYSTEM_PROMPT_2": prompt}
    assert client.get("/api/admin/config", headers=admin_headers).json() == expected

    response = client.patch(
        "/api/admin/config",
        headers=admin_headers,
        json={"MODEL_2": "legacy-model-v2", "RAG_SYSTEM_PROMPT_2": ""},
    )
    assert response.status_code == 200
    profiles = client.get(BASE, headers=admin_headers).json()["profiles"]
    assert profiles[1] == {
        **_public_profile(store.get_profile(2)),
        "label": "Secondaire",
        "model": "legacy-model-v2",
        "system_prompt": "",
    }
    store.initialize_database(config_db)
    assert store.get_profile(2).model == "legacy-model-v2"
    assert store.get_profile(1).model == original["MODEL"]


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/1", {}),
        ("/1", {"model": ""}),
        ("/1", {"model": " \t"}),
        ("/2", {"model": " \t"}),
        ("/2", {"label": " \n"}),
        ("/2", {"system_prompt": None}),
        ("/2", {"model": 42}),
        ("/2", {"is_active": True}),
        ("/0", {"model": "valid"}),
        (f"/{2**63}", {"model": "valid"}),
    ],
)
def test_invalid_profile_changes_do_not_write(admin_headers, path, payload):
    original = store.list_profiles()
    response = client.patch(BASE + path, headers=admin_headers, json=payload)
    assert response.status_code == 422
    assert store.list_profiles() == original


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("POST", "", {"label": ""}),
        ("POST", "", {"label": 123}),
        ("POST", "", {"label": "Valid", "source_profile_id": True}),
        ("POST", "", {"label": "Valid", "source_profile_id": "1"}),
        ("POST", "", {"label": "Valid", "source_profile_id": 0}),
        ("POST", "", {"label": "Valid", "source_profile_id": 2**63}),
        ("PUT", "/active", {"profile_ids": [1, True]}),
        ("PUT", "/active", {"profile_ids": [1, "2"]}),
        ("PUT", "/active", {"profile_ids": [1, 1]}),
        ("PUT", "/active", {"profile_ids": [0]}),
        ("PUT", "/active", {"profile_ids": [2**63]}),
        ("PUT", "/active", {"profile_ids": [1, 2], "extra": True}),
    ],
)
def test_invalid_creation_and_activation(admin_headers, method, path, payload):
    initial = store.list_profiles()
    response = client.request(method, BASE + path, headers=admin_headers, json=payload)
    assert response.status_code == 422
    assert store.list_profiles() == initial


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("PATCH", "/2", {"model": {"token": "sensitive-submitted-value"}}),
        ("POST", "", {"label": ["sensitive-submitted-value"]}),
        ("POST", "", {"label": "Valid", "API_KEY": "sensitive-submitted-value"}),
        ("PUT", "/active", {"profile_ids": [{"key": "sensitive-submitted-value"}]}),
    ],
)
def test_validation_never_echoes_submitted_values(admin_headers, method, path, payload):
    response = client.request(method, BASE + path, headers=admin_headers, json=payload)
    assert response.status_code == 422
    assert "sensitive-submitted-value" not in response.text
    for error in response.json()["detail"]:
        assert set(error) == {"loc", "type", "msg"}


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("PATCH", "/999", {"model": "Valid"}),
        ("POST", "", {"label": "Copy", "source_profile_id": 999}),
    ],
)
def test_unknown_profiles_are_not_created_implicitly(
    admin_headers, method, path, payload
):
    initial = store.list_profiles()
    response = client.request(method, BASE + path, headers=admin_headers, json=payload)
    assert response.status_code == 404
    assert store.list_profiles() == initial


@pytest.mark.parametrize("operation", ["settings", "activation"])
def test_profile_api_rolls_back_real_sqlite_failure(
    admin_headers, config_db, monkeypatch, operation
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    profile = store.create_profile("Optional")
    initial = store.list_profiles()
    with closing(sqlite3.connect(config_db)) as connection, connection:
        condition = (
            f"NEW.id = {profile.id}"
            if operation == "activation"
            else "NEW.system_prompt = 'New'"
        )
        connection.execute(
            "CREATE TRIGGER fail_profile_update BEFORE UPDATE ON profiles "
            f"WHEN {condition} BEGIN SELECT RAISE(ABORT, 'private-sqlite-diagnostic'); END"
        )
    if operation == "activation":
        response = client.put(
            f"{BASE}/active",
            headers=admin_headers,
            json={"profile_ids": [1, 2, profile.id]},
        )
    else:
        response = client.patch(
            f"{BASE}/2",
            headers=admin_headers,
            json={"model": "Changed", "system_prompt": "New"},
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "private-sqlite-diagnostic" not in response.text
    assert store.list_profiles() == initial


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("GET", "", None),
        ("POST", "", {"label": "New"}),
        ("PATCH", "/1", {"model": "Updated"}),
        ("PUT", "/active", {"profile_ids": [1, 2]}),
    ],
)
def test_locked_profile_storage_returns_503(
    admin_headers, config_db, monkeypatch, method, path, payload
):
    initial = store.list_profiles()
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0.01))
    with closing(sqlite3.connect(config_db)) as locked:
        locked.execute("BEGIN EXCLUSIVE")
        try:
            response = client.request(
                method, BASE + path, headers=admin_headers, json=payload
            )
        finally:
            locked.rollback()
    assert response.status_code == 503
    assert response.json() == {
        "detail": "Configuration storage temporarily unavailable."
    }
    assert store.list_profiles() == initial


@pytest.mark.parametrize(
    "operation", ["create", "copy", "rename", "slot", "slot-rename"]
)
def test_duplicate_name_returns_explicit_conflict_and_rolls_back(
    admin_headers, config_db, monkeypatch, operation
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    store.create_profile("Campus médecine")
    before = store.list_profiles()
    before_slots = store.get_profile_slots()[1]
    label = "  CAMPUS   MÉDECINE "
    if operation in ("create", "copy"):
        body = {"label": label}
        if operation == "copy":
            body["source_profile_id"] = 1
        response = client.post(BASE, headers=admin_headers, json=body)
    elif operation == "rename":
        response = client.patch(
            BASE + "/1",
            headers=admin_headers,
            json={"model": "rollback", "label": label},
        )
    else:
        response = client.put(
            BASE + "/slots/3",
            headers=admin_headers,
            json={
                "expected_profile_id": None,
                "create": {"label": label if operation == "slot" else "Temporary"},
                "changes": {"label": label},
            },
        )
    assert response.status_code == 409
    assert response.json() == {"detail": "Profile name already in use."}
    assert label not in response.text
    store.initialize_database(config_db)
    assert store.list_profiles() == before
    assert store.get_profile_slots()[1] == before_slots


def test_profile_search_limit_is_saved_atomically_and_preserved_by_reranker(
    admin_headers,
):
    store.save_profile_reranker(1, store.RerankerSettings(True, "ranker", 4, 10))
    invalid = client.patch(
        BASE + "/1", headers=admin_headers, json={"retrieval_k": 3, "label": "Invalid"}
    )
    assert invalid.status_code == 422
    assert store.get_profile(1).label != "Invalid"

    updated = client.patch(
        BASE + "/1", headers=admin_headers, json={"retrieval_k": 6, "label": "Updated"}
    )
    assert updated.status_code == 200
    assert updated.json()["retrieval_k"] == 6
    assert updated.json()["label"] == "Updated"

    reranker = client.put(
        BASE + "/1/reranker",
        headers=admin_headers,
        json={"enabled": True, "model": "ranker", "top_n": 5},
    )
    assert reranker.status_code == 200
    assert reranker.json()["retrieval_k"] == 6

    for enabled in (False, True):
        patched = client.patch(
            BASE + "/1/reranker", headers=admin_headers, json={"enabled": enabled}
        )
        assert patched.status_code == 200
        assert patched.json() == {
            "enabled": enabled,
            "model": "ranker",
            "top_n": 5,
            "retrieval_k": 6,
        }
    invalid = client.patch(
        BASE + "/1/reranker", headers=admin_headers, json={"top_n": 7}
    )
    assert invalid.status_code == 422
    assert store.get_profile(1).reranker.top_n == 5
