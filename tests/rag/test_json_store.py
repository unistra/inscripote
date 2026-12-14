"""Tests for the shared atomic JSON writer used by the RAG state files."""

import json
from pathlib import Path

import pytest

from core.rag import json_store


@pytest.fixture
def store_dir(tmp_path):
    # Dedicated subdirectory: the test environment isolates CONFIG_DB_PATH
    # inside tmp_path, which would pollute directory-content assertions.
    directory = tmp_path / "store"
    directory.mkdir()
    return directory


def test_write_creates_parent_directory_and_content(store_dir):
    target = store_dir / "nested" / "state.json"
    json_store.write_json_atomic(target, {"table": "rag_profile_1", "count": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "table": "rag_profile_1",
        "count": 2,
    }


def test_write_replaces_existing_content_without_leftovers(store_dir):
    target = store_dir / "state.json"
    json_store.write_json_atomic(target, {"version": 1})
    json_store.write_json_atomic(target, {"version": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 2}
    assert [path.name for path in store_dir.iterdir()] == ["state.json"]


def test_failed_write_keeps_previous_content_and_removes_tmp(store_dir):
    target = store_dir / "state.json"
    json_store.write_json_atomic(target, {"version": 1})
    with pytest.raises(TypeError):
        json_store.write_json_atomic(target, object())
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert [path.name for path in store_dir.iterdir()] == ["state.json"]


def test_cleanup_failure_does_not_mask_the_original_error(store_dir, monkeypatch):
    target = store_dir / "state.json"

    def failing_unlink(self, missing_ok=False):
        raise OSError("cleanup failed")

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    with pytest.raises(TypeError):
        json_store.write_json_atomic(target, object())
