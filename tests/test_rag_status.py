import json
from unittest.mock import Mock

import pytest

from core.rag import admin as rag_admin
from core.rag import index as rag_index


@pytest.mark.parametrize(
    "raw",
    [
        "[",
        "[]",
        "null",
        "{}",
        '{"status": []}',
        '{"status": "UNKNOWN"}',
        '{"status": "RUNNING"}',
        '{"status": "RUNNING", "new_table": []}',
        '{"status": "RUNNING", "new_table": "temporary", "operation": "unknown"}',
        '{"status": "SUCCESS", "last_success_at": 42}',
        '{"status": "FAILED", "error": {}}',
        '{"status": "RUNNING", "operation": "copy", "copy_token": "../other"}',
    ],
)
def test_corrupt_status_blocks_cleanup_without_changing_files(
    tmp_path, monkeypatch, raw
):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path))
    path = tmp_path / "reindex_status_1.json"
    path.write_text(raw)
    pending = {"rag_profile_1_reindex_old": 0}
    rag_index._write_pending_deletes_atomic(pending)
    connect = Mock(
        side_effect=AssertionError("No table may be deleted under uncertainty")
    )
    monkeypatch.setattr(rag_index.lancedb, "connect", connect)
    status = rag_admin._read_status("1")
    assert status["status"] == "FAILED"
    assert status["error_code"] == "corrupt_status"
    assert not status.get("last_success_at")
    with pytest.raises(rag_index.CorruptReindexStatusError):
        rag_admin.recover_orphaned_status("1")
    rag_index.process_pending_deletions()
    assert path.read_text() == raw
    assert json.loads((tmp_path / "pending_deletes.json").read_text()) == pending
    connect.assert_not_called()


@pytest.mark.parametrize(
    "raw", ["[]", "null", '{"table": "yesterday"}', '{"table": true}', '{"table": NaN}']
)
def test_corrupt_pending_deletes_are_retained(tmp_path, monkeypatch, raw):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path))
    path = tmp_path / "pending_deletes.json"
    path.write_text(raw)
    rag_index.process_pending_deletions()
    assert path.read_text() == raw


def test_missing_status_is_idle(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path))
    assert rag_admin._read_status("1")["status"] == "IDLE"
    assert not (tmp_path / "reindex_status_1.json").exists()


@pytest.mark.parametrize(
    "table", ["rag_profile_2_reindex_other", "rag_profile_1_reindex_active"]
)
def test_recovery_does_not_drop_another_published_table(tmp_path, monkeypatch, table):
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path))
    monkeypatch.setattr(rag_index, "get_active_table", lambda _: "current")
    monkeypatch.setattr(rag_index, "_active_tables", lambda: {"current", table})
    drop = Mock()
    monkeypatch.setattr(rag_index, "drop_table", drop)
    rag_admin._write_status("1", {"status": "RUNNING", "new_table": table})
    rag_admin.recover_orphaned_status("1")
    assert rag_admin._read_status("1")["status"] == "FAILED"
    drop.assert_not_called()
