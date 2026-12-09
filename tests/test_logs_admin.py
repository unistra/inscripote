import csv
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import StringIO
from pathlib import Path
from threading import Event

import pytest

from fastapi.testclient import TestClient

from main import app
from core import chat_logs
from api.routes import logs_admin

client = TestClient(app)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _setup_logs(tmp_path, monkeypatch, files: list[str]):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    for filename in files:
        (log_dir / filename).write_text(
            "request_id,question_id,question,answer,retrieved_contexts,retrieved_sources,retrieval_k,profile_id,rag_mode,model,timestamp,latency_ms,task_error\n",
            encoding="utf-8",
        )
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    return log_dir


# --- Liste des logs ---


def test_list_logs_empty(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data == {"logs": [], "total_files": 0}


def test_list_logs_single_file(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 1
    assert data["logs"] == [{"date": "2026-10-27"}]


def test_list_logs_multiple_files(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-23.csv", "logs_2026-10-27.csv"])
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 2
    dates = [log["date"] for log in data["logs"]]
    assert dates == ["2026-10-23", "2026-10-27"]


def test_list_logs_ignores_non_log_files(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv", "other.txt"])
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 1
    assert data["logs"][0]["date"] == "2026-10-27"


def test_list_logs_ignores_subdirectories(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "logs_2026-10-27.csv").write_text(
        ",".join(chat_logs.RICH_LOG_COLUMNS) + "\n", encoding="utf-8"
    )
    (log_dir / "subdir").mkdir()
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 1


# --- Téléchargement ---


def test_download_log_valid(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.get("/api/admin/logs/2026-10-27/download", headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert 'filename="logs_2026-10-27.csv"' in response.headers["content-disposition"]
    assert "Timestamp,User,Assistant" in response.text


def test_download_log_rich_format(tmp_path, monkeypatch):
    log_dir = _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    csv_file = log_dir / "logs_2026-10-27.csv"
    csv_file.write_text(
        "request_id,question_id,question,answer,retrieved_contexts,retrieved_sources,retrieval_k,profile_id,rag_mode,model,timestamp,latency_ms,task_error\n"
        "req-1,,Question,Answer,[],[],0,1,false,model,2026-10-27T12:00:00+01:00,100,\n",
        encoding="utf-8",
    )
    response = client.get(
        "/api/admin/logs/2026-10-27/download?format=rich", headers=AUTH
    )
    assert response.status_code == 200
    assert "request_id,question_id,question,answer" in response.text
    rows = list(csv.DictReader(StringIO(response.text)))
    assert rows[0]["request_id"] == "req-1"
    assert rows[0]["retrieval_k"] == ""
    assert rows[0]["retrieved_count"] == "0"
    assert rows[0]["timestamp"] == "2026-10-27 12:00:00"
    assert "2026-10-27T12:00:00+01:00" in csv_file.read_text(encoding="utf-8")


def test_download_log_rich_projects_legacy_rows(tmp_path, monkeypatch):
    log_dir = _setup_logs(tmp_path, monkeypatch, [])
    path = log_dir / "logs_2026-10-27.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(
            [
                chat_logs.HISTORICAL_LOG_COLUMNS,
                ["2026-10-27 12:00:00", "Première ligne\nDeuxième", "Réponse"],
                [],
                ["#STATS", "Nombre requêtes utilisateur", 1],
            ]
        )

    rich = logs_admin.download_log("2026-10-27", "rich")
    rows = list(csv.reader(StringIO(rich.body.decode())))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert rows[1][2:4] == ["Première ligne\nDeuxième", "Réponse"]
    assert rows[1][10] == "2026-10-27 12:00:00"
    assert len(rows) == 2


def test_download_log_historical_excludes_errors(concurrent_log):
    chat_logs.log_to_csv(
        chat_logs.ChatLog(request_id="failed", question="Q1", task_error="http_503")
    )
    response = logs_admin.download_log("2026-10-27")
    rows = list(csv.reader(StringIO(response.body.decode())))
    assert [row[1:] for row in rows[1:-2]] == [["Q0", "A0"]]
    assert rows[-1] == ["#STATS", "Nombre requêtes utilisateur", "1"]


@pytest.fixture
def concurrent_log(tmp_path, monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 27, 12, tzinfo=tz)

    log_dir = _setup_logs(tmp_path, monkeypatch, [])
    monkeypatch.setattr(chat_logs, "datetime", FixedDateTime)
    chat_logs.log_to_csv(
        chat_logs.ChatLog(
            request_id="req-0",
            question="Q0",
            answer="A0",
            timestamp="2026-10-27T12:00:00+00:00",
        )
    )
    return log_dir / "logs_2026-10-27.csv"


def _pause_before_replace(monkeypatch, csv_file):
    at_replace = Event()
    release = Event()
    replace = os.replace

    def paused_replace(src, dst):
        if dst == csv_file:
            at_replace.set()
            assert release.wait(5), "Timed out waiting to publish the CSV"
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", paused_replace)
    return at_replace, release


def _observe_contended_lock(monkeypatch, mode):
    contended = Event()
    flock = fcntl.flock

    def observed_flock(fd, operation):
        if operation == mode:
            try:
                flock(fd, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                contended.set()
            else:
                return
        flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", observed_flock)
    return contended


def test_download_log_during_write(concurrent_log, monkeypatch):
    at_replace, release = _pause_before_replace(monkeypatch, concurrent_log)

    with ThreadPoolExecutor(max_workers=2) as pool:
        write = pool.submit(
            chat_logs.log_to_csv,
            chat_logs.ChatLog(
                request_id="req-1",
                question="Q1",
                answer="A1",
                timestamp="2026-10-27T12:00:01+00:00",
            ),
        )
        try:
            assert at_replace.wait(5)
            download_attempted = _observe_contended_lock(monkeypatch, fcntl.LOCK_SH)
            download = pool.submit(logs_admin.download_log, "2026-10-27")
            assert download_attempted.wait(5)
        finally:
            release.set()
        write.result(timeout=5)
        response = download.result(timeout=5)

    assert response.status_code == 200
    rows = list(csv.reader(StringIO(response.body.decode())))
    assert rows[0] == ["Timestamp", "User", "Assistant"]
    assert rows[1:3] == [
        ["2026-10-27 12:00:00", "Q0", "A0"],
        ["2026-10-27 12:00:01", "Q1", "A1"],
    ]
    assert rows[-1] == ["#STATS", "Nombre requêtes utilisateur", "2"]


def test_download_log_rich_during_write(concurrent_log, monkeypatch):
    at_replace, release = _pause_before_replace(monkeypatch, concurrent_log)

    with ThreadPoolExecutor(max_workers=2) as pool:
        write = pool.submit(
            chat_logs.log_to_csv,
            chat_logs.ChatLog(
                request_id="req-1",
                question="Q1",
                answer="A1",
                timestamp="2026-10-27T12:00:01+00:00",
            ),
        )
        try:
            assert at_replace.wait(5)
            download_attempted = _observe_contended_lock(monkeypatch, fcntl.LOCK_SH)
            download = pool.submit(logs_admin.download_log, "2026-10-27", "rich")
            assert download_attempted.wait(5)
        finally:
            release.set()
        write.result(timeout=5)
        response = download.result(timeout=5)

    assert response.status_code == 200
    rows = list(csv.reader(StringIO(response.body.decode())))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert len(rows) == 3  # header + 2 data
    assert rows[1][2] == "Q0"
    assert rows[2][2] == "Q1"


def test_delete_during_write_write_first(concurrent_log, monkeypatch):
    at_replace, release = _pause_before_replace(monkeypatch, concurrent_log)
    body = logs_admin.DeleteLogsRequest(dates=["2026-10-27"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        write = pool.submit(
            chat_logs.log_to_csv,
            chat_logs.ChatLog(
                request_id="req-1",
                question="Q1",
                answer="A1",
                timestamp="2026-10-27T12:00:01+00:00",
            ),
        )
        try:
            assert at_replace.wait(5)
            delete_attempted = _observe_contended_lock(monkeypatch, fcntl.LOCK_EX)
            delete = pool.submit(logs_admin.delete_logs, body)
            assert delete_attempted.wait(5)
        finally:
            release.set()
        write.result(timeout=5)
        result = delete.result(timeout=5)

    assert result == {"deleted": ["2026-10-27"], "not_found": []}
    assert not concurrent_log.exists()


def test_download_log_invalid_format(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.get(
        "/api/admin/logs/2026-10-27/download?format=invalid", headers=AUTH
    )
    assert response.status_code == 422


def test_delete_during_write_delete_first(concurrent_log, monkeypatch):
    at_unlink = Event()
    release = Event()
    unlink = Path.unlink

    def paused_unlink(path, *args, **kwargs):
        if path == concurrent_log:
            at_unlink.set()
            assert release.wait(5), "Timed out waiting to finish the deletion"
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", paused_unlink)
    body = logs_admin.DeleteLogsRequest(dates=["2026-10-27"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        delete = pool.submit(logs_admin.delete_logs, body)
        try:
            assert at_unlink.wait(5)
            write_attempted = _observe_contended_lock(monkeypatch, fcntl.LOCK_EX)
            write = pool.submit(
                chat_logs.log_to_csv,
                chat_logs.ChatLog(
                    request_id="req-1",
                    question="Q1",
                    answer="A1",
                    timestamp="2026-10-27T12:00:01+00:00",
                ),
            )
            assert write_attempted.wait(5)
        finally:
            release.set()
        assert delete.result(timeout=5) == {"deleted": ["2026-10-27"], "not_found": []}
        write.result(timeout=5)

    with concurrent_log.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert len(rows) == 4
    assert rows[1][2:4] == ["Q1", "A1"]
    assert rows[-1] == ["#STATS", "Nombre requêtes utilisateur", "1"]


def test_download_log_not_found(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs/2026-10-27/download", headers=AUTH)
    assert response.status_code == 404
    assert response.json()["detail"] == "Log file not found."


# --- Validation des dates ---


def test_download_log_invalid_date_format(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs/20261027/download", headers=AUTH)
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid date format."


def test_download_log_invalid_date(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs/2026-13-45/download", headers=AUTH)
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid date."


def test_download_log_invalid_date_feb30(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs/2026-02-30/download", headers=AUTH)
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid date."


# --- Traversées de chemin ---


def test_download_log_path_traversal(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs/../../etc/passwd/download", headers=AUTH)
    assert response.status_code in (400, 404)


def test_download_log_path_traversal_encoded(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get(
        "/api/admin/logs/%2e%2e%2f%2e%2e%2fetc%2fpasswd/download", headers=AUTH
    )
    assert response.status_code in (400, 404)


# --- Symlinks ---


def test_download_log_symlink_rejected(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    real_file = tmp_path / "real.csv"
    real_file.write_text(chat_logs.RICH_LOG_COLUMNS[0] + "\n", encoding="utf-8")
    link_file = log_dir / "logs_2026-10-27.csv"
    link_file.symlink_to(real_file)
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    response = client.get("/api/admin/logs/2026-10-27/download", headers=AUTH)
    assert response.status_code == 404
    assert response.json()["detail"] == "Log file not found."


def test_list_logs_ignores_symlinks(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    real_file = tmp_path / "real.csv"
    real_file.write_text(chat_logs.RICH_LOG_COLUMNS[0] + "\n", encoding="utf-8")
    link_file = log_dir / "logs_2026-10-27.csv"
    link_file.symlink_to(real_file)
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    response = client.get("/api/admin/logs", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 0


# --- Authentification ---


def test_list_logs_no_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get("/api/admin/logs")
    assert response.status_code == 401


def test_list_logs_invalid_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.get(
        "/api/admin/logs", headers={"Authorization": "Bearer wrong-token"}
    )
    assert response.status_code == 401


def test_download_log_no_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.get("/api/admin/logs/2026-10-27/download")
    assert response.status_code == 401


def test_download_log_invalid_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.get(
        "/api/admin/logs/2026-10-27/download",
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert response.status_code == 401


# --- Suppression batch ---


def test_delete_logs_batch_valid(tmp_path, monkeypatch):
    log_dir = _setup_logs(
        tmp_path, monkeypatch, ["logs_2026-10-27.csv", "logs_2026-10-28.csv"]
    )
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["2026-10-27", "2026-10-28"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["deleted"] == ["2026-10-27", "2026-10-28"]
    assert data["not_found"] == []
    assert not (log_dir / "logs_2026-10-27.csv").exists()
    assert not (log_dir / "logs_2026-10-28.csv").exists()


def test_delete_logs_batch_partial(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["2026-10-27", "2026-10-28"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["deleted"] == ["2026-10-27"]
    assert data["not_found"] == ["2026-10-28"]


def test_delete_logs_batch_none_found(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["2026-10-27"]},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No log files found."


def test_delete_logs_batch_empty_dates(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": []},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "No dates provided."


def test_delete_logs_batch_invalid_date_format(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["20261027"]},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No log files found."


def test_delete_logs_batch_invalid_date_value(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, [])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["2026-13-45"]},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No log files found."


def test_delete_logs_batch_symlink_rejected(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    real_file = tmp_path / "real.csv"
    real_file.write_text(",".join(chat_logs.RICH_LOG_COLUMNS) + "\n", encoding="utf-8")
    link_file = log_dir / "logs_2026-10-27.csv"
    link_file.symlink_to(real_file)
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": ["2026-10-27"]},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No log files found."
    assert real_file.exists()


def test_delete_logs_batch_no_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        json={"dates": ["2026-10-27"]},
    )
    assert response.status_code == 401


def test_delete_logs_batch_invalid_token(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers={"Authorization": "Bearer wrong-token"},
        json={"dates": ["2026-10-27"]},
    )
    assert response.status_code == 401


def test_delete_logs_batch_non_string_dates(tmp_path, monkeypatch):
    _setup_logs(tmp_path, monkeypatch, ["logs_2026-10-27.csv"])
    response = client.request(
        "DELETE",
        "/api/admin/logs",
        headers=AUTH,
        json={"dates": [20261027]},
    )
    assert response.status_code == 422


# --- Vérification du token ---


def test_verify_valid_token():
    response = client.get("/api/admin/verify", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["rag_mode"] is False
    assert isinstance(data["public_page_editable"], bool)
    assert data["rag_mode"] is False


def test_verify_no_token():
    response = client.get("/api/admin/verify")
    assert response.status_code == 401


def test_verify_invalid_token():
    response = client.get(
        "/api/admin/verify", headers={"Authorization": "Bearer wrong-token"}
    )
    assert response.status_code == 401
