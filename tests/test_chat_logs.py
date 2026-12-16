import csv
import json
from datetime import datetime

import pytest

from core import chat_logs


def _today_log_file(base_dir):
    return base_dir / f"logs_{datetime.now().strftime('%Y-%m-%d')}.csv"


def _make_log(question, answer, **kwargs):
    return chat_logs.ChatLog(
        request_id=kwargs.pop("request_id", "req-test"),
        question=question,
        answer=answer,
        timestamp=kwargs.pop("timestamp", "2026-11-23T12:00:00+00:00"),
        **kwargs,
    )


def test_log_to_csv_new_file(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    chat_logs.log_to_csv(_make_log("Question ?", "Réponse."))
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 4
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    data_row = rows[1]
    assert data_row[2] == "Question ?"
    assert data_row[3] == "Réponse."
    assert data_row[10] == "2026-11-23T12:00:00+00:00"
    assert rows[3] == ["#STATS", "Nombre requêtes utilisateur", "1"]


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_log_to_csv_appends_and_updates_stats(tmp_path, monkeypatch, line_ending):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    exchanges = [
        ('Q1, "inscription" ?', 'A1, "première réponse".'),
        (
            f"  Q2{line_ending}日本語  ",
            f"  A2{line_ending}Zoë{line_ending}Ελλάδα  ",
        ),
        ("Question répétée ?", "Même réponse."),
        ("Question répétée ?", "Même réponse."),
    ]
    previous_entries = []
    for count, (question, answer) in enumerate(exchanges, 1):
        chat_logs.log_to_csv(_make_log(question, answer))

        with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == chat_logs.RICH_LOG_COLUMNS
        assert rows[-2:] == [
            [],
            ["#STATS", "Nombre requêtes utilisateur", str(count)],
        ]
        entries = rows[1:-2]
        assert [row[2:4] for row in entries] == [[q, a] for q, a in exchanges[:count]]
        assert entries[:-1] == previous_entries
        previous_entries = entries


def test_log_to_csv_concurrent_writes(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    n_threads = 10
    barrier = threading.Barrier(n_threads)

    def worker(i):
        barrier.wait()
        chat_logs.log_to_csv(_make_log(f"Q{i}", f"A{i}", request_id=f"req-{i}"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert rows[-1] == ["#STATS", "Nombre requêtes utilisateur", str(n_threads)]
    data_rows = rows[1:-2]
    assert len(data_rows) == n_threads
    questions = {r[2] for r in data_rows}
    assert questions == {f"Q{i}" for i in range(n_threads)}


def test_log_to_csv_migrates_legacy_rows(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    today = datetime.now().strftime("%Y-%m-%d")
    csv_file = log_dir / f"logs_{today}.csv"
    csv_file.write_text(
        "Timestamp,User,Assistant\n2026-01-01 10:00:00,Ancienne question,Ancienne réponse.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    chat_logs.log_to_csv(_make_log("Nouvelle question", "Nouvelle réponse."))
    with csv_file.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert len(rows) == 5
    legacy_row = rows[1]
    assert legacy_row[2] == "Ancienne question"
    assert legacy_row[3] == "Ancienne réponse."
    assert legacy_row[10] == "2026-01-01 10:00:00"
    new_row = rows[2]
    assert new_row[2] == "Nouvelle question"
    assert new_row[3] == "Nouvelle réponse."
    assert rows[4] == ["#STATS", "Nombre requêtes utilisateur", "2"]


def test_log_to_csv_rag_fields(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    log = chat_logs.ChatLog(
        request_id="req-123",
        question="Q RAG",
        answer="A RAG",
        question_id="test-001",
        retrieved_contexts=["passage A", "passage B"],
        retrieved_sources=[
            {"source": "doc.pdf", "source_url": None, "page": 3, "chunk": 1},
            {"source": "doc.pdf", "source_url": None, "page": 4, "chunk": 2},
        ],
        retrieval_k=10,
        retrieved_count=4,
        profile_id="1",
        rag_mode=True,
        model="gpt-4",
        timestamp="2026-11-23T12:00:00+00:00",
        latency_ms=1500,
    )
    chat_logs.log_to_csv(log)
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    data_row = rows[1]
    assert data_row[0] == "req-123"
    assert data_row[1] == "test-001"
    assert data_row[2] == "Q RAG"
    assert data_row[3] == "A RAG"
    assert json.loads(data_row[4]) == ["passage A", "passage B"]
    assert json.loads(data_row[5]) == [
        {"source": "doc.pdf", "source_url": None, "page": 3, "chunk": 1},
        {"source": "doc.pdf", "source_url": None, "page": 4, "chunk": 2},
    ]
    assert data_row[6] == "10"
    assert data_row[13] == "4"
    assert data_row[7] == "1"
    assert data_row[8] == "true"
    assert data_row[9] == "gpt-4"
    assert data_row[10] == "2026-11-23T12:00:00+00:00"
    assert data_row[11] == "1500"
    assert data_row[12] == ""


def test_log_to_csv_task_error(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    log = chat_logs.ChatLog(
        request_id="req-err",
        question="Q erreur",
        answer="",
        task_error="upstream timeout",
        timestamp="2026-11-23T12:00:00+00:00",
        latency_ms=500,
    )
    chat_logs.log_to_csv(log)
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    data_row = rows[1]
    assert data_row[2] == "Q erreur"
    assert data_row[3] == ""
    assert data_row[12] == "upstream timeout"


def test_log_to_csv_neutralizes_formula_cells(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    chat_logs.log_to_csv(
        _make_log(
            '=HYPERLINK("http://evil", "Cliquez")',
            "=cmd|'/C calc'!A0",
            question_id="=1+1",
        )
    )
    with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    data_row = rows[1]
    assert data_row[1] == "'=1+1"
    assert data_row[2] == '\'=HYPERLINK("http://evil", "Cliquez")'
    assert data_row[3] == "'=cmd\\|'/C calc'!A0"
    assert rows[-1][0] == "#STATS"


@pytest.mark.parametrize(
    "payload",
    [
        "Question normale ?",
        "-42",
        "1 000 €",
        "Un - tiret au milieu",
        "50% des étudiants",
    ],
)
def test_log_to_csv_keeps_safe_cells_untouched(tmp_path, monkeypatch, payload):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    chat_logs.log_to_csv(_make_log(payload, "Réponse."))
    with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1][2] == payload
