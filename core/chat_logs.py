"""Chat log model and CSV persistence.

This module is the single owner of the log directory and of the ``.log.lock``
file shared by the chat writer, the admin download and the admin deletion:
every operation resolves :func:`log_dir` once and derives both the CSV file
path and the lock path from that same ``Path``, so writes, downloads and
deletions always coordinate on the same directory and the same lock file.
"""

import asyncio
import fcntl
import io
import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from defusedcsv import csv  # drop-in csv: neutralizes Excel formula injection

CSV_STATS_MARKER = "#STATS"
LOG_LOCK_FILENAME = ".log.lock"
RICH_LOG_COLUMNS = [
    "request_id",
    "question_id",
    "question",
    "answer",
    "retrieved_contexts",
    "retrieved_sources",
    "retrieval_k",
    "profile_id",
    "rag_mode",
    "model",
    "timestamp",
    "latency_ms",
    "task_error",
    "retrieved_count",
]
HISTORICAL_LOG_COLUMNS = ["Timestamp", "User", "Assistant"]


@dataclass
class ChatLog:
    """One chat exchange, enriched with RAG retrieval metadata when available."""

    request_id: str
    question: str
    answer: str = ""
    question_id: str = ""
    retrieved_contexts: list[str] = field(default_factory=list)
    retrieved_sources: list[dict] = field(default_factory=list)
    retrieval_k: int | None = None
    profile_id: str = ""
    rag_mode: bool = False
    model: str = ""
    timestamp: str = ""
    latency_ms: int = 0
    task_error: str = ""
    retrieved_count: int | None = None
    _start: float = field(default_factory=time.monotonic, repr=False)


def log_dir() -> Path:
    """Resolve the log directory from the environment.

    Read once per operation (chat write, admin download, admin deletion) so
    that the CSV file path and the lock path share the same directory.
    """
    return Path(os.getenv("LOG_DIR", "./logs"))


@contextmanager
def _lock(directory: Path, mode: int) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / LOG_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, mode)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@contextmanager
def csv_log_shared_lock(directory: Path) -> Iterator[None]:
    """Shared lock allowing concurrent reads of the daily log files."""
    with _lock(directory, fcntl.LOCK_SH):
        yield


@contextmanager
def csv_log_exclusive_lock(directory: Path) -> Iterator[None]:
    """Exclusive lock serialising writes and deletions on the daily log files."""
    with _lock(directory, fcntl.LOCK_EX):
        yield


def now_iso() -> str:
    """Current local time as an ISO-8601 string with second precision."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _row_to_rich(row: list[str]) -> list[str]:
    """Normalize historical and earlier enriched rows to the current schema."""
    if len(row) == len(RICH_LOG_COLUMNS):
        return row
    if len(row) == 13:
        return [*row[:6], "", *row[7:], row[6]]
    # Legacy 3-column row: Timestamp, User, Assistant
    if len(row) >= 3:
        return ["", "", row[1], row[2], "", "", "", "", "", "", row[0], "", "", ""]
    # Fallback: pad with empty strings
    padded = list(row) + [""] * (len(RICH_LOG_COLUMNS) - len(row))
    return padded[: len(RICH_LOG_COLUMNS)]


def log_to_csv(log: ChatLog) -> None:
    """Append one enriched chat exchange to the daily CSV.

    The file is published by atomic replacement under the exclusive lock,
    keeping the ``#STATS`` trailer consistent with the row count.
    """
    directory = log_dir()
    directory.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    csv_filename = directory / f"logs_{today}.csv"

    row = [
        log.request_id,
        log.question_id,
        log.question,
        log.answer,
        json.dumps(log.retrieved_contexts, ensure_ascii=False),
        json.dumps(log.retrieved_sources, ensure_ascii=False),
        "" if log.retrieval_k is None else str(log.retrieval_k),
        log.profile_id,
        str(log.rag_mode).lower(),
        log.model,
        log.timestamp,
        str(log.latency_ms),
        log.task_error,
        "" if log.retrieved_count is None else str(log.retrieved_count),
    ]

    with csv_log_exclusive_lock(directory):
        rows = read_rich_rows(csv_filename)

        rows.append(row)
        nb_requetes = len(rows)

        tmp_filename = csv_filename.with_suffix(".tmp")
        with open(tmp_filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(RICH_LOG_COLUMNS)
            for r in rows:
                writer.writerow(r)
            writer.writerow([])
            writer.writerow(
                [CSV_STATS_MARKER, "Nombre requêtes utilisateur", nb_requetes]
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_filename, csv_filename)


def _format_export_timestamp(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp


def render_historical_csv(rich_rows: list[list[str]]) -> str:
    """Project successful exchanges onto the legacy three-column export."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(HISTORICAL_LOG_COLUMNS)
    count = 0
    for row in rich_rows:
        if row[12]:
            continue
        writer.writerow([_format_export_timestamp(row[10]), row[2], row[3]])
        count += 1
    writer.writerow([])
    writer.writerow([CSV_STATS_MARKER, "Nombre requêtes utilisateur", count])
    return output.getvalue()


def render_rich_csv(rich_rows: list[list[str]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(RICH_LOG_COLUMNS)
    for row in rich_rows:
        writer.writerow([*row[:10], _format_export_timestamp(row[10]), *row[11:]])
    return output.getvalue()


def read_rich_rows(csv_filename: Path) -> list[list[str]]:
    """Read all data rows from a daily CSV in the current schema."""
    rows = []
    if not csv_filename.is_file():
        return rows
    with open(csv_filename, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if (
                row
                and not row[0].startswith(CSV_STATS_MARKER)
                and row[0] != RICH_LOG_COLUMNS[0]
                and row[0] != "Timestamp"
            ):
                rows.append(_row_to_rich(row))
    return rows


async def log_chat_exchange(log: ChatLog) -> None:
    """Finalize the latency and append the exchange to the daily CSV.

    Called once per exchange by the chat route or the streaming response.
    A logging failure never breaks the chat answer: it is reported in the
    application log only.
    """
    log.latency_ms = int((time.monotonic() - log._start) * 1000)
    logging.info("User: %s | Assistant: %s", log.question, log.answer)
    try:
        await asyncio.to_thread(log_to_csv, log)
    except Exception as e:
        logging.error("[CSV LOGGING FAILURE] %s", e)
