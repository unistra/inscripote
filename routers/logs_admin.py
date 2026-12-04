import fcntl
import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, StrictStr

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from admin_auth import require_admin

logs_admin_router = APIRouter(
    prefix="/api/admin/logs", dependencies=[Depends(require_admin)]
)

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOG_FILE_PATTERN = re.compile(r"^logs_(\d{4}-\d{2}-\d{2})\.csv$")
_LOG_LOCK_FILENAME = ".log.lock"


@contextmanager
def _csv_log_shared_lock():
    log_dir = _log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / _LOG_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@contextmanager
def _csv_log_exclusive_lock():
    log_dir = _log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / _LOG_LOCK_FILENAME
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class DeleteLogsRequest(BaseModel):
    dates: list[StrictStr]


def _log_dir() -> Path:
    return Path(os.getenv("LOG_DIR", "./logs"))


def _validate_date(date: str) -> None:
    if not DATE_PATTERN.match(date):
        raise HTTPException(status_code=400, detail="Invalid date format.")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date.")


def _resolve_log_file(date: str) -> Path:
    _validate_date(date)
    log_dir = _log_dir()
    file_path = log_dir / f"logs_{date}.csv"
    if file_path.is_symlink() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Log file not found.")
    return file_path


@logs_admin_router.get("")
async def list_logs():
    log_dir = _log_dir()
    if not log_dir.is_dir():
        return {"logs": [], "total_files": 0}

    logs = []
    for entry in sorted(log_dir.iterdir()):
        match = LOG_FILE_PATTERN.match(entry.name)
        if match and entry.is_file() and not entry.is_symlink():
            date = match.group(1)
            logs.append({"date": date})

    return {"logs": logs, "total_files": len(logs)}


@logs_admin_router.get("/{date}/download")
def download_log(
    date: str,
    format: Literal["historical", "rich"] = "historical",
):
    import main

    with _csv_log_shared_lock():
        file_path = _resolve_log_file(date)
        rows = main.read_rich_rows(file_path)
    render = main.render_rich_csv if format == "rich" else main.render_historical_csv
    content = render(rows).encode("utf-8")
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="logs_{date}.csv"'},
    )


@logs_admin_router.delete("")
def delete_logs(body: DeleteLogsRequest):
    if not body.dates:
        raise HTTPException(status_code=422, detail="No dates provided.")
    deleted: list[str] = []
    not_found: list[str] = []
    for date in body.dates:
        try:
            _validate_date(date)
        except HTTPException:
            not_found.append(date)
            continue
        with _csv_log_exclusive_lock():
            file_path = _log_dir() / f"logs_{date}.csv"
            if file_path.is_symlink() or not file_path.is_file():
                not_found.append(date)
                continue
            file_path.unlink()
            deleted.append(date)
    if not deleted:
        raise HTTPException(status_code=404, detail="No log files found.")
    return {"deleted": deleted, "not_found": not_found}
