"""Admin routes for the daily chat-log CSV files.

One UTF-8 file per day (``logs_YYYY-MM-DD.csv``) in the directory resolved
once per operation by ``core.chat_logs.log_dir()`` (LOG_DIR). Reads and
downloads take the shared file lock so they never observe a half-written
day; deletions take the exclusive lock per date. Symlinked and non-regular
entries are never listed, downloaded or deleted.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from api.auth import require_admin
from api.schemas.logs import DeleteLogsRequest
from core.chat_logs import (
    csv_log_exclusive_lock,
    csv_log_shared_lock,
    log_dir,
    read_rich_rows,
    render_historical_csv,
    render_rich_csv,
)

logs_admin_router = APIRouter(
    prefix="/api/admin/logs", dependencies=[Depends(require_admin)]
)

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOG_FILE_PATTERN = re.compile(r"^logs_(\d{4}-\d{2}-\d{2})\.csv$")


def _validate_date(date: str) -> None:
    if not DATE_PATTERN.match(date):
        raise HTTPException(status_code=400, detail="Invalid date format.")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date.")


def _resolve_log_file(date: str, directory: Path) -> Path:
    _validate_date(date)
    file_path = directory / f"logs_{date}.csv"
    if file_path.is_symlink() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Log file not found.")
    return file_path


@logs_admin_router.get("")
async def list_logs() -> dict:
    """List available log dates; an absent directory yields an empty list."""
    directory = log_dir()
    if not directory.is_dir():
        return {"logs": [], "total_files": 0}

    logs = []
    for entry in sorted(directory.iterdir()):
        match = LOG_FILE_PATTERN.match(entry.name)
        if match and entry.is_file() and not entry.is_symlink():
            date = match.group(1)
            logs.append({"date": date})

    return {"logs": logs, "total_files": len(logs)}


@logs_admin_router.get("/{date}/download")
def download_log(
    date: str,
    format: Literal["historical", "rich"] = "historical",
) -> Response:
    """Download one day's log as CSV, rendered under the shared lock.

    ``historical`` (default) projects successful exchanges to three columns;
    ``rich`` returns the full 13-column enriched format.

    Raises:
        HTTPException: 400 for an invalid date; 404 when the file is
            missing or symlinked.
    """
    directory = log_dir()
    with csv_log_shared_lock(directory):
        file_path = _resolve_log_file(date, directory)
        rows = read_rich_rows(file_path)
    render = render_rich_csv if format == "rich" else render_historical_csv
    content = render(rows).encode("utf-8")
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="logs_{date}.csv"'},
    )


@logs_admin_router.delete("")
def delete_logs(body: DeleteLogsRequest) -> dict:
    """Delete several log days, each under the exclusive lock.

    Partial success is normal: deleted and not-found dates are both reported
    (invalid dates and missing files land in ``not_found``).

    Raises:
        HTTPException: 422 when the body lists no date; 404 only when
            nothing was deleted.
    """
    if not body.dates:
        raise HTTPException(status_code=422, detail="No dates provided.")
    directory = log_dir()
    deleted: list[str] = []
    not_found: list[str] = []
    for date in body.dates:
        try:
            _validate_date(date)
        except HTTPException:
            not_found.append(date)
            continue
        with csv_log_exclusive_lock(directory):
            file_path = directory / f"logs_{date}.csv"
            if file_path.is_symlink() or not file_path.is_file():
                not_found.append(date)
                continue
            file_path.unlink()
            deleted.append(date)
    if not deleted:
        raise HTTPException(status_code=404, detail="No log files found.")
    return {"deleted": deleted, "not_found": not_found}
