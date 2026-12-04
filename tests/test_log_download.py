import io
import json
import zipfile

import httpx
import pytest

from utils import api_client


def test_build_log_download_single(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api_client,
        "download_log",
        lambda date, format="historical": b"Timestamp,User,Assistant",
    )
    content, filename, mime = api_client.build_log_download(["2026-10-28"])
    assert content == b"Timestamp,User,Assistant"
    assert filename == "logs_2026-10-28.csv"
    assert mime == "text/csv"


def test_build_log_download_multiple_zip(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_download(date: str, format: str = "historical") -> bytes:
        return f"Timestamp,User,Assistant\nlog {date}".encode()

    monkeypatch.setattr(api_client, "download_log", fake_download)
    content, filename, mime = api_client.build_log_download(
        ["2026-10-28", "2026-10-29"]
    )
    assert filename == "logs.zip"
    assert mime == "application/zip"

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = sorted(zf.namelist())
        assert names == ["logs_2026-10-28.csv", "logs_2026-10-29.csv"]
        assert zf.read("logs_2026-10-28.csv") == (
            b"Timestamp,User,Assistant\nlog 2026-10-28"
        )
        assert zf.read("logs_2026-10-29.csv") == (
            b"Timestamp,User,Assistant\nlog 2026-10-29"
        )


def test_build_log_download_rich_format(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_download(date: str, format: str = "historical") -> bytes:
        assert format == "rich"
        return b"request_id,question_id,question,answer"

    monkeypatch.setattr(api_client, "download_log", fake_download)
    content, filename, mime = api_client.build_log_download(
        ["2026-10-28"], format="rich"
    )
    assert content == b"request_id,question_id,question,answer"
    assert filename == "logs_2026-10-28.csv"
    assert mime == "text/csv"


def test_build_log_download_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_error(date: str, format: str = "historical") -> bytes:
        raise api_client.ApiError(404, "Not found")

    monkeypatch.setattr(api_client, "download_log", raise_error)
    with pytest.raises(api_client.ApiError, match="Not found"):
        api_client.build_log_download(["2026-10-28"])


def test_build_log_download_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_error(date: str, format: str = "historical") -> bytes:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(api_client, "download_log", raise_error)
    with pytest.raises(httpx.HTTPError):
        api_client.build_log_download(["2026-10-28"])


def test_delete_logs_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api_client, "_headers", lambda: {"Authorization": "Bearer test"}
    )

    def handle_request(request):
        assert request.method == "DELETE"
        assert request.url.path == "/api/admin/logs"
        assert request.headers["Authorization"] == "Bearer test"
        assert json.loads(request.content) == {"dates": ["2026-10-28"]}
        return httpx.Response(200, json={"deleted": ["2026-10-28"], "not_found": []})

    with httpx.Client(
        base_url="http://test.local", transport=httpx.MockTransport(handle_request)
    ) as client:
        monkeypatch.setattr(api_client, "_get_client", lambda: client)
        result = api_client.delete_logs(["2026-10-28"])
    assert result == {"deleted": ["2026-10-28"], "not_found": []}


def test_delete_logs_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api_client, "_headers", lambda: {"Authorization": "Bearer test"}
    )

    def handle_request(request):
        return httpx.Response(404, json={"detail": "No log files found."})

    with httpx.Client(
        base_url="http://test.local", transport=httpx.MockTransport(handle_request)
    ) as client:
        monkeypatch.setattr(api_client, "_get_client", lambda: client)
        with pytest.raises(api_client.ApiError, match="No log files found"):
            api_client.delete_logs(["2026-10-28"])
