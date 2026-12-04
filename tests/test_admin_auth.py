import os

from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from admin_auth import require_admin


def _make_app():
    app = FastAPI()

    @app.get("/admin/test")
    async def test_route(_=Depends(require_admin)):
        return {"status": "ok"}

    return app


client = TestClient(_make_app())


def test_admin_auth_missing_header():
    response = client.get("/admin/test")
    assert response.status_code == 401
    assert response.json()["detail"] == "Authorization header missing or malformed."


def test_admin_auth_malformed_header():
    response = client.get(
        "/admin/test", headers={"Authorization": "Basic test-admin-token"}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Authorization header missing or malformed."


def test_admin_auth_empty_token():
    response = client.get("/admin/test", headers={"Authorization": "Bearer "})
    assert response.status_code == 401
    assert response.json()["detail"] == "Authorization header missing or malformed."


def test_admin_auth_invalid_token():
    response = client.get(
        "/admin/test", headers={"Authorization": "Bearer wrong-token"}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid admin token."


def test_admin_auth_valid_token():
    token = os.getenv("ADMIN_API_TOKEN")
    response = client.get("/admin/test", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_admin_auth_token_not_exposed_in_errors():
    token = os.getenv("ADMIN_API_TOKEN")
    response = client.get(
        "/admin/test", headers={"Authorization": f"Bearer {token}-wrong"}
    )
    assert response.status_code == 401
    assert token not in response.text


def test_admin_auth_unconfigured_token(monkeypatch):
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    response = client.get("/admin/test", headers={"Authorization": "Bearer any-token"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid admin token."


def test_admin_auth_non_ascii_token():
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/admin/test",
        "headers": [
            (b"authorization", "Bearer tëst-tôken".encode("utf-8")),
        ],
    }
    request = Request(scope)
    try:
        require_admin(request)
        assert False, "Expected HTTPException"
    except HTTPException as exc:
        assert exc.status_code == 401
        assert exc.detail == "Invalid admin token."
