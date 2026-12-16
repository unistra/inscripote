import os

import pytest


os.environ["RAG_MODE"] = "false"  # hermetique: pas de preload RAG au import de main
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": True}


def test_chat_openapi_documents_service_unavailable():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    responses = response.json()["paths"]["/api/chat"]["post"]["responses"]
    assert "503" in responses
    assert "RAG context" in responses["503"]["description"]
    assert "not indexed" in responses["503"]["description"]


@pytest.mark.parametrize(
    "path,method,status",
    [
        ("/api/chat", "post", "401"),
        ("/api/chat", "post", "403"),
        ("/api/chat", "post", "422"),
        ("/api/chat", "post", "500"),
        ("/api/chat", "post", "502"),
        ("/api/admin/verify", "get", "401"),
    ],
)
def test_openapi_documents_endpoint_errors(path, method, status):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    responses = response.json()["paths"][path][method]["responses"]
    assert responses[status]["description"]
