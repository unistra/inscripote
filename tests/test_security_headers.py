"""Toutes les réponses HTTP portent les en-têtes anti-framing (clickjacking)."""

import os

os.environ["RAG_MODE"] = "false"  # hermetique: pas de preload RAG au import de main
import pytest
from fastapi.testclient import TestClient

from api.security_headers import FRAME_ANCESTORS_POLICY, X_FRAME_OPTIONS_POLICY
from main import app

client = TestClient(app)

EXPECTED_HEADERS = {
    "content-security-policy": FRAME_ANCESTORS_POLICY,
    "x-frame-options": X_FRAME_OPTIONS_POLICY,
}

ADMIN_TOKEN = os.environ["ADMIN_API_TOKEN"]


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/",  # page publique (INDEX_TEMPLATE_FILE des tests)
        "/inscripote",
        "/api/admin/verify",  # 401 sans jeton : les en-têtes s'appliquent aussi
        "/images/inscripote_small.png",  # montage statique
        "/route-inexistante",  # 404
    ],
)
def test_anti_framing_headers_present(path):
    response = client.get(path)
    assert response.status_code < 500
    for name, value in EXPECTED_HEADERS.items():
        assert response.headers[name] == value


def test_anti_framing_headers_on_authenticated_admin_response():
    response = client.get(
        "/api/admin/verify", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}
    )
    assert response.status_code == 200
    for name, value in EXPECTED_HEADERS.items():
        assert response.headers[name] == value
