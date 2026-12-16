import pytest

from shared.settings import upload_limit_mb


@pytest.mark.parametrize("raw", ["", " ", "null", "invalid", "0", "-1", "1.5"])
def test_upload_limit_requires_positive_integer(monkeypatch, raw):
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", raw)
    with pytest.raises(ValueError, match="RAG_MAX_UPLOAD_SIZE_MB.*strictement positif"):
        upload_limit_mb()


def test_upload_limit_default_and_valid_value(monkeypatch):
    monkeypatch.delenv("RAG_MAX_UPLOAD_SIZE_MB", raising=False)
    assert upload_limit_mb() == 10
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "2")
    assert upload_limit_mb() == 2
