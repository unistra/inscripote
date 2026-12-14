import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
from db.connection import database_path
from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.rag import admin as rag_admin
from core.rag import documents as rag_documents
from api.routes.rag_admin import admin_rag_router

rag_app = FastAPI()
rag_app.include_router(admin_rag_router)
client = TestClient(rag_app)
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "test-admin-token")
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _setup_dirs(tmp_path, monkeypatch):
    docs1 = tmp_path / "docs1"
    docs1.mkdir()
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    with (
        closing(sqlite3.connect(database_path(None))) as connection,
        connection,
    ):
        connection.execute(
            "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 1",
            (str(docs1),),
        )
        connection.execute(
            "UPDATE profiles SET rag_context_profile_id = 1 WHERE id = 2"
        )
    return docs1


def _setup_dirs_independent(tmp_path, monkeypatch):
    docs1 = tmp_path / "docs1"
    docs1.mkdir()
    docs2 = tmp_path / "docs2"
    docs2.mkdir()
    monkeypatch.setenv("RAG_DOCS_DIR", str(docs1))
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(docs2))
    with (
        closing(sqlite3.connect(database_path(None))) as connection,
        connection,
    ):
        connection.execute(
            "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 1",
            (str(docs1),),
        )
        connection.execute(
            "UPDATE rag_corpora SET docs_dir = ? WHERE owner_profile_id = 2",
            (str(docs2),),
        )
        connection.execute(
            "UPDATE profiles SET rag_context_profile_id = 2 WHERE id = 2"
        )
    return docs1, docs2


# --- Validation directe ---


def test_validate_filename_rejects_parent_traversal():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("../etc/passwd")


def test_validate_filename_rejects_absolute_path():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("/etc/passwd")


def test_validate_filename_rejects_empty_segment():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("a//b.txt")


def test_validate_filename_rejects_trailing_slash():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("a/b.txt/")


def test_validate_filename_rejects_backslash():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("a\\b.txt")


def test_validate_filename_rejects_bad_extension():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("malware.exe")


def test_validate_filename_rejects_empty():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("")


def test_validate_filename_rejects_dot():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename(".")


def test_validate_filename_rejects_double_dot():
    with pytest.raises(rag_admin.ValidationError):
        rag_documents._validate_filename("..")


def test_validate_filename_accepts_valid():
    rag_documents._validate_filename("document.txt")


def test_validate_filename_accepts_valid_md():
    rag_documents._validate_filename("notes.md")


def test_validate_filename_accepts_relative_path():
    rag_documents._validate_filename("faq/aide.txt")


def test_validate_filename_accepts_nested_path():
    rag_documents._validate_filename("guides/accueil/bienvenue.md")


# --- GET ---


def test_get_empty_list(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["documents"] == []
    assert data["shared"] is False


def test_get_with_files(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    (docs1 / "b.md").write_text("world")
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    names = [d["name"] for d in data["documents"]]
    assert "a.txt" in names
    assert "b.md" in names
    assert data["shared"] is False


def test_get_excludes_temporary_files(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    (docs1 / ".upload-test123.tmp").write_text("temp")
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    names = [d["name"] for d in response.json()["documents"]]
    assert "a.txt" in names
    assert ".upload-test123.tmp" not in names


def test_get_excludes_symlinks(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(str(outside), str(docs1 / "link.txt"))
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    names = [d["name"] for d in response.json()["documents"]]
    assert "a.txt" in names
    assert "link.txt" not in names


def test_get_with_subdirectory_files(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "aide.txt").write_text("help")
    (subdir / "faq.md").write_text("faq")
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    entries = {d["name"]: d for d in data["documents"]}
    assert "a.txt" in entries
    assert "faq/aide.txt" in entries
    assert "faq/faq.md" in entries
    assert "faq" in entries
    assert entries["faq"]["is_dir"] is True
    assert entries["a.txt"]["is_dir"] is False
    assert entries["a.txt"]["size"] == 5


def test_get_includes_empty_directories(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("hello")
    empty_dir = docs1 / "empty"
    empty_dir.mkdir()
    nested_empty = docs1 / "nested" / "empty"
    nested_empty.mkdir(parents=True)
    response = client.get("/api/admin/rag/1/documents", headers=AUTH)
    assert response.status_code == 200
    entries = {d["name"]: d for d in response.json()["documents"]}
    assert "empty" in entries
    assert entries["empty"]["is_dir"] is True
    assert "nested" in entries
    assert "nested/empty" in entries
    assert entries["nested/empty"]["is_dir"] is True


def test_get_profile_shared(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/2/documents", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["shared"] is True


def test_get_unknown_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/3/documents", headers=AUTH)
    assert response.status_code == 404


def test_get_no_auth(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.get("/api/admin/rag/1/documents")
    assert response.status_code == 401


# --- POST ---


def test_post_add_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("new.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "new.txt"
    assert data["size"] == 7
    assert (docs1 / "new.txt").read_text() == "content"


def test_post_duplicate(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "existing.txt").write_text("old")
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("existing.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 409
    assert (docs1 / "existing.txt").read_text() == "old"


def test_post_bad_extension(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("malware.exe", BytesIO(b"bad"), "application/octet-stream")},
    )
    assert response.status_code == 400


def test_post_traversal_filename(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("../etc/passwd", BytesIO(b"bad"), "text/plain")},
    )
    assert response.status_code == 400


def test_post_size_exceeded(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    big_content = b"x" * (11 * 1024 * 1024)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("big.txt", BytesIO(big_content), "text/plain")},
    )
    assert response.status_code == 413
    tmp_files = [
        f for f in os.listdir(str(tmp_path / "docs1")) if f.startswith(".upload-")
    ]
    assert tmp_files == []


def test_post_size_exceeded_env(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "1")
    monkeypatch.setattr(rag_documents, "MAX_UPLOAD_SIZE_MB", 1)
    monkeypatch.setattr(rag_documents, "MAX_UPLOAD_SIZE", 1 * 1024 * 1024)
    big_content = b"x" * (2 * 1024 * 1024)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("big.txt", BytesIO(big_content), "text/plain")},
    )
    assert response.status_code == 413
    assert not (docs1 / "big.txt").exists()


@pytest.mark.parametrize("new_name", ["guide.txt", "renamed.txt"])
def test_oversized_replacement_preserves_original(tmp_path, monkeypatch, new_name):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    original = docs1 / "guide.txt"
    original.write_bytes(b"Original")
    monkeypatch.setattr(rag_documents, "MAX_UPLOAD_SIZE", 4)
    with pytest.raises(rag_admin.SizeExceededError):
        rag_documents.replace_document(
            "1", str(docs1), "", "guide.txt", new_name, iter([b"12", b"345"])
        )
    assert original.read_bytes() == b"Original"
    assert not list(docs1.glob(".upload-*.tmp"))
    if new_name != "guide.txt":
        assert not (docs1 / new_name).exists()
    assert (
        rag_documents.add_document("1", str(docs1), "", "exact.txt", iter([b"1234"]))[
            "size"
        ]
        == 4
    )


def test_post_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/2/documents",
        headers=AUTH,
        files={"file": ("new.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 403


def test_post_independent_profile(tmp_path, monkeypatch):
    docs1, docs2 = _setup_dirs_independent(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/2/documents",
        headers=AUTH,
        files={"file": ("new.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 201
    assert (docs2 / "new.txt").read_text() == "content"
    assert not (docs1 / "new.txt").exists()


def test_post_concurrent_single_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)

    def do_post():
        return client.post(
            "/api/admin/rag/1/documents",
            headers=AUTH,
            files={"file": ("race.txt", BytesIO(b"content"), "text/plain")},
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: do_post(), range(2)))

    status_codes = sorted(r.status_code for r in results)
    assert status_codes == [201, 409]
    assert (docs1 / "race.txt").exists()


def test_post_add_in_subdirectory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("faq/aide.txt", BytesIO(b"help"), "text/plain")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "faq/aide.txt"
    assert data["size"] == 4
    assert (docs1 / "faq" / "aide.txt").read_text() == "help"


def test_post_add_creates_subdirectory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("nouveau/dossier/doc.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 201
    assert (docs1 / "nouveau" / "dossier" / "doc.txt").exists()


def test_post_link_collision(tmp_path, monkeypatch):
    """Simule une destination créée entre la vérification initiale et os.link()."""
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    target = docs1 / "collide.txt"
    original_content = b"original"
    target.write_bytes(original_content)

    response = client.post(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        files={"file": ("collide.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 409
    assert target.read_bytes() == original_content


# --- PUT ---


def test_put_replace_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("old")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "doc.txt"},
        files={"file": ("doc.txt", BytesIO(b"new content"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "doc.txt"
    assert data["size"] == 11
    assert (docs1 / "doc.txt").read_text() == "new content"


def test_put_replace_rename(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "old.txt").write_text("old content")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "old.txt", "new_path": "new.txt"},
        files={"file": ("new.txt", BytesIO(b"new content"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "new.txt"
    assert data["size"] == 11
    assert not (docs1 / "old.txt").exists()
    assert (docs1 / "new.txt").read_text() == "new content"


def test_put_replace_rename_conflict(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "old.txt").write_text("old content")
    (docs1 / "new.txt").write_text("existing")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "old.txt", "new_path": "new.txt"},
        files={"file": ("new.txt", BytesIO(b"new content"), "text/plain")},
    )
    assert response.status_code == 409
    assert (docs1 / "old.txt").read_text() == "old content"
    assert (docs1 / "new.txt").read_text() == "existing"


def test_put_replace_in_subdirectory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "aide.txt").write_text("old")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "faq/aide.txt", "new_path": "faq/aide.txt"},
        files={"file": ("aide.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 200
    assert (subdir / "aide.txt").read_text() == "new"


def test_put_replace_move_to_subdirectory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("old")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "doc.txt", "new_path": "faq/doc.txt"},
        files={"file": ("doc.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 200
    assert not (docs1 / "doc.txt").exists()
    assert (docs1 / "faq" / "doc.txt").read_text() == "new"


def test_put_replace_no_new_path_preserves_subdirectory(tmp_path, monkeypatch):
    """PUT sans new_path : le dossier parent de path est conservé.

    Un remplacement de faq/aide.txt par un upload nommé nouveau.txt (sans
    new_path) doit produire faq/nouveau.txt, pas nouveau.txt à la racine.
    """
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "aide.txt").write_text("old")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "faq/aide.txt"},
        files={"file": ("nouveau.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "faq/nouveau.txt"
    assert not (subdir / "aide.txt").exists()
    assert (subdir / "nouveau.txt").read_text() == "new"
    # Rien n'est créé à la racine.
    assert not (docs1 / "nouveau.txt").exists()


def test_put_replace_no_new_path_multipart_path_stays_in_parent(tmp_path, monkeypatch):
    """Un nom multipart contenant un chemin ne doit pas permettre de sortir du
    dossier parent attendu : seul le basename est conservé."""
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "aide.txt").write_text("old")
    # Le nom multipart contient un chemin (../evil.txt) : le basename "evil.txt"
    # est conservé, préfixé du dossier parent "faq".
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "faq/aide.txt"},
        files={"file": ("../evil.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "faq/evil.txt"
    assert (subdir / "evil.txt").read_text() == "new"
    # Rien n'est créé en dehors du dossier parent.
    assert not (docs1 / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_put_replace_no_new_path_root_file(tmp_path, monkeypatch):
    """PUT sans new_path sur un fichier de racine : le fichier est remplacé
    sur place (même nom)."""
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("old")
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "doc.txt"},
        files={"file": ("doc.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "doc.txt"
    assert (docs1 / "doc.txt").read_text() == "new"


def test_put_not_found(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "missing.txt"},
        files={"file": ("missing.txt", BytesIO(b"content"), "text/plain")},
    )
    assert response.status_code == 404


def test_put_bad_extension(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "malware.exe"},
        files={"file": ("malware.exe", BytesIO(b"bad"), "application/octet-stream")},
    )
    assert response.status_code == 400


def test_put_traversal(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "../etc/passwd"},
        files={"file": ("passwd", BytesIO(b"bad"), "text/plain")},
    )
    assert response.status_code == 400


def test_put_symlink_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(str(outside), str(docs1 / "link.txt"))
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "link.txt"},
        files={"file": ("link.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 400
    assert outside.read_text() == "outside"


def test_put_directory_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "subdir.txt"
    subdir.mkdir()
    response = client.put(
        "/api/admin/rag/1/documents",
        headers=AUTH,
        params={"path": "subdir.txt"},
        files={"file": ("subdir.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 400


def test_put_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.put(
        "/api/admin/rag/2/documents",
        headers=AUTH,
        params={"path": "doc.txt"},
        files={"file": ("doc.txt", BytesIO(b"new"), "text/plain")},
    )
    assert response.status_code == 403


# --- DELETE ---


def test_delete_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "doc.txt"}
    )
    assert response.status_code == 200
    assert response.json() == {"deleted": "doc.txt"}
    assert not (docs1 / "doc.txt").exists()


def test_delete_in_subdirectory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "aide.txt").write_text("content")
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "faq/aide.txt"}
    )
    assert response.status_code == 200
    assert response.json() == {"deleted": "faq/aide.txt"}
    assert not (subdir / "aide.txt").exists()


def test_delete_not_found(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "missing.txt"}
    )
    assert response.status_code == 404


def test_delete_traversal(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "../etc/passwd"}
    )
    assert response.status_code == 400


def test_delete_symlink_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(str(outside), str(docs1 / "link.txt"))
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "link.txt"}
    )
    assert response.status_code == 400
    assert outside.read_text() == "outside"


def test_delete_directory_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "subdir.txt"
    subdir.mkdir()
    response = client.delete(
        "/api/admin/rag/1/documents", headers=AUTH, params={"path": "subdir.txt"}
    )
    assert response.status_code == 400


def test_delete_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/2/documents", headers=AUTH, params={"path": "doc.txt"}
    )
    assert response.status_code == 403


# --- MOVE ---


def test_move_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "doc.txt", "to": "faq/doc.txt"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "faq/doc.txt"
    assert data["size"] == 7
    assert not (docs1 / "doc.txt").exists()
    assert (docs1 / "faq" / "doc.txt").read_text() == "content"


def test_move_creates_destination_directory(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "doc.txt", "to": "nouveau/dossier/doc.txt"},
    )
    assert response.status_code == 200
    assert (docs1 / "nouveau" / "dossier" / "doc.txt").exists()


def test_move_not_found(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "missing.txt", "to": "new.txt"},
    )
    assert response.status_code == 404


def test_move_conflict(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "a.txt").write_text("a")
    (docs1 / "b.txt").write_text("b")
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "a.txt", "to": "b.txt"},
    )
    assert response.status_code == 409
    assert (docs1 / "a.txt").read_text() == "a"
    assert (docs1 / "b.txt").read_text() == "b"


def test_move_traversal_source(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "../etc/passwd", "to": "new.txt"},
    )
    assert response.status_code == 400


def test_move_traversal_dest(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "doc.txt", "to": "../outside.txt"},
    )
    assert response.status_code == 400
    assert (docs1 / "doc.txt").exists()


def test_move_bad_extension(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "doc.txt", "to": "malware.exe"},
    )
    assert response.status_code == 400
    assert (docs1 / "doc.txt").exists()


def test_move_symlink_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(str(outside), str(docs1 / "link.txt"))
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "link.txt", "to": "new.txt"},
    )
    assert response.status_code == 400
    assert outside.read_text() == "outside"


def test_move_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/2/documents/move",
        headers=AUTH,
        json={"from": "a.txt", "to": "b.txt"},
    )
    assert response.status_code == 403


def test_move_directory_rejected(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "subdir"
    subdir.mkdir()
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json={"from": "subdir", "to": "newdir"},
    )
    assert response.status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"from": 123, "to": "new.txt"},
        {"from": "doc.txt", "to": 456},
        {"from": None, "to": "new.txt"},
        {"from": "doc.txt", "to": None},
        {"from": ["a"], "to": "new.txt"},
        {"to": "new.txt"},
        {"from": "doc.txt"},
        {},
    ],
)
def test_move_rejects_invalid_json(tmp_path, monkeypatch, payload):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json=payload,
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        123,
        "123",
        True,
        None,
        ["a"],
        1.5,
    ],
)
def test_move_rejects_non_object_json(tmp_path, monkeypatch, payload):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/documents/move",
        headers=AUTH,
        json=payload,
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"path": 123},
        {"path": None},
        {"path": ["a"]},
        {},
    ],
)
def test_create_folder_rejects_invalid_json(tmp_path, monkeypatch, payload):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json=payload,
    )
    assert response.status_code == 422


# --- FOLDERS ---


def test_create_folder_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "faq"},
    )
    assert response.status_code == 201
    assert response.json() == {"path": "faq"}
    assert (docs1 / "faq").is_dir()


def test_create_folder_nested(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "guides/accueil"},
    )
    assert response.status_code == 201
    assert (docs1 / "guides" / "accueil").is_dir()


def test_create_folder_already_exists(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "faq").mkdir()
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "faq"},
    )
    assert response.status_code == 201
    assert (docs1 / "faq").is_dir()


def test_create_folder_conflict_with_file(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "doc.txt"},
    )
    assert response.status_code == 409
    assert (docs1 / "doc.txt").is_file()


def test_create_folder_traversal(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "../outside"},
    )
    assert response.status_code == 400


def test_create_folder_empty_path(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": ""},
    )
    assert response.status_code == 400


def test_create_folder_absolute_path(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/1/folders",
        headers=AUTH,
        json={"path": "/etc/passwd"},
    )
    assert response.status_code == 400


def test_create_folder_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.post(
        "/api/admin/rag/2/folders",
        headers=AUTH,
        json={"path": "faq"},
    )
    assert response.status_code == 403


def test_delete_folder_success(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "faq").mkdir()
    response = client.delete(
        "/api/admin/rag/1/folders", headers=AUTH, params={"path": "faq"}
    )
    assert response.status_code == 200
    assert response.json() == {"deleted": "faq"}
    assert not (docs1 / "faq").exists()


def test_delete_folder_not_empty(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    subdir = docs1 / "faq"
    subdir.mkdir()
    (subdir / "doc.txt").write_text("content")
    (subdir / "sub").mkdir()
    (subdir / "sub" / "nested.txt").write_text("nested")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    os.symlink(outside, subdir / "link.txt")
    response = client.delete(
        "/api/admin/rag/1/folders", headers=AUTH, params={"path": "faq"}
    )
    assert response.status_code == 200
    assert response.json() == {"deleted": "faq"}
    assert not (docs1 / "faq").exists()
    assert outside.exists()
    assert outside.read_text() == "outside"


def test_delete_folder_not_found(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/1/folders", headers=AUTH, params={"path": "missing"}
    )
    assert response.status_code == 404


def test_delete_folder_is_file(tmp_path, monkeypatch):
    docs1 = _setup_dirs(tmp_path, monkeypatch)
    (docs1 / "doc.txt").write_text("content")
    response = client.delete(
        "/api/admin/rag/1/folders", headers=AUTH, params={"path": "doc.txt"}
    )
    assert response.status_code == 400
    assert (docs1 / "doc.txt").exists()


def test_delete_folder_traversal(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/1/folders", headers=AUTH, params={"path": "../outside"}
    )
    assert response.status_code == 400


def test_delete_folder_shared_profile(tmp_path, monkeypatch):
    _setup_dirs(tmp_path, monkeypatch)
    response = client.delete(
        "/api/admin/rag/2/folders", headers=AUTH, params={"path": "faq"}
    )
    assert response.status_code == 403


# --- ERROR MAPPING ---


def test_context_unavailable_maps_to_503_without_error_log(monkeypatch, caplog):
    """Pin the mapping order in ``_rag_admin_errors``.

    ``ContextUnavailableError`` is a ``RuntimeError`` subclass: it must be
    caught by the admin mapping (503, fixed message) before
    ``storage_errors()`` sees it and turns it into a logged 500.
    """

    def unavailable(*args, **kwargs):
        raise rag_admin.ContextUnavailableError("Profile has no RAG context.")

    monkeypatch.setattr(rag_admin, "get_reindex_status", unavailable)
    caplog.set_level(logging.ERROR)
    response = client.get("/api/admin/rag/1/reindex/status", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["detail"] == "RAG context unavailable."
    assert caplog.records == []
