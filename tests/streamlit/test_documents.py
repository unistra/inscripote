from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client


# --- Documents RAG ---


def test_documents_single_profile(
    app: AppTest, monkeypatch: pytest.MonkeyPatch, profile_data
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    profile_data["profiles"][1]["is_active"] = False
    profile_data["required_profile_ids"] = [1]
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    # Pas de segmented control quand un seul profil
    assert len(at.segmented_control) == 0
    assert len(at.selectbox(key="rag_profil_v2").options) == 1
    assert len(at.dataframe) == 1
    assert at.selectbox(key="folder_select_1").value == "/"


def test_documents_two_profiles(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setenv("RAG_DOCS_DIR_2", "./documents2")
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    # Segmented control présent quand deux profils
    assert len(at.selectbox(key="rag_profil_v2").options) == 2
    assert len(at.dataframe) == 1


def test_documents_page_profile1(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc1.pdf", "size": 1000, "is_dir": False},
                {"name": "doc2.txt", "size": 500, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_documents_page_with_subdirectory(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc1.pdf", "size": 1000, "is_dir": False},
                {"name": "faq", "size": 0, "is_dir": True},
                {"name": "faq/aide.txt", "size": 500, "is_dir": False},
                {"name": "guides", "size": 0, "is_dir": True},
                {"name": "guides/accueil", "size": 0, "is_dir": True},
                {"name": "guides/accueil/bienvenue.md", "size": 300, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_documents_display_names_with_subdirectories(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [
                {"name": "doc.pdf", "size": 1000, "is_dir": False},
                {"name": "faq", "size": 0, "is_dir": True},
                {"name": "faq/doc.pdf", "size": 500, "is_dir": False},
                {"name": "guides", "size": 0, "is_dir": True},
                {"name": "guides/doc.pdf", "size": 600, "is_dir": False},
            ],
            "shared": False,
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception

    df = at.dataframe[0].value
    assert df["name"].tolist() == ["doc.pdf", "faq/doc.pdf", "guides/doc.pdf"]

    at.selectbox(key="folder_select_1").set_value("faq").run()
    df_faq = at.dataframe[0].value
    assert df_faq["name"].tolist() == ["doc.pdf"]

    at.selectbox(key="folder_select_1").set_value("guides").run()
    df_guides = at.dataframe[0].value
    assert df_guides["name"].tolist() == ["doc.pdf"]

    # Fichiers homonymes dans des sous-dossiers différents :
    # la racine affiche le chemin relatif pour les distinguer.
    from ui.document_paths import display_name

    assert display_name("doc.pdf", "/") == "doc.pdf"
    assert display_name("faq/doc.pdf", "/") == "faq/doc.pdf"
    assert display_name("guides/doc.pdf", "/") == "guides/doc.pdf"
    assert display_name("faq/doc.pdf", "faq") == "doc.pdf"
    assert display_name("guides/doc.pdf", "guides") == "doc.pdf"
    assert (
        display_name("guides/accueil/bienvenue.md", "guides") == "accueil/bienvenue.md"
    )


@pytest.mark.parametrize("profile_id", [1, 2])
def test_documents_repeated_parent_child_selection_with_active_filter(
    document_upload_page, profile_data, monkeypatch, profile_id
):
    at, upload = document_upload_page
    parent = "Test Prof 1"
    child = f"{parent}/Test 2 Prof 1"
    documents = [
        {"name": parent, "size": 0, "is_dir": True},
        {"name": child, "size": 0, "is_dir": True},
        {"name": "Vide", "size": 0, "is_dir": True},
    ] + [
        {"name": name, "size": 12, "is_dir": False}
        for name in (
            "root-guide.md",
            f"{parent}/parent-guide.md",
            f"{parent}/parent-note.txt",
            f"{child}/child-guide.md",
            f"{child}/child-note.txt",
            "Test Prof 10/other-guide.md",
        )
    ]
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    listing = Mock(return_value={"documents": documents, "shared": profile_id == 2})
    monkeypatch.setattr(api_client, "list_documents", listing)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value(str(profile_id)).run()
    expected_by_folder = {
        "": ["root-guide.md"],
        "/": [
            "root-guide.md",
            f"{parent}/parent-guide.md",
            f"{parent}/parent-note.txt",
            f"{child}/child-guide.md",
            f"{child}/child-note.txt",
            "Test Prof 10/other-guide.md",
        ],
        parent: [
            "parent-guide.md",
            "parent-note.txt",
            "Test 2 Prof 1/child-guide.md",
            "Test 2 Prof 1/child-note.txt",
        ],
        child: ["child-guide.md", "child-note.txt"],
        "Vide": [],
    }
    for search in ("", "guide", "note", "absent", "GUIDE", ""):
        at.text_input(key=f"search_{profile_id}").set_value(search).run()
        for folder in (
            parent,
            child,
            "",
            parent,
            child,
            "/",
            "",
            "Vide",
            parent,
            child,
        ):
            at.selectbox(key=f"folder_select_{profile_id}").set_value(folder).run()
            assert not at.exception
            assert at.selectbox(key=f"folder_select_{profile_id}").value == folder
            assert at.text_input(key=f"search_{profile_id}").value == search
            expected = [
                name
                for name in expected_by_folder[folder]
                if search.lower() in name.lower()
            ]
            actual = at.dataframe[0].value["name"].tolist() if at.dataframe else []
            assert actual == expected
    listing.assert_called_with(str(profile_id))
    upload.assert_not_called()


@pytest.mark.parametrize("folder", ["/", ""])
def test_documents_root_upload_uses_main_folder_selection(
    document_upload_page, folder, monkeypatch
):
    at, upload = document_upload_page
    create_folder = Mock()
    monkeypatch.setattr(api_client, "create_folder", create_folder)
    at.selectbox(key="folder_select_1").set_value(folder).run()
    assert not any(button.key == "btn_del_folder_1" for button in at.button)
    assert (
        at.selectbox(key="folder_select_1").options.count("Documents sans dossier") == 1
    )
    _run_add_dialog(at)
    assert not any(item.label == "Dossier (optionnel)" for item in at.text_input)
    assert any(item.value == "Destination : (racine)" for item in at.caption)
    at.file_uploader(key="upload_add_1").set_value(
        [("one.md", b"One", "text/markdown"), ("two.txt", b"Two", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "one.md", b"One"),
        call("1", "two.txt", b"Two"),
    ]
    create_folder.assert_not_called()


def test_documents_folder_and_filter_follow_profile_and_corpus_navigation(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def documents(profile_id, **kwargs):
        owner = 2 if profile_id == "2" and kwargs.get("scope") == "own" else 1
        return {
            "documents": [
                {"name": f"parent/owner-{owner}-guide.md", "size": 8},
                {"name": f"parent/child/owner-{owner}-guide.md", "size": 8},
            ],
            "shared": profile_id == "2" and owner == 1,
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    for _ in range(3):
        for profile_id in ("1", "2", "1", "2"):
            at.selectbox(key="rag_profil_v2").set_value(profile_id).run()
            modes = (False, True, False) if profile_id == "2" else (False,)
            for managing_own in modes:
                if (
                    at.session_state.get(f"rag_manage_own_{profile_id}", False)
                    != managing_own
                ):
                    at.button(key=f"rag_manage_own_button_{profile_id}").click().run()
                at.text_input(key=f"search_{profile_id}").set_value("guide").run()
                owner = 2 if managing_own else 1
                for folder, expected in (
                    (
                        "parent",
                        [f"owner-{owner}-guide.md", f"child/owner-{owner}-guide.md"],
                    ),
                    ("parent/child", [f"owner-{owner}-guide.md"]),
                    (
                        "parent",
                        [f"owner-{owner}-guide.md", f"child/owner-{owner}-guide.md"],
                    ),
                ):
                    at.selectbox(key=f"folder_select_{profile_id}").set_value(
                        folder
                    ).run()
                    assert not at.exception
                    assert at.dataframe[0].value["name"].tolist() == expected
    upload.assert_not_called()
    changed.assert_not_called()


def test_documents_empty_state(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "new_table": None,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert at.info
    assert any("Aucun document" in i.value for i in at.info)


@pytest.fixture
def document_upload_page(app, monkeypatch):
    monkeypatch.setenv("RAG_DOCS_DIR_2", "./documents2")
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    monkeypatch.setattr(
        api_client, "list_documents", lambda profil: {"documents": [], "shared": False}
    )
    monkeypatch.setattr(
        api_client, "get_reindex_status", lambda profil, **kwargs: {"status": "IDLE"}
    )
    upload = Mock(spec=api_client.add_document, return_value={"name": "guide.txt"})
    monkeypatch.setattr(api_client, "add_document", upload)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    return at, upload


def _run_add_dialog(at, profil="1"):
    # AppTest reruns the whole page; use the real opening button to render the dialog.
    at.button(key=f"btn_open_add_{profil}").click().run()


def _select_upload_folder(at, monkeypatch, folder, profil="1"):
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda *args, **kwargs: {
            "documents": [{"name": folder, "size": 0, "is_dir": True}],
            "shared": False,
        },
    )
    at.run()
    at.selectbox(key=f"folder_select_{profil}").set_value(folder).run()


def _assert_document_notice_position(at, profil):
    elements = list(at.main)
    add_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"btn_open_add_{profil}"
    )
    notice_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"rag_upload_notice_{profil}"
    )
    reindex_position = next(
        i
        for i, node in enumerate(elements)
        if getattr(node, "key", None) == f"rag_reindex_controls_{profil}"
    )
    assert add_position < notice_position < reindex_position
    assert len(at.container(key=f"rag_upload_notice_{profil}").success) == 1


def test_documents_add_dialog_opens(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    assert not at.exception
    uploader = at.file_uploader(key="upload_add_1")
    assert uploader.value == []
    assert set(uploader.allowed_type) == {
        ".txt",
        ".md",
        ".rst",
        ".pdf",
        ".docx",
        ".xlsx",
        ".xls",
    }
    assert uploader.accept_multiple_files
    assert uploader.proto.max_upload_size_mb == 10
    assert any(
        "Taille max : 10 Mo par fichier." in caption.value for caption in at.caption
    )
    assert not any(button.key == "btn_add_1" for button in at.button)
    assert not at.success
    assert not at.error
    upload.assert_not_called()


@pytest.mark.parametrize("profil", ["1", "2"])
def test_documents_add_success(document_upload_page, profil):
    at, upload = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    _run_add_dialog(at, profil)
    content = "Inscription été\r\nPièces à fournir.\n".encode()
    at.file_uploader(key=f"upload_add_{profil}").set_value(
        ("guide.txt", content, "text/plain")
    )
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_not_called()
    assert not at.success
    at.button(key=f"btn_add_{profil}").click()
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_called_once_with(profil, "guide.txt", content)
    assert not at.error
    assert [message.value for message in at.success] == [
        "Document 'guide.txt' ajouté. "
        "Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]
    _assert_document_notice_position(at, profil)
    at.run()
    assert not at.exception
    assert not at.success
    upload.assert_called_once_with(profil, "guide.txt", content)


@pytest.mark.parametrize("profil", ["1", "2"])
@pytest.mark.parametrize("operation", ["move", "delete"])
def test_documents_move_and_delete_notices_use_upload_location(
    document_upload_page, monkeypatch, profil, operation
):
    path = Path(__file__).parents[2] / "ui/pages/documents.py"
    corpus_info = {}
    # AppTest cannot click ButtonColumn cells; open the real dialogs from a test button.
    at = AppTest.from_string(
        f"""
import runpy
import streamlit as st
from ui.components.document_actions import _delete_dialog, _move_dialog
st.session_state['backend_rag_mode'] = True
runpy.run_path({str(path)!r})
if st.button('Open document dialog', key='open_test_dialog'):
    if {operation!r} == 'move':
        _move_dialog({profil!r}, 'used', 'faq/guide.txt', ['faq', 'target'], {corpus_info!r})
    else:
        _delete_dialog({profil!r}, 'used', 'faq/guide.txt', {corpus_info!r})
""",
        default_timeout=10,
    )
    mutation = Mock()
    reindex = Mock()
    monkeypatch.setattr(api_client, f"{operation}_document", mutation)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    at.button(key="open_test_dialog").click().run()
    if operation == "move":
        at.selectbox(key=f"move_dest_{profil}").set_value("target")
        at.button(key="open_test_dialog").click().run()
        expected = "Document 'faq/guide.txt' déplacé vers 'target/guide.txt'."
        arguments = (profil, "faq/guide.txt", "target/guide.txt")
    else:
        expected = "Document 'faq/guide.txt' supprimé."
        arguments = (profil, "faq/guide.txt")
    at.button(key=f"btn_{operation}_{profil}").click()
    at.button(key="open_test_dialog").click().run()
    assert not at.exception and not at.error
    mutation.assert_called_once_with(*arguments)
    assert [message.value for message in at.success] == [
        expected
        + " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]
    _assert_document_notice_position(at, profil)
    assert not at.session_state.get("rag_notices")
    at.text_input(key=f"search_{profil}").set_value("guide").run()
    assert not at.exception and not at.success
    mutation.assert_called_once_with(*arguments)
    reindex.assert_not_called()


@pytest.mark.parametrize(
    "profil,managing_own",
    [("1", False), ("2", False), ("2", True)],
    ids=["own-1", "own-2", "own-while-sharing"],
)
@pytest.mark.parametrize("parent", ["/", "existing"])
def test_documents_folder_creation_notice_is_below_folder_frame(
    document_upload_page, profile_data, monkeypatch, profil, managing_own, parent
):
    at, _ = document_upload_page
    if managing_own:
        profile_data["profiles"][1]["rag_context_profile_id"] = 1
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda identity, **kwargs: {
            "documents": [{"name": "existing", "size": 0, "is_dir": True}],
            "shared": managing_own and kwargs.get("scope") != "own",
        },
    )
    creation = Mock(return_value={"path": "new"})
    reindex = Mock()
    monkeypatch.setattr(api_client, "create_folder", creation)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    if managing_own:
        at.button(key=f"rag_manage_own_button_{profil}").click().run()
    at.selectbox(key=f"folder_select_{profil}").set_value(parent).run()
    at.button(key=f"btn_new_folder_{profil}").click().run()
    at.text_input(key=f"folder_name_{profil}").set_value("new")
    at.button(key=f"btn_new_folder_{profil}").click().run()
    at.button(key=f"btn_create_folder_{profil}").click()
    at.button(key=f"btn_new_folder_{profil}").click().run()
    assert not at.exception and not at.error
    path = "new" if parent == "/" else "existing/new"
    creation.assert_called_once_with(
        profil, path, **({"scope": "own"} if managing_own else {})
    )
    assert [item.value for item in at.success] == [f"Dossier '{path}' créé."]
    column = at.get("column")[0]
    frame, confirmation = column.children.values()
    assert frame.proto.flex_container.border
    assert frame.selectbox[0].key == f"folder_select_{profil}"
    assert not frame.success
    assert confirmation is at.success[0]
    assert not at.session_state.get("rag_notices")
    assert not any("réindexation" in item.value.lower() for item in at.success)
    assert not any(
        getattr(child, "key", None) == f"rag_upload_notice_{profil}"
        for child in at.main
    )
    at.text_input(key=f"search_{profil}").set_value("next interaction").run()
    assert not at.exception and not at.success
    creation.assert_called_once()
    reindex.assert_not_called()
    assert profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"] == (
        1 if managing_own else int(profil)
    )


def test_documents_failed_folder_creation_has_no_success_notice(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    creation = Mock(side_effect=api_client.ApiError(409, "Corpus verrouillé."))
    monkeypatch.setattr(api_client, "create_folder", creation)
    at.button(key="btn_new_folder_1").click().run()
    at.text_input(key="folder_name_1").set_value("new")
    at.button(key="btn_new_folder_1").click().run()
    at.button(key="btn_create_folder_1").click()
    at.button(key="btn_new_folder_1").click().run()
    assert not at.exception and not at.success
    assert any(error.value == "Corpus verrouillé." for error in at.error)
    assert not at.session_state.get("rag_notices")
    creation.assert_called_once_with("1", "new")


@pytest.mark.parametrize(
    "profil,managing_own",
    [("1", False), ("2", False), ("2", True)],
    ids=["own-1", "own-2", "own-while-sharing"],
)
@pytest.mark.parametrize("contains_documents", [False, True], ids=["empty", "nested"])
def test_documents_folder_deletion_notices_use_document_location(
    document_upload_page,
    profile_data,
    monkeypatch,
    profil,
    managing_own,
    contains_documents,
):
    at, _ = document_upload_page
    entries = [
        {"name": "faq", "size": 0, "is_dir": True},
        {"name": "faq/sub", "size": 0, "is_dir": True},
        {"name": "faq_archive/keep.md", "size": 10, "is_dir": False},
    ]
    if contains_documents:
        entries.extend(
            {"name": name, "size": 10, "is_dir": False}
            for name in ("faq/sub/one.md", "faq/sub/two.txt")
        )
    if managing_own:
        profile_data["profiles"][1]["rag_context_profile_id"] = 1
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda identity, **kwargs: {
            "documents": deepcopy(entries),
            "shared": managing_own and kwargs.get("scope") != "own",
        },
    )

    def remove(identity, folder, **kwargs):
        entries[:] = [
            item
            for item in entries
            if item["name"] != folder and not item["name"].startswith(folder + "/")
        ]
        return {"deleted": folder}

    deletion = Mock(side_effect=remove)
    reindex = Mock()
    monkeypatch.setattr(api_client, "delete_folder", deletion)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    if managing_own:
        at.button(key=f"rag_manage_own_button_{profil}").click().run()
    at.selectbox(key=f"folder_select_{profil}").set_value("faq").run()
    at.text_input(key=f"search_{profil}").set_value("not-a-document").run()
    at.button(key=f"btn_del_folder_{profil}").click().run()
    at.button(key=f"btn_delete_folder_{profil}").click()
    at.button(key=f"btn_del_folder_{profil}").click().run()
    assert not at.exception and not at.error
    deletion.assert_called_once_with(
        profil, "faq", **({"scope": "own"} if managing_own else {})
    )
    expected = "Dossier 'faq' supprimé."
    if contains_documents:
        expected += " Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    assert [message.value for message in at.success] == [expected]
    _assert_document_notice_position(at, profil)
    assert not at.session_state.get("rag_notices")
    assert "faq" not in at.selectbox(key=f"folder_select_{profil}").options
    at.text_input(key=f"search_{profil}").set_value("").run()
    assert not at.exception and not at.success
    assert not at.session_state.get("rag_upload_notices")
    reindex.assert_not_called()
    assert profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"] == (
        1 if managing_own else int(profil)
    )


def test_documents_failed_folder_deletion_does_not_queue_success(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    _select_upload_folder(at, monkeypatch, "faq")
    deletion = Mock(side_effect=api_client.ApiError(409, "Corpus verrouillé."))
    reindex = Mock()
    monkeypatch.setattr(api_client, "delete_folder", deletion)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.button(key="btn_del_folder_1").click().run()
    at.button(key="btn_delete_folder_1").click()
    at.button(key="btn_del_folder_1").click().run()
    assert not at.exception and not at.success
    assert any(error.value == "Corpus verrouillé." for error in at.error)
    assert not at.session_state.get("rag_upload_notices")
    assert not at.session_state.get("rag_notices")
    deletion.assert_called_once_with("1", "faq")
    reindex.assert_not_called()


@pytest.mark.parametrize("profil", ["1", "2"])
def test_documents_add_with_folder(document_upload_page, monkeypatch, profil):
    at, upload = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value(profil).run()
    _select_upload_folder(at, monkeypatch, "faq", profil)
    _run_add_dialog(at, profil)
    content = "Content".encode()
    at.file_uploader(key=f"upload_add_{profil}").set_value(
        ("guide.txt", content, "text/plain")
    )
    assert not any(item.label == "Dossier (optionnel)" for item in at.text_input)
    assert any(item.value == "Destination : faq" for item in at.caption)
    _run_add_dialog(at, profil)
    at.button(key=f"btn_add_{profil}").click()
    _run_add_dialog(at, profil)
    assert not at.exception
    upload.assert_called_once_with(profil, "faq/guide.txt", content)
    assert not at.error


@pytest.mark.parametrize(
    "error,message",
    [
        (
            api_client.ApiError(401, "Unauthorized"),
            "Session expirée. Veuillez vous reconnecter.",
        ),
        (api_client.ApiError(409, "Document déjà présent."), "Document déjà présent."),
        (api_client.ApiError(413, "Too large"), "Fichier trop volumineux (max 10 Mo)."),
        (api_client.ApiError(500, "Internal error"), "Erreur : Internal error"),
        (httpx.ConnectError("offline"), "Backend inaccessible."),
    ],
    ids=["unauthorized", "conflict", "too-large", "server-error", "network"],
)
def test_documents_add_error_and_retry(document_upload_page, error, message):
    at, upload = document_upload_page
    upload.side_effect = error
    _run_add_dialog(at)
    content = b"Temporary document"
    at.file_uploader(key="upload_add_1").set_value(("guide.txt", content, "text/plain"))
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "guide.txt", content)
    assert [item.value for item in at.error] == [f"guide.txt : {message}"]
    assert not at.success
    assert not at.session_state.get("rag_notices")
    assert at.file_uploader(key="upload_add_1").value[0].getvalue() == content

    upload.side_effect = None
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "guide.txt", content),
        call("1", "guide.txt", content),
    ]
    assert not at.error
    assert [item.value for item in at.success] == [
        "Document 'guide.txt' ajouté. "
        "Pensez à lancer une réindexation pour mettre à jour la base de connaissance."
    ]


@pytest.mark.parametrize(
    "filename,folders,expected_options,expected_index",
    [
        ("faq/doc.txt", ["faq"], ["faq", ""], 0),
        ("faq/guides/doc.txt", ["faq", "faq/guides"], ["faq", "faq/guides", ""], 1),
        ("doc.txt", ["faq"], ["faq", ""], 1),
        ("faq/doc.txt", ["faq", "other"], ["other", "faq", ""], 1),
    ],
    ids=["subfolder", "nested", "root", "siblings"],
)
def test_documents_move_dialog_options(
    filename, folders, expected_options, expected_index
):
    from ui.document_paths import compute_move_options

    options, default_index = compute_move_options(filename, folders)
    assert options == expected_options
    assert default_index == expected_index


def test_documents_add_rejects_invalid_extension(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        ("guide.exe", b"Not an allowed document", "application/octet-stream")
    )
    _run_add_dialog(at)
    # AppTest bypasses the browser filter; Streamlit rejects the extension on deserialize.
    assert len(at.exception) == 1
    assert "Invalid file extension" in at.exception[0].message
    assert not at.success
    upload.assert_not_called()


def test_documents_add_forbidden_for_shared_profile(document_upload_page, monkeypatch):
    at, upload = document_upload_page
    monkeypatch.setattr(
        api_client, "list_documents", lambda profil: {"documents": [], "shared": True}
    )
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert any(item.value == "Lecture seule" for item in at.caption)
    assert not any(button.key == "btn_open_add_2" for button in at.button)
    assert not at.file_uploader
    upload.assert_not_called()


def test_documents_shared_profile2(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {
            "documents": [{"name": "doc1.pdf", "size": 1000, "is_dir": False}],
            "shared": True,
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert any(item.value == "Lecture seule" for item in at.caption)
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert at.dataframe[0].value["size"].tolist() == ["1000 o"]


def test_reindex_status_running(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "RUNNING",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": None,
            "error": None,
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception


def test_reindex_status_success(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "SUCCESS",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": "2026-10-29T10:01:00",
            "error": None,
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "dirty": False,
            "status": api_client.get_reindex_status(profil),
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert not at.success
    assert "Réindexation terminée avec succès" in at.get("toast")[0].proto.body
    assert at.session_state["rag_reindex"]["1"]["polling"] is False
    assert at.session_state["rag_reindex"]["1"]["last_status"] is not None

    expected = (
        ":material/check_circle: Dernière indexation réussie : 29/10/2026 à 11:01"
    )
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected

    # The notification is transient; the successful result remains visible.
    at.run()
    assert not at.success and not at.get("toast")
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected


def test_reindex_status_failed(app: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil: {"documents": [], "shared": False},
    )
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda profil: {
            "status": "FAILED",
            "started_at": "2026-10-29T10:00:00",
            "finished_at": "2026-10-29T10:01:00",
            "error": "Test error",
            "new_table": "rag_profile_1_reindex_test",
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": api_client.get_reindex_status(profil),
        },
    )
    at = app.run()
    at.text_input[0].set_value("good-token")
    at.button[0].click().run()
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.switch_page("ui/pages/documents.py").run()
    assert not at.exception
    assert at.error
    assert "Réindexation échouée" in at.error[0].value
    assert at.session_state["rag_reindex"]["1"]["polling"] is False
    assert at.session_state["rag_reindex"]["1"]["last_status"] is not None

    # Le message persiste au rerun suivant (reindex_polling est False)
    at.run()
    assert at.error
    assert "Réindexation échouée" in at.error[0].value


def test_documents_use_active_backend_profiles_and_shared_permissions(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["required_profile_ids"] = [1]
    profile_data["profiles"][1]["is_active"] = False
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][0],
            "id": 17,
            "label": "Campus partagé",
            "rag_context_profile_id": 1,
        }
    )
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    documents = Mock(
        return_value={"documents": [{"name": "guide.txt", "size": 10}], "shared": True}
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    at.run()
    assert at.selectbox(key="rag_profil_v2").options == [
        "Profil 1",
        "Campus partagé",
    ]
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    assert not at.exception
    documents.assert_called_with("17")
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert not any(
        button.label
        in ("Ajouter un document", "Lancer la réindexation", "Remplacer", "Supprimer")
        for button in at.button
    )
    upload.assert_not_called()


@pytest.mark.parametrize("owner", [1, 17])
def test_documents_can_associate_a_new_own_or_shared_context(
    document_upload_page, profile_data, monkeypatch, owner
):
    at, _ = document_upload_page
    for profile in profile_data["profiles"]:
        profile["is_active"] = False
    profile_data["profiles"][0]["is_active"] = owner == 1
    profile_data["required_profile_ids"] = [17]
    profile_data["profiles"].append(
        {
            "id": 17,
            "label": "Nouveau",
            "model": "model",
            "system_prompt": "",
            "rag_context_profile_id": None,
            "is_active": True,
        }
    )
    documents = Mock(return_value={"documents": [], "shared": owner != 17})
    monkeypatch.setattr(api_client, "list_documents", documents)

    def update(identity, changes):
        profile_data["profiles"][-1].update(changes)
        return deepcopy(profile_data["profiles"][-1])

    update_call = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", update_call)
    at.run()
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    assert not at.exception
    documents.assert_called_with("17", scope="own")
    update_call.assert_not_called()
    if owner == 17:
        at.radio(key="rag_chat_mode_17").set_value("own").run()
    else:
        at.radio(key="rag_chat_mode_17").set_value("shared").run()
        update_call.assert_not_called()
        at.selectbox(key="rag_context_17").set_value(owner).run()
    assert not at.exception
    update_call.assert_called_once_with(17, {"rag_context_profile_id": owner})
    documents.assert_called_with("17")


def test_documents_keep_reindex_status_per_profile(document_upload_page, monkeypatch):
    at, _ = document_upload_page
    status = Mock(
        side_effect=lambda identity: {
            "status": "SUCCESS" if identity == "1" else "FAILED"
        }
    )
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.session_state["rag_reindex"] = {
        "1": {"triggered": False, "polling": True, "last_status": None}
    }
    at.run()
    assert at.get("toast") and not at.success
    status.reset_mock()
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert not at.success and not at.error
    status.assert_not_called()
    at.session_state["rag_reindex"]["2"]["polling"] = True
    at.run()
    assert any("échouée" in item.value for item in at.error)
    at.selectbox(key="rag_profil_v2").set_value("1").run()
    assert not at.get("toast") and not at.success
    assert not at.error


def test_documents_stop_polling_if_reindex_request_fails(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "trigger_reindex",
        Mock(side_effect=api_client.ApiError(503, "Unavailable")),
    )
    at.button(key="btn_reindex_1").click().run()
    assert not at.exception
    assert at.error
    assert at.session_state["rag_reindex"]["1"]["polling"] is False


def test_documents_become_inaccessible_after_backend_disables_rag(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    documents, status, upload = Mock(), Mock(), Mock()
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(api_client, "add_document", upload)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, True))
    at.run()
    assert not at.exception
    with pytest.raises(ValueError, match="registered"):
        at.switch_page("ui/pages/documents.py")
    documents.assert_not_called()
    status.assert_not_called()
    upload.assert_not_called()


def test_documents_notices_do_not_mix_between_profiles(document_upload_page):
    at, _ = document_upload_page
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    at.session_state["rag_notices"] = {"1": "Document du profil 1 ajouté."}
    at.run()
    assert not at.success
    at.selectbox(key="rag_profil_v2").set_value("1").run()
    assert at.success[0].value == "Document du profil 1 ajouté."
    assert at.session_state["rag_notices"] == {}


def test_documents_restore_corpus_choices_without_duplicate_widget_initialization(
    document_upload_page, profile_data, monkeypatch
):
    from streamlit.elements.lib import policies

    at, _ = document_upload_page
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    warning = Mock(wraps=policies._LOGGER.warning)
    monkeypatch.setattr(policies._LOGGER, "warning", warning)
    update = Mock(side_effect=api_client.ApiError(503, "Unavailable"))
    monkeypatch.setattr(api_client, "update_profile", update)
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    at.run()
    assert not at.exception
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    at.radio(key="rag_chat_mode_1").set_value("own").run()
    assert not at.exception and at.error
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    for identity, owner in (("2", 1), ("1", 2), ("2", 1), ("1", 2)):
        at.selectbox(key="rag_profil_v2").set_value(identity).run()
        assert not at.exception
        assert at.radio(key=f"rag_chat_mode_{identity}").value == "shared"
        assert at.selectbox(key=f"rag_context_{identity}").value == owner
    update.assert_called_once_with(1, {"rag_context_profile_id": 1})
    warning.assert_not_called()


@pytest.mark.parametrize("initial_owner,target", [(1, 2), (2, 1), (2, 17), (None, 2)])
@pytest.mark.parametrize("connection_error", [False, True])
def test_documents_failed_auto_save_restores_backend_selection(
    document_upload_page,
    profile_data,
    monkeypatch,
    initial_owner,
    target,
    connection_error,
):
    at, _ = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = initial_owner
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][1],
            "id": 17,
            "label": "Archive",
            "is_active": True,
        }
    )
    documents = Mock(
        return_value={
            "documents": [{"name": "saved.txt", "size": 8}],
            "shared": initial_owner not in (None, 1),
        }
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    error = (
        httpx.ConnectError("private-diagnostic")
        if connection_error
        else api_client.ApiError(503, "private-diagnostic")
    )
    update = Mock(side_effect=error)
    monkeypatch.setattr(api_client, "update_profile", update)
    at.run()
    documents.reset_mock()
    if target == 1:
        at.radio(key="rag_chat_mode_1").set_value("own").run()
    else:
        if initial_owner in (None, 1):
            at.radio(key="rag_chat_mode_1").set_value("shared").run()
            update.assert_not_called()
        at.selectbox(key="rag_context_1").set_value(target).run()
    assert not at.exception
    update.assert_called_once_with(1, {"rag_context_profile_id": target})
    assert at.error and "private-diagnostic" not in at.error[0].value
    expected_mode = (
        None if initial_owner is None else "own" if initial_owner == 1 else "shared"
    )
    assert at.radio(key="rag_chat_mode_1").value == expected_mode
    if expected_mode == "shared":
        assert at.selectbox(key="rag_context_1").value == initial_owner
    else:
        assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert profile_data["profiles"][0]["rag_context_profile_id"] == initial_owner
    if initial_owner is None:
        documents.assert_called_with("1", scope="own")
    else:
        documents.assert_called_with("1")
    assert at.dataframe[0].value["name"].tolist() == ["saved.txt"]
    assert not at.get("toast")
    at.run()
    assert not at.exception and not at.error
    assert update.call_count == 1


def test_documents_reindex_uses_dynamic_profile_id(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"].append(
        {**profile_data["profiles"][0], "id": 17, "rag_context_profile_id": 17}
    )
    profile_data["max_profiles"] = 3
    events = []
    snapshots = {}

    def launch(identity):
        events.append(("POST", identity))
        snapshots[identity] = {"status": "RUNNING", "new_table": "new-task"}
        return {"status": "RUNNING"}

    def status(identity):
        launched = any(method == "POST" for method, _ in events)
        polls = sum(method == "GET" for method, _ in events)
        events.append(("GET", identity))
        if not launched:
            return {"status": "SUCCESS", "new_table": "previous-task"}
        snapshots[identity] = {
            "status": "RUNNING" if polls == 0 else "SUCCESS",
            "new_table": "new-task",
        }
        return deepcopy(snapshots[identity])

    trigger = Mock(side_effect=launch)
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)
    monkeypatch.setattr(api_client, "get_reindex_status", Mock(side_effect=status))
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda identity, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": deepcopy(snapshots.get(identity, {"status": "IDLE"})),
        },
    )
    at.run()
    at.selectbox(key="rag_profil_v2").set_value("17").run()
    at.button(key="btn_reindex_17").click().run()
    assert not at.exception
    trigger.assert_called_once_with("17")
    assert not at.success
    assert events[:2] == [("POST", "17"), ("GET", "17")]
    at.run()
    assert not at.exception
    assert at.session_state["rag_reindex"]["17"]["last_status"] == {
        "status": "SUCCESS",
        "new_table": "new-task",
    }
    assert at.session_state["rag_reindex"]["1"]["last_status"] is None


def test_documents_administers_own_corpus_without_changing_chat_selection(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    documents = Mock(
        side_effect=lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        }
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    renamed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    monkeypatch.setattr(api_client, "rename_corpus", renamed)
    mutations = [Mock() for _ in range(3)]
    for name, mock in zip(
        ("trigger_reindex", "copy_corpus", "delete_document"), mutations, strict=True
    ):
        monkeypatch.setattr(api_client, name, mock)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception
    assert not any(button.label == "Ajouter un document" for button in at.button)
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    assert len(at.radio) == 1
    header = at.container(key="rag_corpus_header_2")
    layout = header.proto.flex_container
    assert layout.direction == layout.HORIZONTAL
    assert not layout.wrap
    assert layout.justify == layout.JUSTIFY_START
    assert layout.align == layout.ALIGN_CENTER
    assert any(item.value == "Corpus utilisé pour le chat" for item in at.caption)
    selection = at.container(key="rag_corpus_selection_2")
    assert list(header.children.values())[0] is selection
    assert selection.proto.flex_container.border
    assert not selection.button
    assert header.radio[0].key == "rag_chat_mode_2"
    assert header.button[0].label == "Gérer mon corpus"
    assert header.button[0].proto.type == "secondary"
    assert header.button[0].proto.help == (
        "Permet de gérer son propre corpus pendant que le chatbot continue "
        "d'utiliser le corpus partagé sélectionné."
    )
    assert not any(
        button.key in ("rag_initialize_2", "rag_copy_2", "rag_name_save_2")
        for button in at.button
    )
    at.text_input(key="search_2").set_value("guide").run()
    at.button(key="rag_manage_own_button_2").click().run()
    assert not at.exception
    documents.assert_called_with("2", scope="own")
    assert at.button(key="btn_open_add_2")
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    header = at.container(key="rag_corpus_header_2")
    assert any(item.value == "Gestion de mon corpus" for item in at.caption)
    assert header.proto.flex_container.justify == layout.JUSTIFY_START
    selection = at.container(key="rag_corpus_selection_2")
    assert list(header.children.values())[0] is selection
    assert selection.proto.flex_container.border
    assert not selection.button
    assert header.radio[0].key == "rag_chat_mode_2"
    assert header.button[0].label == "Revenir au corpus partagé"
    assert header.button[0].proto.type == "secondary"
    assert len(header.children) == 2
    assert not header.title and not header.header and not header.subheader
    assert at.text_input(key="search_2").value == "guide"
    at.button(key="rag_manage_own_button_2").click().run()
    documents.assert_called_with("2")
    assert not any(button.key == "btn_open_add_2" for button in at.button)
    assert at.text_input(key="search_2").value == "guide"
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    changed.assert_not_called()
    renamed.assert_not_called()
    upload.assert_not_called()
    for mock in mutations:
        mock.assert_not_called()


@pytest.mark.parametrize(
    "mode,owner", [("own", 1), ("shared", 1), ("shared", 2), ("shared", None)]
)
def test_documents_selection_border_contains_only_chat_controls(
    document_upload_page, profile_data, monkeypatch, mode, owner
):
    at, _ = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = owner
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    if at.radio(key="rag_chat_mode_1").value != mode:
        at.radio(key="rag_chat_mode_1").set_value(mode).run()
    assert not at.exception
    selection = at.container(key="rag_corpus_selection_1")
    assert selection.proto.flex_container.border
    assert selection.caption[0].value == "Corpus utilisé pour le chat"
    assert selection.radio[0].key == "rag_chat_mode_1"
    assert not selection.button
    if mode == "shared":
        assert selection.selectbox[0].key == "rag_context_1"
        assert selection.selectbox[0].value == (2 if owner == 2 else None)
    else:
        assert not selection.selectbox
    header = at.container(key="rag_corpus_header_1")
    assert list(header.children.values())[0] is selection
    if owner == 2:
        assert len(header.children) == 2
        assert list(header.children.values())[1].key == "rag_manage_own_button_1"
        assert header.button[0].proto.type == "secondary"
        assert header.button[0].proto.help == (
            "Permet de gérer son propre corpus pendant que le chatbot continue "
            "d'utiliser le corpus partagé sélectionné."
        )
    else:
        assert not header.button
    changed.assert_not_called()
    assert profile_data["profiles"][0]["rag_context_profile_id"] == owner


@pytest.mark.parametrize(
    "maximum,active_ids,choices",
    [(1, {1}, []), (2, {1, 2}, ["Profil 2"]), (4, {1, 2, 17}, ["Profil 2", "Campus"])],
)
def test_documents_shared_choices_only_include_other_active_profiles(
    document_upload_page, profile_data, monkeypatch, maximum, active_ids, choices
):
    at, _ = document_upload_page
    profile_data["max_profiles"] = maximum
    for identity, label in ((17, "Campus"), (18, "Inactive")):
        profile_data["profiles"].append(
            {**profile_data["profiles"][0], "id": identity, "label": label}
        )
    for profile in profile_data["profiles"]:
        profile["is_active"] = profile["id"] in active_ids
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    if maximum == 1:
        assert not at.radio
        assert not any(item.key == "rag_context_1" for item in at.selectbox)
        assert at.button(key="btn_open_add_1")
    else:
        at.radio(key="rag_chat_mode_1").set_value("shared").run()
        assert at.selectbox(key="rag_context_1").options == choices
        assert at.selectbox(key="rag_context_1").value is None
    assert not at.exception
    changed.assert_not_called()


@pytest.mark.parametrize("saved_owner", [None, 1, 2])
def test_documents_single_profile_manages_own_corpus_without_changing_association(
    document_upload_page, profile_data, monkeypatch, saved_owner
):
    at, upload = document_upload_page
    profile_data["max_profiles"] = 1
    profile_data["profiles"][0]["rag_context_profile_id"] = saved_owner
    profile_data["profiles"][1]["is_active"] = False
    documents = Mock(
        return_value={"documents": [{"name": "own.md", "size": 12}], "shared": False}
    )
    monkeypatch.setattr(api_client, "list_documents", documents)
    changed = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    assert not at.exception
    assert at.selectbox(key="rag_profil_v2").options == ["Profil 1"]
    assert not at.radio
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert not any(item.key == "rag_manage_own_button_1" for item in at.button)
    assert not any(item.value == "Corpus utilisé pour le chat" for item in at.caption)
    assert at.button(key="btn_open_add_1")
    assert at.button(key="btn_reindex_1")
    documents.assert_called_with("1", **({} if saved_owner == 1 else {"scope": "own"}))
    assert at.dataframe[0].value["name"].tolist() == ["own.md"]
    at.run()
    assert not at.exception
    assert profile_data["profiles"][0]["rag_context_profile_id"] == saved_owner
    changed.assert_not_called()
    upload.assert_not_called()


def test_documents_shared_choices_follow_owner_activation(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {"documents": [], "shared": False},
    )
    profile_data["profiles"].append(
        {
            **profile_data["profiles"][0],
            "id": 17,
            "label": "Archive",
            "is_active": False,
            "rag_context_profile_id": 2,
        }
    )

    def update(identity, changes):
        profile_data["profiles"][0].update(changes)
        return deepcopy(profile_data["profiles"][0])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.run()
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2"]
    changed.assert_not_called()
    profile_data["max_profiles"] = 3
    profile_data["profiles"][2]["is_active"] = True
    at.run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2", "Archive"]
    at.selectbox(key="rag_context_1").set_value(17).run()
    assert not at.exception
    changed.assert_called_once_with(1, {"rag_context_profile_id": 17})
    assert profile_data["profiles"][2]["rag_context_profile_id"] == 2
    assert at.text_input(key="search_1").value == ""
    profile_data["max_profiles"] = 1
    for profile in profile_data["profiles"][1:]:
        profile["is_active"] = False
    at.run()
    assert not at.exception
    assert not at.radio
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 17
    assert at.button(key="btn_open_add_1")
    profile_data["max_profiles"] = 3
    for profile in profile_data["profiles"][1:]:
        profile["is_active"] = True
    at.run()
    assert not at.exception
    assert at.selectbox(key="rag_context_1").options == ["Profil 2", "Archive"]
    assert at.selectbox(key="rag_context_1").value == 17
    assert changed.call_count == 1


def test_documents_polls_copy_without_exposing_partial_files(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    copying = {"active": False, "started": False}

    def documents(profil, **kwargs):
        if copying["active"]:
            raise api_client.ApiError(
                409, "Corpus copy is incomplete; retry after recovery."
            )
        return {"documents": [{"name": "copied.txt", "size": 8}], "shared": False}

    def copy(*args):
        copying.update(active=True, started=True)
        return {"status": "RUNNING"}

    def status(*args, **kwargs):
        return {
            "status": "RUNNING" if copying["active"] else "SUCCESS",
            "operation": "copy",
            "phase": "COPYING" if copying["active"] else "COMPLETE",
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "copy_corpus", copy)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": copying["started"],
            "indexed": copying["started"] and not copying["active"],
            "shared": False,
            "status": status() if copying["started"] else {"status": "IDLE"},
        },
    )
    at.run()
    at.selectbox(key="rag_copy_source_1").set_value(2).run()
    at.button(key="rag_copy_1").click().run()
    assert not at.exception and not at.error
    assert copying["started"]
    assert not at.dataframe
    assert at.session_state["rag_reindex"]["1"]["polling"]
    copying["active"] = False
    at.run()
    assert not at.exception
    assert at.dataframe[0].value["name"].tolist() == ["copied.txt"]
    assert not at.session_state["rag_reindex"]["1"]["polling"]


def test_documents_multiple_uploads_keep_selection_and_allow_individual_removal(
    document_upload_page,
    monkeypatch,
):
    at, upload = document_upload_page
    _select_upload_folder(at, monkeypatch, "guides/accueil/etrangers")
    _run_add_dialog(at)
    first = ("first.txt", b"First", "text/plain")
    removed = ("removed.md", b"Removed", "text/markdown")
    last = ("last.pdf", b"Last", "application/pdf")
    at.file_uploader(key="upload_add_1").set_value([first, removed])
    _run_add_dialog(at)
    assert [file.name for file in at.file_uploader(key="upload_add_1").value] == [
        "first.txt",
        "removed.md",
    ]
    # Browser additions and removals submit the updated native widget list.
    at.file_uploader(key="upload_add_1").set_value([first, removed, last])
    _run_add_dialog(at)
    assert [file.name for file in at.file_uploader(key="upload_add_1").value] == [
        "first.txt",
        "removed.md",
        "last.pdf",
    ]
    at.file_uploader(key="upload_add_1").set_value([first, last])
    _run_add_dialog(at)
    upload.assert_not_called()
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    assert upload.call_args_list == [
        call("1", "guides/accueil/etrangers/first.txt", b"First"),
        call("1", "guides/accueil/etrangers/last.pdf", b"Last"),
    ]
    assert len(at.success) == 2
    assert "first.txt" in at.success[0].value
    assert "last.pdf" in at.success[1].value
    assert "removed.md" not in " ".join(item.value for item in at.success)


def test_documents_partial_upload_retries_only_failed_files(document_upload_page):
    at, upload = document_upload_page

    def add(profil, path, content):
        if path.endswith("second.txt"):
            raise api_client.ApiError(409, "Ce document existe déjà.")
        return {"name": path}

    upload.side_effect = add
    _run_add_dialog(at)
    files = [
        (name, name.encode(), "text/plain")
        for name in ("first.txt", "second.txt", "third.txt")
    ]
    at.file_uploader(key="upload_add_1").set_value(files)
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert len(at.success) == 2 and len(at.error) == 1
    assert at.error[0].value == "second.txt : Ce document existe déjà."
    assert len(at.file_uploader(key="upload_add_1").value) == 3
    assert upload.call_count == 3
    upload.side_effect = None
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    assert upload.call_args_list == [
        call("1", "first.txt", b"first.txt"),
        call("1", "second.txt", b"second.txt"),
        call("1", "third.txt", b"third.txt"),
        call("1", "second.txt", b"second.txt"),
    ]
    assert len(at.success) == 3


def test_documents_rejects_duplicate_names_in_upload_selection(document_upload_page):
    at, upload = document_upload_page
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        [
            ("guide.txt", b"First source", "text/plain"),
            ("guide.txt", b"Second source", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_not_called()
    assert len(at.error) == 2
    assert all("Retirez les doublons" in item.value for item in at.error)
    at.file_uploader(key="upload_add_1").set_value(
        [("guide.txt", b"Second source", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception and not at.error
    upload.assert_called_once_with("1", "guide.txt", b"Second source")


def test_documents_upload_size_is_checked_per_file(document_upload_page, monkeypatch):
    at, upload = document_upload_page
    monkeypatch.setenv("RAG_MAX_UPLOAD_SIZE_MB", "1")
    at.run()
    _run_add_dialog(at)
    assert at.file_uploader(key="upload_add_1").proto.max_upload_size_mb == 1
    at.file_uploader(key="upload_add_1").set_value(
        [
            ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain"),
            ("small.txt", b"Small", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "small.txt", b"Small")
    assert any(
        "large.txt" in item.value and "max 1 Mo" in item.value for item in at.error
    )
    assert any("small.txt" in item.value for item in at.success)
    at.button(key="upload_done_1").click()
    _run_add_dialog(at)
    assert not at.exception
    assert any("small.txt" in item.value for item in at.success)
    upload.assert_called_once_with("1", "small.txt", b"Small")


def test_documents_multiple_uploads_use_own_corpus_scope(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        },
    )
    at.run()
    at.button(key="rag_manage_own_button_1").click().run()
    _select_upload_folder(at, monkeypatch, "nested/folder")
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1_own").set_value(
        [
            ("one.txt", b"One", "text/plain"),
            ("two.txt", b"Two", "text/plain"),
        ]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1_own").click()
    _run_add_dialog(at)
    assert not at.exception
    assert upload.call_args_list == [
        call("1", "nested/folder/one.txt", b"One", scope="own"),
        call("1", "nested/folder/two.txt", b"Two", scope="own"),
    ]
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 2


@pytest.mark.parametrize(
    "initialized,indexed,status,documents,expected",
    [
        (False, False, "IDLE", [], "Créez d’abord votre corpus"),
        (True, False, "IDLE", [], "Il est créé et vide"),
        (
            True,
            False,
            "IDLE",
            [{"name": "guide.txt", "size": 5}],
            "Aucun index disponible",
        ),
        (
            True,
            True,
            "IDLE",
            [{"name": "guide.txt", "size": 5}],
            "Index disponible",
        ),
        (True, False, "RUNNING", [{"name": "guide.txt", "size": 5}], "Démarrée le"),
        (
            True,
            False,
            "FAILED",
            [{"name": "guide.txt", "size": 5}],
            "Réindexation échouée",
        ),
    ],
)
def test_documents_corpus_states_are_consistent(
    document_upload_page, monkeypatch, initialized, indexed, status, documents, expected
):
    at, _ = document_upload_page
    info = {
        "initialized": initialized,
        "indexed": indexed,
        "shared": False,
        "status": {
            "status": status,
            "started_at": "2026-11-12",
            "error": "Simulated indexing error" if status == "FAILED" else None,
        },
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda profil, **kwargs: info)
    listing = Mock(return_value={"documents": documents, "shared": False})
    monkeypatch.setattr(api_client, "list_documents", listing)
    monkeypatch.setattr(
        api_client, "get_reindex_status", lambda profil, **kwargs: info["status"]
    )
    at.run()
    assert not at.exception
    messages = [
        item.value for elements in (at.info, at.caption, at.error) for item in elements
    ]
    assert any(expected in message for message in messages)
    if not initialized:
        assert at.button(key="rag_initialize_1").label == "Créer un corpus vide"
        assert not any(
            button.key in ("btn_open_add_1", "btn_new_folder_1") for button in at.button
        )
        listing.assert_not_called()
    else:
        assert not any(button.key == "rag_initialize_1" for button in at.button)
    if status == "RUNNING":
        assert at.button(key="btn_reindex_1").disabled
        assert not any(
            button.key in ("btn_open_add_1", "btn_new_folder_1") for button in at.button
        )


def test_documents_create_empty_corpus_then_show_document_actions(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    info = {
        "initialized": False,
        "indexed": False,
        "shared": False,
        "status": {"status": "IDLE"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda profil, **kwargs: info)

    def initialize(profil):
        info["initialized"] = True
        return {"initialized": True}

    created = Mock(side_effect=initialize)
    monkeypatch.setattr(api_client, "initialize_corpus", created)
    at.run()
    assert not at.error and not at.exception
    at.button(key="rag_initialize_1").click().run()
    assert not at.exception and not at.error
    created.assert_called_once_with("1")
    assert any("Corpus vide créé" in item.value for item in at.success)
    assert not any(button.key == "rag_initialize_1" for button in at.button)
    assert at.button(key="btn_open_add_1")
    assert at.button(key="btn_new_folder_1")


def test_documents_copy_own_corpus_without_changing_chat_selection(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def info(profil, **kwargs):
        own = kwargs.get("scope") == "own"
        return {
            "initialized": not own,
            "indexed": not own,
            "shared": not own,
            "status": {"status": "IDLE"},
        }

    monkeypatch.setattr(api_client, "get_corpus_info", info)
    documents = Mock(return_value={"documents": [], "shared": True})
    monkeypatch.setattr(api_client, "list_documents", documents)
    copied = Mock(return_value={"status": "RUNNING"})
    changed = Mock()
    monkeypatch.setattr(api_client, "copy_corpus", copied)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception and not at.error
    assert not any(button.key == "rag_copy_2" for button in at.button)
    at.button(key="rag_manage_own_button_2").click().run()
    documents.reset_mock()
    assert at.button(key="rag_initialize_2")
    assert at.selectbox(key="rag_copy_source_2").options == ["Profil 1"]
    at.selectbox(key="rag_copy_source_2").set_value(1).run()
    assert not any(item.label == "Nom de la copie" for item in at.text_input)
    copied.assert_not_called()
    at.button(key="rag_copy_2").click().run()
    assert not at.exception and not at.error
    copied.assert_called_once_with("2", 1, "Profil 2")
    assert at.radio(key="rag_chat_mode_2").value == "shared"
    assert at.selectbox(key="rag_context_2").value == 1
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    documents.assert_not_called()
    changed.assert_not_called()


def test_documents_use_profile_names_and_hide_custom_corpus_names(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    original = api_client.list_corpora()
    for item in original["corpora"]:
        item["display_name"] = "Existing custom name"
    monkeypatch.setattr(api_client, "list_corpora", lambda: deepcopy(original))
    renamed = Mock()
    monkeypatch.setattr(api_client, "rename_corpus", renamed)
    at.run()
    assert not at.exception
    assert not any(item.label == "Nom du corpus" for item in at.text_input)
    assert not any(button.key == "rag_name_save_1" for button in at.button)
    assert not any(item.key == "rag_context_1" for item in at.selectbox)
    assert not any(item.value == "Mon corpus" for item in at.subheader)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    assert at.selectbox(key="rag_context_1").options == ["Profil 2"]
    assert at.selectbox(key="rag_context_1").value is None
    assert not at.dataframe
    assert len(at.radio) == 1
    assert "Existing custom name" not in str(at)
    renamed.assert_not_called()


def test_documents_automatically_save_shared_owner_and_refresh_documents(
    document_upload_page, profile_data, monkeypatch
):
    at, upload = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def documents(profil, **kwargs):
        owner = (
            int(profil)
            if kwargs.get("scope") == "own"
            else profile_data["profiles"][int(profil) - 1]["rag_context_profile_id"]
        )
        return {
            "documents": [{"name": f"owner-{owner}.txt", "size": 8}],
            "shared": owner != int(profil),
        }

    listing = Mock(side_effect=documents)
    monkeypatch.setattr(api_client, "list_documents", listing)

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "update_profile", changed)
    mutations = [Mock() for _ in range(4)]
    for name, mock in zip(
        ("trigger_reindex", "delete_document", "copy_corpus", "initialize_corpus"),
        mutations,
        strict=True,
    ):
        monkeypatch.setattr(api_client, name, mock)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    changed.assert_not_called()
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 1
    assert at.selectbox(key="rag_context_1").value is None
    assert not any(button.label == "Confirmer le changement" for button in at.button)
    assert not any("Confirmez pour changer" in item.value for item in at.caption)
    listing.reset_mock()
    at.selectbox(key="rag_context_1").set_value(2).run()
    assert not at.exception
    changed.assert_called_once_with(1, {"rag_context_profile_id": 2})
    listing.assert_called_once_with("1")
    assert at.dataframe[0].value["name"].tolist() == ["owner-2.txt"]
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert not any(
        button.key
        in (
            "btn_open_add_1",
            "btn_new_folder_1",
            "btn_reindex_1",
            "rag_copy_1",
            "rag_initialize_1",
        )
        for button in at.button
    )
    assert at.get("toast")[0].proto.body == "Corpus utilisé pour le chat enregistré."
    assert profile_data["profiles"][0]["rag_context_profile_id"] == 2
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 1
    at.run()
    assert not at.get("toast")
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    changed.assert_called_once()
    upload.assert_not_called()
    for mock in mutations:
        mock.assert_not_called()


def test_documents_automatically_save_own_corpus(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1
    documents = Mock(return_value={"documents": [], "shared": False})

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    at.radio(key="rag_chat_mode_2").set_value("own").run()
    assert not at.exception
    changed.assert_called_once_with(2, {"rag_context_profile_id": 2})
    documents.assert_called_with("2")
    assert at.button(key="btn_open_add_2")
    assert not any(button.key == "rag_manage_own_button_2" for button in at.button)
    assert not any(item.key == "rag_context_2" for item in at.selectbox)
    assert profile_data["profiles"][1]["rag_context_profile_id"] == 2
    assert at.get("toast")
    at.run()
    assert not at.get("toast")
    changed.assert_called_once()
    at.radio(key="rag_chat_mode_2").set_value("shared").run()
    assert at.selectbox(key="rag_context_2").value is None
    assert not any(button.key == "rag_manage_own_button_2" for button in at.button)
    changed.assert_called_once()
    at.radio(key="rag_chat_mode_2").set_value("own").run()
    assert not at.exception
    changed.assert_called_once()


@pytest.mark.parametrize("target_owner", [1, 2])
@pytest.mark.parametrize("lost_response", [False, True])
def test_documents_auto_save_persists_in_sqlite_after_new_session(
    config_db, monkeypatch, target_owner, lost_response
):
    from db import config_store
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routes.profiles_admin import profiles_admin_router

    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("MAX_PROFILES", "2")
    config_store.update_configs(
        {"MODEL": "primary-model", "MODEL_2": "secondary-model"}
    )
    config_store.update_profile(1, {"rag_context_profile_id": 3 - target_owner})
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    monkeypatch.setattr(
        api_client,
        "list_corpora",
        lambda: {
            "corpora": [
                {"owner_profile_id": profile.id, "owner_label": profile.label}
                for profile in config_store.list_profiles()
            ]
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": {"status": "IDLE"},
        },
    )

    def documents(profil, **kwargs):
        owner = config_store.get_profile(int(profil)).rag_context_profile_id
        return {
            "documents": [{"name": f"owner-{owner}.txt", "size": 8}],
            "shared": owner != int(profil),
        }

    monkeypatch.setattr(api_client, "list_documents", documents)
    mutations = [Mock() for _ in range(3)]
    for name, mock in zip(
        ("trigger_reindex", "delete_document", "copy_corpus"), mutations, strict=True
    ):
        monkeypatch.setattr(api_client, name, mock)

    def open_documents():
        page = AppTest.from_file(
            Path(__file__).parents[2] / "streamlit_app.py", default_timeout=10
        ).run()
        page.text_input[0].set_value("ui-test-token")
        page.button[0].click().run()
        page.switch_page("ui/pages/documents.py").run()
        assert not page.exception
        return page

    backend_app = FastAPI()
    backend_app.include_router(profiles_admin_router)
    writes = []
    with TestClient(backend_app) as backend:

        def handle(request):
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            response = backend.request(
                request.method,
                request.url.path,
                content=request.content,
                headers=dict(request.headers),
            )
            if request.method != "GET":
                writes.append((request.method, request.url.path))
                if lost_response:
                    assert response.status_code == 200
                    raise httpx.ReadTimeout("Simulated lost response after commit")
            return httpx.Response(response.status_code, json=response.json())

        with httpx.Client(
            base_url="http://backend.test", transport=httpx.MockTransport(handle)
        ) as transport:
            monkeypatch.setattr(api_client, "_get_client", lambda: transport)
            at = open_documents()
            if target_owner == 1:
                at.radio(key="rag_chat_mode_1").set_value("own").run()
            else:
                at.radio(key="rag_chat_mode_1").set_value("shared").run()
                assert writes == []
                at.selectbox(key="rag_context_1").set_value(2).run()
            assert not at.exception
            assert bool(at.error) == lost_response
            assert bool(at.get("toast")) != lost_response
            assert config_store.get_profile(1).rag_context_profile_id == target_owner
            expected_mode = "own" if target_owner == 1 else "shared"
            assert at.radio(key="rag_chat_mode_1").value == expected_mode
            if target_owner == 2:
                assert at.selectbox(key="rag_context_1").value == 2
            assert at.dataframe[0].value["name"].tolist() == [
                f"owner-{target_owner}.txt"
            ]
            reloaded = open_documents()
            assert not reloaded.error and not reloaded.get("toast")
            assert reloaded.radio(key="rag_chat_mode_1").value == expected_mode
            if target_owner == 2:
                assert reloaded.selectbox(key="rag_context_1").value == 2
            assert reloaded.dataframe[0].value["name"].tolist() == [
                f"owner-{target_owner}.txt"
            ]
            assert config_store.get_profile(1).rag_context_profile_id == target_owner
    assert writes == [("PATCH", "/api/admin/profiles/1")]
    for mock in mutations:
        mock.assert_not_called()


def test_documents_missing_shared_corpus_has_no_creation_controls(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {"initialized": False, "status": {"status": "IDLE"}},
    )
    listing = Mock()

    def update(identity, changes):
        profile_data["profiles"][identity - 1].update(changes)
        return deepcopy(profile_data["profiles"][identity - 1])

    changed = Mock(side_effect=update)
    monkeypatch.setattr(api_client, "list_documents", listing)
    monkeypatch.setattr(api_client, "update_profile", changed)
    at.radio(key="rag_chat_mode_1").set_value("shared").run()
    at.selectbox(key="rag_context_1").set_value(2).run()
    assert not at.exception
    assert any("pas encore été créé" in item.value for item in at.info)
    assert not any(
        button.key
        in ("rag_initialize_1", "rag_copy_1", "btn_open_add_1", "btn_reindex_1")
        for button in at.button
    )
    listing.assert_not_called()
    changed.assert_called_once_with(1, {"rag_context_profile_id": 2})


@pytest.mark.parametrize(
    "utc,expected",
    [
        ("2026-11-12T17:02:43.123456+00:00", "12/11/2026 à 18:02"),
        ("2026-07-12T16:02:00Z", "12/07/2026 à 18:02"),
        ("2026-03-29T00:30:00+00:00", "29/03/2026 à 01:30"),
        ("2026-03-29T01:30:00+00:00", "29/03/2026 à 03:30"),
        ("2026-10-25T00:30:00Z", "25/10/2026 à 02:30"),
        ("2026-10-25T01:30:00Z", "25/10/2026 à 02:30"),
    ],
)
def test_documents_index_dates_use_paris_time(
    document_upload_page, monkeypatch, utc, expected
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": utc,
        "status": {"status": "SUCCESS"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception and not at.success
    assert any(
        item.value
        == f":material/check_circle: Dernière indexation réussie : {expected}"
        for item in at.caption
    )
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any(utc in item.value for item in at.caption)


def test_documents_upload_invalidates_displayed_success_and_failure_keeps_date(
    document_upload_page, monkeypatch
):
    at, upload = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": "2026-11-12T17:02:00+00:00",
        "status": {"status": "SUCCESS", "finished_at": "2026-11-12T17:02:00+00:00"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))

    def add(*args, **kwargs):
        info["dirty"] = True
        return {"name": "new.md"}

    upload.side_effect = add
    at.run()
    assert not at.success
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1").set_value(
        [("new.md", b"# Nouveau", "text/markdown")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1").click()
    _run_add_dialog(at)
    at.run()
    assert not at.exception and not at.success and not at.get("toast")
    assert any(item.value == "Index disponible" for item in at.caption)
    assert any(
        item.value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
        for item in at.caption
    )
    info["status"] = {
        "status": "FAILED",
        "error": "Corpus non vide, table 'rag_profile_1_reindex_internal' vide",
    }
    at.run()
    assert any("Réindexation échouée" in item.value for item in at.error)
    visible = " ".join(
        item.value for group in (at.caption, at.error, at.info) for item in group
    )
    assert "rag_profile_1_reindex_internal" not in visible
    assert any(
        item.value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
        for item in at.caption
    )
    info["indexed"] = False
    info["last_success_at"] = None
    at.run()
    assert any(item.value == "Aucun index disponible." for item in at.caption)
    assert not any("Dernière indexation" in item.value for item in at.caption)


def test_documents_shared_and_own_status_follow_displayed_corpus(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    profile_data["profiles"][1]["rag_context_profile_id"] = 1

    def info(profil, **kwargs):
        own_second = profil == "2" and kwargs.get("scope") == "own"
        return {
            "initialized": True,
            "indexed": True,
            "dirty": not own_second,
            "last_success_at": "2026-07-12T16:02:00Z"
            if own_second
            else "2026-11-12T17:02:00Z",
            "status": {"status": "SUCCESS"},
        }

    monkeypatch.setattr(api_client, "get_corpus_info", info)
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [{"name": "nested/unindexed.md", "size": 8}],
            "shared": profil == "2" and kwargs.get("scope") != "own",
        },
    )
    changed = Mock()
    reindex = Mock()
    monkeypatch.setattr(api_client, "update_profile", changed)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    at.selectbox(key="rag_profil_v2").set_value("2").run()
    assert not at.exception and not at.success
    assert at.dataframe[0].value["name"].tolist() == ["nested/unindexed.md"]
    assert [list(actions) for actions in at.dataframe[0].value["actions"]] == [[]]
    assert any(item.value == "Index disponible" for item in at.caption)
    assert any("12/11/2026 à 18:02" in item.value for item in at.caption)
    at.button(key="rag_manage_own_button_2").click().run()
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any("Documents modifiés" in item.value for item in at.caption)
    assert any("12/07/2026 à 18:02" in item.value for item in at.caption)
    assert not any("12/11/2026" in item.value for item in at.caption)
    at.selectbox(key="folder_select_2").set_value("nested").run()
    at.button(key="btn_reindex_2").click().run()
    reindex.assert_called_once_with("2", scope="own")
    at.button(key="rag_manage_own_button_2").click().run()
    assert any("12/11/2026 à 18:02" in item.value for item in at.caption)
    assert not any("12/07/2026" in item.value for item in at.caption)
    assert not any(button.key == "btn_reindex_2" for button in at.button)
    changed.assert_not_called()


def test_documents_own_corpus_mutation_and_reindex_stay_on_own_scope(
    document_upload_page, profile_data, monkeypatch
):
    # Chat uses profile 2's corpus while profile 1 manages its own: the upload,
    # the reindex trigger and the status polling must all stay on scope="own".
    at, upload = document_upload_page
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    monkeypatch.setattr(
        api_client,
        "list_documents",
        lambda profil, **kwargs: {
            "documents": [],
            "shared": kwargs.get("scope") != "own",
        },
    )
    reindex = Mock()
    outcome = {"status": "FAILED", "error": "Indexing failed"}
    status = Mock(return_value=outcome)
    monkeypatch.setattr(api_client, "trigger_reindex", reindex)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.run()
    at.button(key="rag_manage_own_button_1").click().run()
    _run_add_dialog(at)
    at.file_uploader(key="upload_add_1_own").set_value(
        [("guide.txt", b"Guide", "text/plain")]
    )
    _run_add_dialog(at)
    at.button(key="btn_add_1_own").click()
    _run_add_dialog(at)
    assert not at.exception
    upload.assert_called_once_with("1", "guide.txt", b"Guide", scope="own")
    at.button(key="btn_reindex_1").click().run()
    reindex.assert_called_once_with("1", scope="own")
    status.assert_called_once_with("1", scope="own")
    reindex_state = at.session_state["rag_reindex"]
    assert reindex_state["1_own"]["last_status"] == outcome
    assert not reindex_state["1_own"]["polling"]
    assert reindex_state["1"]["last_status"] is None


def test_documents_external_owner_change_drops_previous_corpus_polling(
    document_upload_page, profile_data, monkeypatch
):
    at, _ = document_upload_page
    at.session_state["rag_reindex"]["1"].update(
        polling=True, last_status={"status": "FAILED", "error": "old corpus error"}
    )
    profile_data["profiles"][0]["rag_context_profile_id"] = 2
    status = Mock()
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *a, **k: {
            "owner_profile_id": 2,
            "initialized": True,
            "indexed": False,
            "last_success_at": None,
            "status": {"status": "IDLE"},
        },
    )
    monkeypatch.setattr(
        api_client, "list_documents", lambda *a, **k: {"documents": [], "shared": True}
    )
    at.run()
    assert not at.exception and not at.error and not at.success
    assert at.radio(key="rag_chat_mode_1").value == "shared"
    assert at.selectbox(key="rag_context_1").value == 2
    assert not at.session_state["rag_reindex"]["1"]["polling"]
    assert any(item.value == "Aucun index disponible." for item in at.caption)
    assert not any("Dernière indexation" in item.value for item in at.caption)
    status.assert_not_called()


@pytest.mark.parametrize("shape", ["top", "nested", "finished"])
def test_documents_last_success_is_restored_from_api_in_new_session(
    document_upload_page, monkeypatch, shape
):
    at, _ = document_upload_page
    timestamp = "2026-11-12T17:02:12.345678Z"
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "status": {"status": "SUCCESS"},
    }
    if shape == "top":
        info["last_success_at"] = timestamp
    elif shape == "nested":
        info["status"]["last_success_at"] = timestamp
    else:
        info["status"].update(finished_at=timestamp, new_table="published")
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    status = Mock()
    trigger = Mock()
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)
    expected = (
        ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    for page in (
        at,
        AppTest.from_file(
            Path(__file__).parents[2] / "streamlit_app.py", default_timeout=10
        ),
    ):
        if page is not at:
            page.run()
            page.text_input[0].set_value("ui-test-token")
            page.button[0].click().run()
            page.switch_page("ui/pages/documents.py").run()
        else:
            page.run()
        assert not page.exception and not page.error and not page.success
        assert page.container(key="rag_reindex_controls_1").caption[0].value == expected
        assert page.button(key="btn_reindex_1")
        assert [item.value for item in page.caption].count(expected) == 1
        page.run()
        assert page.container(key="rag_reindex_controls_1").caption[0].value == expected
        assert not page.get("toast")
    status.assert_not_called()
    trigger.assert_not_called()


def test_documents_completion_refresh_keeps_success_beside_reindex_button(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": False,
        "dirty": None,
        "last_success_at": None,
        "status": {"status": "IDLE"},
    }
    timestamp = "2026-11-12T17:02:00Z"

    def finish(profil, **kwargs):
        info.update(
            indexed=True,
            dirty=False,
            last_success_at=timestamp,
            status={
                "status": "SUCCESS",
                "finished_at": timestamp,
                "last_success_at": timestamp,
            },
        )
        return deepcopy(info["status"])

    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    status = Mock(side_effect=finish)
    monkeypatch.setattr(api_client, "get_reindex_status", status)
    at.session_state["rag_reindex"]["1"]["polling"] = True
    at.session_state["rag_upload_notices"] = {
        "1": {"messages": ["Obsolete upload reminder"], "last_success_at": None},
        "2": {"messages": ["Other corpus reminder"], "last_success_at": None},
    }
    at.run()
    expected = (
        ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    assert not at.exception and not at.error and not at.success
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected
    assert at.get("toast")
    assert any(item.value == "Index disponible" for item in at.caption)
    assert not any("Aucun index disponible" in item.value for item in at.caption)
    assert not any("réindexation nécessaire" in item.value for item in at.caption)
    assert "1" not in at.session_state["rag_upload_notices"]
    assert "2" in at.session_state["rag_upload_notices"]
    status.assert_called_once_with("1")
    at.run()
    assert at.container(key="rag_reindex_controls_1").caption[0].value == expected
    assert not at.get("toast") and not at.success
    status.assert_called_once()


@pytest.mark.parametrize("phase", ["RUNNING", "FAILED", "IDLE"])
def test_documents_previous_success_remains_visible_for_current_api_phase(
    document_upload_page, monkeypatch, phase
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": True,
        "last_success_at": "2026-11-12T17:02:00Z",
        "status": {
            "status": phase,
            "finished_at": "2026-11-13T12:00:00Z" if phase == "FAILED" else None,
        },
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    monkeypatch.setattr(
        api_client,
        "get_reindex_status",
        lambda *a, **k: {
            **deepcopy(info["status"]),
            "last_success_at": info["last_success_at"],
        },
    )
    at.run()
    assert not at.exception and not at.success
    footer = at.container(key="rag_reindex_controls_1")
    assert (
        footer.caption[0].value
        == ":material/check_circle: Dernière indexation réussie : 12/11/2026 à 18:02"
    )
    assert not any("13/11/2026" in item.value for item in at.caption)
    if phase == "FAILED":
        assert any("Réindexation échouée" in item.value for item in footer.error)
    if phase != "RUNNING":
        assert any(item.value == "Index disponible" for item in at.caption)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("phase", ["SUCCESS", "FAILED"])
def test_documents_index_label_tracks_published_index_without_permanent_reminder(
    document_upload_page, monkeypatch, indexed, phase
):
    at, _ = document_upload_page
    info = {
        "initialized": True,
        "indexed": indexed,
        "dirty": True,
        "status": {"status": phase},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception
    assert any(
        item.value == ("Index disponible" if indexed else "Aucun index disponible.")
        for item in at.caption
    )
    assert not any(
        "réindexation nécessaire" in item.value.lower() for item in at.caption
    )
    assert sum(item.value == "Index disponible" for item in at.caption) == int(indexed)


def test_documents_upload_reminder_is_discarded_if_indexed_before_next_visit(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    at.session_state["rag_upload_notices"] = {
        "1": {
            "messages": ["Old upload reminder"],
            "last_success_at": "2026-11-12T17:02:00Z",
        },
        "2": {"messages": ["Other corpus reminder"], "last_success_at": None},
    }
    at.session_state["rag_notices"] = {"1": "Folder created"}
    info = {
        "initialized": True,
        "indexed": True,
        "dirty": False,
        "last_success_at": "2026-11-13T12:00:00Z",
        "status": {"status": "SUCCESS"},
    }
    monkeypatch.setattr(api_client, "get_corpus_info", lambda *a, **k: deepcopy(info))
    at.run()
    assert not at.exception
    assert [item.value for item in at.success] == ["Folder created"]
    assert "1" not in at.session_state["rag_upload_notices"]
    assert "2" in at.session_state["rag_upload_notices"]
    assert any(
        "Dernière indexation réussie : 13/11/2026 à 13:00" in item.value
        for item in at.caption
    )
    at.run()
    assert not at.success


def test_documents_reports_embedding_detection_failure(
    document_upload_page, monkeypatch
):
    at, _ = document_upload_page
    status = {
        "status": "FAILED",
        "error_code": "embedding_detection_failed",
        "error": "Impossible de détecter la dimension du modèle d’embedding « modèle ».",
    }
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *args, **kwargs: {
            "initialized": True,
            "indexed": True,
            "status": status,
        },
    )
    at.run()
    assert any(status["error"] in error.value for error in at.error)


def test_documents_submit_embedding_for_the_corpus(document_upload_page, monkeypatch):
    at, _ = document_upload_page
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: ["new-embedder"])
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda *_args, **_kwargs: {
            "owner_profile_id": 1,
            "initialized": True,
            "indexed": True,
            "active_embedding": {"model": "current", "dimensions": 8},
            "next_embedding": {"model": "pending"},
            "status": {"status": "IDLE"},
        },
    )
    trigger = Mock(side_effect=api_client.ApiError(503, "Unavailable"))
    monkeypatch.setattr(api_client, "trigger_reindex", trigger)

    at.run()
    assert any(
        "Index actif · current · 8 dimensions" == item.value for item in at.caption
    )
    selector = at.selectbox(key="rag_embedding_model_1")
    assert selector.options == ["pending", "new-embedder"]
    assert selector.value == "pending"
    selector.set_value("new-embedder").run()
    assert "rag_embedding_dimensions_1" not in [
        widget.key for widget in at.number_input
    ]
    at.button(key="btn_reindex_1").click().run()
    trigger.assert_called_once_with("1", embedding_model="new-embedder")
