import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import streamlit as st

from ui import api_client


@pytest.fixture
def public_page_editor(app, monkeypatch):
    from core.public_page import initial_page

    def mount_text_area(label, *, key, height, on_change, args, max_chars):
        st.text_area(
            label,
            key=key,
            height=height,
            on_change=on_change,
            args=args,
            max_chars=max_chars,
        )

    monkeypatch.setattr("ui.components.live_text_area.live_text_area", mount_text_area)
    page = {
        "name": "Assistant initial",
        "tagline": "",
        "institution": "",
        "color": "#0073aa",
        "font_family": "Lato",
        "logo": "",
        "logo_height": 60,
        "favicon": "",
        "blocks": [],
        "require_terms": True,
        "terms": {"title": "CGU", "text": "Conditions."},
        "footer_note": "",
        "footer_links": [{"label": "Contact", "url": "https://example.org"}],
    }
    defaults = initial_page(
        {
            "BOT_NAME": "Chatbot par défaut",
            "BOT_TAGLINE": "Un service expérimental",
            "BOT_INSTITUTION": "Université",
            "BOT_PRIMARY_COLOR": "#0073aa",
            "BOT_LOGO": "",
            "BOT_FAVICON": "",
        }
    ).model_dump()
    backend = {
        "template": "index.j2",
        "images": [],
        "revision": 0,
        "page": page,
        "defaults": defaults,
    }

    def save(draft, revision):
        if revision != backend["revision"]:
            raise api_client.ApiError(409, "La page a été publiée ailleurs.")
        backend["page"] = deepcopy(draft)
        backend["revision"] += 1
        return {"page": deepcopy(draft), "revision": backend["revision"]}

    preview = Mock(return_value="<p>Aperçu</p>")
    publish = Mock(side_effect=save)
    read = Mock(side_effect=lambda: deepcopy(backend))
    monkeypatch.setattr(api_client, "get_public_page", read)
    monkeypatch.setattr(api_client, "preview_public_page", preview)
    monkeypatch.setattr(api_client, "publish_public_page", publish)
    monkeypatch.setattr(api_client, "verify_token", lambda _: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/appearance.py").run()
    assert not at.exception
    return SimpleNamespace(
        at=at, backend=backend, preview=preview, publish=publish, read=read
    )


def test_public_page_editor_previews_and_publishes_draft(public_page_editor):
    at = public_page_editor.at
    page = deepcopy(public_page_editor.backend["page"])
    preview = public_page_editor.preview
    publish = public_page_editor.publish
    assert next(button for button in at.button if button.label == "Publier").disabled
    preview.assert_called_once()
    assert preview.call_args.kwargs["section"] == "header"
    assert all(button.label != "Réessayer l’aperçu" for button in at.button)
    at.run()
    preview.assert_called_once()
    next(
        widget for widget in at.selectbox if widget.label == "Police de caractères"
    ).select("Luciole").run()
    assert preview.call_args.args[0]["font_family"] == "Luciole"
    next(
        widget for widget in at.number_input if widget.label == "Hauteur du logo (px)"
    ).set_value(100).run()
    assert preview.call_args.args[0]["logo_height"] == 100
    at.session_state["public_page_editor_tab"] = "Pied de page"
    at.run()
    assert preview.call_args.kwargs["section"] == "footer"

    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Nouveau nom").run()
    next(
        button for button in at.button if button.label == "Ajouter un bloc"
    ).click().run()
    next(
        widget for widget in at.text_area if widget.label == "Texte du bloc"
    ).set_value("**Bonjour**").run()
    assert preview.call_args.args[0]["blocks"] == [{"title": "", "text": "**Bonjour**"}]
    next(
        widget for widget in at.text_area if widget.label == "Texte des CGU"
    ).set_value("Conditions mises à jour.").run()
    assert preview.call_args.args[0]["terms"]["text"] == "Conditions mises à jour."
    publish.assert_not_called()

    assert all(button.label != "Ajouter un lien" for button in at.button)
    assert not at.segmented_control
    assert preview.call_args.args[0]["footer_links"] == page["footer_links"]
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert publish.call_args.args[0]["name"] == "Nouveau nom"
    assert publish.call_args.args[0]["font_family"] == "Luciole"
    assert publish.call_args.args[0]["logo_height"] == 100
    assert publish.call_args.args[1] == 0
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert at.success
    at.run()
    assert not at.success
    publish.assert_called_once()


@pytest.mark.parametrize("revision", [0, 3])
def test_public_page_editor_dirty_state_and_reload(public_page_editor, revision):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = revision
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    original_name = backend["page"]["name"]
    name = next(widget for widget in at.text_input if widget.label == "Nom du chatbot")
    name.set_value("Brouillon").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value(original_name).run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    next(
        button for button in at.button if button.label == "Ajouter un bloc"
    ).click().run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button for button in at.button if button.label == "Supprimer le bloc"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    next(
        widget for widget in at.text_area if widget.label == "Texte des CGU"
    ).set_value("Conditions modifiées.").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert at.session_state["public_page_editor"]["revision"] == revision
    assert (
        next(widget for widget in at.text_area if widget.label == "Texte des CGU").value
        == backend["page"]["terms"]["text"]
    )
    public_page_editor.publish.assert_not_called()
    assert not at.exception


def test_public_page_editor_restores_defaults_only_in_draft(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = 7
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon abandonné").run()
    published = deepcopy(backend)
    old_prefix = at.session_state["public_page_editor"]["widget_prefix"]
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    assert not at.exception
    editor = at.session_state["public_page_editor"]
    assert editor["published"] == published["page"]
    assert editor["revision"] == 7
    assert editor["widget_prefix"] != old_prefix
    assert backend == published
    assert (
        next(
            widget for widget in at.text_input if widget.label == "Nom du chatbot"
        ).value
        == backend["defaults"]["name"]
    )
    assert public_page_editor.preview.call_args.args[0] == backend["defaults"]
    public_page_editor.publish.assert_not_called()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(button for button in at.button if button.label == "Publier").click().run()
    public_page_editor.publish.assert_called_once_with(backend["defaults"], 7)
    assert backend["page"] == backend["defaults"]
    assert next(button for button in at.button if button.label == "Publier").disabled


def test_public_page_editor_restoring_published_defaults_is_clean(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["page"] = deepcopy(backend["defaults"])
    next(
        button for button in at.button if button.label == "Recharger la version publiée"
    ).click().run()
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Autre nom").run()
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    assert not at.exception
    assert next(button for button in at.button if button.label == "Publier").disabled
    public_page_editor.publish.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [api_client.ApiError(422, "Configuration invalide."), httpx.ConnectError("HS")],
)
def test_public_page_editor_publish_failure_keeps_draft_for_retry(
    public_page_editor, error
):
    at = public_page_editor.at
    publish = public_page_editor.publish
    save = publish.side_effect
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon à conserver").run()
    draft = deepcopy(at.session_state["public_page_editor"]["draft"])
    published = deepcopy(public_page_editor.backend)
    publish.side_effect = error
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert at.error
    assert at.session_state["public_page_editor"]["draft"] == draft
    assert at.session_state["public_page_editor"]["revision"] == 0
    assert public_page_editor.backend == published
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    publish.side_effect = save
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.error
    assert next(button for button in at.button if button.label == "Publier").disabled
    assert public_page_editor.backend["page"]["name"] == "Brouillon à conserver"
    assert publish.call_count == 2


def test_public_page_editor_restore_preserves_revision_conflicts(public_page_editor):
    at = public_page_editor.at
    backend = public_page_editor.backend
    backend["revision"] = 1
    backend["page"]["name"] = "Version publiée ailleurs"
    published = deepcopy(backend)
    next(
        button
        for button in at.button
        if button.label == "Rétablir les paramètres par défaut"
    ).click().run()
    next(button for button in at.button if button.label == "Publier").click().run()
    assert not at.exception
    assert any("publiée ailleurs" in message.value for message in at.error)
    assert backend == published
    assert at.session_state["public_page_editor"]["revision"] == 0
    assert public_page_editor.preview.call_args.args[0] == backend["defaults"]
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ("Rétablir les paramètres par défaut", "Restauration impossible"),
        ("Recharger la version publiée", "Impossible de charger l’apparence publique"),
    ],
)
def test_public_page_editor_load_failure_preserves_draft(
    public_page_editor, action, message
):
    at = public_page_editor.at
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon à conserver").run()
    editor = deepcopy(at.session_state["public_page_editor"])
    public_page_editor.read.side_effect = httpx.ConnectError("HS")
    next(button for button in at.button if button.label == action).click().run()
    assert not at.exception
    assert any(message in error.value for error in at.error)
    assert at.session_state["public_page_editor"] == editor
    assert not next(
        button for button in at.button if button.label == "Publier"
    ).disabled
    public_page_editor.publish.assert_not_called()


def test_public_page_editor_can_retry_failed_preview(public_page_editor):
    at = public_page_editor.at
    preview = public_page_editor.preview
    preview.side_effect = [httpx.ConnectError("HS"), "<p>Aperçu rétabli</p>"]
    next(
        widget for widget in at.text_input if widget.label == "Nom du chatbot"
    ).set_value("Brouillon").run()
    assert any("Aperçu indisponible" in info.value for info in at.info)
    next(
        button for button in at.button if button.label == "Réessayer l’aperçu"
    ).click().run()
    assert not at.exception
    assert preview.call_args.args[0]["name"] == "Brouillon"
    assert (
        at.session_state["public_page_editor"]["preview_html"]
        == "<p>Aperçu rétabli</p>"
    )
    assert all(button.label != "Réessayer l’aperçu" for button in at.button)


def test_navigation_hides_appearance_for_other_templates(app, monkeypatch):
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, False))
    monkeypatch.setattr(api_client, "verify_token", lambda _: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()

    assert not at.exception
    with pytest.raises(ValueError, match="registered"):
        at.switch_page("ui/pages/appearance.py")


def test_appearance_page_loads_without_backend_modules():
    """La page Apparence ne doit charger ni core.public_page ni db.config_store.

    Exécutée dans un sous-processus isolé : la session de tests principale
    importe ces modules pour d'autres tests, ce qui masquerait toute fuite.
    Les appels HTTP sont simulés au niveau du client ui.api_client.
    """
    script = """
import sys
from streamlit.testing.v1 import AppTest
from ui import api_client

page = {
    "name": "Assistant", "tagline": "", "institution": "", "color": "#0073aa",
    "font_family": "Lato", "logo": "", "logo_height": 60, "favicon": "",
    "blocks": [], "require_terms": True,
    "terms": {"title": "CGU", "text": "Conditions."},
    "footer_note": "", "footer_links": [],
}
api_client.verify_token = lambda token: True
api_client.list_logs = lambda: {"logs": [], "total_files": 0}
api_client.get_backend_capabilities = lambda: (True, True)
api_client.get_public_page = lambda: {
    "template": "index.j2", "images": [], "revision": 0,
    "page": dict(page), "defaults": dict(page),
}
at = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
at.text_input[0].set_value("ui-test-token")
at.button[0].click().run()
at.switch_page("ui/pages/appearance.py").run()
assert not at.exception, at.exception
leaks = [name for name in sys.modules
         if name in {"core.public_page", "db.config_store"}]
assert not leaks, f"Modules backend importes par la page Apparence: {leaks}"
print("ISOLATION OK")
"""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ISOLATION OK" in result.stdout
