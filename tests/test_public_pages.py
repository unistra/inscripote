import base64
import json
import os
import re
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from jinja2 import Template

from db import config_store

os.environ["RAG_MODE"] = "false"  # hermetique: pas de preload RAG au import de main
import main  # noqa: E402
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_read_index(monkeypatch):
    monkeypatch.setattr(
        main.public_pages_settings, "index_template_file", "inscripote.j2"
    )
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Université de Strasbourg" in response.text


def test_read_inscripote_fr():
    response = client.get("/inscripote")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert (
        "<title>Inscripote - Service expérimental de l’Université de Strasbourg</title>"
        in response.text
    )
    assert 'lang="fr"' in response.text


def test_read_accueil_international():
    response = client.get("/accueil_international")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Chatbot Accueil International" in response.text


def test_read_accueil_international_en():
    response = client.get("/accueil_international_en")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'lang="en"' in response.text
    # La welcome message est traduite automatiquement vers l'anglais
    assert "Hello, how can I help you?" in response.text


def _rendered_template(response: httpx.Response) -> Template:
    template = getattr(response, "template")
    assert isinstance(template, Template)
    return template


def _rendered_context(response: httpx.Response) -> dict[str, object]:
    context = getattr(response, "context")
    assert isinstance(context, dict)
    return context


@pytest.mark.parametrize(
    "template",
    [
        "index.j2",
        "inscripote.j2",
        "inscripote_montpellier.j2",
        "inscripote_toulouse.j2",
        "accueil_international.j2",
        "accueil_international_en.j2",
        "moodle.j2",
    ],
)
def test_legacy_template_widget_configuration(monkeypatch, template):
    monkeypatch.setattr(main.public_pages_settings, "index_template_file", template)
    monkeypatch.setattr(main, "CHATBOT_PROXY_URL", "/api/chat")
    monkeypatch.setattr(main, "CHATBOT_ACCESS_KEY", "template-chat-key")
    response = client.get("/")

    assert response.status_code == 200
    assert _rendered_template(response).name == template
    assert (
        'src="https://unpkg.com/@iaat/chatbot@1.0.5/dist/js/chatbot.min.js"'
        in response.text
    )
    assert 'accessKey: "template-chat-key"' in response.text
    assert "stream: true" in response.text
    if template == "moodle.j2":
        assert 'name="model_type" value="1" checked' in response.text
        assert 'name="model_type" value="2"' in response.text
        assert "localStorage.getItem('chatbotModelType') || '1'" in response.text
        assert 'let initialProxyUrl = "/api/chat";' in response.text
        assert 'let newProxyUrl = "/api/chat";' in response.text
        assert "window.chatbotInstance.setProxyUrl(newProxyUrl)" in response.text
        assert re.findall(
            r'(?:initialProxyUrl|newProxyUrl) \+= "([^"]+)"', response.text
        ) == ["?type=2", "?type=1", "?type=2", "?type=1"]
    elif template == "index.j2":
        assert 'new URL("/api/chat", window.location.href)' in response.text
        assert "proxyUrl.searchParams.set('type', profileId)" in response.text
    else:
        assert 'proxyUrl: "/api/chat"' in response.text
        assert "?type=" not in response.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "maximum,active_ids",
    [(2, [1, 2]), (1, [1]), (3, [1, 2, 3])],
)
def test_legacy_template_urls_respect_active_profiles(
    monkeypatch, strict_llm_transport, stream, maximum, active_ids
):
    monkeypatch.setenv("MAX_PROFILES", str(maximum))
    config_store.initialize_database()
    if 3 in active_ids:
        assert config_store.create_profile("Replacement").id == 3
    config_store.set_active_profiles(active_ids)
    config_store.update_configs({"MODEL": "student-model", "MODEL_2": "staff-model"})
    monkeypatch.setattr(main, "CHATBOT_PROXY_URL", "/api/chat")
    messages = [{"role": "user", "content": "Question Moodle"}]
    answer = {"choices": [{"message": {"content": "Answer"}}]}
    sse = b'data: {"choices":[{"delta":{"content":"Answer"}}]}\n\ndata: [DONE]\n\n'

    # Exercise the rendered URLs against FastAPI, without loading the CDN widget.
    for template in ("index.j2", "moodle.j2"):
        monkeypatch.setattr(main.public_pages_settings, "index_template_file", template)
        page = client.get("/")
        assert page.status_code == 200
        if template == "index.j2":
            base = re.search(r'new URL\("([^"]+)"', page.text)
            targets = []
            for identity in active_ids:
                selected_page = client.get("/", params={"profile": identity})
                selected = re.search(r"const profileId = (\d+);", selected_page.text)
                assert selected is not None
                assert int(selected.group(1)) == identity
                targets.append((f"?type={identity}", identity))
        else:
            base = re.search(r'initialProxyUrl = "([^"]+)"', page.text)
            suffixes = re.findall(r'initialProxyUrl \+= "([^"]+)"', page.text)
            assert suffixes == ["?type=2", "?type=1"]
            targets = [(suffix, int(suffix[-1])) for suffix in suffixes]
        assert base is not None
        for suffix, profile_id in targets:
            requests = strict_llm_transport(
                {
                    "messages": messages,
                    "stream": stream,
                    "model": "staff-model" if profile_id == 2 else "student-model",
                },
                httpx.Response(
                    200, content=sse, headers={"Content-Type": "text/event-stream"}
                )
                if stream
                else httpx.Response(200, json=answer),
            )
            # Render again after the fixture assigns its synthetic access key.
            page = client.get("/")
            key = re.search(r'accessKey: "([^"]+)"', page.text)
            assert key is not None
            response = client.post(
                base.group(1) + suffix,
                headers={"Authorization": f"Bearer {key.group(1)}"},
                json={"messages": messages, "stream": stream},
            )
            if profile_id in active_ids:
                assert response.status_code == 200
                assert len(requests) == 1
                if stream:
                    assert response.headers["content-type"].startswith(
                        "text/event-stream"
                    )
                    assert response.content == sse
                else:
                    assert response.json() == answer
            else:
                assert response.status_code == 404
                assert response.json() == {"detail": "Profile unavailable."}
                assert requests == []


@pytest.fixture
def demo_profiles(monkeypatch):
    monkeypatch.setattr(
        main.public_pages_settings, "index_template_file", "profiles_demo.j2"
    )
    monkeypatch.setattr(main, "CHATBOT_PROXY_URL", "/api/chat?existing=kept&type=999")
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    monkeypatch.setenv("MAX_PROFILES", "4")
    for profile_id in range(3, 10):
        assert config_store.create_profile(f"Demo {profile_id}").id == profile_id
    for profile_id in range(1, 10):
        config_store.update_profile(
            profile_id,
            {
                "label": f"Demo {profile_id}",
                "model": f"demo-model-{profile_id}",
                "system_prompt": f"private-prompt-{profile_id}",
            },
        )


@pytest.mark.parametrize("active_ids", [[1], [1, 2], [1, 2, 7], [1, 2, 5, 8]])
@pytest.mark.parametrize("stream", [False, True])
def test_profiles_demo_selection_and_chat(
    demo_profiles, monkeypatch, strict_llm_transport, active_ids, stream
):
    monkeypatch.setenv("MAX_PROFILES", str(len(active_ids)))
    config_store.initialize_database()
    config_store.set_active_profiles(active_ids)
    payload = {
        "messages": [{"role": "user", "content": "Question démonstration"}],
        "stream": stream,
    }
    answer = {"choices": [{"message": {"content": "Réponse"}}]}
    sse = 'data: {"choices":[{"delta":{"content":"Réponse"}}]}\n\ndata: [DONE]\n\n'.encode()
    for profile_id in active_ids:
        requests = strict_llm_transport(
            {**payload, "model": f"demo-model-{profile_id}"},
            httpx.Response(
                200, content=sse, headers={"Content-Type": "text/event-stream"}
            )
            if stream
            else httpx.Response(200, json=answer),
        )
        page = client.get(f"/?profile={profile_id}&stream={str(stream).lower()}")
        assert page.status_code == 200
        assert _rendered_template(page).name == "profiles_demo.j2"
        context = _rendered_context(page)
        assert context["DEMO_PROFILES"] == [
            {"id": pid, "label": f"Demo {pid}"} for pid in active_ids
        ]
        select = re.search(r'<select id="profile".*?</select>', page.text, re.S)
        assert select is not None
        assert re.findall(r'<option value="(\d+)"', select.group()) == list(
            map(str, active_ids)
        )
        assert (
            f'<option value="{profile_id}" selected>Demo {profile_id} (ID {profile_id})</option>'
            in select.group()
        )
        assert f"stream: {str(stream).lower()}" in page.text
        assert 'accessKey: "chat-only-test-key"' in page.text
        assert "private-prompt-" not in page.text
        assert "demo-model-" not in page.text
        assert "llm-only-test-key" not in page.text
        assert (
            "proxyUrl.searchParams.set('type', document.getElementById('profile').value)"
            in page.text
        )
        encoded_url = re.search(r'new URL\((".*?"), window.location.href\)', page.text)
        assert encoded_url is not None
        assert json.loads(encoded_url.group(1)) == "/api/chat?existing=kept&type=999"

        # Exercise the selected ID and mode against the existing chat contract.
        response = client.post(
            "/api/chat",
            params={
                "existing": "kept",
                "type": str(context["DEMO_SELECTED_PROFILE"]),
            },
            headers={"Authorization": "Bearer chat-only-test-key"},
            json=payload,
        )
        assert response.status_code == 200
        assert len(requests) == 1
        if stream:
            assert response.content == sse
            assert response.headers["content-type"].startswith("text/event-stream")
        else:
            assert response.json() == answer


@pytest.mark.parametrize(
    "requested", ["", "?profile=1", "?profile=999", "?profile=invalid"]
)
def test_profiles_demo_defaults_to_first_active_profile(demo_profiles, requested):
    config_store.set_active_profiles([1, 2, 4, 7])
    page = client.get("/" + requested)
    assert page.status_code == 200
    assert _rendered_context(page)["DEMO_SELECTED_PROFILE"] == 1
    assert '<option value="1" selected>Demo 1 (ID 1)</option>' in page.text
    assert "stream: true" in page.text


def test_profiles_demo_refreshes_activation_and_labels(demo_profiles):
    config_store.set_active_profiles([1, 2, 4, 7])
    assert _rendered_context(client.get("/?profile=7"))["DEMO_SELECTED_PROFILE"] == 7
    config_store.set_active_profiles([1, 2, 4, 8])
    label = 'Études <script>alert("label")</script> & 日本語'
    config_store.update_profile(8, {"label": label})
    page = client.get("/?profile=7")
    assert _rendered_context(page)["DEMO_SELECTED_PROFILE"] == 1
    assert "Demo 7 (ID 7)" not in page.text
    assert "&lt;script&gt;" in page.text
    assert "&amp; 日本語 (ID 8)" in page.text
    assert label not in page.text
    assert _rendered_context(client.get("/?profile=8"))["DEMO_SELECTED_PROFILE"] == 8


def test_profiles_demo_without_active_profiles(demo_profiles, monkeypatch):
    monkeypatch.setattr(config_store, "list_profiles", lambda **kwargs: [])
    page = client.get("/")
    assert page.status_code == 200
    assert "Aucun profil actif." in page.text
    assert "IaatChatbot" not in page.text
    assert "new URL(" not in page.text
    assert 'id="profile"' not in page.text


def test_profiles_demo_requires_explicit_template_selection(monkeypatch):
    monkeypatch.setattr(
        main.public_pages_settings, "index_template_file", "inscripote.j2"
    )
    with patch.object(
        config_store,
        "list_profiles",
        side_effect=AssertionError("Unexpected demo lookup"),
    ):
        page = client.get("/?profile=4&stream=false")
    assert page.status_code == 200
    assert _rendered_template(page).name == "inscripote.j2"
    assert "DEMO_PROFILES" not in _rendered_context(page)
    assert client.get("/profiles_demo").status_code == 404


@pytest.fixture
def public_page_admin(monkeypatch):
    monkeypatch.setattr(main.public_pages_settings, "index_template_file", "index.j2")
    monkeypatch.setattr(main, "BOT_NAME", "Nom de l’installation")
    monkeypatch.setattr(main, "CHATBOT_ACCESS_KEY", "public-key-example")
    return {"Authorization": f"Bearer {os.environ['ADMIN_API_TOKEN']}"}


def test_public_page_preview_and_publish(public_page_admin):
    endpoint = "/api/admin/public-page"
    assert client.get(endpoint).status_code == 401
    settings = client.get(endpoint, headers=public_page_admin).json()
    assert settings["revision"] == 0
    assert settings["defaults"] == settings["page"]
    assert settings["page"]["font_family"] == "Lato"
    assert settings["page"]["logo_height"] == 60
    assert settings["page"]["name"] == "Nom de l’installation"
    assert len(settings["page"]["blocks"]) == 4
    page = {
        **settings["page"],
        "name": "Assistant local",
        "font_family": "Luciole",
        "logo_height": 100,
        "logo": "data:image/png;base64,"
        + base64.b64encode(
            Path("static/images/inscripote_small.png").read_bytes()
        ).decode(),
        "blocks": [
            {
                "title": "",
                "text": "**Bienvenue** *ici* <script>alert(1)</script>\n\n"
                "[Nous contacter](mailto:contact@exemple.fr)",
            }
        ],
        "require_terms": False,
        "footer_note": "Service expérimental",
        "footer_links": [{"label": "Contact", "url": "https://example.org/contact"}],
    }

    preview = client.post(endpoint + "/preview", headers=public_page_admin, json=page)
    assert preview.status_code == 200
    assert "<strong>Bienvenue</strong>" in preview.text
    assert "<em>ici</em>" in preview.text
    assert 'href="mailto:contact@exemple.fr"' in preview.text
    assert "font-family: 'Luciole'" in preview.text
    assert "height: 100px; max-width: 100%; object-fit: contain;" in preview.text
    assert "&lt;script&gt;" in preview.text
    assert "<script" not in preview.text
    assert "public-key-example" not in preview.text
    popup = preview.text.split('class="cb-chat-popup"', 1)[1]
    assert 'id="profile"' not in popup
    assert (
        '<select id="profile" name="profile">'
        in preview.text.split('class="cb-chat-popup"', 1)[0]
    )
    assert ">Choisir</button>" not in popup
    assert "Assistant local" not in client.get("/").text

    footer_preview = client.post(
        endpoint + "/preview",
        headers=public_page_admin,
        json=page,
        params={"section": "footer"},
    )
    assert footer_preview.status_code == 200
    assert 'data-preview-anchor="appearance-footer"' in footer_preview.text
    assert '<footer id="appearance-footer">' in footer_preview.text
    assert "window.scrollTo" in footer_preview.text
    assert "public-key-example" not in footer_preview.text

    payload = {"revision": 0, "page": page}
    published = client.put(endpoint, headers=public_page_admin, json=payload)
    assert published.status_code == 200
    assert published.json()["revision"] == 1
    saved = client.get(endpoint, headers=public_page_admin).json()
    assert saved["defaults"] == settings["defaults"]
    assert saved["page"] == page
    assert saved["revision"] == 1
    assert (
        client.put(endpoint, headers=public_page_admin, json=payload).status_code == 409
    )
    config_store.initialize_database()
    rendered = client.get("/").text
    assert "Assistant local" in rendered
    assert "/fonts/Luciole-BoldItalic.ttf" in rendered
    assert f'src="{page["logo"]}"' in rendered
    assert "height: 100px; max-width: 100%; object-fit: contain;" in rendered
    assert "<strong>Bienvenue</strong>" in rendered
    assert 'id="cgu-content"' not in rendered
    assert "Service expérimental" in rendered
    assert 'href="https://example.org/contact"' not in rendered


def test_public_page_selects_only_active_profiles(public_page_admin, monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "3")
    config_store.initialize_database()
    custom = config_store.create_profile("Accueil international")
    config_store.set_active_profiles([1, 2, custom.id])
    response = client.get("/", params={"profile": custom.id})
    assert f"const profileId = {custom.id};" in response.text
    popup = response.text.split('class="cb-chat-popup"', 1)[1]
    assert 'id="profile"' not in popup
    assert 'id="profile"' in response.text.split('class="cb-chat-popup"', 1)[0]
    assert 'openByDefault: selectedFromUrl === String(profileId) ? "true"' in popup
    assert (
        "profileSelect?.addEventListener('change', () => profileSelect.form.requestSubmit())"
        in popup
    )
    assert ">Choisir</button>" not in popup
    assert (
        f'<option value="{custom.id}" selected>Accueil international</option>'
        in response.text
    )
    assert "chatbotConversation:public:${profileId}" in response.text

    monkeypatch.setenv("MAX_PROFILES", "1")
    config_store.initialize_database()
    response = client.get("/", params={"profile": custom.id})
    assert 'id="profile"' not in response.text
    assert "const profileId = 1;" in response.text


def test_public_page_rejects_invalid_assets_and_requires_terms(public_page_admin):
    endpoint = "/api/admin/public-page"
    settings = client.get(endpoint, headers=public_page_admin).json()
    for changes in (
        {"font_family": "Invalid"},
        {"logo": "data:image/svg+xml;base64,PHN2Zy8+"},
        {"terms": {"title": "", "text": ""}},
        {"footer_links": [{"label": "Lien", "url": "javascript:alert(1)"}]},
    ):
        page = {**settings["page"], **changes}
        response = client.put(
            endpoint, headers=public_page_admin, json={"page": page, "revision": 0}
        )
        assert response.status_code == 422
    assert client.get(endpoint, headers=public_page_admin).json()["revision"] == 0
