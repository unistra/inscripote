import asyncio
import base64
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock, AsyncMock

import httpx
import anyio
import pytest
from jinja2 import Template

from db import config_store
from core.profiles import resolve_chat_profile

os.environ["RAG_MODE"] = "false"  # hermetique: pas de preload RAG au import de main
import main  # noqa: E402
from core import chat_logs  # noqa: E402
from core import chat as core_chat  # noqa: E402
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from main import app

client = TestClient(app)


def _mock_upstream(response):
    mock_client = MagicMock()
    mock_client.build_request.return_value = MagicMock(name="upstream_request")
    mock_client.send = AsyncMock(return_value=response)
    mock_client.aclose = AsyncMock()
    return mock_client


@pytest.fixture
def llm_clients():
    clients = []
    close = httpx.AsyncClient.aclose
    yield clients
    for instance in clients:
        if not instance.is_closed:
            asyncio.run(close(instance))


@pytest.fixture
def strict_llm_transport(monkeypatch, llm_clients):
    monkeypatch.setattr(
        main.chat_settings, "api_url", "https://llm.invalid/v1/chat/completions"
    )
    monkeypatch.setattr(main.chat_settings, "api_key", "llm-only-test-key")
    # Les deux sources doivent rester cohérentes : la page rend la clé globale,
    # la route valide la clé des settings.
    monkeypatch.setattr(main, "CHATBOT_ACCESS_KEY", "chat-only-test-key")
    monkeypatch.setattr(main.chat_settings, "access_key", "chat-only-test-key")
    async_client = httpx.AsyncClient

    def install(expected_payload, response):
        requests = []

        def handle(request):
            requests.append(request)
            assert request.method == "POST"
            assert str(request.url) == "https://llm.invalid/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer llm-only-test-key"
            assert request.headers["Content-Type"] == "application/json"
            assert json.loads(request.content) == expected_payload
            if isinstance(response, BaseException):
                raise response
            if callable(response):
                return response(request)
            return response

        def create_client(*args, **kwargs):
            instance = async_client(
                *args,
                **kwargs,
                transport=httpx.MockTransport(handle),
                trust_env=False,
            )
            instance.aclose = AsyncMock(wraps=instance.aclose)
            llm_clients.append(instance)
            return instance

        monkeypatch.setattr(core_chat.httpx, "AsyncClient", create_client)
        return requests

    return install


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": True}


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


def test_chat_proxy_missing_auth():
    response = client.post("/api/chat", json={"message": "Bonjour"})
    assert response.status_code == 401


def test_chat_proxy_malformed_auth():
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Basic test-access-key"},
        json={"message": "Bonjour"},
    )
    assert response.status_code == 401


def test_chat_proxy_invalid_key():
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer cle_invalide"},
        json={"message": "Bonjour"},
    )
    assert response.status_code == 403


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


@pytest.mark.parametrize(
    "content",
    [
        "Réponse [1] utile [2].",
        "[]Réponse[annexe]",
        "Avant [note [interne] après] fin",
        "Avant [note\nsuite] fin [2]",
        "Avant [note\r\nsuite] fin",
        "Avant [note\rsuite] fin",
        "Avant [sans fin",
        "Voir [la documentation](https://example.unistra.fr) pour [détails].",
    ],
)
def test_chat_non_streaming_response_preserves_content_verbatim(
    strict_llm_transport, monkeypatch, content
):
    """Non-streaming answers are relayed unchanged: bracket markers and
    Markdown links must survive exactly like in the streaming passthrough."""
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    config_store.update_configs({"MODEL": "verbatim-test-model"})
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": False}
    requests = strict_llm_transport(
        {**payload, "model": "verbatim-test-model"},
        httpx.Response(200, json={"choices": [{"message": {"content": content}}]}),
    )
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=payload,
    )
    assert response.status_code == 200
    assert response.json() == {"choices": [{"message": {"content": content}}]}
    assert len(requests) == 1


def test_chat_markdown_content_identical_in_streaming_and_non_streaming(
    strict_llm_transport, monkeypatch, tmp_path
):
    """The same assistant content must reach the client identically in both
    modes: the SSE stream relays its deltas, the JSON response its content."""
    content = "Voir [la documentation](https://example.unistra.fr) pour [détails]."
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    model = config_store.get_config()["MODEL"]
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": True}
    strict_llm_transport(
        {**payload, "model": model},
        httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_ControlledSSE([_sse_delta(content), b"data: [DONE]\n\n"]),
        ),
    )
    sent = []
    asyncio.run(_call_chat_asgi(payload, sent))
    wire = b"".join(item.get("body", b"") for item in sent)
    events = [
        json.loads(line.removeprefix("data: "))
        for line in wire.decode().split("\n\n")
        if line.startswith("data: {")
    ]
    streamed = "".join(
        choice["delta"].get("content", "")
        for event in events
        for choice in event.get("choices", [])
    )
    assert streamed == content

    non_stream_payload = {
        "messages": [{"role": "user", "content": "Question"}],
        "stream": False,
    }
    strict_llm_transport(
        {**non_stream_payload, "model": model},
        httpx.Response(200, json={"choices": [{"message": {"content": content}}]}),
    )
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=non_stream_payload,
    )
    assert response.status_code == 200
    assert response.json() == {"choices": [{"message": {"content": content}}]}


@pytest.mark.parametrize(
    "model_type,secondary_model,expected_model",
    [
        ("1", "secondary-model", "primary-model"),
        ("2", "secondary-model", "secondary-model"),
        ("2", "", "primary-model"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("rag_enabled", [False, True])
def test_chat_proxy(
    strict_llm_transport,
    llm_clients,
    monkeypatch,
    model_type,
    secondary_model,
    expected_model,
    stream,
    rag_enabled,
):
    config_store.update_configs({"MODEL": "primary-model", "MODEL_2": secondary_model})
    monkeypatch.setattr(main.chat_settings, "rag_mode", rag_enabled)
    mock_rag = _mock_rag(monkeypatch)
    messages = [
        {"role": "user", "content": "Première question"},
        {"role": "assistant", "content": "Première réponse"},
        {"role": "user", "content": "  Et ensuite ?\n日本語  "},
    ]
    expected_messages = [dict(message) for message in messages]
    if rag_enabled:
        expected_messages[-1]["content"] += " <references>doc1</references>"
    expected_payload = {
        "messages": expected_messages,
        "model": expected_model,
        "stream": stream,
    }
    answer = {
        "choices": [{"message": {"content": "Ceci est une réponse mockée de l'API."}}]
    }
    sse = (
        b'data: {"choices": [{"delta": {"content": "Bonjour !"}}]}\n\ndata: [DONE]\n\n'
    )
    upstream = (
        httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})
        if stream
        else httpx.Response(200, json=answer)
    )
    requests = strict_llm_transport(expected_payload, upstream)

    response = client.post(
        f"/api/chat?type={model_type}",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json={
            "messages": messages,
            "model": "untrusted-client-model",
            "stream": stream,
        },
    )

    assert response.status_code == 200
    assert len(requests) == 1
    assert len(llm_clients) == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()
    if stream:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.content == sse
    else:
        assert response.json() == answer
    if rag_enabled:
        selected = resolve_chat_profile(model_type)
        mock_rag.inject_context_with_docs.assert_awaited_once_with(
            messages, selected.rag_type, selected.rag_config
        )
    else:
        mock_rag.inject_context_with_docs.assert_not_awaited()


def _sse_response(chunks):
    mock_response = MagicMock()

    async def aiter_bytes():
        for chunk in chunks:
            yield chunk

    mock_response.aiter_bytes = aiter_bytes
    mock_response.aclose = AsyncMock()
    return mock_response


class _ControlledSSE(httpx.AsyncByteStream):
    def __init__(self, chunks, *, error=None, pause=False):
        self.chunks = chunks
        self.error = error
        self.pause = pause
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False
        self.reached_eof = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.pause:
            self.waiting.set()
            await self.release.wait()
        if self.error is not None:
            raise self.error
        self.reached_eof = True

    async def aclose(self):
        self.closed = True


class _ClosingSSE(_ControlledSSE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.close_calls = 0

    async def aclose(self):
        self.close_calls += 1
        # Real network cleanup can suspend inside Starlette's cancelled scope.
        await anyio.lowlevel.checkpoint()
        await super().aclose()


def _sse_delta(content):
    payload = {"choices": [{"delta": {"content": content}}]}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


async def _call_chat_asgi(
    payload, sent, *, disconnect=None, spec_version="2.3", fail_send_on=None
):
    disconnect = disconnect if disconnect is not None else asyncio.Event()
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": json.dumps(payload).encode()}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == fail_send_on:
            raise OSError("client disconnected")
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/chat",
        "raw_path": b"/api/chat",
        "query_string": b"",
        "headers": [
            (b"authorization", b"Bearer chat-only-test-key"),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("chat.invalid", 80),
    }
    await app(scope, receive, send)


@pytest.fixture
def sse_endpoint(strict_llm_transport, monkeypatch, tmp_path):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    payload = {
        "messages": [{"role": "user", "content": "Question SSE"}],
        "stream": True,
    }

    def install(stream):
        requests = strict_llm_transport(
            {**payload, "model": config_store.get_config()["MODEL"]},
            httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=stream
            ),
        )
        return payload, requests

    return install


@pytest.mark.parametrize("done_marker", [True, False], ids=["done", "eof"])
def test_chat_sse_fragmented_utf8_and_events(
    sse_endpoint, llm_clients, tmp_path, done_marker
):
    first = _sse_delta("  Été 🙂")
    accent = first.index("É".encode()) + 1
    emoji = first.index("🙂".encode()) + 2
    chunks = [
        b": heartbeat\r\nid: 1\r\nevent: message\r\n",
        first[:accent],
        first[accent:emoji],
        first[emoji:-1],
        first[-1:],
        b"data: {invalid JSON}\n\ndata:\n\n",
        _sse_delta("\n日本語  ")[:-2],
    ]
    if done_marker:
        chunks += [
            b'\n\ndata: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n',
            b'data: {"choices": [], "usage": {"total_tokens": 12}}\n\n',
            b"data: [DO",
            b"NE]\n\n",
        ]
    stream = _ClosingSSE(chunks, pause=True)
    payload, requests = sse_endpoint(stream)

    async def scenario():
        sent = []
        task = asyncio.create_task(_call_chat_asgi(payload, sent))
        try:
            await asyncio.wait_for(stream.waiting.wait(), timeout=5)
            assert not task.done()
            assert len(llm_clients) == 1
            assert not llm_clients[0].is_closed
            llm_clients[0].aclose.assert_not_awaited()
            assert sent[0]["status"] == 200
            assert dict(sent[0]["headers"])[b"content-type"].startswith(
                b"text/event-stream"
            )
            assert [item["body"] for item in sent[1:]] == chunks
            assert all(item["more_body"] for item in sent[1:])
            stream.release.set()
            await asyncio.wait_for(task, timeout=5)
            assert sent[-1] == {
                "type": "http.response.body",
                "body": b"",
                "more_body": False,
            }
            assert b"".join(item.get("body", b"") for item in sent) == b"".join(chunks)
        finally:
            stream.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert len(requests) == 1
    assert stream.reached_eof and stream.closed
    assert stream.close_calls == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()
    with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert [row[2:4] for row in rows[1:-2]] == [["Question SSE", "  Été 🙂\n日本語  "]]


@pytest.mark.parametrize(
    "malformed",
    [b"data: null\n\n", b'data: {"choices": [null]}\n\n'],
    ids=["non-object-json", "non-object-choice"],
)
def test_chat_sse_logging_does_not_truncate_passthrough(sse_endpoint, malformed):
    chunks = [malformed, _sse_delta("Valid answer"), b"data: [DONE]\n\n"]
    stream = _ControlledSSE(chunks)
    payload, _ = sse_endpoint(stream)
    sent = []
    # Logging must not interrupt the documented byte-for-byte passthrough.
    asyncio.run(_call_chat_asgi(payload, sent))
    assert b"".join(item.get("body", b"") for item in sent) == b"".join(chunks)
    assert sent[-1]["more_body"] is False


@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.ReadTimeout])
def test_chat_sse_provider_interruption(
    sse_endpoint, llm_clients, error_type, tmp_path
):
    chunks = [_sse_delta("Partial answer")]
    stream = _ClosingSSE(
        chunks, error=error_type("private llm-only-test-key diagnostic")
    )
    payload, _ = sse_endpoint(stream)
    sent = []
    with pytest.raises(error_type):
        asyncio.run(_call_chat_asgi(payload, sent))
    assert sent[0]["status"] == 200
    assert [item["body"] for item in sent[1:]] == chunks
    assert all(item["more_body"] for item in sent[1:])
    assert b"private" not in b"".join(item.get("body", b"") for item in sent)
    assert stream.closed and not stream.reached_eof
    assert stream.close_calls == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()

    (row,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert row[3] == "Partial answer"
    assert row[12] == (
        "upstream_timeout"
        if error_type is httpx.ReadTimeout
        else "upstream_stream_error"
    )


def test_chat_sse_provider_error_event_passthrough(sse_endpoint, tmp_path):
    diagnostic = "private provider diagnostic llm-only-test-key"
    error = {"error": {"message": diagnostic}}
    chunks = [
        b"event: error\n",
        f"data: {json.dumps(error)}\n\n".encode(),
        b"data: [DONE]\n\n",
    ]
    payload, _ = sse_endpoint(_ControlledSSE(chunks))
    sent = []
    asyncio.run(_call_chat_asgi(payload, sent))
    assert sent[0]["status"] == 200
    wire = b"".join(item.get("body", b"") for item in sent)
    assert wire == b"".join(chunks)
    # Characterization: passthrough also exposes provider diagnostics; no redaction policy exists.
    assert diagnostic.encode() in wire

    (row,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert row[3] == ""
    assert row[12] == "upstream_stream_error"


@pytest.mark.parametrize("interrupt", ["disconnect", "cancel"])
def test_chat_sse_client_interruption(
    sse_endpoint, llm_clients, interrupt, tmp_path, monkeypatch
):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    chunks = [_sse_delta("Partial answer")]
    stream = _ClosingSSE(chunks, pause=True)
    payload, _ = sse_endpoint(stream)

    async def scenario():
        sent = []
        disconnect = asyncio.Event()
        task = asyncio.create_task(
            _call_chat_asgi(payload, sent, disconnect=disconnect)
        )
        try:
            await asyncio.wait_for(stream.waiting.wait(), timeout=5)
            assert not llm_clients[0].is_closed
            llm_clients[0].aclose.assert_not_awaited()
            assert [item["body"] for item in sent[1:]] == chunks
            if interrupt == "disconnect":
                disconnect.set()
                await asyncio.wait_for(task, timeout=5)
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert sent[0]["status"] == 200
            assert all(item["more_body"] for item in sent[1:])
            assert stream.closed and not stream.reached_eof
            assert stream.close_calls == 1
            assert llm_clients[0].is_closed
            llm_clients[0].aclose.assert_awaited_once()
        finally:
            stream.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    (row,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert row[3] == "Partial answer"
    assert row[12] == "stream_interrupted"


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
@pytest.mark.parametrize("stream", [False, True])
def test_chat_proxy_transport_error(
    strict_llm_transport, llm_clients, monkeypatch, error_type, stream
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": stream}
    requests = strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]},
        error_type("private llm-only-test-key diagnostic"),
    )
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=payload,
    )
    assert len(requests) == 1
    assert response.status_code == 502
    assert response.json() == {
        "detail": "Error communicating with the assistant service."
    }
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


@pytest.mark.parametrize(
    "body",
    [
        b"null",
        b"[]",
        b'"private input"',
        b'{"messages": [null]}',
        b'{"messages": [42]}',
        b'{"messages": "private input"}',
        b'{"messages": "private input"',
    ],
    ids=[
        "null",
        "array",
        "string",
        "null-message",
        "numeric-message",
        "string-history",
        "invalid-json",
    ],
)
def test_chat_conversation_errors_are_generic(strict_llm_transport, monkeypatch, body):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    requests = strict_llm_transport({}, httpx.Response(200, json={}))
    response = client.post(
        "/api/chat",
        headers={
            "Authorization": "Bearer chat-only-test-key",
            "Content-Type": "application/json",
        },
        content=body,
    )
    expected_status = 400 if body == b'{"messages": "private input"' else 422
    assert response.status_code == expected_status
    assert "private input" not in response.json()["detail"]
    assert not requests


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"null",
        b"[]",
        b"{}",
        b'{"choices": []}',
        b'{"choices": null}',
        b'{"choices": [null]}',
        b'{"choices": [{"message": null}]}',
        b'{"choices": [{"message": {"content": null}}]}',
        b'{"choices": [{"message": {"content": 42}}]}',
        b'{"choices": [{"message": {"content": ""}}]}',
    ],
)
def test_chat_invalid_upstream_response_is_502(strict_llm_transport, llm_clients, body):
    payload = {"messages": [{"role": "user", "content": "Question"}]}
    strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]},
        httpx.Response(200, content=body),
    )
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=payload,
    )
    assert response.status_code == 502
    assert response.json() == {"detail": "Invalid response from the assistant service."}
    assert llm_clients[0].is_closed


def _mock_rag(monkeypatch, reference="doc1"):
    async def inject_with_docs(messages, model_type, config):
        augmented = [
            *messages[:-1],
            {
                **messages[-1],
                "content": f"{messages[-1]['content']} <references>{reference}</references>",
            },
        ]
        return (
            augmented,
            [SimpleNamespace(content=reference, name="ref.doc", meta_data={})],
            1,
        )

    mock_rag = MagicMock()
    mock_rag.inject_context_with_docs = AsyncMock(side_effect=inject_with_docs)
    monkeypatch.setattr(main.chat_service, "rag", mock_rag)
    return mock_rag


def _mock_llm_answer(content):
    mock_response = MagicMock()
    mock_response.json.return_value = {"choices": [{"message": {"content": content}}]}
    return mock_response


def test_chat_proxy_rag_mode(monkeypatch, tmp_path):
    from core.rag import search as rag

    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    config_store.save_profile_reranker(1, (True, "ranker", 2, 9))
    docs = [
        SimpleNamespace(
            content="Premier passage\navec ponctuation.",
            name="inscription.pdf",
            meta_data={
                "source_url": "https://example.edu/inscription",
                "page": 2,
                "source_path": "licence/inscription.pdf",
            },
        ),
        SimpleNamespace(content="Second passage", name=None, meta_data=None),
    ]

    agent = SimpleNamespace(
        knowledge=SimpleNamespace(search=MagicMock(return_value=docs))
    )
    monkeypatch.setattr(rag, "get_agent", lambda *_: (agent, "test_table"))

    mock_client = _mock_upstream(_mock_llm_answer("Réponse RAG mockée [1]."))
    with patch("core.chat.httpx.AsyncClient", return_value=mock_client):
        response = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
            json={
                "messages": [{"role": "user", "content": "Bonjour"}],
                "question_id": "  ex-1  ",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "choices": [{"message": {"content": "Réponse RAG mockée [1]."}}]
    }
    agent.knowledge.search.assert_called_once_with("Bonjour")
    sent = mock_client.build_request.call_args.kwargs["json"]
    assert "question_id" not in sent
    (record,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert record[1] == "  ex-1  "
    assert record[2:4] == ["Bonjour", "Réponse RAG mockée [1]."]
    contexts = json.loads(record[4])
    assert contexts == [doc.content for doc in docs]
    references = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, 1))
    assert sent["messages"][-1]["content"].endswith(
        f"<references>\n{references}\n</references>"
    )
    assert json.loads(record[5]) == [
        {
            "source": "licence/inscription.pdf",
            "source_url": "https://example.edu/inscription",
            "page": 2,
            "chunk": None,
        },
        {"source": None, "source_url": None, "page": None, "chunk": None},
    ]
    metrics = dict(zip(chat_logs.RICH_LOG_COLUMNS, record, strict=True))
    assert metrics["retrieval_k"] == "9"
    assert metrics["retrieved_count"] == "2"


def test_chat_proxy_rejects_non_string_question_id(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    with patch("core.chat.httpx.AsyncClient") as upstream:
        response = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
            json={
                "messages": [{"role": "user", "content": "Bonjour"}],
                "question_id": 123,
            },
        )
    assert response.status_code == 422
    upstream.assert_not_called()
    (record,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert record[12] == "http_422"


def test_chat_proxy_rag_type2(monkeypatch):
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    mock_rag = _mock_rag(monkeypatch)
    mock_client = _mock_upstream(_mock_llm_answer("Réponse profil 2."))
    with patch("core.chat.httpx.AsyncClient") as mock_client_cls:
        mock_client_cls.return_value = mock_client
        response = client.post(
            "/api/chat?type=2",
            headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
            json={"messages": [{"role": "user", "content": "Bonjour"}]},
        )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Réponse profil 2."
    assert mock_rag.inject_context_with_docs.await_args.args[1] == "1"
    assert mock_rag.inject_context_with_docs.await_args.args[2]["RAG_CONTEXT_ID"] == "1"


def test_chat_proxy_rag_streaming(monkeypatch):
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    mock_rag = _mock_rag(monkeypatch)
    chunks = [
        b'data: {"choices": [{"delta": {"content": "Bon"}}]}\n\n',
        b'data: {"choices": [{"delta": {"content": "jour !"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    mock_client = _mock_upstream(_sse_response(chunks))
    with patch("core.chat.httpx.AsyncClient") as mock_client_cls:
        mock_client_cls.return_value = mock_client
        response = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
            json={"messages": [{"role": "user", "content": "Bonjour"}], "stream": True},
        )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.content == b"".join(chunks)
    mock_rag.inject_context_with_docs.assert_awaited_once()
    send_kwargs = mock_client.send.call_args.kwargs
    assert send_kwargs["stream"] is True
    assert mock_client.build_request.call_args.kwargs["json"]["messages"][-1][
        "content"
    ].endswith("<references>doc1</references>")


@pytest.mark.parametrize("model_type", ["1", "2"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("rag_enabled", [False, True])
def test_chat_proxy_reads_updated_sqlite_models(
    monkeypatch, model_type, stream, rag_enabled
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", rag_enabled)
    mock_rag = _mock_rag(monkeypatch) if rag_enabled else None
    if stream:
        response = _sse_response([b"data: [DONE]\n\n"])
    else:
        response = _mock_llm_answer("Answer")
    upstream = _mock_upstream(response)
    key = "MODEL_2" if model_type == "2" else "MODEL"
    monkeypatch.setenv(key, "environment-model")

    with patch("core.chat.httpx.AsyncClient", return_value=upstream):
        for model in ("sqlite-model-v1", "sqlite-model-v2"):
            config_store.update_config(key, model)
            result = client.post(
                f"/api/chat?type={model_type}",
                headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
                json={
                    "messages": [{"role": "user", "content": "Question"}],
                    "model": "client-model",
                    "stream": stream,
                },
            )

            assert result.status_code == 200
            assert upstream.build_request.call_args.kwargs["json"]["model"] == model
            if mock_rag is not None:
                assert (
                    mock_rag.inject_context_with_docs.await_args.args[2][key] == model
                )


def test_chat_proxy_empty_second_model_falls_back_to_first():
    config_store.update_config("MODEL", "primary-model")
    config_store.update_config("MODEL_2", "")
    upstream = _mock_upstream(_mock_llm_answer("Answer"))

    with patch("core.chat.httpx.AsyncClient", return_value=upstream):
        response = client.post(
            "/api/chat?type=2",
            headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
            json={"messages": [{"role": "user", "content": "Question"}]},
        )

    assert response.status_code == 200
    assert upstream.build_request.call_args.kwargs["json"]["model"] == "primary-model"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["dynamic-model", ""])
def test_chat_dynamic_profile_reads_updated_settings_and_activation(
    monkeypatch, strict_llm_transport, stream, model
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setenv("ADMIN_API_TOKEN", "profiles-admin-test-token")
    admin = {"Authorization": "Bearer profiles-admin-test-token"}
    config_store.update_config("MODEL", "primary-model")
    created = client.post(
        "/api/admin/profiles", headers=admin, json={"label": "Dynamic"}
    )
    assert created.status_code == 201
    profile_id = created.json()["id"]
    chat = {
        "messages": [{"role": "user", "content": "Question 日本語"}],
        "stream": stream,
    }
    upstream = (
        httpx.Response(200, content=b"data: [DONE]\n\n")
        if stream
        else httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})
    )
    for current_model in (model, "changed-model"):
        response = client.patch(
            f"/api/admin/profiles/{profile_id}",
            headers=admin,
            json={"model": current_model},
        )
        assert response.status_code == 200
        activated = client.put(
            "/api/admin/profiles/active",
            headers=admin,
            json={"profile_ids": [1, 2, profile_id]},
        )
        assert activated.status_code == 200
        requests = strict_llm_transport(
            {**chat, "model": current_model or "primary-model"}, upstream
        )
        response = client.post(
            f"/api/chat?type={profile_id}",
            headers={"Authorization": "Bearer chat-only-test-key"},
            json={**chat, "model": "untrusted-model"},
        )
        assert response.status_code == 200
        assert len(requests) == 1
        if stream:
            assert response.content == b"data: [DONE]\n\n"
            assert response.headers["content-type"].startswith("text/event-stream")
        else:
            assert response.json() == {"choices": [{"message": {"content": "Answer"}}]}

    assert (
        client.put(
            "/api/admin/profiles/active", headers=admin, json={"profile_ids": [1, 2]}
        ).status_code
        == 200
    )
    response = client.post(
        f"/api/chat?type={profile_id}",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=chat,
    )
    assert response.status_code == 404
    assert len(requests) == 1


@pytest.mark.parametrize(
    "model_type", [None, "", "1", "2", "3", "999", "bad", "0", "-1"]
)
def test_chat_profile_selection_and_authorization(monkeypatch, model_type):
    inactive = config_store.create_profile("private-inactive-label")
    assert inactive.id == 3
    url = "/api/chat" if model_type is None else f"/api/chat?type={model_type}"
    upstream = _mock_upstream(_mock_llm_answer("Answer"))
    with patch("core.chat.httpx.AsyncClient", return_value=upstream):
        denied = client.post(url, json={"messages": [{"role": "user", "content": "Q"}]})
        assert denied.status_code == 401
        assert upstream.build_request.call_count == 0
        response = client.post(
            url,
            headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
            json={"messages": [{"role": "user", "content": "Question"}]},
        )
    if model_type in (None, "", "1", "2"):
        assert response.status_code == 200
        key = "MODEL_2" if model_type == "2" else "MODEL"
        config = config_store.get_config()
        assert upstream.build_request.call_args.kwargs["json"]["model"] == (
            config[key] or config["MODEL"]
        )
    else:
        assert response.status_code == (404 if model_type in ("3", "999") else 422)
        assert upstream.build_request.call_count == 0
        assert "private-inactive-label" not in response.text
        if model_type in ("3", "999"):
            assert response.json() == {"detail": "Profile unavailable."}


def test_chat_rejects_inactive_historical_profile(monkeypatch):
    monkeypatch.setenv("MAX_PROFILES", "1")
    config_store.initialize_database()
    with patch("core.chat.httpx.AsyncClient") as upstream:
        response = client.post(
            "/api/chat?type=2",
            headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
            json={"messages": [{"role": "user", "content": "Q"}]},
        )
    assert response.status_code == 404
    upstream.assert_not_called()


@pytest.mark.parametrize("policy", ["1", "3"])
def test_chat_refuses_inconsistent_activation_policy(monkeypatch, policy):
    monkeypatch.setenv("MAX_PROFILES", policy)
    if policy == "3":
        from dataclasses import replace

        profiles = config_store.list_profiles()
        monkeypatch.setattr(
            config_store,
            "list_profiles",
            lambda: [replace(profile, is_active=False) for profile in profiles],
        )
    with patch("core.chat.httpx.AsyncClient") as upstream:
        response = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
            json={"messages": [{"role": "user", "content": "Q"}]},
        )
    assert response.status_code == 503
    upstream.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("source_id,context_id", [(1, 1), (2, 1), (2, 2), (None, 3)])
def test_dynamic_profile_rag_uses_shared_corpus_and_own_settings(
    monkeypatch, tmp_path, strict_llm_transport, stream, source_id, context_id
):
    from core.rag import search as rag
    from core.rag import index as rag_index

    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setenv(
        "RAG_DOCS_DIR_2", str(tmp_path / "docs2") if context_id == 2 else ""
    )
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_DOCS_DIR", str(tmp_path / "docs1"))
    monkeypatch.setattr(
        rag, "RAG_DOCS_DIR_2", str(tmp_path / "docs2") if context_id == 2 else ""
    )
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    monkeypatch.setattr(rag, "RAG_CONTEXT_HEADER", "References:")
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "_profile_locks", {})
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path / "indexes"))
    config_store.update_profile(
        2, {"rag_context_profile_id": 2 if context_id == 2 else 1}
    )
    profile = config_store.create_profile("Dynamic", source_profile_id=source_id)
    if source_id is None:
        config_store.update_profile(profile.id, {"rag_context_profile_id": profile.id})
    config_store.set_active_profiles([1, 2, profile.id])
    prompt = "  Dynamic prompt\r\n日本語  "
    messages = [{"role": "user", "content": "Question"}]
    knowledge = MagicMock()
    knowledge.search = MagicMock(
        return_value=[SimpleNamespace(content="Shared reference")]
    )
    upstream = (
        httpx.Response(200, content=b"data: [DONE]\n\n")
        if stream
        else httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})
    )
    with (
        patch.object(
            rag_index, "get_active_table", return_value="shared-table"
        ) as table,
        patch.object(rag_index, "_table_exists", return_value=True),
        patch.object(rag_index, "_build_knowledge", return_value=knowledge) as build,
    ):
        for model in ("dynamic-model-v1", "dynamic-model-v2"):
            config_store.update_profile(
                profile.id, {"model": model, "system_prompt": prompt}
            )
            expected_messages = messages
            if context_id:
                expected_messages = [
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": "Question\n\nReferences:\n<references>\n[1] Shared reference\n</references>",
                    },
                ]
            requests = strict_llm_transport(
                {"messages": expected_messages, "model": model, "stream": stream},
                upstream,
            )
            response = client.post(
                f"/api/chat?type={profile.id}",
                headers={"Authorization": "Bearer chat-only-test-key"},
                json={"messages": messages, "stream": stream},
            )
            assert response.status_code == 200
            assert len(requests) == 1
            if context_id:
                table.assert_called_with(str(context_id))
                build.assert_called_with(
                    "shared-table", reranker=config_store.get_reranker_settings()
                )
                agent = rag._profiles[
                    (
                        str(context_id),
                        "shared-table",
                        model,
                        config_store.get_reranker_settings(),
                    )
                ]
                assert agent.model is not None
                assert agent.model.id == model
            else:
                table.assert_not_called()
                build.assert_not_called()
    assert knowledge.search.call_count == (2 if context_id else 0)


@pytest.mark.parametrize("context_id", [None, 2, 3])
@pytest.mark.parametrize("stream", [False, True])
def test_dynamic_profile_cannot_silently_fall_back_to_another_rag_corpus(
    monkeypatch, tmp_path, context_id, stream
):
    from core.rag import search as rag
    from core.rag import index as rag_index

    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(tmp_path / "docs2"))
    config_store.update_profile(2, {"rag_context_profile_id": 2})
    profile = config_store.create_profile(
        "Dynamic", source_profile_id=2 if context_id else None
    )
    if context_id == 3:
        config_store.update_profile(profile.id, {"rag_context_profile_id": profile.id})
    config_store.set_active_profiles([1, 2, profile.id])
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "")
    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path / "indexes"))
    with patch("core.chat.httpx.AsyncClient") as upstream:
        response = client.post(
            f"/api/chat?type={profile.id}",
            headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
            json={"messages": [{"role": "user", "content": "Q"}], "stream": stream},
        )
    assert response.status_code == 503
    assert "RAG context unavailable" in response.json()["detail"]
    upstream.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_ignores_unavailable_rag_context(
    monkeypatch, tmp_path, strict_llm_transport, stream
):
    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setenv("RAG_DOCS_DIR_2", str(tmp_path / "docs2"))
    profile = config_store.create_profile("Dynamic", source_profile_id=2)
    config_store.set_active_profiles([1, 2, profile.id])
    monkeypatch.setenv("RAG_DOCS_DIR_2", "")
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    mock_rag = _mock_rag(monkeypatch)
    messages = [{"role": "user", "content": "Question"}]
    upstream = (
        httpx.Response(200, content=b"data: [DONE]\n\n")
        if stream
        else httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})
    )
    requests = strict_llm_transport(
        {
            "messages": messages,
            "model": profile.model or config_store.get_config()["MODEL"],
            "stream": stream,
        },
        upstream,
    )
    result = client.post(
        f"/api/chat?type={profile.id}",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json={"messages": messages, "stream": stream},
    )
    assert result.status_code == 200
    assert len(requests) == 1
    mock_rag.inject_context_with_docs.assert_not_awaited()


def test_chat_supports_active_nonconsecutive_ids(monkeypatch, strict_llm_transport):
    monkeypatch.setenv("MAX_PROFILES", "3")
    for identity in range(3, 18):
        assert config_store.create_profile(f"Saved {identity}").id == identity
    config_store.set_active_profiles([1, 2, 17])
    config_store.update_profile(17, {"model": "model-17"})
    messages = [{"role": "user", "content": "Question"}]
    requests = strict_llm_transport(
        {"messages": messages, "model": "model-17"},
        httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]}),
    )
    response = client.post(
        "/api/chat?type=17",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json={"messages": messages},
    )
    assert response.status_code == 200
    assert len(requests) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_dynamic_profile_keeps_one_snapshot_through_inflight_changes(
    monkeypatch, strict_llm_transport, stream
):
    from core.rag import search as rag
    from core.rag import index as rag_index

    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    monkeypatch.setattr(rag, "RAG_NO_DOCS_MESSAGE", "No references")
    monkeypatch.setattr(rag, "RAG_CONTEXT_HEADER", "References:")
    monkeypatch.setattr(rag, "_profiles", {})
    monkeypatch.setattr(rag, "_profile_locks", {})
    profile = config_store.create_profile("Dynamic", source_profile_id=1)
    config_store.update_profile(
        profile.id, {"model": "model-v1", "system_prompt": "prompt-v1"}
    )
    config_store.set_active_profiles([1, 2, profile.id])

    def search(query):
        config_store.update_profile(
            profile.id, {"model": "model-v2", "system_prompt": "prompt-v2"}
        )
        config_store.set_active_profiles([1, 2])
        return []

    knowledge = MagicMock()
    knowledge.search = MagicMock(side_effect=search)
    upstream = (
        httpx.Response(200, content=b"data: [DONE]\n\n")
        if stream
        else httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})
    )
    with (
        patch.object(rag_index, "get_active_table", return_value="shared-table"),
        patch.object(rag_index, "_table_exists", return_value=True),
        patch.object(rag_index, "_build_knowledge", return_value=knowledge),
    ):
        for version in ("v1", "v2"):
            expected = {
                "messages": [
                    {"role": "system", "content": f"prompt-{version}"},
                    {
                        "role": "user",
                        "content": "Question\n\nReferences:\n<references>\nNo references\n</references>",
                    },
                ],
                "model": f"model-{version}",
                "stream": stream,
            }
            requests = strict_llm_transport(expected, upstream)
            response = client.post(
                f"/api/chat?type={profile.id}",
                headers={"Authorization": "Bearer chat-only-test-key"},
                json={
                    "messages": [{"role": "user", "content": "Question"}],
                    "stream": stream,
                },
            )
            assert response.status_code == 200
            assert len(requests) == 1
            denied = client.post(
                f"/api/chat?type={profile.id}",
                headers={"Authorization": "Bearer chat-only-test-key"},
                json={"messages": [{"role": "user", "content": "Question"}]},
            )
            assert denied.status_code == 404
            assert len(requests) == 1
            config_store.set_active_profiles([1, 2, profile.id])


@pytest.mark.parametrize("secondary_model", ["", "secondary-model"])
@pytest.mark.parametrize("model_type", ["2", "02"])
@pytest.mark.parametrize("stream", [False, True])
def test_second_rag_profile_uses_effective_model(
    tmp_path, monkeypatch, secondary_model, stream, model_type, corpus_paths
):
    from core.rag import search as rag
    from core.rag import index as rag_index

    monkeypatch.setattr(rag_index, "LANCEDB_PATH", str(tmp_path / "indexes"))
    rag_index._write_index_json(
        rag_index._embedding_path("profile_2_table"),
        config_store.get_embedding_settings(),
    )
    docs1 = tmp_path / "docs1"
    docs2 = tmp_path / "docs2"
    docs1.mkdir()
    docs2.mkdir()
    corpus_paths(docs1=docs1, docs2=docs2)
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_DOCS_DIR", str(docs1))
    monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", str(docs2))
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
    monkeypatch.setattr(rag, "_profiles", {})
    config_store.update_config("MODEL_2", secondary_model)
    config_store.update_config("RAG_SYSTEM_PROMPT", "Profile 1 prompt")
    config_store.update_config("RAG_SYSTEM_PROMPT_2", "Profile 2 prompt")
    knowledge = MagicMock()
    knowledge.search = MagicMock(
        return_value=[SimpleNamespace(content="Profile 2 reference")]
    )
    response = (
        _sse_response([b"data: [DONE]\n\n"]) if stream else _mock_llm_answer("Answer")
    )
    upstream = _mock_upstream(response)
    previous_agent = None

    with (
        patch.object(
            rag_index, "get_active_table", return_value="profile_2_table"
        ) as active_table,
        patch.object(rag_index, "_table_exists", return_value=True),
        patch.object(
            rag_index, "_build_knowledge", return_value=knowledge
        ) as build_knowledge,
        patch("core.chat.httpx.AsyncClient", return_value=upstream),
    ):
        for primary_model in ("primary-v1", "primary-v2"):
            config_store.update_config("MODEL", primary_model)
            expected_model = secondary_model or primary_model
            result = client.post(
                f"/api/chat?type={model_type}",
                headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
                json={
                    "messages": [{"role": "user", "content": "Question"}],
                    "stream": stream,
                },
            )

            assert result.status_code == 200
            sent = upstream.build_request.call_args.kwargs["json"]
            assert sent["model"] == expected_model
            assert sent["messages"][0] == {
                "role": "system",
                "content": "Profile 2 prompt",
            }
            assert "Profile 2 reference" in sent["messages"][-1]["content"]
            assert rag._resolve_profile("2", config_store.get_config()) == (
                "2",
                expected_model,
                str(docs2),
            )
            agent, _ = rag.get_agent("2")
            assert agent.model is not None
            assert agent.model.id == expected_model
            assert (
                agent
                is rag._profiles[
                    (
                        "2",
                        "profile_2_table",
                        expected_model,
                        config_store.get_reranker_settings(),
                    )
                ]
            )
            active_table.assert_called_with("2")
            build_knowledge.assert_called_with(
                "profile_2_table", reranker=config_store.get_reranker_settings()
            )
            if previous_agent is not None:
                if secondary_model:
                    assert agent is previous_agent
                else:
                    assert agent is not previous_agent
            previous_agent = agent


def test_chat_proxy_preserves_config_snapshot_during_rag(monkeypatch):
    from core.rag import search as rag

    config_store.update_config("MODEL", "model-v1")
    config_store.update_config("RAG_SYSTEM_PROMPT", "prompt-v1")
    monkeypatch.setattr(main.chat_settings, "rag_mode", True)
    monkeypatch.setattr(main.chat_service, "rag", rag)
    monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)

    def search(query):
        config_store.update_config("MODEL", "model-v2")
        config_store.update_config("RAG_SYSTEM_PROMPT", "prompt-v2")
        return []

    agent = MagicMock()
    agent.knowledge.search = MagicMock(side_effect=search)
    monkeypatch.setattr(rag, "get_agent", lambda model_type, config: (agent, "table"))
    upstream = _mock_upstream(_mock_llm_answer("Answer"))

    with patch("core.chat.httpx.AsyncClient", return_value=upstream):
        for version in ("v1", "v2"):
            response = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
                json={"messages": [{"role": "user", "content": "Question"}]},
            )

            assert response.status_code == 200
            sent = upstream.build_request.call_args.kwargs["json"]
            assert sent["model"] == f"model-{version}"
            assert sent["messages"][0] == {
                "role": "system",
                "content": f"prompt-{version}",
            }


@pytest.mark.parametrize("model_type", ["1", "2"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("rag_enabled", [False, True])
def test_config_api_updates_chat_without_restart(
    monkeypatch, model_type, stream, rag_enabled
):
    monkeypatch.setenv("ADMIN_API_TOKEN", "configuration-admin-token")
    monkeypatch.setattr(main.chat_settings, "rag_mode", rag_enabled)
    if rag_enabled:
        from core.rag import search as rag
        from core.rag import index as rag_index

        monkeypatch.setattr(
            rag_index,
            "table_embedding_settings",
            lambda _: config_store.get_embedding_settings(),
        )
        knowledge = MagicMock()
        knowledge.search = MagicMock(return_value=[])
        monkeypatch.setattr(main.chat_service, "rag", rag)
        monkeypatch.setattr(rag, "RAG_DOCS_DIR_2", "./documents2")
        monkeypatch.setattr(rag, "RAG_REWRITE_QUERY", False)
        monkeypatch.setattr(rag, "_profiles", {})
        monkeypatch.setattr(
            rag_index, "get_active_table", lambda profile: f"table_{profile}"
        )
        monkeypatch.setattr(rag_index, "_table_exists", lambda table: True)
        monkeypatch.setattr(
            rag_index, "_build_knowledge", lambda table, **kwargs: knowledge
        )
    chunks = [
        b'data: {"choices": [{"delta": {"content": "Answer"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    response = _sse_response(chunks) if stream else _mock_llm_answer("Answer")
    upstream = _mock_upstream(response)

    with patch("core.chat.httpx.AsyncClient", return_value=upstream):
        for version in ("v1", "v2"):
            changes = {
                "MODEL": f"primary-{version}",
                "MODEL_2": f"secondary-{version}",
                "RAG_SYSTEM_PROMPT": f"Primary prompt {version}",
                "RAG_SYSTEM_PROMPT_2": f"Secondary prompt {version}",
            }
            updated = client.patch(
                "/api/admin/config",
                headers={"Authorization": "Bearer configuration-admin-token"},
                json=changes,
            )
            assert updated.status_code == 200
            assert updated.json() == changes

            result = client.post(
                f"/api/chat?type={model_type}",
                headers={"Authorization": f"Bearer {main.chat_settings.access_key}"},
                json={
                    "messages": [{"role": "user", "content": "Question"}],
                    "stream": stream,
                },
            )

            assert result.status_code == 200
            if stream:
                assert result.content == b"".join(chunks)
            else:
                assert result.json()["choices"][0]["message"]["content"] == "Answer"
            sent = upstream.build_request.call_args.kwargs["json"]
            model_key = "MODEL_2" if model_type == "2" else "MODEL"
            assert sent["model"] == changes[model_key]
            if rag_enabled:
                prompt_key = (
                    "RAG_SYSTEM_PROMPT_2" if model_type == "2" else "RAG_SYSTEM_PROMPT"
                )
                assert sent["messages"][0] == {
                    "role": "system",
                    "content": changes[prompt_key],
                }
                agent, _ = rag.get_agent(model_type)
                assert agent.model is not None
                assert agent.model.id == changes[model_key]


@pytest.mark.parametrize("status", [401, 403, 429, 500])
@pytest.mark.parametrize("stream", [False, True])
def test_chat_proxy_upstream_error(
    strict_llm_transport, llm_clients, monkeypatch, status, stream
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    config_store.update_config("MODEL", "primary-model")
    messages = [{"role": "user", "content": "Bonjour"}]
    requests = strict_llm_transport(
        {"messages": messages, "model": "primary-model", "stream": stream},
        httpx.Response(status, json={"detail": "private upstream diagnostic"}),
    )

    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json={"messages": messages, "stream": stream},
    )

    assert len(requests) == 1
    assert response.status_code == 502
    assert response.json() == {
        "detail": "Error communicating with the assistant service."
    }
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


def test_chat_proxy_malformed_upstream_is_generic(
    strict_llm_transport, llm_clients, monkeypatch
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    payload = {"messages": [{"role": "user", "content": "Question"}]}
    requests = strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]},
        httpx.Response(200, content=b"private llm-only-test-key diagnostic"),
    )
    response = client.post(
        "/api/chat",
        headers={"Authorization": "Bearer chat-only-test-key"},
        json=payload,
    )
    assert len(requests) == 1
    assert response.status_code == 502
    assert response.json() == {"detail": "Invalid response from the assistant service."}
    assert len(llm_clients) == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stage", ["request", "send", "cancel"])
def test_chat_http_client_closes_on_failure(
    strict_llm_transport, llm_clients, monkeypatch, stream, stage
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    client_type = httpx.AsyncClient
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": stream}
    failure = (
        asyncio.CancelledError()
        if stage == "cancel"
        else RuntimeError("private diagnostic")
    )
    strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]}, failure
    )
    if stage == "request":
        monkeypatch.setattr(
            client_type, "build_request", MagicMock(side_effect=failure)
        )

    sent = []
    if stage == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_call_chat_asgi(payload, sent))
        assert not sent
    else:
        asyncio.run(_call_chat_asgi(payload, sent))
        assert sent[0]["status"] == 500
        assert json.loads(b"".join(message.get("body", b"") for message in sent)) == {
            "detail": "Internal server error."
        }
    assert len(llm_clients) == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


def test_chat_http_client_closes_unread_provider_error(
    strict_llm_transport, llm_clients, monkeypatch
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    stream = _ClosingSSE([b"private diagnostic"])
    upstream = httpx.Response(500, stream=stream)
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": True}
    strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]}, upstream
    )
    sent = []
    asyncio.run(_call_chat_asgi(payload, sent))
    assert sent[0]["status"] == 502
    assert json.loads(b"".join(message.get("body", b"") for message in sent)) == {
        "detail": "Error communicating with the assistant service."
    }
    assert not stream.reached_eof
    assert stream.closed
    assert stream.close_calls == 1
    assert upstream.is_closed
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


@pytest.mark.parametrize("fail_send_on", ["http.response.start", "http.response.body"])
def test_chat_http_client_closes_on_asgi_send_failure(
    sse_endpoint, llm_clients, fail_send_on
):
    stream = _ClosingSSE([_sse_delta("Answer")])
    payload, _ = sse_endpoint(stream)
    with pytest.raises(ClientDisconnect):
        asyncio.run(
            _call_chat_asgi(payload, [], spec_version="2.4", fail_send_on=fail_send_on)
        )
    assert stream.closed
    assert stream.close_calls == 1
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


def test_chat_http_client_closes_if_response_close_fails(
    strict_llm_transport, llm_clients, monkeypatch
):
    monkeypatch.setattr(main.chat_settings, "rag_mode", False)
    stream = _ClosingSSE([b"private diagnostic"])

    async def fail_close():
        await anyio.lowlevel.checkpoint()
        raise httpx.CloseError("simulated close failure")

    monkeypatch.setattr(stream, "aclose", fail_close)
    upstream = httpx.Response(500, stream=stream)
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": True}
    strict_llm_transport(
        {**payload, "model": config_store.get_config()["MODEL"]}, upstream
    )
    sent = []
    asyncio.run(_call_chat_asgi(payload, sent))
    assert sent[0]["status"] == 502
    assert json.loads(b"".join(message.get("body", b"") for message in sent)) == {
        "detail": "Error communicating with the assistant service."
    }
    assert llm_clients[0].is_closed
    llm_clients[0].aclose.assert_awaited_once()


def test_chat_cancellation_during_upstream_send_closes_client_and_logs(
    strict_llm_transport, monkeypatch, tmp_path, llm_clients
):
    """Ownership phase 1: cancellation while open_upstream sends must close the
    client under a shielded scope and log request_interrupted — before any
    streaming response could take ownership of the connection."""
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    payload = {"messages": [{"role": "user", "content": "Question"}], "stream": False}
    original_close = httpx.AsyncClient.aclose

    async def close_with_checkpoint(client):
        await anyio.lowlevel.checkpoint()
        await original_close(client)

    monkeypatch.setattr(httpx.AsyncClient, "aclose", close_with_checkpoint)

    async def exercise_cancelled_request():
        with anyio.CancelScope() as scope:

            async def cancel_during_send(_request):
                scope.cancel()
                await anyio.lowlevel.checkpoint()
                pytest.fail("The upstream send should have been cancelled")

            requests = strict_llm_transport(
                {**payload, "model": config_store.get_config()["MODEL"]},
                cancel_during_send,
            )
            with pytest.raises(asyncio.CancelledError):
                await _call_chat_asgi(payload, [])
            assert len(requests) == 1

    asyncio.run(exercise_cancelled_request())
    assert llm_clients[0].is_closed
    (row,) = chat_logs.read_rich_rows(_today_log_file(tmp_path))
    assert row[12] == "request_interrupted"


def _csv_log_failure(monkeypatch):
    def boom(log):
        raise OSError("écriture CSV impossible")

    monkeypatch.setattr(chat_logs, "log_to_csv", boom)


@patch("core.chat.httpx.AsyncClient")
def test_chat_proxy_csv_log_failure(mock_client_cls, monkeypatch):
    _csv_log_failure(monkeypatch)
    mock_client = _mock_upstream(_mock_llm_answer("Réponse."))
    mock_client_cls.return_value = mock_client

    response = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
        json={"messages": [{"role": "user", "content": "Bonjour"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Réponse."


@patch("core.chat.httpx.AsyncClient")
def test_chat_proxy_streaming_csv_log_failure(mock_client_cls, monkeypatch):
    _csv_log_failure(monkeypatch)
    chunks = [
        b'data: {"choices": [{"delta": {"content": "Bon"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    mock_client = _mock_upstream(_sse_response(chunks))
    mock_client_cls.return_value = mock_client

    response = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {os.getenv('CHATBOT_ACCESS_KEY')}"},
        json={"messages": [{"role": "user", "content": "Bonjour"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.content == b"".join(chunks)


def _today_log_file(base_dir):
    return base_dir / f"logs_{datetime.now().strftime('%Y-%m-%d')}.csv"


def _make_log(question, answer, **kwargs):
    return chat_logs.ChatLog(
        request_id=kwargs.pop("request_id", "req-test"),
        question=question,
        answer=answer,
        timestamp=kwargs.pop("timestamp", "2026-11-23T12:00:00+00:00"),
        **kwargs,
    )


def test_log_to_csv_new_file(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    chat_logs.log_to_csv(_make_log("Question ?", "Réponse."))
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 4
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    data_row = rows[1]
    assert data_row[2] == "Question ?"
    assert data_row[3] == "Réponse."
    assert data_row[10] == "2026-11-23T12:00:00+00:00"
    assert rows[3] == ["#STATS", "Nombre requêtes utilisateur", "1"]


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_log_to_csv_appends_and_updates_stats(tmp_path, monkeypatch, line_ending):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    exchanges = [
        ('Q1, "inscription" ?', 'A1, "première réponse".'),
        (
            f"  Q2{line_ending}日本語  ",
            f"  A2{line_ending}Zoë{line_ending}Ελλάδα  ",
        ),
        ("Question répétée ?", "Même réponse."),
        ("Question répétée ?", "Même réponse."),
    ]
    previous_entries = []
    for count, (question, answer) in enumerate(exchanges, 1):
        chat_logs.log_to_csv(_make_log(question, answer))

        with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == chat_logs.RICH_LOG_COLUMNS
        assert rows[-2:] == [
            [],
            ["#STATS", "Nombre requêtes utilisateur", str(count)],
        ]
        entries = rows[1:-2]
        assert [row[2:4] for row in entries] == [[q, a] for q, a in exchanges[:count]]
        assert entries[:-1] == previous_entries
        previous_entries = entries


def test_log_to_csv_concurrent_writes(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    n_threads = 10
    barrier = threading.Barrier(n_threads)

    def worker(i):
        barrier.wait()
        chat_logs.log_to_csv(_make_log(f"Q{i}", f"A{i}", request_id=f"req-{i}"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with _today_log_file(tmp_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert rows[-1] == ["#STATS", "Nombre requêtes utilisateur", str(n_threads)]
    data_rows = rows[1:-2]
    assert len(data_rows) == n_threads
    questions = {r[2] for r in data_rows}
    assert questions == {f"Q{i}" for i in range(n_threads)}


def test_log_to_csv_migrates_legacy_rows(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    today = datetime.now().strftime("%Y-%m-%d")
    csv_file = log_dir / f"logs_{today}.csv"
    csv_file.write_text(
        "Timestamp,User,Assistant\n2026-01-01 10:00:00,Ancienne question,Ancienne réponse.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    chat_logs.log_to_csv(_make_log("Nouvelle question", "Nouvelle réponse."))
    with csv_file.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == chat_logs.RICH_LOG_COLUMNS
    assert len(rows) == 5
    legacy_row = rows[1]
    assert legacy_row[2] == "Ancienne question"
    assert legacy_row[3] == "Ancienne réponse."
    assert legacy_row[10] == "2026-01-01 10:00:00"
    new_row = rows[2]
    assert new_row[2] == "Nouvelle question"
    assert new_row[3] == "Nouvelle réponse."
    assert rows[4] == ["#STATS", "Nombre requêtes utilisateur", "2"]


def test_log_to_csv_rag_fields(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    log = chat_logs.ChatLog(
        request_id="req-123",
        question="Q RAG",
        answer="A RAG",
        question_id="test-001",
        retrieved_contexts=["passage A", "passage B"],
        retrieved_sources=[
            {"source": "doc.pdf", "source_url": None, "page": 3, "chunk": 1},
            {"source": "doc.pdf", "source_url": None, "page": 4, "chunk": 2},
        ],
        retrieval_k=10,
        retrieved_count=4,
        profile_id="1",
        rag_mode=True,
        model="gpt-4",
        timestamp="2026-11-23T12:00:00+00:00",
        latency_ms=1500,
    )
    chat_logs.log_to_csv(log)
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    data_row = rows[1]
    assert data_row[0] == "req-123"
    assert data_row[1] == "test-001"
    assert data_row[2] == "Q RAG"
    assert data_row[3] == "A RAG"
    assert json.loads(data_row[4]) == ["passage A", "passage B"]
    assert json.loads(data_row[5]) == [
        {"source": "doc.pdf", "source_url": None, "page": 3, "chunk": 1},
        {"source": "doc.pdf", "source_url": None, "page": 4, "chunk": 2},
    ]
    assert data_row[6] == "10"
    assert data_row[13] == "4"
    assert data_row[7] == "1"
    assert data_row[8] == "true"
    assert data_row[9] == "gpt-4"
    assert data_row[10] == "2026-11-23T12:00:00+00:00"
    assert data_row[11] == "1500"
    assert data_row[12] == ""


def test_log_to_csv_task_error(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    log = chat_logs.ChatLog(
        request_id="req-err",
        question="Q erreur",
        answer="",
        task_error="upstream timeout",
        timestamp="2026-11-23T12:00:00+00:00",
        latency_ms=500,
    )
    chat_logs.log_to_csv(log)
    with _today_log_file(log_dir).open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    data_row = rows[1]
    assert data_row[2] == "Q erreur"
    assert data_row[3] == ""
    assert data_row[12] == "upstream timeout"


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
