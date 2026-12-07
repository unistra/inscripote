"""Prompt input state and real browser events against an isolated test UI."""

import json
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from ui.components import live_text_area


def test_live_input_preserves_drafts_and_only_revisions_explicit_resets(monkeypatch):
    state = {"prompt": "Saved prompt"}
    calls = []
    monkeypatch.setattr(live_text_area.st, "session_state", state)

    def mount(**kwargs):
        state.setdefault(kwargs["key"], kwargs["default"].copy())
        calls.append(kwargs)

    monkeypatch.setattr(
        live_text_area.st.components.v2, "component", lambda *a, **k: mount
    )
    changes = []

    def render():
        live_text_area.live_text_area(
            "Prompt système",
            key="prompt",
            height=180,
            on_change=lambda: changes.append(state["prompt"]),
            args=(),
        )

    render()
    state["prompt_live"]["value"] = "  New\n日本語  "
    calls[-1]["on_value_change"]()
    render()
    assert state["prompt"] == "  New\n日本語  "
    assert changes == ["  New\n日本語  "]
    assert calls[-1]["data"]["revision"] == 0
    state["prompt"] = "Reloaded prompt"
    render()
    assert state["prompt_live"]["value"] == "Reloaded prompt"
    assert calls[-1]["data"]["revision"] == 1
    render()
    assert calls[-1]["data"]["revision"] == 1
    assert changes == ["  New\n日本語  "]


def test_live_input_callbacks_are_bound_to_their_own_keys(monkeypatch):
    state = {"prompt_1": "First prompt", "prompt_2": "Second prompt"}
    calls = {}
    changes = []
    monkeypatch.setattr(live_text_area.st, "session_state", state)

    def mount(**kwargs):
        state.setdefault(kwargs["key"], kwargs["default"].copy())
        calls[kwargs["key"]] = kwargs

    monkeypatch.setattr(
        live_text_area.st.components.v2, "component", lambda *a, **k: mount
    )
    for identity in ("1", "2"):
        live_text_area.live_text_area(
            "Prompt système",
            key=f"prompt_{identity}",
            height=180,
            on_change=changes.append,
            args=(identity,),
        )
    state["prompt_1_live"]["value"] = "First draft"
    calls["prompt_1_live"]["on_value_change"]()
    assert state["prompt_1"] == "First draft"
    assert state["prompt_2"] == "Second prompt"
    assert state["prompt_2_live"]["value"] == "Second prompt"
    assert changes == ["1"]
    state["prompt_2_live"]["value"] = "Second draft"
    calls["prompt_2_live"]["on_value_change"]()
    assert state["prompt_1"] == "First draft"
    assert state["prompt_2"] == "Second draft"
    assert changes == ["1", "2"]


def _wait(check: Callable, timeout: float = 60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = check()
        except httpx.HTTPError:
            value = None
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for the isolated browser UI")


class _Browser:
    def __init__(self, connection):
        self.connection = connection
        self.counter = 0
        self.profile_id = 1

    def call(self, method: str, **params):
        self.counter += 1
        identity = self.counter
        self.connection.send(
            json.dumps({"id": identity, "method": method, "params": params})
        )
        while True:
            message = json.loads(self.connection.recv(timeout=15))
            if message.get("id") == identity:
                assert "error" not in message, message
                return message["result"]

    def evaluate(self, expression: str):
        result = self.call(
            "Runtime.evaluate",
            expression="""(() => {
                const section = id => document.querySelector(`.st-key-config_actions_${id}`)
                    ?.closest('[data-testid="stExpander"]');
                const editors = () => Array.from(section(PROFILE_ID)?.querySelectorAll('*') ?? [])
                    .flatMap(e => e.shadowRoot
                        ? Array.from(e.shadowRoot.querySelectorAll('textarea')) : []);
                const save = id => document.querySelector(`.st-key-config_save_${id} button`);
                const reload = id => document.querySelector(`.st-key-config_reload_${id} button`);
                const backend = () => JSON.parse(document.querySelector('[data-testid="stCode"] code').textContent);
                return (""".replace("PROFILE_ID", str(self.profile_id))
            + expression
            + "); })()",
            returnByValue=True,
        )
        assert "exceptionDetails" not in result, result
        return result["result"].get("value")

    def until(self, expression: str):
        return _wait(lambda: self.evaluate(expression))

    def select_profile(self, identity: int):
        self.profile_id = identity
        self.evaluate(
            f"section({identity}).querySelector('details').open || "
            f"section({identity}).querySelector('summary').click()"
        )
        self.until(
            f"save({identity}) !== null && editors().length === 1 && "
            f"section({identity}).querySelector('details').open"
        )


@pytest.fixture
def prompt_browser(tmp_path, request):
    chromium = shutil.which("chromium") or shutil.which("chromium-browser")
    if chromium is None:
        pytest.skip("Chromium is required for the prompt typing browser test")
    websocket = pytest.importorskip("websockets.sync.client")
    project = Path(__file__).resolve().parents[1]
    app = tmp_path / "prompt_test_app.py"
    other_page = tmp_path / "other.py"
    other_page.write_text("import streamlit as st\nst.caption('Autre page')\n")
    app.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(project)!r})\n"
        f"initial_prompt = {getattr(request, 'param', None)!r}\n"
        """
import json
from copy import deepcopy
import streamlit as st
from ui import api_client

profiles = st.session_state.setdefault('test_profiles', [
    dict(id=i, label=f'Campus {i}', model='test-model',
         system_prompt=initial_prompt if initial_prompt is not None else f'Prompt {i}\\nÉté 日本語',
         rag_context_profile_id=i, is_active=True) for i in (1, 2, 17)
])
st.session_state['backend_rag_mode'] = True
st.session_state.setdefault('patch_count', 0)
def snapshot():
    return dict(profiles=deepcopy(profiles), max_profiles=3, required_profile_ids=[1, 2],
                slots=[dict(position=n, profile_id=p['id']) for n, p in enumerate(profiles, 1)])
def update(identity, changes):
    st.session_state['patch_count'] += 1
    profile = next(p for p in profiles if p['id'] == identity)
    profile.update(changes)
    return deepcopy(profile)
api_client.list_profile_slots = snapshot
api_client.update_profile = update
api_client.list_chat_models = lambda: ['test-model', 'gateway-model']
rerankers = st.session_state.setdefault('test_rerankers', {
    p['id']: dict(enabled=True, model='test-reranker', top_n=7, retrieval_k=10)
    for p in profiles
})
api_client.get_reranker_configuration = lambda identity: deepcopy(rerankers[identity])
def update_reranker(identity, changes):
    rerankers[identity].update(changes)
    return deepcopy(rerankers[identity])
api_client.save_reranker_configuration = update_reranker
api_client.list_rag_models = lambda _: ['test-reranker']
""" + f"st.navigation([st.Page({str(project / 'ui/pages/configuration.py')!r}, "
        f"title='Configuration', default=True), st.Page({str(other_page)!r}, title='Autre')]).run()\n"
        + "st.code(json.dumps(dict(profiles=profiles, patches=st.session_state['patch_count'], "
        "drafts=st.session_state.get('config_draft', {}), rerankers=rerankers)))\n",
        encoding="utf-8",
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = []
    with (tmp_path / "browser.log").open("w") as log:
        try:
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "streamlit",
                        "run",
                        str(app),
                        "--server.address=127.0.0.1",
                        f"--server.port={port}",
                        "--server.headless=true",
                        "--server.fileWatcherType=none",
                        "--browser.gatherUsageStats=false",
                        "--theme.primaryColor=#0073aa",
                    ],
                    cwd=tmp_path,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
            _wait(
                lambda: httpx.get(
                    f"http://127.0.0.1:{port}/_stcore/health", timeout=1
                ).status_code
                == 200
            )
            browser_data = tmp_path / "chromium"
            processes.append(
                subprocess.Popen(
                    [
                        chromium,
                        "--headless",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        "--disable-background-networking",
                        "--disable-component-update",
                        "--disable-sync",
                        "--no-first-run",
                        "--no-proxy-server",
                        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                        "--remote-debugging-port=0",
                        f"--user-data-dir={browser_data}",
                        "about:blank",
                    ],
                    cwd=tmp_path,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
            active_port = browser_data / "DevToolsActivePort"
            _wait(active_port.exists)
            debug_port = active_port.read_text().splitlines()[0]
            target = httpx.get(f"http://127.0.0.1:{debug_port}/json/list").json()[0]
            with websocket.connect(target["webSocketDebuggerUrl"]) as connection:
                browser = _Browser(connection)
                browser.call("Page.navigate", url=f"http://127.0.0.1:{port}")
                browser.until(
                    "editors().length === 1 && save(1) !== null && "
                    "document.querySelector('[data-testid=stCode] code') !== null && "
                    "editors()[0].value === "
                    "backend().profiles[0].system_prompt.replace(/\\r\\n?/g, '\\n')"
                )
                assert browser.evaluate(
                    "Array.from(document.querySelectorAll('[data-testid=stExpander] details'))"
                    ".length === 3 && "
                    "Array.from(document.querySelectorAll('[data-testid=stExpander] details'))"
                    ".every(el => !el.open)"
                )
                browser.select_profile(1)
                yield browser
                browser.call("Browser.close")
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def test_profile_sections_preserve_independent_drafts_and_reranker_style(
    prompt_browser,
):
    browser = prompt_browser
    for identity in (2, 17):
        browser.select_profile(identity)
    assert browser.evaluate(
        "Array.from(document.querySelectorAll('[data-testid=stExpander] details'))"
        ".every(el => el.open)"
    )
    for identity in (1, 2):
        browser.select_profile(identity)
        browser.evaluate("(editors()[0].focus(), editors()[0].select())")
        browser.call("Input.insertText", text=f"Draft {identity}")
        browser.until(
            f"backend().drafts['{identity}'].system_prompt === 'Draft {identity}'"
        )
    browser.evaluate("section(1).querySelector('summary').click()")
    browser.until("!section(1).querySelector('details').open")
    assert browser.evaluate("section(2).querySelector('details').open")

    field = "document.querySelector('.st-key-rag_reranker_2_top_n input')"
    button = "document.querySelector('.st-key-rag_reranker_2_save button')"
    disabled_color = browser.evaluate(f"getComputedStyle({button}).backgroundColor")
    assert browser.evaluate(f"{button}.disabled")
    assert disabled_color == browser.evaluate(
        "getComputedStyle(document.querySelector('.st-key-rag_reranker_1_save button')).backgroundColor"
    )
    for value, disabled in (("8", False), ("7", True), ("8", False)):
        browser.evaluate(f"({field}.focus(), {field}.select())")
        browser.call("Input.insertText", text=value)
        browser.until(f"{button}.disabled === {str(disabled).lower()}")
        browser.until(
            f"getComputedStyle({button}).backgroundColor === "
            + json.dumps(disabled_color if disabled else "rgb(0, 115, 170)")
        )
    assert not browser.evaluate("section(1).querySelector('details').open")
    browser.evaluate("section(2).querySelector('summary').click()")
    browser.until("!section(2).querySelector('details').open")
    browser.select_profile(2)
    assert browser.evaluate("editors()[0].value") == "Draft 2"
    assert browser.evaluate(f"{field}.value") == "8"
    browser.evaluate(f"{button}.click()")
    browser.until(f"{button}.disabled && backend().rerankers['2'].top_n === 8")
    assert browser.evaluate("backend().rerankers['1'].top_n") == 7
    assert browser.evaluate("!save(1).disabled && !save(2).disabled")
    browser.select_profile(1)
    assert browser.evaluate("editors()[0].value") == "Draft 1"
    browser.evaluate("save(1).click()")
    browser.until("save(1).disabled && backend().patches === 1")
    browser.select_profile(2)
    assert browser.evaluate("editors()[0].value") == "Draft 2"
    assert browser.evaluate("!save(2).disabled && save(17).disabled")
    assert not browser.evaluate(
        "Array.from(document.querySelectorAll('[data-testid=stAlert]'))"
        ".some(el => /default value|Session State API|DuplicateElement/.test(el.textContent))"
    )


@pytest.mark.parametrize(
    "prompt_browser", [None, "", "Same prompt", "Same\r\n日本語"], indirect=True
)
def test_prompt_editing_only_marks_its_own_profile_dirty(prompt_browser):
    browser = prompt_browser
    originals = browser.evaluate("backend().profiles")
    assert browser.evaluate("save(1).disabled")
    browser.evaluate("(editors()[0].focus(), editors()[0].select())")
    browser.call("Input.insertText", text="Only profile 1 changed")
    browser.until("backend().drafts['1'].system_prompt === 'Only profile 1 changed'")
    drafts = browser.evaluate("backend().drafts")
    assert drafts["2"]["system_prompt"] == originals[1]["system_prompt"], drafts
    assert drafts["17"]["system_prompt"] == originals[2]["system_prompt"], drafts
    assert browser.evaluate("!save(1).disabled")
    for identity in (2, 17):
        browser.select_profile(identity)
        assert browser.evaluate(f"save({identity}).disabled")


@pytest.mark.parametrize("prompt_browser", [None, ""], indirect=True)
def test_prompt_save_and_reload_preserve_other_profile_drafts(prompt_browser):
    browser = prompt_browser
    for identity in (1, 2, 17):
        if identity != 1:
            browser.select_profile(identity)
        browser.evaluate("(editors()[0].focus(), editors()[0].select())")
        browser.call("Input.insertText", text=f"Draft {identity}")
        browser.until(
            f"backend().drafts['{identity}'].system_prompt === 'Draft {identity}'"
        )
        assert browser.evaluate(f"!save({identity}).disabled")
    browser.select_profile(1)
    browser.evaluate("save(1).click()")
    browser.until("backend().patches === 1 && save(1).disabled")
    browser.select_profile(2)
    assert browser.evaluate("editors()[0].value") == "Draft 2"
    assert browser.evaluate("!save(2).disabled")
    browser.evaluate("reload(2).click()")
    browser.until("save(2).disabled")
    browser.select_profile(17)
    assert browser.evaluate("editors()[0].value") == "Draft 17"
    assert browser.evaluate("!save(17).disabled")
    browser.select_profile(1)
    browser.evaluate("(editors()[0].focus(), editors()[0].select())")
    browser.call("Input.insertText", text="Another draft 1")
    browser.until("backend().drafts['1'].system_prompt === 'Another draft 1'")
    browser.select_profile(17)
    browser.evaluate("save(17).click()")
    browser.until("backend().patches === 2 && save(17).disabled")
    browser.select_profile(1)
    assert browser.evaluate("editors()[0].value") == "Another draft 1"
    assert browser.evaluate("!save(1).disabled")


@pytest.mark.parametrize(
    ("field_key", "button_key", "changed", "saved"),
    [
        ("config_1_retrieval_k", "config_save_1", "15", "10"),
        ("rag_reranker_1_top_n", "rag_reranker_1_save", "8", "7"),
    ],
)
def test_result_count_typing_updates_save_without_losing_focus(
    prompt_browser, field_key, button_key, changed, saved
):
    browser = prompt_browser
    field = f"document.querySelector('.st-key-{field_key} input')"
    button = f"document.querySelector('.st-key-{button_key} button')"
    assert browser.evaluate(f"{button}.disabled")
    browser.evaluate(f"({field}.focus(), {field}.select())")
    browser.call("Input.insertText", text=changed)
    browser.until(f"!{button}.disabled")
    assert browser.evaluate(f"document.activeElement === {field}")
    assert browser.evaluate("backend().patches") == 0
    browser.evaluate(f"{field}.select()")
    browser.call("Input.insertText", text=saved)
    browser.until(f"{button}.disabled")
    assert browser.evaluate(f"document.activeElement === {field}")


def test_prompt_typing_updates_buttons_without_blur_and_never_autosaves(prompt_browser):
    browser = prompt_browser
    for index, identity in enumerate((1, 2, 17)):
        if identity != 1:
            browser.select_profile(identity)
        original = browser.evaluate("editors()[0].value")
        browser.evaluate("(editors()[0].focus(), editors()[0].select())")
        browser.call("Input.insertText", text="x")
        browser.until(f"!save({identity}).disabled")
        assert browser.evaluate(
            "editors()[0].getRootNode().activeElement === editors()[0]"
        )
        assert browser.evaluate("backend().patches") == index
        assert (
            browser.evaluate(f"backend().profiles[{index}].system_prompt") == original
        )
        assert (
            browser.evaluate(f"getComputedStyle(save({identity})).backgroundColor")
            == "rgb(0, 115, 170)"
        )
        browser.evaluate("editors()[0].select()")
        browser.call("Input.insertText", text=original)
        browser.until(f"save({identity}).disabled")
        assert browser.evaluate(
            "editors()[0].getRootNode().activeElement === editors()[0]"
        )
        changed = original + "\n  Brouillon — 日本語  "
        browser.call("Input.insertText", text="\n  Brouillon — 日本語  ")
        browser.until(f"!save({identity}).disabled")
        browser.evaluate(f"save({identity}).click()")
        browser.until(f"save({identity}).disabled && backend().patches === {index + 1}")
        assert browser.evaluate(f"backend().profiles[{index}].system_prompt") == changed
        assert browser.evaluate("editors()[0].value") == changed

    # Multiple input events can overtake Python reruns. None may reset the text
    # or cursor to an older acknowledgment from the server.
    browser.evaluate("(editors()[0].focus(), editors()[0].select())")
    chunks = ["Saisie", " ", "rapide", "\n", "日本語", "  "]
    for chunk in chunks:
        browser.call("Input.insertText", text=chunk)
    rapid_text = "".join(chunks)
    browser.until(f"backend().drafts['17'].system_prompt === {json.dumps(rapid_text)}")
    assert browser.evaluate("editors()[0].value") == rapid_text
    assert browser.evaluate("editors()[0].selectionStart") == len(rapid_text)
    assert browser.evaluate("editors()[0].getRootNode().activeElement === editors()[0]")
    browser.select_profile(1)
    browser.evaluate(
        "(document.querySelector('.st-key-config_1_model input').focus(), "
        "document.querySelector('.st-key-config_1_model input').select())"
    )
    browser.call("Input.insertText", text="other-model")
    browser.until("backend().drafts['1'].model === 'other-model'")
    browser.select_profile(17)
    assert browser.evaluate("editors()[0].value") == rapid_text
    browser.evaluate(
        "Array.from(document.querySelectorAll('[data-testid=stSidebar] a'))"
        ".find(el => el.textContent.trim() === 'Autre').click()"
    )
    browser.until("editors().length === 0")
    browser.evaluate(
        "Array.from(document.querySelectorAll('[data-testid=stSidebar] a'))"
        ".find(el => el.textContent.trim() === 'Configuration').click()"
    )
    browser.until(
        f"editors().length === 1 && editors()[0].value === {json.dumps(rapid_text)}"
    )
    assert browser.evaluate("!save(17).disabled")
    assert browser.evaluate("backend().patches") == 3
    saved_prompt = browser.evaluate("backend().profiles[2].system_prompt")
    browser.evaluate("reload(17).click()")
    browser.until(
        f"editors()[0].value === {json.dumps(saved_prompt)} && save(17).disabled"
    )
    assert browser.evaluate("backend().patches") == 3
