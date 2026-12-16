import sys
from concurrent.futures import Future
from copy import deepcopy
from functools import partial
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import api_client
from ui import chat_jobs
from ui.components import live_text_area


@pytest.fixture(autouse=True)
def restore_main_module():
    # AppTest remplace sys.modules["__main__"] par le module du script exécuté
    # sans le restaurer. La méthode de démarrage "spawn" de multiprocessing
    # ré-exécute __main__ par chemin dans chaque worker : une exécution AppTest
    # non restaurée ferait relancer l'application Streamlit entière dans les
    # workers des tests spawn ultérieurs. On restaure le module d'origine après
    # chaque test, succès ou échec.
    original = sys.modules["__main__"]
    try:
        yield
    finally:
        sys.modules["__main__"] = original


@pytest.fixture(autouse=True)
def app_test_prompt_input(monkeypatch):
    # AppTest cannot drive Components v2. Browser tests cover the real input;
    # retain native widgets here to exercise the existing configuration workflows.
    monkeypatch.setattr(live_text_area, "live_text_area", st.text_area)
    monkeypatch.setattr(api_client, "list_chat_models", lambda: [])
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: [])
    monkeypatch.setattr(
        api_client,
        "prepare_chat",
        lambda *args, **kwargs: partial(api_client.send_chat, *args, **kwargs),
    )

    def immediate(function):
        future = Future()
        try:
            future.set_result(function())
        except Exception as error:
            future.set_exception(error)
        return future

    monkeypatch.setattr(chat_jobs, "submit", immediate)


def _slot_snapshot(data):
    """Simulate the slot API boundary while tests mutate their backend fixture."""
    active = {p["id"] for p in data["profiles"] if p["is_active"]}
    assigned = {
        slot["position"]: slot["profile_id"]
        for slot in data.get("slots", [])
        if slot["profile_id"] in active and slot["position"] <= data["max_profiles"]
    }
    for identity in sorted(active - set(assigned.values())):
        position = next(
            p for p in range(1, data["max_profiles"] + 1) if p not in assigned
        )
        assigned[position] = identity
    data["slots"] = [
        {"position": position, "profile_id": assigned.get(position)}
        for position in range(1, data["max_profiles"] + 1)
    ]
    return deepcopy(data)


@pytest.fixture
def slot_snapshot():
    """Expose the slot-API simulation helper to domain fixtures."""
    return _slot_snapshot


@pytest.fixture
def profile_data():
    return {
        "profiles": [
            {
                "id": 1,
                "label": "Profil 1",
                "model": "primary-model",
                "system_prompt": "  Premier prompt\nÉté  ",
                "rag_context_profile_id": 1,
                "is_active": True,
            },
            {
                "id": 2,
                "label": "Profil 2",
                "model": "secondary-model",
                "system_prompt": "Second prompt",
                "rag_context_profile_id": 2,
                "is_active": True,
            },
        ],
        "max_profiles": 2,
        "required_profile_ids": [1, 2],
    }


@pytest.fixture
def app(monkeypatch, profile_data) -> AppTest:
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    monkeypatch.setattr(
        api_client,
        "get_reranker_configuration",
        lambda profile_id: {
            "enabled": True,
            "model": "bge-reranker",
            "top_n": 7,
            "retrieval_k": 10,
        },
    )
    monkeypatch.setattr(
        api_client,
        "list_corpora",
        lambda: {
            "corpora": [
                {
                    "owner_profile_id": item["id"],
                    "display_name": f"Corpus de {item['label']}",
                    "owner_label": item["label"],
                }
                for item in profile_data["profiles"]
            ]
        },
    )
    monkeypatch.setattr(
        api_client,
        "get_corpus_info",
        lambda profil, **kwargs: {
            "owner_profile_id": int(profil),
            "initialized": True,
            "indexed": True,
            "status": {"status": "IDLE"},
        },
    )
    monkeypatch.setattr(api_client, "list_profiles", lambda: deepcopy(profile_data))
    monkeypatch.setattr(
        api_client, "list_profile_slots", lambda: _slot_snapshot(profile_data)
    )
    return AppTest.from_file(
        Path(__file__).resolve().parents[2] / "streamlit_app.py", default_timeout=10
    )
