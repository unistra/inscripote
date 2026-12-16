from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client


def test_ui_profile_workflow_with_real_fastapi_and_temporary_sqlite(
    config_db, monkeypatch
):
    from db import config_store
    import main
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("MAX_PROFILES", "3")
    monkeypatch.setattr(main, "RAG_MODE", False)
    prompt = "  Prompt enregistré\r\n日本語  "
    config_store.update_configs(
        {
            "MODEL": "primary-model",
            "MODEL_2": "secondary-model",
            "RAG_SYSTEM_PROMPT": prompt,
            "RAG_SYSTEM_PROMPT_2": prompt,
        }
    )
    requests = []
    with TestClient(main.app) as backend:

        def handle(request):
            requests.append((request.method, request.url.path))
            assert request.headers["Authorization"] == "Bearer ui-test-token"
            response = backend.request(
                request.method,
                request.url.path,
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(
                response.status_code, headers=response.headers, content=response.content
            )

        with httpx.Client(
            base_url="http://backend.test", transport=httpx.MockTransport(handle)
        ) as transport:
            monkeypatch.setattr(api_client, "_get_client", lambda: transport)
            at = AppTest.from_file(
                Path(__file__).parents[2] / "streamlit_app.py", default_timeout=10
            ).run()
            at.text_input[0].set_value("ui-test-token")
            at.button[0].click().run()
            at.switch_page("ui/pages/configuration.py").run()
            assert not at.exception and not at.text_area
            at.text_input(key="config_1_model").set_value("  ").run()
            assert at.button(key="config_save_1").disabled
            assert not at.exception
            assert "Renseignez un modèle valide" in at.error[0].value
            assert config_store.get_config()["MODEL"] == "primary-model"
            assert at.text_input(key="config_1_model").value == "  "
            at.text_input(key="config_1_model").set_value("proxy-model").run()
            at.button(key="config_save_1").click().run()
            assert config_store.get_config()["RAG_SYSTEM_PROMPT"] == prompt

            at.text_input(key="config_2_model").set_value("").run()
            at.button(key="config_save_2").click().run()
            assert config_store.get_config()["MODEL_2"] == ""
            original_profiles = config_store.list_profiles()

            at.text_input(key="config_new_3_None_empty_empty_label").set_value(
                "  PROFIL   2 "
            ).run()
            assert at.button(key="config_slot_3_None_apply").disabled
            assert any("déjà utilisé" in error.value for error in at.error)
            assert config_store.list_profiles() == original_profiles
            assert not any(
                method == "PUT" and path.endswith("/slots/3")
                for method, path in requests
            )
            at.text_input(key="config_new_3_None_empty_empty_label").set_value(
                "Nouveau campus"
            ).run()
            at.button(key="config_slot_3_None_apply").click().run()
            assert not at.exception
            assert config_store.get_profile(3).is_active
            original_profiles = config_store.list_profiles()

            at.text_input(key="config_1_label").set_value(" NOUVEAU  CAMPUS ").run()
            assert at.button(key="config_save_1").disabled
            assert at.text_input(key="config_1_label").value == " NOUVEAU  CAMPUS "
            assert config_store.list_profiles() == original_profiles
            at.text_input(key="config_1_label").set_value("Profil 1").run()

            at.text_input(key="config_3_model").set_value("new-profile-model").run()
            at.button(key="config_save_3").click().run()
            assert not at.exception
            assert {p.id for p in config_store.list_profiles(active_only=True)} == {
                1,
                2,
                3,
            }
            assert not any(
                (
                    radio.key is not None and radio.key.startswith("config_slot_")
                    for radio in at.radio
                )
            )
            assert not at.checkbox
            assert not any(
                (
                    not (selector.key or "").startswith("rag_reranker_")
                    for selector in at.selectbox
                )
            )
            assert config_store.get_profile(2).system_prompt == prompt
            assert config_store.get_profile(3).model == "new-profile-model"
            _, slots_before = config_store.get_profile_slots(config_db)
            config_store.initialize_database(config_db)
            _, slots_after = config_store.get_profile_slots(config_db)
            assert slots_after == slots_before
            assert config_store.get_profile(3, config_db).is_active
            with pytest.raises(ValueError, match="registered"):
                at.switch_page("ui/pages/documents.py")
    assert ("GET", "/api/admin/verify") in requests
    assert ("PATCH", "/api/admin/profiles/1") in requests
    assert ("PUT", "/api/admin/profiles/slots/3") in requests
    assert not any("/api/admin/rag" in path for _, path in requests)
