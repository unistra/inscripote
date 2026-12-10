from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client


@pytest.fixture
def configuration_page(app, monkeypatch, profile_data, slot_snapshot):
    fetch = Mock(side_effect=lambda: slot_snapshot(profile_data))

    def update(identity, changes):
        profile = next(p for p in profile_data["profiles"] if p["id"] == identity)
        profile.update(changes)
        return deepcopy(profile)

    def create(label, source_profile_id=None):
        identity = max(p["id"] for p in profile_data["profiles"]) + 1
        source = next(
            (p for p in profile_data["profiles"] if p["id"] == source_profile_id), None
        )
        profile = {
            "id": identity,
            "label": label,
            "model": "",
            "system_prompt": "",
            "rag_context_profile_id": None,
            "is_active": False,
        }
        if source:
            profile.update(
                {
                    field: source[field]
                    for field in ("model", "system_prompt", "rag_context_profile_id")
                }
            )
        profile_data["profiles"].append(profile)
        return deepcopy(profile)

    def assign(position, body):
        slot_snapshot(profile_data)
        slot = profile_data["slots"][position - 1]
        assert slot["profile_id"] == body["expected_profile_id"]
        if "create" in body:
            created = create_call(**body["create"])
            target = next(
                p for p in profile_data["profiles"] if p["id"] == created["id"]
            )
            target.update(body.get("changes", {}))
            if body.get("own_rag_context"):
                target["rag_context_profile_id"] = target["id"]
            identity = target["id"]
        else:
            identity = body["profile_id"]
        for profile in profile_data["profiles"]:
            if profile["id"] == slot["profile_id"]:
                profile["is_active"] = False
            if profile["id"] == identity:
                profile["is_active"] = True
        slot["profile_id"] = identity
        return slot_snapshot(profile_data)

    save, create_call, activate_call = (
        Mock(side_effect=update),
        Mock(side_effect=create),
        Mock(side_effect=assign),
    )
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "list_logs", lambda: {"logs": [], "total_files": 0})
    monkeypatch.setattr(api_client, "list_profiles", fetch)
    monkeypatch.setattr(api_client, "list_profile_slots", fetch)
    monkeypatch.setattr(api_client, "update_profile", save)
    monkeypatch.setattr(api_client, "create_profile", create_call)
    monkeypatch.setattr(api_client, "assign_profile_slot", activate_call)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    return at, profile_data, fetch, save, create_call, activate_call


def test_configuration_prefills_active_profiles_and_policy(configuration_page):
    at, data, _, save, _, assign = configuration_page
    assert len(at.expander) == data["max_profiles"]
    assert [section.label for section in at.expander] == [
        profile["label"] for profile in data["profiles"]
    ]
    assert all(not section.proto.expanded for section in at.expander)
    assert not any(selector.key == "config_profile" for selector in at.selectbox)
    assert not at.warning
    assert [item.value for item in at.header] == ["Configuration des profils"]
    for position, profile in enumerate(data["profiles"], 1):
        assert at.expander[position - 1].subheader[0].value == f"Profil {position}"
        assert (
            at.text_input(key=f"config_{profile['id']}_label").value == profile["label"]
        )
        assert (
            at.text_input(key=f"config_{profile['id']}_model").value == profile["model"]
        )
        assert (
            at.text_area(key=f"config_{profile['id']}_system_prompt").value
            == profile["system_prompt"]
        )
    assert not any(
        radio.key is not None and radio.key.startswith("config_slot_")
        for radio in at.radio
    )
    assert not any(
        "(#" in item.value or "Profils actifs :" in item.value for item in at.caption
    )
    save.assert_not_called()
    assign.assert_not_called()


def test_configuration_gateway_choices_only_change_the_selected_profile_draft(
    configuration_page, monkeypatch
):
    at, data, _, save, _, _ = configuration_page
    fetch = Mock(return_value=["gateway-a", "gateway-b"])
    monkeypatch.setattr(api_client, "list_chat_models", fetch)
    del at.session_state["config_model_catalog"]
    at.run()
    original = deepcopy(data["profiles"])
    assert at.radio(key="config_1_model_mode").options == [
        "Saisir un modèle manuellement",
        "Choisir parmi les modèles disponibles",
    ]
    assert at.radio(key="config_1_model_mode").value == "manual"
    assert not any(item.key == "config_1_model_choice" for item in at.selectbox)

    at.text_area(key="config_2_system_prompt").set_value("Other prompt draft").run()

    at.radio(key="config_1_model_mode").set_value("available").run()
    assert not any(item.key == "config_1_model" for item in at.text_input)
    at.selectbox(key="config_1_model_choice").set_value("gateway-a").run()
    assert not at.exception
    assert at.selectbox(key="config_1_model_choice").value == "gateway-a"

    assert at.text_input(key="config_2_model").value == original[1]["model"]
    assert at.text_area(key="config_2_system_prompt").value == "Other prompt draft"

    assert not at.button(key="config_save_1").disabled
    assert data["profiles"] == original
    save.assert_not_called()

    at.radio(key="config_2_model_mode").set_value("available").run()
    at.selectbox(key="config_2_model_choice").set_value("gateway-b").run()

    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "gateway-a"
    at.text_input(key="config_1_model").set_value("manually-entered-model").run()
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "manually-entered-model"})

    assert at.selectbox(key="config_2_model_choice").value == "gateway-b"
    assert at.text_area(key="config_2_system_prompt").value == "Other prompt draft"
    at.button(key="config_reload_2").click().run()
    assert at.selectbox(key="config_2_model_choice").value is None
    at.radio(key="config_2_model_mode").set_value("manual").run()
    assert at.text_input(key="config_2_model").value == original[1]["model"]
    assert at.button(key="config_save_2").disabled

    assert at.text_input(key="config_1_model").value == "manually-entered-model"
    fetch.assert_called_once()


@pytest.mark.parametrize(
    "failure", [api_client.ApiError(502, "private"), httpx.ConnectError("private")]
)
def test_configuration_gateway_failure_keeps_manual_entry_and_drafts(
    configuration_page, monkeypatch, failure
):
    at, _, _, save, _, _ = configuration_page
    fetch = Mock(side_effect=failure)
    monkeypatch.setattr(api_client, "list_chat_models", fetch)
    del at.session_state["config_model_catalog"]
    at.run()
    assert not at.exception
    assert not any(item.key == "config_1_model_choice" for item in at.selectbox)
    assert any("saisie libre reste disponible" in item.value for item in at.caption)
    at.text_input(key="config_1_model").set_value("unlisted-model").run()
    at.radio(key="config_1_model_mode").set_value("available").run()
    assert at.selectbox(key="config_1_model_choice").disabled
    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "unlisted-model"
    assert not at.button(key="config_save_1").disabled
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "unlisted-model"})
    assert "private" not in str(at)
    fetch.assert_called_once()


def test_configuration_new_dynamic_profile_can_use_gateway_choices(
    configuration_page, monkeypatch
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(api_client, "list_chat_models", lambda: ["gateway-model"])
    del at.session_state["config_model_catalog"]
    at.run()

    identity = "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("New campus")
    at.radio(key=f"config_{identity}_model_mode").set_value("available").run()
    at.selectbox(key=f"config_{identity}_model_choice").set_value("gateway-model").run()
    assert not at.exception
    assert at.selectbox(key=f"config_{identity}_model_choice").value == "gateway-model"
    at.button(key="config_slot_3_None_apply").click().run()
    assert assign.call_args.args[1]["changes"]["model"] == "gateway-model"
    assert at.text_input(key="config_3_model").value == "gateway-model"
    assert at.radio(key="config_3_model_mode").value == "manual"
    at.radio(key="config_3_model_mode").set_value("available").run()
    assert at.selectbox(key="config_3_model_choice").options == ["gateway-model"]


def test_configuration_model_mode_preserves_unlisted_draft_and_navigation(
    configuration_page, monkeypatch
):
    at, data, _, save, _, _ = configuration_page
    monkeypatch.setattr(api_client, "list_chat_models", lambda: ["gateway-model"])
    del at.session_state["config_model_catalog"]
    at.run()
    original = deepcopy(data["profiles"])
    at.text_input(key="config_1_model").set_value("  private-unlisted-model  ").run()
    for _ in range(3):
        at.radio(key="config_1_model_mode").set_value("available").run()
        assert not at.exception
        assert at.selectbox(key="config_1_model_choice").value is None
        assert not any(item.key == "config_1_model" for item in at.text_input)

        assert at.radio(key="config_2_model_mode").value == "manual"
        assert at.text_input(key="config_2_model").value == original[1]["model"]

        at.radio(key="config_1_model_mode").set_value("manual").run()
        assert at.text_input(key="config_1_model").value == "  private-unlisted-model  "
        assert not any(item.key == "config_1_model_choice" for item in at.selectbox)
    assert data["profiles"] == original
    save.assert_not_called()
    at.radio(key="config_1_model_mode").set_value("available").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert at.radio(key="config_1_model_mode").value == "available"
    assert (
        at.session_state["config_draft"]["1"]["model"] == "  private-unlisted-model  "
    )
    at.selectbox(key="config_1_model_choice").set_value("gateway-model").run()
    at.button(key="config_save_1").click().run()
    save.assert_called_once_with(1, {"model": "gateway-model"})
    assert at.button(key="config_save_1").disabled
    at.radio(key="config_1_model_mode").set_value("manual").run()
    assert at.text_input(key="config_1_model").value == "gateway-model"


@pytest.mark.parametrize("rag_mode", [False, True])
@pytest.mark.parametrize("has_inactive", [False, True])
def test_configuration_free_slot_offers_only_available_actions(
    configuration_page, monkeypatch, rag_mode, has_inactive
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 4
    if has_inactive:
        data["profiles"].append(
            {**data["profiles"][0], "id": 17, "label": "Archive", "is_active": False}
        )
    original = deepcopy(data["profiles"])
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    assert not at.exception
    assert [section.label for section in at.expander] == [
        *(profile["label"] for profile in data["profiles"] if profile["is_active"]),
        "Profil 3 — Disponible",
        "Profil 4 — Disponible",
    ]
    assert len(at.expander) == 4
    expected = (["Activer un profil enregistré"] if has_inactive else []) + [
        "Créer un profil"
    ]
    if rag_mode:
        expected.append("Créer à partir d'un profil existant")
    for position in (3, 4):
        section = at.expander[position - 1]
        assert [title.value for title in section.subheader] == [
            f"Profil {position} — Disponible"
        ]
        assert not any(
            (button.key or "").startswith("config_save_") for button in section.button
        )
        assert at.radio(key=f"config_slot_{position}_None_mode").options == expected
        if has_inactive:
            assert at.selectbox(key=f"config_slot_{position}_None_source").options == [
                "Archive"
            ]
    if not has_inactive:
        assert not any(
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    if not rag_mode:
        assert not at.text_area
    assert not any("Aucun profil inactif disponible" in item.value for item in at.info)
    assert data["profiles"] == original
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_hidden_copy_action_cannot_submit_a_stale_selection(
    configuration_page, monkeypatch
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    prompt = "  Brouillon copié\r\n日本語  "
    at.text_area(key="config_new_3_None_copy_2_system_prompt").set_value(prompt).run()
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (False, True))
    at.run()
    assert not at.exception
    assert at.radio(key="config_slot_3_None_mode").options == ["Créer un profil"]
    assert at.radio(key="config_slot_3_None_mode").value == "empty"
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert not at.text_area
    assert (
        at.session_state["config_draft"]["new_3_None_copy_2"]["system_prompt"] == prompt
    )
    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Campus proxy"
    ).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Campus proxy")
    assign.assert_called_once_with(
        3,
        {
            "expected_profile_id": None,
            "create": {"label": "Campus proxy"},
            "changes": {"model": ""},
        },
    )
    assert data["profiles"][-1]["system_prompt"] == ""
    assert data["profiles"][-1]["rag_context_profile_id"] is None


def test_configuration_creation_choices_preserve_hidden_source_and_drafts(
    configuration_page,
):
    at, data, _, save, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()
    at.text_input(key="config_1_model").set_value("unsaved-model").run()

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Nouveau campus"
    ).run()
    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    at.text_input(key="config_new_3_None_copy_2_label").set_value(
        "Copie brouillon"
    ).run()
    at.radio(key="config_slot_3_None_mode").set_value("empty").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert (
        at.text_input(key="config_new_3_None_empty_empty_label").value
        == "Nouveau campus"
    )

    assert at.text_input(key="config_1_model").value == "unsaved-model"

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    assert at.selectbox(key="config_slot_3_None_source").value == 2
    assert (
        at.text_input(key="config_new_3_None_copy_2_label").value == "Copie brouillon"
    )
    at.radio(key="config_slot_3_None_mode").set_value("empty").run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Nouveau campus")
    assert data["profiles"][-1]["is_active"]
    assert data["profiles"][-1]["model"] == ""
    assert assign.call_args.args[0] == 3
    save.assert_not_called()


def test_configuration_copy_requires_source_before_api_call(configuration_page):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    assert at.selectbox(key="config_slot_3_None_source").value is None
    assert not any(button.key == "config_slot_3_None_apply" for button in at.button)
    assert not any(
        field.label == "Nom du profil" and field.key.startswith("config_new_")
        for field in at.text_input
    )
    create.assert_not_called()
    assign.assert_not_called()


@pytest.mark.parametrize("position", [4, 5])
@pytest.mark.parametrize("custom_name", [None, "Assistant international"])
def test_configuration_copy_names_the_destination_and_preserves_source_settings(
    configuration_page, position, custom_name
):
    at, data, _, _, create, assign = configuration_page
    source = {
        **data["profiles"][0],
        "id": 17,
        "label": "Assistant médecine",
        "model": "medical-model",
        "system_prompt": "  Médecine\r\n日本語  ",
    }
    data["profiles"].append(source)
    data["max_profiles"] = 5
    original_source = deepcopy(source)
    at.run()

    at.radio(key=f"config_slot_{position}_None_mode").set_value("copy").run()
    at.selectbox(key=f"config_slot_{position}_None_source").set_value(17).run()
    identity = f"new_{position}_None_copy_17"
    assert at.text_input(key=f"config_{identity}_label").value == f"Profil {position}"
    assert at.text_input(key=f"config_{identity}_model").value == source["model"]
    assert (
        at.text_area(key=f"config_{identity}_system_prompt").value
        == source["system_prompt"]
    )
    if custom_name is not None:
        at.text_input(key=f"config_{identity}_label").set_value(custom_name).run()
    expected_name = custom_name or f"Profil {position}"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.text_input(key=f"config_{identity}_label").value == expected_name
    at.button(key=f"config_slot_{position}_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label=expected_name, source_profile_id=17)
    assign.assert_called_once_with(
        position,
        {
            "expected_profile_id": None,
            "create": {"label": expected_name, "source_profile_id": 17},
            "changes": {
                "model": source["model"],
                "system_prompt": source["system_prompt"],
            },
        },
    )
    created = data["profiles"][-1]
    assert created["id"] != source["id"]
    assert created["label"] == expected_name
    assert created["model"] == source["model"]
    assert created["system_prompt"] == source["system_prompt"]
    assert created["rag_context_profile_id"] == source["rag_context_profile_id"]
    assert source == original_source
    assert at.expander[position - 1].subheader[0].value == f"Profil {position}"
    assert at.text_input(key=f"config_{created['id']}_label").value == expected_name
    assert at.button(key=f"config_save_{created['id']}").disabled


def test_configuration_activation_with_free_capacity_hides_replacement(
    configuration_page,
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {
            **data["profiles"][0],
            "id": 17,
            "label": "Campus disponible",
            "is_active": False,
        }
    )
    at.run()

    assert at.expander[2].label == "Profil 3 — Disponible"
    assert at.selectbox(key="config_slot_3_None_source").options == [
        "Campus disponible"
    ]
    at.selectbox(key="config_slot_3_None_source").set_value(17).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assign.assert_called_once_with(3, {"expected_profile_id": None, "profile_id": 17})
    assert at.expander[2].label == "Campus disponible"
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_17_label").value == "Campus disponible"


def test_configuration_mandatory_profile_name_remains_editable(configuration_page):
    at, data, _, save, _, assign = configuration_page
    at.text_input(key="config_1_label").set_value("Campus principal").run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    save.assert_called_once_with(1, {"label": "Campus principal"})
    assert at.subheader[0].value == "Profil 1"
    assert at.text_input(key="config_1_label").value == "Campus principal"
    assert data["profiles"][0]["is_active"]
    assert not at.checkbox
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assign.assert_not_called()


def test_configuration_uses_persisted_slot_order_instead_of_ids(configuration_page):
    at, data, _, _, _, _ = configuration_page
    primary = deepcopy(data["profiles"][0])
    for profile in data["profiles"]:
        profile["is_active"] = False
    data["profiles"].extend(
        [
            {**primary, "id": 4, "label": "Campus quatre"},
            {**primary, "id": 17, "label": "Campus distant"},
            {**primary, "id": 93, "label": "Assistant international"},
        ]
    )
    data["max_profiles"] = 5
    data["required_profile_ids"] = [4]
    data["slots"] = [
        {"position": 1, "profile_id": 17},
        {"position": 2, "profile_id": 4},
        {"position": 3, "profile_id": None},
        {"position": 4, "profile_id": None},
        {"position": 5, "profile_id": 93},
    ]
    at.run()
    assert not at.exception
    assert len(at.expander) == 5
    assert [section.label for section in at.expander] == [
        "Campus distant",
        "Campus quatre",
        "Profil 3 — Disponible",
        "Profil 4 — Disponible",
        "Assistant international",
    ]
    assert at.text_input(key="config_17_label").value == "Campus distant"

    assert at.text_input(key="config_4_label").value == "Campus quatre"

    assert at.text_input(key="config_93_label").value == "Assistant international"
    assert not any(
        "#" in option for select in at.selectbox for option in select.options
    )


def test_configuration_new_profile_does_not_change_corpus_rules(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    identity = "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("Nouveau campus").run()
    at.text_input(key=f"config_{identity}_model").set_value("campus-model").run()
    at.text_area(key=f"config_{identity}_system_prompt").set_value(
        "  Prompt\r\n日本語 "
    ).run()
    assert not any(
        not (selector.key or "").startswith("rag_reranker_")
        for selector in at.selectbox
    )
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assign.assert_called_once_with(
        3,
        {
            "expected_profile_id": None,
            "create": {"label": "Nouveau campus"},
            "changes": {
                "model": "campus-model",
                "system_prompt": "  Prompt\r\n日本語 ",
            },
        },
    )
    assert data["profiles"][-1]["rag_context_profile_id"] is None


def test_configuration_optional_profile_keeps_its_corpus_when_saved(
    configuration_page,
):
    at, data, _, save, _, assign = configuration_page
    data["required_profile_ids"] = [1]
    data["profiles"][1]["is_active"] = False
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus partagé"}
    )
    at.run()

    assert at.expander[1].subheader[0].value == "Profil 2"
    assert at.text_input(key="config_17_label").value == "Campus partagé"
    assert not any(
        (
            not (selector.key or "").startswith("rag_reranker_")
            for selector in at.selectbox
        )
    )
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert [
        button.label for button in at.container(key="config_actions_17").button
    ] == [
        "Enregistrer",
        "Recharger les valeurs enregistrées",
    ]
    at.text_input(key="config_17_model").set_value("campus-model").run()
    at.text_area(key="config_17_system_prompt").set_value("  Texte\r\n日本語 ").run()
    at.button(key="config_save_17").click().run()
    assert not at.exception
    save.assert_called_once_with(
        17, {"model": "campus-model", "system_prompt": "  Texte\r\n日本語 "}
    )
    assert data["profiles"][-1]["rag_context_profile_id"] == 1
    assert data["profiles"][-1]["is_active"]
    assign.assert_not_called()


def test_configuration_partial_save_is_per_profile_and_preserves_other_drafts(
    configuration_page,
):
    at, data, _, save, _, _ = configuration_page
    prompt = "  Zoë — Καλημέρα\r\n\t日本語\n  "

    at.text_input(key="config_2_model").set_value("unsaved-secondary").run()

    at.text_input(key="config_1_label").set_value("Campus A")
    at.text_area(key="config_1_system_prompt").set_value(prompt)
    at.run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    save.assert_called_once_with(1, {"label": "Campus A", "system_prompt": prompt})
    assert data["profiles"][0]["system_prompt"] == prompt
    assert data["profiles"][1]["model"] == "secondary-model"
    assert at.button(key="config_save_1").disabled
    at.run()
    save.assert_called_once()

    assert at.text_input(key="config_2_model").value == "unsaved-secondary"
    at.button(key="config_save_2").click().run()
    assert save.call_args == call(2, {"model": "unsaved-secondary"})


def test_configuration_saves_search_limit_with_profile_fields(configuration_page):
    at, data, _, save, _, _ = configuration_page
    data["profiles"][0]["retrieval_k"] = 12
    at.run()
    field = at.text_input(key="config_1_retrieval_k")
    assert field.value == "12"
    assert not field.disabled

    field.set_value("").run()
    assert at.button(key="config_save_1").disabled
    field.set_value("14").run()
    assert not at.button(key="config_save_1").disabled
    at.button(key="config_1_retrieval_k_1").click().run()
    at.text_input(key="config_1_label").set_value("Nouveau nom").run()
    at.button(key="config_save_1").click().run()

    assert not at.exception
    save.assert_called_once_with(1, {"label": "Nouveau nom", "retrieval_k": 15})
    assert at.text_input(key="config_1_retrieval_k").value == "15"
    assert at.button(key="config_save_1").disabled


def test_configuration_uses_patch_response_for_the_saved_profile(configuration_page):
    at, data, _, save, _, _ = configuration_page

    def update(identity, changes):
        data["profiles"][0].update(
            {**changes, "system_prompt": "Updated by another administrator"}
        )
        return deepcopy(data["profiles"][0])

    save.side_effect = update
    at.text_input(key="config_1_model").set_value("new-model").run()
    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert (
        at.text_area(key="config_1_system_prompt").value
        == "Updated by another administrator"
    )
    assert at.session_state["config_saved"]["1"]["model"] == "new-model"
    assert at.button(key="config_save_1").disabled
    at.run()
    save.assert_called_once_with(1, {"model": "new-model"})


def test_configuration_no_patch_without_changes(configuration_page):
    at, _, _, save, _, _ = configuration_page
    assert at.button(key="config_save_1").disabled
    at.run()
    assert not at.exception
    save.assert_not_called()
    assert at.button(key="config_save_1").disabled


@pytest.mark.parametrize("profile_id", [1, 2, 17])
@pytest.mark.parametrize("action", ["save", "reload"])
def test_configuration_confirmation_is_inline_and_scoped_to_clicked_profile(
    configuration_page, profile_id, action
):
    at, data, _, save, _, _ = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Dernier campus"}
    )
    at.run()

    at.text_input(key=f"config_{profile_id}_model").set_value("modified-model").run()
    at.button(key=f"config_{action}_{profile_id}").click().run()
    assert not at.exception
    message = (
        "Configuration enregistrée. Elle s'applique aux nouvelles requêtes de chat."
        if action == "save"
        else "Valeurs enregistrées rechargées."
    )
    assert [item.value for item in at.success] == [message]
    footer = at.container(key=f"config_actions_{profile_id}")
    assert [child.type for child in footer.children.values()] == [
        "button",
        "button",
        "success",
    ]
    assert footer.success[0].value == message
    layout = footer.proto.flex_container
    assert layout.direction == layout.HORIZONTAL
    assert not layout.wrap
    assert at.button(key=f"config_save_{profile_id}").disabled
    if action == "save":
        save.assert_called_once_with(profile_id, {"model": "modified-model"})
    else:
        save.assert_not_called()
    other_profile_id = 2 if profile_id == 1 else 1

    at.text_input(key=f"config_{other_profile_id}_model").set_value("new-draft").run()
    assert not at.exception and not at.success
    at.run()
    assert not at.success


@pytest.mark.parametrize("profile_id", [1, 2, 17])
@pytest.mark.parametrize(
    ("rag_mode", "field"),
    [
        (False, "label"),
        (False, "model"),
        (True, "label"),
        (True, "model"),
        (True, "system_prompt"),
    ],
)
def test_configuration_save_button_tracks_visible_changes_and_saved_values(
    configuration_page, monkeypatch, rag_mode, field, profile_id
):
    at, data, _, save, _, _ = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus dynamique"}
    )
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()

    profile = next(item for item in data["profiles"] if item["id"] == profile_id)
    original = profile[field]
    widget_key = f"config_{profile_id}_{field}"
    save_key = f"config_save_{profile_id}"
    actions = at.container(key=f"config_actions_{profile_id}")
    assert [child.type for child in actions.children.values()] == ["button", "button"]
    assert [button.key for button in actions.button] == [
        save_key,
        f"config_reload_{profile_id}",
    ]
    modified = (
        "  Nouveau contenu\n日本語  " if field == "system_prompt" else "Modified value"
    )
    widgets = at.text_area if field == "system_prompt" else at.text_input
    if field != "system_prompt":
        assert widgets(key=widget_key).proto.HasField("live_debounce_ms")
        assert widgets(key=widget_key).proto.live_debounce_ms == 0
    assert at.button(key=save_key).disabled
    assert at.button(key=save_key).proto.type == "primary"
    widgets(key=widget_key).set_value(modified).run()
    assert not at.button(key=save_key).disabled
    assert at.button(key=f"config_save_{2 if profile_id == 1 else 1}").disabled
    at.run()
    assert not at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(original).run()
    assert at.button(key=save_key).disabled
    save.assert_not_called()
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(modified).run()
    at.button(key=save_key).click().run()
    assert not at.exception
    save.assert_called_once_with(profile_id, {field: modified})
    assert profile[field] == modified
    assert at.session_state["config_saved"][str(profile_id)][field] == modified
    assert at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(original).run()
    assert not at.button(key=save_key).disabled
    widgets = at.text_area if field == "system_prompt" else at.text_input
    widgets(key=widget_key).set_value(modified).run()
    assert at.button(key=save_key).disabled


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_failed_save_keeps_button_active_until_retry_succeeds(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, save, _, _ = configuration_page
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    original = deepcopy(at.session_state["config_saved"]["1"])
    at.text_input(key="config_1_model").set_value("retry-model").run()
    successful_update = save.side_effect
    save.side_effect = api_client.ApiError(503, "private-diagnostic")
    at.button(key="config_save_1").click().run()
    assert not at.exception and at.error
    assert not at.button(key="config_save_1").disabled
    assert at.session_state["config_saved"]["1"] == original
    assert data["profiles"][0]["model"] == original["model"]
    save.side_effect = successful_update
    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert save.call_count == 2
    assert save.call_args == call(1, {"model": "retry-model"})
    assert data["profiles"][0]["model"] == "retry-model"
    assert at.session_state["config_saved"]["1"]["model"] == "retry-model"
    assert at.button(key="config_save_1").disabled


def test_configuration_preserves_drafts_across_navigation_and_reload_restores_saved(
    configuration_page,
):
    at, data, _, save, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("draft-model").run()

    at.text_area(key="config_2_system_prompt").set_value("  Brouillon\n日本語  ").run()
    data["profiles"][0]["model"] = "changed-on-server"
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception

    assert at.text_input(key="config_1_model").value == "draft-model"

    assert at.text_area(key="config_2_system_prompt").value == "  Brouillon\n日本語  "

    at.button(key="config_reload_1").click().run()
    assert at.text_input(key="config_1_model").value == "changed-on-server"
    assert at.button(key="config_save_1").disabled

    assert at.text_area(key="config_2_system_prompt").value == "  Brouillon\n日本語  "
    assert not at.button(key="config_save_2").disabled
    save.assert_not_called()


@pytest.mark.parametrize("profile_id", [1, 2, 17])
def test_configuration_footer_reload_restores_only_clicked_profile(
    configuration_page, profile_id
):
    at, data, fetch, save, _, _ = configuration_page
    data["max_profiles"] = 4
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": "Campus dynamique"}
    )
    at.run()
    for profile in data["profiles"]:
        identity = profile["id"]

        at.text_input(key=f"config_{identity}_label").set_value(f"Brouillon {identity}")
        at.text_input(key=f"config_{identity}_model").set_value("draft-model")
        at.text_area(key=f"config_{identity}_system_prompt").set_value(
            "draft-prompt"
        ).run()

    at.text_input(key="config_new_4_None_empty_empty_label").set_value("Nouveau")
    at.run()
    for profile in data["profiles"]:
        assert not at.button(key=f"config_save_{profile['id']}").disabled
        profile.update(
            label=f"Enregistré {profile['id']}",
            model="backend-model",
            system_prompt="backend-prompt",
        )

    reads_before_reload = fetch.call_count
    at.button(key=f"config_reload_{profile_id}").click().run()
    assert not at.exception
    assert fetch.call_count > reads_before_reload
    for profile in data["profiles"]:
        identity = profile["id"]

        reloaded = identity == profile_id
        assert at.text_input(key=f"config_{identity}_label").value == (
            profile["label"] if reloaded else f"Brouillon {identity}"
        )
        assert at.text_input(key=f"config_{identity}_model").value == (
            profile["model"] if reloaded else "draft-model"
        )
        assert at.text_area(key=f"config_{identity}_system_prompt").value == (
            profile["system_prompt"] if reloaded else "draft-prompt"
        )
        assert at.button(key=f"config_save_{identity}").disabled == reloaded
        assert not at.button(key=f"config_reload_{identity}").disabled

    assert at.text_input(key="config_new_4_None_empty_empty_label").value == "Nouveau"
    assert not at.button(key="config_slot_4_None_apply").disabled
    save.assert_not_called()
    at.run()
    assert not at.exception
    assert not at.success


@pytest.mark.parametrize("mode", [False, True])
def test_configuration_and_navigation_follow_backend_rag_mode(
    configuration_page, monkeypatch, mode
):
    at, data, _, save, _, _ = configuration_page
    prompt = "  Prompt draft\r\n日本語  "
    at.text_area(key="config_1_system_prompt").set_value(prompt).run()
    monkeypatch.setenv("RAG_MODE", str(not mode).lower())
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (mode, True))
    documents = Mock(return_value={"documents": [], "shared": False})
    monkeypatch.setattr(api_client, "list_documents", documents)
    at.run()
    assert not at.exception
    if mode:
        assert at.text_area(key="config_1_system_prompt").value == prompt
        assert not at.button(key="config_save_1").disabled
        at.switch_page("ui/pages/documents.py").run()
        documents.assert_called_once_with("1")
    else:
        assert not at.text_area
        assert at.button(key="config_save_1").disabled
        with pytest.raises(ValueError, match="registered"):
            at.switch_page("ui/pages/documents.py")
        at.text_input(key="config_1_model").set_value("proxy-model").run()
        at.button(key="config_save_1").click().run()
        save.assert_called_once_with(1, {"model": "proxy-model"})
        assert data["profiles"][0]["system_prompt"] != prompt
        assert at.session_state["config_draft"]["1"]["system_prompt"] == prompt
        assert at.button(key="config_save_1").disabled
        documents.assert_not_called()
        monkeypatch.setattr(
            api_client, "get_backend_capabilities", lambda: (True, True)
        )
        at.run()
        assert at.text_area(key="config_1_system_prompt").value == prompt
        assert not at.button(key="config_save_1").disabled


@pytest.mark.parametrize("status", [401, 404, 409, 422, 500, 503])
def test_configuration_save_errors_preserve_all_drafts(configuration_page, status):
    at, data, _, save, _, _ = configuration_page
    initial = deepcopy(data)
    at.text_input(key="config_1_model").set_value("draft-model").run()

    at.text_area(key="config_2_system_prompt").set_value("  Draft\n日本語  ").run()
    draft = deepcopy(at.session_state["config_draft"])
    save.side_effect = api_client.ApiError(status, "private-diagnostic")

    at.button(key="config_save_1").click().run()
    assert not at.exception
    assert at.error
    assert "private-diagnostic" not in at.error[0].value
    assert at.session_state["config_draft"] == draft
    assert data == initial
    assert at.text_input(key="config_1_model").value == "draft-model"


def test_configuration_network_and_reload_errors_preserve_drafts(configuration_page):
    at, _, fetch, save, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("draft-model").run()
    save.side_effect = httpx.ConnectError("private-diagnostic")
    at.button(key="config_save_1").click().run()
    assert "Backend inaccessible" in at.error[0].value
    fetch.side_effect = httpx.ConnectError("private-diagnostic")
    at.button(key="config_reload_1").click().run()
    assert not at.exception
    assert at.session_state["config_draft"]["1"]["model"] == "draft-model"
    fetch.side_effect = None
    fetch.return_value = {
        "profiles": [],
        "max_profiles": 2,
        "required_profile_ids": [],
        "slots": [
            {"position": 1, "profile_id": None},
            {"position": 2, "profile_id": None},
        ],
    }
    at.run()
    assert not at.exception
    assert at.session_state["config_draft"]["1"]["model"] == "draft-model"


@pytest.mark.parametrize("source", [None, 1, 2])
def test_configuration_creates_and_activates_profiles_atomically(
    configuration_page, source
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    if source is not None:
        at.radio(key="config_slot_3_None_mode").set_value("copy").run()
        at.selectbox(key="config_slot_3_None_source").set_value(source).run()
    identity = f"new_3_None_copy_{source}" if source else "new_3_None_empty_empty"
    at.text_input(key=f"config_{identity}_label").set_value("Nouveau campus").run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    expected = {"label": "Nouveau campus"}
    if source is not None:
        expected["source_profile_id"] = source
    create.assert_called_once_with(**expected)
    assert data["profiles"][-1]["is_active"]
    if source:
        assert (
            data["profiles"][-1]["system_prompt"]
            == data["profiles"][source - 1]["system_prompt"]
        )
        assert (
            data["profiles"][-1]["rag_context_profile_id"]
            == data["profiles"][source - 1]["rag_context_profile_id"]
        )
    else:
        assert (
            data["profiles"][-1]["model"] == data["profiles"][-1]["system_prompt"] == ""
        )
    assert assign.call_count == 1
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_3_label").value == "Nouveau campus"


def test_configuration_optional_profile_has_no_replacement_actions(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["required_profile_ids"] = [1]
    data["profiles"].append(
        {**data["profiles"][1], "id": 17, "label": "Archive", "is_active": False}
    )
    original = deepcopy(data["profiles"])

    at.text_input(key="config_2_model").set_value("profile-2-draft").run()
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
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
    assert not any(button.key.startswith("config_deactivate_") for button in at.button)
    assert not any("doit rester actif" in item.value for item in at.caption)
    assert at.text_input(key="config_2_model").value == "profile-2-draft"
    assert data["profiles"] == original
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_cannot_replace_mandatory_profiles(configuration_page):
    at, data, _, _, create, assign = configuration_page
    data["profiles"].append({**data["profiles"][0], "id": 7, "is_active": False})
    at.run()
    assert not at.exception
    assert not any(
        (
            radio.key is not None and radio.key.startswith("config_slot_")
            for radio in at.radio
        )
    )
    assert not at.checkbox
    assert not any(button.key.startswith("config_deactivate_") for button in at.button)
    assert len(at.expander) == data["max_profiles"]
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_created_profile_has_the_same_controls_as_required_profiles(
    configuration_page,
):
    at, data, _, save, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Campus créé"
    ).run()
    at.button(key="config_slot_3_None_apply").click().run()
    assert [item.value for item in at.success] == ["Profil enregistré."]
    assert at.container(key="config_actions_3").success[0].value == "Profil enregistré."
    assign.reset_mock()
    at.text_input(key="config_3_model").set_value("created-model").run()
    at.button(key="config_save_3").click().run()
    assert not at.exception
    save.assert_called_once_with(3, {"model": "created-model"})
    assert at.expander[2].subheader[0].value == "Profil 3"
    assert at.text_input(key="config_3_label").value == "Campus créé"
    assert {
        item.key for item in at.expander[2].text_input if item.key.startswith("config_")
    } == {
        "config_3_label",
        "config_3_model",
        "config_3_retrieval_k",
    }
    assert len(at.expander[2].text_area) == 1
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
    assert [button.label for button in at.container(key="config_actions_3").button] == [
        "Enregistrer",
        "Recharger les valeurs enregistrées",
    ]
    assert data["profiles"][-1]["is_active"]
    assign.assert_not_called()


def test_configuration_creation_and_activation_errors_do_not_lose_inputs(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    at.text_input(key="config_new_3_None_copy_2_label").set_value("Keep label").run()
    assign.side_effect = api_client.ApiError(503, "private-diagnostic")
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assert at.text_input(key="config_new_3_None_copy_2_label").value == "Keep label"
    assert at.selectbox(key="config_slot_3_None_source").value == 2
    assert len(data["profiles"]) == 2
    create.assert_not_called()
    assert "private-diagnostic" not in at.error[0].value


@pytest.mark.parametrize("status", [401, 500, 503])
def test_configuration_initial_fetch_failure_stops_fields(app, monkeypatch, status):
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    at = app.run()
    at.text_input[0].set_value("ui-test-token")
    at.button[0].click().run()
    monkeypatch.setattr(
        api_client,
        "list_profile_slots",
        Mock(side_effect=api_client.ApiError(status, "private-diagnostic")),
    )
    at.switch_page("ui/pages/configuration.py").run()
    assert not at.exception
    assert at.error and not at.text_input and not at.text_area
    assert "private-diagnostic" not in at.error[0].value


def test_configuration_logout_clears_only_its_state(configuration_page):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("unsaved").run()
    at.session_state["other_page_state"] = "keep"
    at.button(key="btn_logout").click().run()
    assert not at.exception
    assert not any(
        key.startswith(("config_", "chat_test_", "rag_")) for key in at.session_state
    )
    assert at.session_state["other_page_state"] == "keep"


def test_mode_failure_stops_pages_and_preserves_drafts(configuration_page, monkeypatch):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_model").set_value("keep-draft").run()
    documents = Mock()
    monkeypatch.setattr(api_client, "list_documents", documents)
    monkeypatch.setattr(
        api_client,
        "get_backend_capabilities",
        Mock(side_effect=api_client.ApiError(401, "private-diagnostic")),
    )
    at.run()
    assert not at.exception
    assert "Impossible de lire les fonctionnalités" in at.error[0].value
    assert at.session_state["config_draft"]["1"]["model"] == "keep-draft"
    documents.assert_not_called()


@pytest.mark.parametrize("identity", [3, 17])
def test_configuration_uses_arbitrary_mandatory_profile_ids(
    configuration_page, identity
):
    at, data, _, save, _, assign = configuration_page
    primary = deepcopy(data["profiles"][0])
    for profile in data["profiles"]:
        profile["is_active"] = False
    data["profiles"].append({**primary, "id": identity, "label": "Campus actif"})
    data["required_profile_ids"] = [identity]
    at.run()
    assert not at.exception
    assert at.subheader[0].value == "Profil 1"
    assert at.text_input(key=f"config_{identity}_label").value == "Campus actif"
    at.text_input(key=f"config_{identity}_model").set_value("model-dynamic").run()
    at.button(key=f"config_save_{identity}").click().run()
    save.assert_called_once_with(identity, {"model": "model-dynamic"})
    assert not any(
        button.key == f"config_deactivate_{identity}" for button in at.button
    )

    at.selectbox(key="config_slot_2_None_source").set_value(2).run()
    at.button(key="config_slot_2_None_apply").click().run()
    assign.assert_called_once_with(2, {"expected_profile_id": None, "profile_id": 2})


@pytest.mark.parametrize("prompt", ["", "  \r\n  "])
def test_configuration_preserves_explicit_empty_models_and_prompt_whitespace(
    configuration_page, prompt
):
    at, data, _, save, _, _ = configuration_page
    original_primary = deepcopy(data["profiles"][0])

    at.text_input(key="config_2_model").set_value("")
    at.text_area(key="config_2_system_prompt").set_value(prompt)
    at.run()
    at.button(key="config_save_2").click().run()
    assert not at.exception
    save.assert_called_once_with(2, {"model": "", "system_prompt": prompt})
    assert data["profiles"][0] == original_primary
    assert at.text_area(key="config_2_system_prompt").value == prompt


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_creation_requires_a_valid_unique_name_and_model(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()

    name_key = "config_new_3_None_empty_empty_label"
    model_key = "config_new_3_None_empty_empty_model"
    assert at.button(key="config_slot_3_None_apply").disabled
    for field in (name_key, model_key):
        assert at.text_input(key=field).proto.HasField("live_debounce_ms")
        assert at.text_input(key=field).proto.live_debounce_ms == 0
    at.text_input(key=name_key).set_value(" ").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=name_key).set_value("PROFIL  1").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    assert any("déjà utilisé" in error.value for error in at.error)
    at.text_input(key=name_key).set_value("N").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=model_key).set_value("  ").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=model_key).set_value("m").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.text_input(key=name_key).set_value("").run()
    assert at.button(key="config_slot_3_None_apply").disabled
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_copy_requires_renaming_if_default_name_is_already_used(
    configuration_page,
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 3
    data["profiles"].append(
        {**data["profiles"][0], "id": 17, "label": " profil  3 ", "is_active": False}
    )
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    name_key = "config_new_3_None_copy_2_label"
    assert at.text_input(key=name_key).value == "Profil 3"
    assert at.button(key="config_slot_3_None_apply").disabled
    assert not at.error
    at.text_input(key=name_key).set_value("Assistant international").run()
    assert not at.button(key="config_slot_3_None_apply").disabled
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    create.assert_called_once_with(label="Assistant international", source_profile_id=2)
    assert assign.call_count == 1
    assert data["profiles"][-1]["system_prompt"] == data["profiles"][1]["system_prompt"]
    assert (
        data["profiles"][-1]["rag_context_profile_id"]
        == data["profiles"][1]["rag_context_profile_id"]
    )


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_rename_rejects_equivalent_inactive_names(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, save, _, _ = configuration_page
    data["profiles"].append(
        {
            **data["profiles"][0],
            "id": 17,
            "label": "Campus médecine",
            "is_active": False,
        }
    )
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.text_input(key="config_1_label").set_value(" CAMPUS\tMÉDECINE ").run()
    assert not at.exception
    assert at.button(key="config_save_1").disabled
    assert any("déjà utilisé" in error.value for error in at.error)
    at.text_input(key="config_1_label").set_value("Profil 1").run()
    assert at.button(key="config_save_1").disabled
    at.text_input(key="config_1_label").set_value("Campus libre").run()
    assert not at.button(key="config_save_1").disabled
    save.assert_not_called()


@pytest.mark.parametrize("rag_mode", [False, True])
@pytest.mark.parametrize("creating", [False, True])
def test_configuration_name_conflict_from_api_preserves_unsaved_values(
    configuration_page, monkeypatch, rag_mode, creating
):
    at, data, _, save, create, assign = configuration_page
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    data["max_profiles"] = 3 if creating else 2
    at.run()
    identity = "new_3_None_empty_empty" if creating else "1"
    name_key = f"config_{identity}_label"
    button_key = "config_slot_3_None_apply" if creating else "config_save_1"
    at.text_input(key=name_key).set_value("Nom concurrent").run()
    operation = assign if creating else save
    operation.side_effect = api_client.ApiError(409, "Profile name already in use.")
    before = deepcopy(data["profiles"])
    saved = deepcopy(at.session_state["config_saved"])
    at.button(key=button_key).click().run()
    assert not at.exception
    assert any("Ce nom de profil est déjà utilisé" in error.value for error in at.error)
    assert at.text_input(key=name_key).value == "Nom concurrent"
    assert not at.button(key=button_key).disabled
    assert at.session_state["config_saved"] == saved
    assert data["profiles"] == before
    assert operation.call_count == 1
    create.assert_not_called()


def test_configuration_reruns_do_not_force_values_back_into_text_widgets(
    configuration_page,
):
    at, _, _, _, _, _ = configuration_page
    at.text_input(key="config_1_label").set_value("Assistant médecine").run()
    at.text_input(key="config_1_model").set_value("live-model").run()
    at.text_area(key="config_1_system_prompt").set_value(
        "  Brouillon\r\n日本語  "
    ).run()
    at.run()
    for field, value in (
        ("label", "Assistant médecine"),
        ("model", "live-model"),
        ("system_prompt", "  Brouillon\r\n日本語  "),
    ):
        widgets = at.text_area if field == "system_prompt" else at.text_input
        assert widgets(key=f"config_1_{field}").value == value
        assert not widgets(key=f"config_1_{field}").proto.set_value


@pytest.mark.parametrize("copying", [False, True])
def test_configuration_sixth_creation_keeps_a_duplicate_name_during_reruns(
    configuration_page, copying
):
    at, data, _, _, create, assign = configuration_page
    data["max_profiles"] = 6
    data["profiles"].extend(
        [
            {**data["profiles"][0], "id": identity, "label": f"Profil {position}"}
            for position, identity in ((3, 7), (4, 17), (5, 31))
        ]
    )
    at.run()

    if copying:
        at.radio(key="config_slot_6_None_mode").set_value("copy").run()
        at.selectbox(key="config_slot_6_None_source").set_value(2).run()
    identity = "new_6_None_copy_2" if copying else "new_6_None_empty_empty"
    if copying:
        assert at.text_input(key=f"config_{identity}_label").value == "Profil 6"
    at.text_input(key=f"config_{identity}_model").set_value("keep-model").run()
    at.text_area(key=f"config_{identity}_system_prompt").set_value(
        "  Prompt\r\n日本語  "
    ).run()
    at.text_input(key=f"config_{identity}_label").set_value("Profil 4").run()
    for _ in range(3):
        at.run()
        assert not at.exception
        assert at.text_input(key=f"config_{identity}_label").value == "Profil 4"
        assert not at.text_input(key=f"config_{identity}_label").proto.set_value
        assert at.text_input(key=f"config_{identity}_model").value == "keep-model"
        assert (
            at.text_area(key=f"config_{identity}_system_prompt").value
            == "  Prompt\r\n日本語  "
        )
        assert at.button(key="config_slot_6_None_apply").disabled
        assert any("déjà utilisé" in error.value for error in at.error)
    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.text_input(key=f"config_{identity}_label").value == "Profil 4"
    assert at.button(key="config_slot_6_None_apply").disabled
    create.assert_not_called()
    assign.assert_not_called()


def test_configuration_copy_draft_is_initialized_once(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()

    at.radio(key="config_slot_3_None_mode").set_value("copy").run()
    at.selectbox(key="config_slot_3_None_source").set_value(2).run()
    identity = "new_3_None_copy_2"
    at.text_input(key=f"config_{identity}_label").set_value("Profil 2").run()
    original = deepcopy(at.session_state["config_draft"][identity])
    data["profiles"][1]["model"] = "source-updated-elsewhere"
    data["profiles"][1]["system_prompt"] = "source prompt updated elsewhere"
    at.run()
    assert not at.exception
    assert at.session_state["config_draft"][identity] == original
    assert at.text_input(key=f"config_{identity}_label").value == "Profil 2"
    assert at.button(key="config_slot_3_None_apply").disabled
    assign.assert_not_called()


def test_configuration_live_duration_warning_filter_is_local(
    configuration_page, monkeypatch, recwarn
):
    import warnings
    import streamlit as st

    at, _, _, _, _, _ = configuration_page
    text_input = st.text_input

    def emitting_input(*args, **kwargs):
        warnings.warn("Unrelated widget deprecation", DeprecationWarning, stacklevel=1)
        return text_input(*args, **kwargs)

    monkeypatch.setattr(st, "text_input", emitting_input)
    at.run()
    assert not at.exception
    messages = [str(item.message) for item in recwarn]
    assert "Unrelated widget deprecation" in messages
    assert not any(
        "'generic' unit for NumPy timedelta" in message for message in messages
    )
    assert at.text_input(key="config_1_label").proto.live_debounce_ms == 0


def test_configuration_creation_has_no_corpus_control(configuration_page):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    at.run()
    assert not at.error

    at.text_input(key="config_new_3_None_empty_empty_label").set_value(
        "Independent"
    ).run()
    assert not any(
        not (selector.key or "").startswith("rag_reranker_")
        for selector in at.selectbox
    )
    assert not at.error
    at.button(key="config_slot_3_None_apply").click().run()
    assert not at.exception
    assert "own_rag_context" not in assign.call_args.args[1]
    assert assign.call_args.args[1]["changes"] == {"model": "", "system_prompt": ""}


def test_fresh_secondary_prompt_is_visible_and_persistent_in_configuration(
    config_db, tmp_path, monkeypatch
):
    from dataclasses import asdict
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from db import config_store
    from api.routes.profiles_admin import profiles_admin_router

    monkeypatch.setenv("CONFIG_DB_PATH", str(tmp_path / "fresh-ui.sqlite3"))
    monkeypatch.setenv("ADMIN_API_TOKEN", "ui-test-token")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Initial primary prompt")
    monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "")
    config_store.initialize_database()
    monkeypatch.setattr(api_client, "verify_token", lambda token: True)
    monkeypatch.setattr(api_client, "get_backend_capabilities", lambda: (True, True))
    backend_app = FastAPI()
    backend_app.include_router(profiles_admin_router)
    with TestClient(backend_app) as backend:

        def handle(request):
            response = backend.request(
                request.method,
                str(request.url.copy_with(scheme="http", host="testserver")),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(response.status_code, json=response.json())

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
            assert not at.exception

            assert (
                at.text_area(key="config_2_system_prompt").value
                == "Initial primary prompt"
            )
            at.text_area(key="config_2_system_prompt").set_value("").run()
            at.button(key="config_save_2").click().run()
            assert not at.exception
            monkeypatch.setenv("RAG_SYSTEM_PROMPT", "Changed environment")
            monkeypatch.setenv("RAG_SYSTEM_PROMPT_2", "Changed secondary")
            config_store.initialize_database()
            at.button(key="config_reload_2").click().run()
            assert at.text_area(key="config_2_system_prompt").value == ""
            assert (
                asdict(config_store.get_profile(1))["system_prompt"]
                == "Initial primary prompt"
            )


@pytest.mark.parametrize("rag_mode", [False, True])
def test_configuration_does_not_show_required_name_error_before_creation(
    configuration_page, monkeypatch, rag_mode
):
    at, data, _, _, _, assign = configuration_page
    data["max_profiles"] = 3
    monkeypatch.setattr(
        api_client, "get_backend_capabilities", lambda: (rag_mode, True)
    )
    at.run()
    assert not at.error

    at.text_input(key="config_new_3_None_empty_empty_model").set_value("My model").run()
    assert not at.error
    assert at.button(key="config_slot_3_None_apply").disabled
    if rag_mode:
        at.text_area(key="config_new_3_None_empty_empty_system_prompt").set_value(
            "My prompt"
        ).run()
        assert not at.error
    assign.assert_not_called()


def test_configuration_preserves_reranker_draft_until_disabled(
    configuration_page, monkeypatch
):
    at, _, _, _, _, _ = configuration_page
    settings = {
        "enabled": False,
        "model": "bge-reranker",
        "top_n": 7,
        "retrieval_k": 10,
    }

    def patch(profile, changes):
        assert profile == 1
        settings.update(changes)
        return settings.copy()

    save = Mock(side_effect=patch)
    monkeypatch.setattr(api_client, "save_reranker_configuration", save)
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    monkeypatch.setattr(api_client, "list_rag_models", lambda mode: ["qwen3-reranker"])
    del at.session_state["rag_model_catalog"]
    at.run()
    assert not any(button.key == "rag_reranker_1_save" for button in at.button)
    at.toggle(key="rag_reranker_1_enabled").set_value(True).run()
    assert at.toggle(key="rag_reranker_1_enabled").value
    assert at.button(key="rag_reranker_1_save").disabled
    assert at.button(key="rag_reranker_1_save").proto.type == "primary"

    selector = at.selectbox(key="rag_reranker_1_model")
    assert selector.options == ["bge-reranker", "qwen3-reranker"]
    selector.set_value("qwen3-reranker").run()
    assert not at.button(key="rag_reranker_1_save").disabled
    at.selectbox(key="rag_reranker_1_model").set_value("bge-reranker").run()
    assert at.button(key="rag_reranker_1_save").disabled
    at.selectbox(key="rag_reranker_1_model").set_value("qwen3-reranker").run()
    at.text_input(key="rag_reranker_1_top_n").set_value("8").run()

    at.switch_page("ui/pages/logs.py").run()
    at.switch_page("ui/pages/configuration.py").run()
    assert at.selectbox(key="rag_reranker_1_model").value == "qwen3-reranker"
    assert at.text_input(key="rag_reranker_1_top_n").value == "8"
    at.toggle(key="rag_reranker_1_enabled").set_value(False).run()
    assert not at.toggle(key="rag_reranker_1_enabled").value
    assert not any(widget.key == "rag_reranker_1_model" for widget in at.selectbox)
    assert not any(widget.key == "rag_reranker_1_top_n" for widget in at.text_input)
    assert not any(button.key == "rag_reranker_1_save" for button in at.button)
    assert 1 not in at.session_state["config_reranker_drafts"]

    at.toggle(key="rag_reranker_1_enabled").set_value(True).run()
    assert at.selectbox(key="rag_reranker_1_model").value == "bge-reranker"
    assert at.text_input(key="rag_reranker_1_top_n").value == "7"
    assert at.button(key="rag_reranker_1_save").disabled
    field = at.text_input(key="rag_reranker_1_top_n")
    field.set_value("").run()
    assert at.button(key="rag_reranker_1_save").disabled
    field.set_value("11").run()
    assert at.button(key="rag_reranker_1_save").disabled
    field.set_value("9").run()
    at.button(key="rag_reranker_1_top_n_-1").click().run()
    assert at.text_input(key="rag_reranker_1_top_n").value == "8"
    at.button(key="rag_reranker_1_save").click().run()
    assert at.button(key="rag_reranker_1_save").disabled
    assert save.call_args_list == [
        call(1, {"enabled": True}),
        call(1, {"enabled": False}),
        call(1, {"enabled": True}),
        call(1, {"top_n": 8}),
    ]


@pytest.mark.parametrize("applied", [False, True])
def test_configuration_reconciles_toggle_after_lost_response(
    configuration_page, monkeypatch, applied
):
    at, _, _, _, _, _ = configuration_page
    settings = {"enabled": True, "model": "bge-reranker", "top_n": 7, "retrieval_k": 10}

    def lose_response(profile, changes):
        if applied:
            settings.update(changes)
        raise httpx.ReadTimeout("Response lost")

    save = Mock(side_effect=lose_response)
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    monkeypatch.setattr(api_client, "save_reranker_configuration", save)
    at.toggle(key="rag_reranker_1_enabled").set_value(False).run()

    assert at.toggle(key="rag_reranker_1_enabled").value is not applied
    assert bool(at.error) is not applied
    save.assert_called_once_with(1, {"enabled": False})


def test_configuration_shows_message_without_a_reranker_model(
    configuration_page, monkeypatch
):
    at, _, _, _, _, _ = configuration_page
    settings = {"enabled": False, "model": "", "top_n": 7, "retrieval_k": 10}
    monkeypatch.setattr(
        api_client, "get_reranker_configuration", lambda _: settings.copy()
    )
    catalog = Mock()
    monkeypatch.setattr(api_client, "list_rag_models", catalog)

    at.run()

    assert not at.exception
    assert any(
        item.value == "Aucun modèle de reranking disponible." for item in at.caption
    )
    assert not any(
        (widget.key or "").startswith("rag_reranker_") for widget in at.toggle
    )
    catalog.assert_not_called()
