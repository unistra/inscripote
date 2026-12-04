"""Multiline input using Streamlit's supported Components v2 state API."""

from collections.abc import Callable

import streamlit as st

HTML = '<label for="prompt"></label><textarea id="prompt"></textarea>'
CSS = """
label {
    display: block;
    margin-bottom: 0.5rem;
    font: 0.875rem var(--st-font);
    color: var(--st-text-color);
}
textarea {
    box-sizing: border-box;
    display: block;
    width: 100%;
    padding: 0.75rem;
    resize: vertical;
    font: 1rem/1.5 var(--st-font);
    color: var(--st-text-color);
    background: var(--st-secondary-background-color);
    border: 1px solid var(--st-widget-border-color);
    border-radius: var(--st-base-radius);
}
textarea:focus {
    outline: 1px solid var(--st-primary-color);
    border-color: var(--st-primary-color);
}
"""
JS = """
export default function({parentElement, data, setStateValue}) {
    const input = parentElement.querySelector('textarea');
    parentElement.querySelector('label').textContent = data.label;
    input.style.minHeight = `${data.height}px`;

    if (data.maxChars === null) input.removeAttribute("maxlength");
    else input.maxLength = data.maxChars;

    // Only explicit Python updates reset the value. Older input acknowledgments
    // must not overwrite newer text or move the cursor during rapid typing.
    if (input.dataset.revision !== String(data.revision)) {
        input.value = data.value;
        input.dataset.revision = String(data.revision);
        // Streamlit sends all widget states on the next interaction. Synchronize
        // restored values so an old browser draft cannot reappear in any profile.
        if (data.revision > 0) {
            setStateValue('value', data.value);
        }
    }
    input.oninput = () => setStateValue('value', input.value);
}
"""


def live_text_area(
    label: str,
    *,
    key: str,
    height: int,
    on_change: Callable[..., None],
    args: tuple[str, ...],
    max_chars: int | None = None,
) -> None:
    """Keep the existing scalar draft key while sending input before blur."""
    component_key = f"{key}_live"
    revision_key = f"{key}_revision"
    value = st.session_state[key]
    revision = st.session_state.setdefault(revision_key, 0)
    state = st.session_state.get(component_key)
    if state is not None and state["value"] != value:
        # Reloads and backend updates are authoritative, even for a focused input.
        state["value"] = value
        revision += 1
        st.session_state[revision_key] = revision

    def remember_input() -> None:
        st.session_state[key] = st.session_state[component_key]["value"]
        on_change(*args)

    component = st.components.v2.component(
        "chatbot_live_text_area", html=HTML, css=CSS, js=JS
    )
    component(
        key=component_key,
        data={
            "label": label,
            "value": value,
            "revision": revision,
            "height": height,
            "maxChars": max_chars,
        },
        default={"value": value},
        on_value_change=remember_input,
    )
