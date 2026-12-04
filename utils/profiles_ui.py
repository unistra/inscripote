"""Shared profile loading and selection for the Streamlit pages."""

import httpx
import streamlit as st

from utils import api_client


def show_profile_error(error: api_client.ApiError | httpx.HTTPError) -> None:
    """Display known conflicts without exposing backend diagnostics."""
    if (
        isinstance(error, api_client.ApiError)
        and error.status_code == 409
        and error.detail == "Profile name already in use."
    ):
        st.error("Ce nom de profil est déjà utilisé. Choisissez un autre nom.")
        return
    if (
        isinstance(error, api_client.ApiError)
        and error.status_code == 422
        and error.detail == "top_n must be less than or equal to retrieval_k."
    ):
        st.error(
            "Le nombre de résultats après reranking doit être inférieur ou égal "
            "au nombre de résultats de recherche enregistré."
        )
        return
    messages = {
        401: "Session expirée. Veuillez vous reconnecter.",
        404: "Ce profil n'est plus disponible. Rechargez les profils.",
        409: "Opération refusée par la configuration actuelle. Rechargez les profils et vérifiez les contraintes d'activation ou de corpus.",
        422: "Configuration refusée. Vérifiez le nom du profil, le modèle et le prompt.",
        503: "Configuration temporairement indisponible. Réessayez dans un instant.",
        500: "Erreur interne du serveur. Impossible de traiter la configuration.",
    }
    st.error(
        messages.get(error.status_code, "Impossible de traiter les profils.")
        if isinstance(error, api_client.ApiError)
        else "Backend inaccessible. Vérifiez la connexion puis réessayez."
    )


def load_profiles(*, slots: bool = False) -> dict:
    """Read the backend snapshot required by the current page or display an error."""
    try:
        return api_client.list_profile_slots() if slots else api_client.list_profiles()
    except (api_client.ApiError, httpx.HTTPError) as error:
        show_profile_error(error)
        st.stop()
        raise


def profile_label(profile: dict) -> str:
    """Display the custom name while keeping IDs exclusively in widget values."""
    return profile["label"]


def select_profile(profiles: list[dict], key: str) -> dict:
    """Retain selection across navigation without exposing internal IDs."""
    by_id = {str(profile["id"]): profile for profile in profiles}
    if not by_id:
        st.info("Aucun profil actif disponible.")
        st.stop()
    selected_key = f"{key}_selected"
    if st.session_state.get(key) not in by_id:
        previous = st.session_state.get(selected_key)
        st.session_state[key] = previous if previous in by_id else next(iter(by_id))
    identity = st.selectbox(
        "Profil",
        list(by_id),
        key=key,
        format_func=lambda value: profile_label(by_id[value]),
    )
    st.session_state[selected_key] = identity
    return by_id[identity]
