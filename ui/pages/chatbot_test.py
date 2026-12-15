"""Chat test page: sends messages to ``/api/chat`` with per-profile history.

Runs each request in the bounded thread pool from ``ui.chat_jobs`` so the
Streamlit UI stays responsive while the chatbot answers.
"""

from pathlib import Path
import uuid

import httpx
import streamlit as st

from ui import api_client
from ui import chat_jobs
from ui.components.profiles_ui import load_profiles, select_profile

avatar_dir = Path(__file__).resolve().parent.parent.parent / "static" / "images"
avatars = {"user": avatar_dir / "user.svg", "assistant": avatar_dir / "assistant.svg"}

st.caption(
    "Posez vos questions pour vérifier les réponses du chatbot avec les documents et la configuration actuels."
)

profile_data = load_profiles()
active = [profile for profile in profile_data["profiles"] if profile["is_active"]]
selected = select_profile(active, "chat_test_profile")
profile = str(selected["id"])
histories = st.session_state.setdefault("chat_test_histories", {})
questions = st.session_state.setdefault("chat_test_questions", {})
question_ids = st.session_state.setdefault("chat_test_question_ids", {})
histories.setdefault(profile, [])
questions.setdefault(profile, "")
jobs = st.session_state.setdefault("chat_test_jobs", {})
errors = st.session_state.setdefault("chat_test_errors", {})
context_missing = (
    st.session_state["backend_rag_mode"] and selected["rag_context_profile_id"] is None
)
if context_missing:
    st.warning(
        "Associez un corpus à ce profil dans Documents RAG avant de tester le chatbot."
    )


def _remember_question(identity: str) -> None:
    st.session_state["chat_test_questions"][identity] = st.session_state[
        f"chat_test_question_{identity}"
    ]


def _remember_question_id(identity: str) -> None:
    st.session_state["chat_test_question_ids"][identity] = st.session_state[
        f"chat_test_question_id_{identity}"
    ]


def _chat_error(error: Exception) -> str:
    if isinstance(error, api_client.ApiError):
        return {
            401: "Session expirée. Veuillez vous reconnecter.",
            403: "Accès au chatbot refusé. Vérifiez la clé d'accès configurée côté Streamlit.",
            404: "Ce profil n'est plus actif ou disponible. Rechargez les profils.",
            503: "Le service de test est indisponible ou son accès ou contexte RAG n'est pas configuré.",
        }.get(
            error.status_code,
            "Le backend n'a pas pu fournir une réponse valide. Réessayez.",
        )
    if isinstance(error, httpx.TimeoutException):
        return "Le chatbot met trop de temps à répondre. Réessayez."
    if isinstance(error, httpx.HTTPError):
        return "Backend inaccessible. Vérifiez la connexion puis réessayez."
    return "Le backend n'a pas pu fournir une réponse valide. Réessayez."


for identity, job in list(jobs.items()):
    if job["future"].done():
        try:
            answer = job["future"].result()
        except Exception as error:
            errors[identity] = _chat_error(error)
        else:
            histories[identity] = [
                *job["messages"],
                {"role": "assistant", "content": answer},
            ]
            if questions.get(identity) == job["question"]:
                questions[identity] = ""
        del jobs[identity]


@st.fragment(run_every=0.5 if profile in jobs else None)
def _watch_chat_request() -> None:
    pending = jobs.get(profile)
    if pending:
        if pending["future"].done():
            st.rerun()
        with st.chat_message("assistant", avatar=avatars["assistant"]):
            st.status("Réponse en cours...", state="running", type="compact")


if st.button(
    "Nouvelle conversation",
    key="chat_test_clear",
    icon=":material/delete:",
    disabled=profile in jobs,
):
    histories[profile] = []
    questions[profile] = ""

for message in histories[profile]:
    with st.chat_message(message["role"], avatar=avatars[message["role"]]):
        st.markdown(message["content"])

if profile in jobs:
    with st.chat_message("user", avatar=avatars["user"]):
        st.markdown(jobs[profile]["question"])
_watch_chat_request()
if error := errors.pop(profile, None):
    st.error(error)

if profile in jobs:
    st.stop()

question_key = f"chat_test_question_{profile}"
st.session_state[question_key] = questions[profile]
question = st.text_area(
    "Votre question",
    key=question_key,
    on_change=_remember_question,
    args=(profile,),
)
question_id_key = f"chat_test_question_id_{profile}"
st.session_state[question_id_key] = question_ids.get(profile, "")
question_id = st.text_input(
    "Question ID (optionnel, pour les tests)",
    key=question_id_key,
    placeholder="ex. test-001",
    on_change=_remember_question_id,
    args=(profile,),
)
if st.button(
    "Envoyer",
    type="primary",
    key=f"chat_test_send_{profile}",
    disabled=context_missing,
):
    if not question.strip():
        st.error("Veuillez saisir une question.")
    else:
        messages = [*histories[profile], {"role": "user", "content": question}]
        try:
            request = api_client.prepare_chat(
                messages, profile, question_id=question_id or None
            )
            jobs[profile] = {
                "id": uuid.uuid4().hex,
                "future": chat_jobs.submit(request),
                "messages": messages,
                "question": question,
            }
        except Exception as error:
            st.error(_chat_error(error))
        else:
            st.rerun()
