import asyncio
from contextlib import ExitStack
import logging
import os
import threading
from typing import cast

from agno.agent import Agent
from agno.knowledge.document import Document
from agno.knowledge.knowledge import Knowledge
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from db import config_store
import rag_index
from utils.async_workers import run_blocking
from profile_resolver import resolve_chat_profile
from rag_contexts import (
    ContextUnavailableError,
    context_directory,
    corpus_directory,
    legacy_context,
)

API_KEY = os.getenv("API_KEY")
API_URL = os.getenv("API_URL")
RAG_DOCS_DIR = os.getenv("RAG_DOCS_DIR", "./documents")
RAG_DOCS_DIR_2 = os.getenv("RAG_DOCS_DIR_2", "")
RAG_CONTEXT_HEADER = os.getenv(
    "RAG_CONTEXT_HEADER", "Références issues de la base de connaissance :"
)
RAG_NO_DOCS_MESSAGE = os.getenv(
    "RAG_NO_DOCS_MESSAGE", "(aucun document trouvé pour cette question)"
)
RAG_REWRITE_QUERY = os.getenv("RAG_REWRITE_QUERY", "true").lower() == "true"
RAG_REWRITE_MAX_MESSAGES = int(os.getenv("RAG_REWRITE_MAX_MESSAGES", "5"))
RAG_REWRITE_SYSTEM_PROMPT = os.getenv(
    "RAG_REWRITE_SYSTEM_PROMPT",
    "Tu reformules la dernière question de l'utilisateur en une question complète et "
    "autonome, en te basant sur le reste de la conversation. Utilise la même langue "
    "que la question. Réponds uniquement avec la question reformulée, sans aucune "
    "introduction ni explication.",
)

_profiles: dict[tuple[str, str, str, config_store.RerankerSettings], Agent] = {}
_profiles_guard = threading.RLock()
_MAX_CACHED_PROFILES = 32
_profile_locks: dict[str, asyncio.Lock] = {}


def _resolve_profile(model_type: str, config: dict[str, str]) -> tuple[str, str, str]:
    profil = config.get("RAG_CONTEXT_ID") or legacy_context(
        model_type or "1", RAG_DOCS_DIR_2
    )
    if "RAG_CONTEXT_ID" in config:
        corpora = config_store.list_corpora()
        corpus = next(
            (item for item in corpora if str(item.owner_profile_id) == profil), None
        )
        if corpus is None:
            raise ContextUnavailableError("RAG corpus is unavailable.")
        directory = corpus_directory(corpus, corpora, rag_index.LANCEDB_PATH)
    else:
        directory = context_directory(
            profil, RAG_DOCS_DIR, RAG_DOCS_DIR_2, rag_index.LANCEDB_PATH
        )
    model = config["MODEL_2"] or config["MODEL"] if profil == "2" else config["MODEL"]
    return profil, model, str(directory)


def _settings(model_type: str) -> tuple[str, dict[str, str]]:
    selected = resolve_chat_profile(model_type)
    if selected.rag_type is None or not selected.rag_context_available:
        raise ContextUnavailableError("Profile has no RAG context.")
    return selected.rag_type, selected.rag_config


def _profile_lock(profil: str) -> asyncio.Lock:
    if profil not in _profile_locks:
        _profile_locks[profil] = asyncio.Lock()
    return _profile_locks[profil]


def _chat_base_url() -> str:
    # ponytail: base_url du client OpenAI dérivée de API_URL, env LLM_BASE_URL si la base n'est pas /v1
    url = (API_URL or "").rstrip("/")
    if url.endswith("/chat/completions"):
        return url[: -len("/chat/completions")]
    return url


def _build_agent(
    model_id: str, table_name: str, reranker: config_store.RerankerSettings
) -> Agent:
    knowledge = rag_index._build_knowledge(table_name, reranker=reranker)
    return Agent(
        model=OpenAIChat(id=model_id, api_key=API_KEY, base_url=_chat_base_url()),
        knowledge=knowledge,
    )


def _build_profile_no_index(
    model_id: str, table_name: str, reranker: config_store.RerankerSettings
) -> Agent:
    if not rag_index._table_exists(table_name):
        raise ContextUnavailableError(
            f"Active table '{table_name}' does not exist. "
            f"Run a reindex or restore the table manually."
        )
    return _build_agent(model_id, table_name, reranker)


def get_agent(
    model_type: str, config: dict[str, str] | None = None
) -> tuple[Agent, str]:
    with _profiles_guard:
        return _get_agent(model_type, config)


def _get_agent(
    model_type: str, config: dict[str, str] | None = None
) -> tuple[Agent, str]:
    if config is None:
        model_type, config = _settings(model_type)
    profil, model_id, _ = _resolve_profile(model_type, config)
    try:
        table = rag_index.get_active_table(profil)
    except (rag_index.NoPointerEntryError, RuntimeError, OSError) as error:
        raise ContextUnavailableError(
            "RAG index is unavailable; reindex the corpus."
        ) from error
    if "RAG_RERANKER_ENABLED" in config:
        reranker = config_store.RerankerSettings(
            config["RAG_RERANKER_ENABLED"] == "1",
            config["RAG_RERANKER_MODEL"],
            int(config["RAG_RERANKER_TOP_N"]),
            int(config["RAG_RETRIEVAL_K"]),
        )
    else:
        reranker = config_store.get_reranker_settings()
    cache_key = (profil, table, model_id, reranker)
    agent = _profiles.get(cache_key)
    if agent is None:
        agent = _build_profile_no_index(model_id, table, reranker)
    else:
        if not rag_index._table_exists(table):
            raise ContextUnavailableError(
                "RAG index is unavailable; reindex the corpus."
            )
        rag_index.table_embedding_settings(table)
        _profiles.pop(cache_key)
    _profiles[cache_key] = agent
    while len(_profiles) > _MAX_CACHED_PROFILES:
        # Active searches keep their own reference; eviction never closes clients.
        del _profiles[next(iter(_profiles))]
    return agent, table


def preload() -> None:
    for profile in config_store.list_profiles(active_only=True):
        key = str(profile.id)
        try:
            get_agent(key)
        except Exception as e:
            logging.error(f"[RAG] Preload failed for profile {key}: {e}")


def system_prompt_for(model_type: str, config: dict[str, str] | None = None) -> str:
    if config is None:
        model_type, config = _settings(model_type)
    if "RAG_CONTEXT_ID" in config:
        return config["RAG_SYSTEM_PROMPT"]
    if legacy_context(model_type or "1", RAG_DOCS_DIR_2) == "2":
        return config["RAG_SYSTEM_PROMPT_2"]
    return config["RAG_SYSTEM_PROMPT"]


async def _rewrite_query(agent, messages: list) -> str:
    """Rewrites the last user message into a standalone question using the
    conversation history, so the knowledge search accounts for earlier turns.
    Falls back to the raw last message if rewriting is disabled or fails."""
    raw = messages[-1]["content"]
    if not RAG_REWRITE_QUERY:
        return raw

    history = [
        m
        for m in messages
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
    ][-max(RAG_REWRITE_MAX_MESSAGES, 1) :]
    if len(history) < 2:
        return raw

    try:
        response = await agent.model.ainvoke(
            messages=[
                Message(role="system", content=RAG_REWRITE_SYSTEM_PROMPT),
                *[Message(role=m["role"], content=m["content"]) for m in history],
            ],
            assistant_message=Message(role="assistant"),
        )
        rewritten = (response.content or "").strip()
        if rewritten:
            logging.info(f"[RAG] Query rewritten: {raw} -> {rewritten}")
            return rewritten
    except Exception as e:
        logging.warning(f"[RAG] Query rewriting failed, using raw query: {e}")
    return raw


async def inject_context_with_docs(
    messages: list, model_type: str, config: dict[str, str] | None = None
) -> tuple[list, list[Document], int]:
    """Searches the knowledge base and returns the augmented messages together
    with the final documents and the candidate count before reranking. The
    ``<references>`` block and the returned docs list are built from the same
    final list, so they always correspond. No generation here: the caller runs
    the LLM (streaming or not) on the returned messages."""
    if config is None:
        model_type, config = await asyncio.to_thread(_settings, model_type)
    docs: list[Document] = []
    candidate_count = 0
    with ExitStack() as reservation:

        def select_agent():
            with rag_index.table_selection():
                agent, table = get_agent(model_type, config)
                reservation.enter_context(rag_index.table_in_use(table))
                return agent, table

        agent, _ = await run_blocking(select_agent)
        if (
            messages
            and isinstance(messages[-1], dict)
            and isinstance(messages[-1].get("content"), str)
        ):
            query = await _rewrite_query(agent, messages)
            logging.info(f"[RAG] Searching knowledge base with query: {query}")
            # _build_agent always attaches the concrete Knowledge implementation.
            knowledge = cast(Knowledge, agent.knowledge)
            with rag_index.capture_reranking_candidates() as counts:
                # LanceDB's async_search currently calls synchronous search directly.
                docs = list(await run_blocking(knowledge.search, query))
            candidate_count = counts[0] if counts else len(docs)
            logging.info(f"[RAG] Search returned {len(docs)} document(s)")
            references = (
                "\n\n".join(f"[{i}] {doc.content}" for i, doc in enumerate(docs, 1))
                if docs
                else RAG_NO_DOCS_MESSAGE
            )
            context = (
                f"\n\n{RAG_CONTEXT_HEADER}\n<references>\n{references}\n</references>"
            )
            messages = [*messages[:-1], {**messages[-1], "content": query + context}]

    prompt = system_prompt_for(model_type, config)
    if prompt and not any(
        isinstance(m, dict) and m.get("role") == "system" for m in messages
    ):
        messages = [{"role": "system", "content": prompt}, *messages]
    logging.info(f"[RAG] Context injection done, {len(messages)} messages to the LLM")
    return messages, docs, candidate_count


async def inject_context(
    messages: list, model_type: str, config: dict[str, str] | None = None
) -> list:
    """Searches the knowledge base and returns the messages augmented with
    the profile system prompt (as a system message) and the retrieved
    references injected into the last user message. No generation here:
    the caller runs the LLM (streaming or not) on the returned messages."""
    augmented, _, _ = await inject_context_with_docs(messages, model_type, config)
    return augmented
