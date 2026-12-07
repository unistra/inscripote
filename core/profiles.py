"""Resolve chat settings from one SQLite profile snapshot, without importing RAG."""

from dataclasses import dataclass

from fastapi import HTTPException

from db import config_store


@dataclass(frozen=True)
class ChatProfile:
    profile: config_store.Profile
    model: str
    rag_type: str | None
    rag_config: dict[str, str]
    rag_context_available: bool = True


def resolve_chat_profile(model_type: str | None) -> ChatProfile:
    """Only an omitted/empty type defaults to profile 1; unavailable IDs share a 404."""
    if model_type and (not model_type.isascii() or not model_type.isdecimal()):
        raise HTTPException(status_code=422, detail="Invalid profile ID.")
    profile_id = int(model_type) if model_type else 1
    if profile_id <= 0:
        raise HTTPException(status_code=422, detail="Invalid profile ID.")
    maximum, required = config_store.get_activation_policy()
    # A single SELECT includes settings, associations and activation flags.
    profiles = {profile.id: profile for profile in config_store.list_profiles()}
    active = {profile.id for profile in profiles.values() if profile.is_active}
    if not required <= active or len(active) > maximum:
        raise HTTPException(
            status_code=503, detail="Profile configuration unavailable."
        )
    profile = profiles.get(profile_id)
    if profile is None or not profile.is_active:
        raise HTTPException(status_code=404, detail="Profile unavailable.")
    model = profile.model or profiles[1].model
    context_id = profile.rag_context_profile_id
    config = {
        "MODEL": model,
        "MODEL_2": model,
        "RAG_SYSTEM_PROMPT": profile.system_prompt,
        "RAG_SYSTEM_PROMPT_2": profile.system_prompt,
        "RAG_RERANKER_ENABLED": str(int(profile.reranker.enabled)),
        "RAG_RERANKER_MODEL": profile.reranker.model,
        "RAG_RERANKER_TOP_N": str(profile.reranker.top_n),
        "RAG_RETRIEVAL_K": str(profile.reranker.retrieval_k),
    }
    if context_id is not None:
        config["RAG_CONTEXT_ID"] = str(context_id)
    return ChatProfile(
        profile,
        model,
        str(context_id) if context_id is not None else None,
        config,
        context_id is not None and context_id in profiles,
    )
