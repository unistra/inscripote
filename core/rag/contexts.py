"""Resolve corpus identities and managed paths without importing Agno or LanceDB."""

from dataclasses import dataclass
from pathlib import Path

from db import config_store


class ContextUnavailableError(RuntimeError):
    """The requested corpus cannot be used safely or is not configured."""


def context_id(value: str) -> str:
    if not value.isascii() or not value.isdecimal() or not 0 < int(value) <= 2**63 - 1:
        raise ValueError("Context IDs must be positive integers.")
    return str(int(value))


@dataclass(frozen=True)
class RagContext:
    id: str
    docs_dir: Path
    shared: bool


def context_directory(
    identity: str, docs_dir: str, docs_dir_2: str, storage_path: str
) -> Path:
    identity = context_id(identity)
    legacy = {"1": docs_dir, "2": docs_dir_2}
    if identity in legacy:
        if not legacy[identity]:
            raise ContextUnavailableError("RAG context is not configured.")
        directory = Path(legacy[identity])
    else:
        root = Path(storage_path).resolve() / "documents"
        directory = root / identity
        if root.is_symlink() or directory.is_symlink():
            raise ContextUnavailableError("RAG corpus path is unsafe.")
        for configured in legacy.values():
            if configured:
                other = Path(configured).resolve()
                if directory.is_relative_to(other) or other.is_relative_to(directory):
                    raise ContextUnavailableError("RAG corpus paths overlap.")
    if directory.is_symlink():
        raise ContextUnavailableError("RAG corpus path is unsafe.")
    if directory.exists() and not directory.is_dir():
        raise ContextUnavailableError("RAG corpus is not a directory.")
    return directory


def legacy_context(identity: str, secondary_docs_dir: str) -> str:
    """Keep the historical profile-2 alias at the compatibility boundary."""
    return str(
        config_store.legacy_context_id(int(context_id(identity)), secondary_docs_dir)
    )


def resolve_profile_context(
    profile_id: str,
    docs_dir: str,
    docs_dir_2: str,
    storage_path: str,
    *,
    profiles: dict[int, config_store.Profile] | None = None,
    own: bool = False,
) -> RagContext:
    identity = context_id(profile_id)
    if profiles is None:
        profiles = {profile.id: profile for profile in config_store.list_profiles()}
    profile = profiles[int(identity)]
    owner_id = int(identity) if own else profile.rag_context_profile_id
    if owner_id is None or owner_id not in profiles:
        raise ContextUnavailableError("Profile has no RAG context.")
    corpora = config_store.list_corpora()
    corpus = next((item for item in corpora if item.owner_profile_id == owner_id), None)
    if corpus is None:
        raise ContextUnavailableError("RAG corpus is unavailable.")
    return RagContext(
        str(owner_id),
        corpus_directory(corpus, corpora, storage_path),
        owner_id != int(identity),
    )


def corpus_directory(
    corpus: config_store.RagCorpus,
    corpora: list[config_store.RagCorpus],
    storage_path: str,
) -> Path:
    """Validate permanent paths without changing or creating their contents."""
    directory = Path(corpus.docs_dir)
    if any(path.is_symlink() for path in (directory, *directory.parents)):
        raise ContextUnavailableError("RAG corpus path is unsafe.")
    resolved = directory.resolve()
    storage = Path(storage_path).resolve()
    if storage.is_relative_to(resolved):
        raise ContextUnavailableError("RAG corpus overlaps index storage.")
    if directory.exists() and not directory.is_dir():
        raise ContextUnavailableError("RAG corpus is not a directory.")
    for other in corpora:
        if other.owner_profile_id == corpus.owner_profile_id:
            continue
        other_path = Path(other.docs_dir).resolve()
        if resolved.is_relative_to(other_path) or other_path.is_relative_to(resolved):
            raise ContextUnavailableError("RAG corpus paths overlap.")
    return directory
