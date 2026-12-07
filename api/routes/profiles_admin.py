"""Authenticated profile settings and explicit, atomic activation replacement."""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException

from api.auth import require_admin
from api.common import ConfigRoute, storage_errors
from api.schemas.profiles import (
    ActiveProfiles,
    AssignSlot,
    CreateProfile,
    ProfileID,
    ProfileResponse,
    ProfilesResponse,
    RerankerConfiguration,
    RerankerPatch,
    RerankerUpdate,
    SlotResponse,
    SlotsResponse,
    UpdateProfile,
)
from db import config_store

profiles_admin_router = APIRouter(
    prefix="/api/admin/profiles",
    dependencies=[Depends(require_admin)],
    route_class=ConfigRoute,
)


@contextmanager
def _profile_errors() -> Iterator[None]:
    """Map storage and profile conflicts to non-sensitive HTTP errors."""
    with storage_errors():
        try:
            yield
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Profile unavailable.") from exc
        except config_store.ProfileNameConflictError as exc:
            raise HTTPException(
                status_code=409, detail="Profile name already in use."
            ) from exc
        except (
            config_store.RetrievalLimitConflictError,
            config_store.MissingRerankerModelError,
        ) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail="Profile operation conflicts with current configuration.",
            ) from exc


def _profiles_response(profiles: list[config_store.Profile]) -> ProfilesResponse:
    """Serialize the existing listing contract."""
    maximum, required = config_store.get_activation_policy()
    return ProfilesResponse(
        profiles=[ProfileResponse.model_validate(profile) for profile in profiles],
        max_profiles=maximum,
        required_profile_ids=sorted(required),
    )


def _slots_response(
    state: tuple[list[config_store.Profile], list[config_store.ProfileSlot]],
) -> SlotsResponse:
    """Serialize a consistent snapshot without changing the legacy listing."""
    profiles, slots = state
    listing = _profiles_response(profiles)
    return SlotsResponse(
        profiles=listing.profiles,
        max_profiles=listing.max_profiles,
        required_profile_ids=listing.required_profile_ids,
        slots=[SlotResponse.model_validate(slot) for slot in slots],
    )


@profiles_admin_router.get("/slots", response_model=SlotsResponse)
def admin_list_slots() -> SlotsResponse:
    """List all saved profiles and every configured display position."""
    with _profile_errors():
        return _slots_response(config_store.get_profile_slots())


@profiles_admin_router.put("/slots/{position}", response_model=SlotsResponse)
def admin_assign_slot(position: ProfileID, body: AssignSlot) -> SlotsResponse:
    """Create or activate a profile and replace its slot occupant atomically."""
    changes = body.changes.model_dump(exclude_unset=True) if body.changes else None
    with _profile_errors():
        return _slots_response(
            config_store.assign_profile_slot(
                position,
                body.expected_profile_id,
                profile_id=body.profile_id,
                label=body.create.label if body.create else None,
                source_profile_id=body.create.source_profile_id
                if body.create
                else None,
                changes=changes,
                own_rag_context=body.own_rag_context,
            )
        )


@profiles_admin_router.get("", response_model=ProfilesResponse)
def admin_list_profiles() -> ProfilesResponse:
    """List all active and inactive profiles using the existing contract."""
    with _profile_errors():
        return _profiles_response(config_store.list_profiles())


@profiles_admin_router.post("", response_model=ProfileResponse, status_code=201)
def admin_create_profile(body: CreateProfile) -> ProfileResponse:
    """Preserve the legacy inactive creation endpoint."""
    with _profile_errors():
        profile = config_store.create_profile(
            body.label, source_profile_id=body.source_profile_id
        )
    return ProfileResponse.model_validate(profile)


@profiles_admin_router.put("/active", response_model=ProfilesResponse)
def admin_set_active_profiles(body: ActiveProfiles) -> ProfilesResponse:
    """Apply an explicit activation selection while retaining slot positions."""
    with _profile_errors():
        return _profiles_response(config_store.set_active_profiles(body.profile_ids))


@profiles_admin_router.patch("/{profile_id}", response_model=ProfileResponse)
def admin_update_profile(profile_id: ProfileID, body: UpdateProfile) -> ProfileResponse:
    """Edit profile metadata and its independently selected corpus."""
    if profile_id == 1 and body.model is not None and not body.model.strip():
        raise HTTPException(status_code=422, detail="Model must not be blank.")
    with _profile_errors():
        profile = config_store.update_profile(
            profile_id, body.model_dump(exclude_unset=True)
        )
    return ProfileResponse.model_validate(profile)


@profiles_admin_router.get("/{profile_id}/reranker")
def admin_get_profile_reranker(profile_id: ProfileID) -> RerankerConfiguration:
    with _profile_errors():
        enabled, model, top_n, retrieval_k = config_store.get_profile(
            profile_id
        ).reranker
    return RerankerConfiguration(
        enabled=enabled, model=model, top_n=top_n, retrieval_k=retrieval_k
    )


@profiles_admin_router.put("/{profile_id}/reranker")
def admin_save_profile_reranker(
    profile_id: ProfileID, body: RerankerUpdate
) -> RerankerConfiguration:
    with _profile_errors():
        settings = config_store.save_profile_reranker(
            profile_id,
            (body.enabled, body.model, body.top_n, body.retrieval_k),
        )
    return RerankerConfiguration(**settings._asdict())  # ty: ignore[missing-argument]


@profiles_admin_router.patch("/{profile_id}/reranker")
def admin_patch_profile_reranker(
    profile_id: ProfileID, body: RerankerPatch
) -> RerankerConfiguration:
    with _profile_errors():
        settings = config_store.save_profile_reranker(
            profile_id, (body.enabled, body.model, body.top_n, None)
        )
    return RerankerConfiguration(**settings._asdict())  # ty: ignore[missing-argument]
