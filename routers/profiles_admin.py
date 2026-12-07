"""Authenticated profile settings and explicit, atomic activation replacement."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictBool,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from db import config_store
from admin_auth import require_admin
from routers.config_common import ConfigRoute, storage_errors

profiles_admin_router = APIRouter(
    prefix="/api/admin/profiles",
    dependencies=[Depends(require_admin)],
    route_class=ConfigRoute,
)
_SQLITE_MAX_ID = 2**63 - 1
PositiveID = Annotated[StrictInt, Field(gt=0, le=_SQLITE_MAX_ID)]
ProfileID = Annotated[int, Path(gt=0, le=_SQLITE_MAX_ID)]


class RerankerUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool
    model: Annotated[str, StringConstraints(strict=True, strip_whitespace=True)]
    top_n: StrictInt = Field(gt=0, le=2**53 - 1)
    retrieval_k: StrictInt | None = Field(default=None, gt=0, le=2**53 - 1)

    @model_validator(mode="after")
    def reject_explicit_null(self) -> "RerankerUpdate":
        if "retrieval_k" in self.model_fields_set and self.retrieval_k is None:
            raise ValueError("retrieval_k must be an integer.")
        return self


class RerankerConfiguration(RerankerUpdate):
    retrieval_k: StrictInt = Field(gt=0, le=2**53 - 1)


class RerankerPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool | None = None
    model: (
        Annotated[
            str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)
        ]
        | None
    ) = None
    top_n: StrictInt | None = Field(default=None, gt=0, le=2**53 - 1)

    @model_validator(mode="after")
    def require_changes(self) -> "RerankerPatch":
        if not self.model_fields_set or any(
            getattr(self, field) is None for field in self.model_fields_set
        ):
            raise ValueError("Provide at least one non-null reranker setting.")
        return self


class ProfileResponse(BaseModel):
    """Editable metadata without deployment secrets."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    label: str
    model: str
    system_prompt: str
    rag_context_profile_id: int | None
    is_active: bool
    retrieval_k: int


class ProfilesResponse(BaseModel):
    """Backward-compatible profile listing and deployment constraints."""

    profiles: list[ProfileResponse]
    max_profiles: int
    required_profile_ids: list[int]


class CreateProfile(BaseModel):
    """Create an inactive profile, optionally copying saved settings."""

    model_config = ConfigDict(extra="forbid")

    label: StrictStr
    source_profile_id: PositiveID | None = None

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Profile label must not be blank.")
        return value


class UpdateProfile(BaseModel):
    """Strict partial update preserving prompt whitespace and explicit empty values."""

    model_config = ConfigDict(extra="forbid")

    label: StrictStr | None = None
    model: StrictStr | None = None
    system_prompt: StrictStr | None = None
    rag_context_profile_id: PositiveID | None = None
    retrieval_k: StrictInt | None = Field(default=None, gt=0, le=2**53 - 1)

    @model_validator(mode="after")
    def validate_changes(self) -> "UpdateProfile":
        if not self.model_fields_set:
            raise ValueError("Profile update must not be empty.")
        if any(
            getattr(self, key) is None
            for key in self.model_fields_set - {"rag_context_profile_id"}
        ):
            raise ValueError("Profile values must not be null.")
        if self.label is not None and not self.label.strip():
            raise ValueError("Profile label must not be blank.")
        if self.model and not self.model.strip():
            raise ValueError("Model must be empty or nonblank.")
        return self


class ActiveProfiles(BaseModel):
    """Explicit complete activation selection for existing API clients."""

    model_config = ConfigDict(extra="forbid")

    profile_ids: list[PositiveID]

    @field_validator("profile_ids")
    @classmethod
    def validate_ids(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)):
            raise ValueError("Profile IDs must be unique.")
        return value


class SlotResponse(BaseModel):
    """Display position and optional internal occupant."""

    model_config = ConfigDict(from_attributes=True)
    position: int
    profile_id: int | None


class SlotsResponse(ProfilesResponse):
    """Profile settings and stable positions read from a single transaction."""

    slots: list[SlotResponse]


class AssignSlot(BaseModel):
    """Explicit slot operation with optimistic occupant validation."""

    model_config = ConfigDict(extra="forbid")
    expected_profile_id: PositiveID | None
    profile_id: PositiveID | None = None
    create: CreateProfile | None = None
    changes: UpdateProfile | None = None
    own_rag_context: StrictBool = False

    @model_validator(mode="after")
    def validate_action(self) -> "AssignSlot":
        """Reject ambiguous creation, activation and clearing requests."""
        if self.create is not None and "profile_id" in self.model_fields_set:
            raise ValueError("Choose creation or an existing profile.")
        if self.create is None and "profile_id" not in self.model_fields_set:
            raise ValueError("Choose a profile or explicitly clear the slot.")
        if (
            self.create is None
            and self.profile_id is None
            and (self.changes or self.own_rag_context)
        ):
            raise ValueError("An empty slot has no settings.")
        if (
            self.own_rag_context
            and self.changes
            and "rag_context_profile_id" in self.changes.model_fields_set
        ):
            raise ValueError("Choose one RAG context association.")
        return self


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
