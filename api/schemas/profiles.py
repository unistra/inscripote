"""Pydantic HTTP schemas for the profile administration endpoints."""

from typing import Annotated

from fastapi import Path
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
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
