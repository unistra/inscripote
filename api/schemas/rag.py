"""Pydantic HTTP schemas for the RAG document administration endpoints."""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)


class MoveDocumentRequest(BaseModel):
    from_: StrictStr
    to: StrictStr

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _rename_from(cls, data: dict) -> dict:
        if isinstance(data, dict) and "from" in data:
            data["from_"] = data.pop("from")
        return data


class CreateFolderRequest(BaseModel):
    path: StrictStr


class ReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Annotated[
        str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)
    ]


class RenameCorpusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: StrictStr


class CopyCorpusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_owner_id: StrictInt = Field(gt=0, le=2**53 - 1)
    display_name: StrictStr | None = None
