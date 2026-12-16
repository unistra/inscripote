"""Pydantic HTTP schemas for the log administration endpoints."""

from pydantic import BaseModel, StrictStr


class DeleteLogsRequest(BaseModel):
    dates: list[StrictStr]
