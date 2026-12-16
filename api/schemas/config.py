"""Pydantic HTTP schemas for the configuration endpoints."""

from pydantic import BaseModel


class ConfigurationResponse(BaseModel):
    MODEL: str
    MODEL_2: str
    RAG_SYSTEM_PROMPT: str
    RAG_SYSTEM_PROMPT_2: str


class ModelCatalogResponse(BaseModel):
    models: list[str]
