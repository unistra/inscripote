"""Admin routes for the four legacy configuration keys and model catalogs.

GET/PATCH ``/api/admin/config`` read and update the stored snapshot exposed
through ``db.config_store`` (MODEL, MODEL_2, RAG_SYSTEM_PROMPT,
RAG_SYSTEM_PROMPT_2); updates are atomic and partial, storage errors are
mapped by ``api.common.storage_errors`` and validation errors keep the
``ConfigRoute`` 422 format. The catalog routes proxy the LLM gateway so the
admin UI can list selectable models without ever receiving the gateway
secret: an unreachable gateway yields 502, a missing configuration 503.
"""

import os
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import StrictStr

from api.auth import require_admin
from api.common import ConfigRoute, storage_errors
from api.schemas.config import ConfigurationResponse, ModelCatalogResponse
from db import config_store


config_admin_router = APIRouter(
    prefix="/api/admin/config",
    dependencies=[Depends(require_admin)],
    route_class=ConfigRoute,
)


async def _gateway_catalog_items(client: httpx.AsyncClient, url: str) -> list | None:
    try:
        response = await client.get(url)
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    items = body.get("data") if isinstance(body, dict) else None
    return items if isinstance(items, list) else None


def _rag_model_names(items: list, mode: str) -> list[str]:
    names = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        info = item.get("model_info")
        nested_mode = info.get("mode") if isinstance(info, dict) else None
        model_mode = nested_mode or item.get("mode")
        name = item.get("model_name") or item.get("id")
        if (
            isinstance(model_mode, str)
            and model_mode.strip().lower() == mode
            and isinstance(name, str)
            and name.strip()
        ):
            names.add(name)
    return sorted(names)


@config_admin_router.get("/rag-models", response_model=ModelCatalogResponse)
async def admin_list_rag_models(
    mode: Literal["embedding", "rerank"],
) -> ModelCatalogResponse:
    """List gateway models of one mode (embedding or rerank), sorted by name.

    Probes ``/model/info`` under API_BASE, then ``/v1/models`` after removing
    any trailing ``/v1`` from the base.

    Returns:
        The first catalog's matching models; an empty list when a catalog
        responds but supplies none.

    Raises:
        HTTPException: 502 when no catalog responds usefully; 503 when
            API_BASE or API_KEY is missing.
    """
    base = os.getenv("API_BASE", "").strip().rstrip("/")
    api_key = os.getenv("API_KEY")
    if not base or not api_key:
        raise HTTPException(
            status_code=503, detail="Gateway model catalog not configured."
        )

    info_url = f"{base}/model/info"
    models_url = f"{base.removesuffix('/v1')}/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    available = False
    async with httpx.AsyncClient(timeout=10.0, headers=headers) as client:
        for url in (info_url, models_url):
            items = await _gateway_catalog_items(client, url)
            if items is not None:
                available = True
                names = _rag_model_names(items, mode)
                if names:
                    return ModelCatalogResponse(models=names)
    if available:
        return ModelCatalogResponse(models=[])
    raise HTTPException(status_code=502, detail="Gateway model catalog unavailable.")


def _chat_model_names(items: list) -> list[str]:
    """Classify LiteLLM entries, retaining OpenAI catalogs without mode metadata."""
    names: set[str] = set()
    unclassified: set[str] = set()
    has_modes = False
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("model_name") or item.get("id")
        if not isinstance(name, str) or not name.strip():
            continue
        info = item.get("model_info")
        info = info if isinstance(info, dict) else {}
        mode = info.get("mode") or item.get("mode")
        mode = mode.strip().lower() if isinstance(mode, str) else ""
        has_modes = has_modes or bool(mode)
        if mode == "chat":
            names.add(name)
        elif not mode:
            unclassified.add(name)
            params = item.get("litellm_params")
            params = params if isinstance(params, dict) else {}
            model = params.get("model") or info.get("key")
            if (
                info.get("litellm_provider") == "hosted_vllm"
                or isinstance(model, str)
                and model.startswith("hosted_vllm/")
                or info.get("max_input_tokens") is not None
                or info.get("max_output_tokens") is not None
            ):
                names.add(name)
    return sorted(names if has_modes else names | unclassified)


@config_admin_router.get(
    "/models",
    response_model=ModelCatalogResponse,
    responses={
        502: {"description": "Gateway model catalog unavailable."},
        503: {"description": "Gateway model catalog not configured."},
    },
)
async def admin_list_chat_models() -> ModelCatalogResponse:
    """Expose model names to administrators without forwarding Gateway secrets."""
    url = (os.getenv("API_URL") or "").rstrip("/")
    api_key = os.getenv("API_KEY")
    if not api_key or not url.endswith("/chat/completions"):
        raise HTTPException(
            status_code=503, detail="Gateway model catalog not configured."
        )
    base = url.removesuffix("/chat/completions")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=10.0, headers=headers) as client:
        for endpoint in ("model/info", "models"):
            items = await _gateway_catalog_items(client, f"{base}/{endpoint}")
            if items is not None and (items or endpoint == "models"):
                return ModelCatalogResponse(models=_chat_model_names(items))
    raise HTTPException(status_code=502, detail="Gateway model catalog unavailable.")


@config_admin_router.get("", response_model=ConfigurationResponse)
def admin_get_config() -> ConfigurationResponse:
    """Return the full stored configuration snapshot (initializing if absent)."""
    with storage_errors():
        values = config_store.get_config()
    return ConfigurationResponse.model_validate(values)


@config_admin_router.patch("", response_model=ConfigurationResponse)
def admin_update_config(changes: dict[str, StrictStr]) -> ConfigurationResponse:
    """Apply a partial update atomically and return the full updated snapshot.

    Raises:
        HTTPException: 422 (via ``ConfigRoute``) for unknown keys or
            non-string values; a blank MODEL and a whitespace-only MODEL_2
            raise 422 explicitly.
    """
    if "MODEL" in changes and not changes["MODEL"].strip():
        raise HTTPException(status_code=422, detail="MODEL must not be blank.")
    if "MODEL_2" in changes and changes["MODEL_2"] and not changes["MODEL_2"].strip():
        raise HTTPException(
            status_code=422, detail="MODEL_2 must be empty or nonblank."
        )
    with storage_errors():
        values = config_store.update_configs(changes)
    return ConfigurationResponse.model_validate(values)
