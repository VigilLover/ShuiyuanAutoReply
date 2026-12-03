"""The stored chat/image endpoint library: CRUD, connectivity probe, activation."""

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from typing import Any, Literal

import aiohttp
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from shuiyuan_auto_reply.bootstrap import AppSettings
from shuiyuan_auto_reply.bootstrap.providers import (
    MissingCustomChatKey,
    official_deepseek_credential,
)
from shuiyuan_auto_reply.infrastructure.llm.deepseek import (
    is_official_deepseek_endpoint,
)
from shuiyuan_auto_reply.infrastructure.persistence.model_configs import (
    endpoint_origin,
)
from shuiyuan_auto_reply.infrastructure.persistence.model_configs import (
    secret_name as model_config_secret_name,
)
from shuiyuan_auto_reply.infrastructure.persistence.state import ModelConfigInUseError

from ..support import (
    DEEPSEEK_VISION_MODEL,
    normalized_base_url,
    profile_defaults,
    scope_switch_lock,
    state_store,
)

logger = logging.getLogger(__name__)
router = APIRouter()

PROBE_TIMEOUT_SECONDS = 10.0


class ModelConfigRequest(BaseModel):
    """One stored endpoint configuration for the chat or image model."""

    kind: Literal["chat", "image"]
    name: str
    base_url: str
    model: str
    api_format: Literal["chat_completions", "responses"] | None = None
    api_key: str | None = None


class ModelConfigProbeRequest(BaseModel):
    kind: Literal["chat", "image"]
    base_url: str
    api_key: str | None = None
    model: str | None = None
    config_id: str | None = None
    scope: Literal["web", "forum"] = "web"


class ModelConfigActivateRequest(BaseModel):
    scope: Literal["web", "forum", "image"]


async def list_provider_models(base_url: str, api_key: str | None) -> list[str]:
    """Read {base_url}/models; the only reliable "is this endpoint usable" probe."""
    url = normalized_base_url(base_url)
    if not url:
        raise ValueError("Base URL 为空")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    timeout = aiohttp.ClientTimeout(total=PROBE_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            f"{url}/models", headers=headers, allow_redirects=False
        ) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            payload = await response.json(content_type=None)
    identifiers = [
        str(item["id"])
        for item in (payload.get("data") or [])
        if isinstance(item, dict) and item.get("id")
    ]
    if not identifiers:
        raise ValueError("响应里没有模型列表")
    return sorted(set(identifiers))


async def decorated_model_config(request: Request, config: dict) -> dict:
    """Add the key status a configuration entry is shown with."""
    entry = dict(config)
    vault = request.app.state.container.secret_vault
    if entry.get("source") == "default":
        env_name = (
            "IMAGE_GEN_API_KEY" if entry["kind"] == "image" else "DEEPSEEK_API_KEY"
        )
        value = os.getenv(env_name)
        entry["secret"] = {
            "configured": bool(value),
            "last_four": value[-4:] if value else None,
            "source": "environment" if value else None,
        }
        return entry
    stored = ""
    if vault is not None:
        stored = (await vault.get(model_config_secret_name(entry["id"])) or "").strip()
    entry["secret"] = {
        "configured": bool(stored),
        "last_four": stored[-4:] if stored else None,
        "source": "ui" if stored else None,
    }
    return entry


def default_model_config(kind: str) -> dict:
    """The built-in endpoint: deployment configuration, never editable."""
    if kind == "image":
        return {
            "id": "default",
            "kind": "image",
            "name": "默认（部署配置）",
            "base_url": os.getenv("IMAGE_GEN_API_URL", "").strip(),
            "model": os.getenv("IMAGE_GEN_MODEL", "").strip() or "gpt-image-2.6",
            "api_format": None,
            "source": "default",
        }
    return {
        "id": "default",
        "kind": "chat",
        "name": "默认（官方 DeepSeek）",
        "base_url": "",
        "model": DEEPSEEK_VISION_MODEL,
        "api_format": AppSettings().providers.deepseek_api_format.value,
        "source": "default",
    }


def validated_model_config(payload: ModelConfigRequest) -> dict:
    name = payload.name.strip()
    model = payload.model.strip()
    if not name:
        raise HTTPException(status_code=400, detail="配置名称不能为空")
    if not model:
        raise HTTPException(status_code=400, detail="模型名称不能为空")
    return {
        "kind": payload.kind,
        "name": name[:60],
        "model": model,
        "base_url": normalized_base_url(payload.base_url),
        "api_format": payload.api_format if payload.kind == "chat" else None,
    }


async def store_model_config_secret(
    request: Request, config_id: str, api_key: str | None
) -> None:
    """An empty or absent key keeps whatever the entry already had."""
    vault = request.app.state.container.secret_vault
    if vault is None or not api_key:
        return
    await vault.set(model_config_secret_name(config_id), api_key.strip())


@router.get("/api/settings/model-configs")
async def get_model_configs(request: Request):
    store = state_store(request)
    active: dict[str, str] = {}
    for scope in ("web", "forum", "image"):
        row = await store.active_model_config(scope)
        active[scope] = row["id"] if row else "default"
    result: dict[str, Any] = {"active": active}
    for kind in ("chat", "image"):
        entries = [await decorated_model_config(request, default_model_config(kind))]
        for stored in await store.list_model_configs(kind):
            entries.append(
                await decorated_model_config(request, {**stored, "source": "custom"})
            )
        result[kind] = entries
    return result


@router.post("/api/settings/model-configs")
async def create_model_config(payload: ModelConfigRequest, request: Request):
    value = validated_model_config(payload)
    config_id = await state_store(request).save_model_config(value)
    await store_model_config_secret(request, config_id, payload.api_key)
    return {"status": "created", "id": config_id}


@router.put("/api/settings/model-configs/{config_id}")
async def update_model_config(
    config_id: str, payload: ModelConfigRequest, request: Request
):
    value = validated_model_config(payload)
    async with AsyncExitStack() as stack:
        for scope in ("web", "forum", "image"):
            await stack.enter_async_context(scope_switch_lock(request, scope))
        existing = await state_store(request).model_config(config_id)
        if existing is None or existing["kind"] != payload.kind:
            raise HTTPException(status_code=404, detail="未知的模型配置")
        try:
            await state_store(request).save_model_config(value, config_id=config_id)
        except ModelConfigInUseError as exc:
            raise HTTPException(
                status_code=409, detail="配置正在使用中，请先切换相关应用"
            ) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="未知的模型配置") from exc
        await store_model_config_secret(request, config_id, payload.api_key)
    return {"status": "updated", "id": config_id}


@router.delete("/api/settings/model-configs/{config_id}")
async def delete_model_config(config_id: str, request: Request):
    async with AsyncExitStack() as stack:
        for scope in ("web", "forum", "image"):
            await stack.enter_async_context(scope_switch_lock(request, scope))
        store = state_store(request)
        try:
            await store.delete_model_config(config_id)
        except ModelConfigInUseError as exc:
            raise HTTPException(
                status_code=409, detail="配置正在使用中，请先切换相关应用"
            ) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="未知的模型配置") from exc
        vault = request.app.state.container.secret_vault
        if vault is not None:
            await vault.set(model_config_secret_name(config_id), "")
    return {"status": "deleted"}


@router.post("/api/settings/model-configs/probe")
async def probe_model_config(payload: ModelConfigProbeRequest, request: Request):
    """Check that an endpoint answers and that the key is accepted."""
    vault = request.app.state.container.secret_vault
    api_key = (payload.api_key or "").strip()
    try:
        target = normalized_base_url(payload.base_url)
        origin = endpoint_origin(target)
        if not origin:
            raise ValueError("Base URL 缺少有效主机或包含凭据")
        if not api_key and payload.config_id and vault is not None:
            async with scope_switch_lock(request, "web"):
                existing = await state_store(request).model_config(payload.config_id)
                if (
                    existing
                    and existing["kind"] == payload.kind
                    and endpoint_origin(existing["base_url"]) == origin
                ):
                    api_key = (
                        await vault.get(model_config_secret_name(payload.config_id))
                        or ""
                    ).strip()
        if (
            not api_key
            and payload.kind == "chat"
            and is_official_deepseek_endpoint(target)
        ):
            settings = request.app.state.container.settings.providers
            api_key, _ = await official_deepseek_credential(
                settings, payload.scope, vault
            )
        if not api_key and payload.kind == "image":
            image_origin = endpoint_origin(os.getenv("IMAGE_GEN_API_URL", "").strip())
            if origin == image_origin:
                api_key = (os.getenv("IMAGE_GEN_API_KEY") or "").strip()
        models = await list_provider_models(target, api_key or None)
    except HTTPException as exc:
        return {
            "ok": False,
            "models": [],
            "model_present": False,
            "message": f"探测失败：{str(exc.detail)[:300]}",
        }
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        return {
            "ok": False,
            "models": [],
            "model_present": False,
            "message": f"探测失败：{(str(exc) or type(exc).__name__)[:300]}",
        }
    wanted = (payload.model or "").strip()
    present = bool(wanted) and wanted in models
    if not wanted:
        message = f"连接成功，返回 {len(models)} 个模型"
    elif present:
        message = f"连接成功，{wanted} 在模型列表中"
    else:
        message = f"连接成功，但列表里没有 {wanted}，仍可手动填写"
    return {
        "ok": True,
        "models": models,
        "model_present": present,
        "message": message,
    }


@router.post("/api/settings/model-configs/{config_id}/activate")
async def activate_model_config(
    config_id: str, payload: ModelConfigActivateRequest, request: Request
):
    """Switch a scope onto this configuration; chat goes through the hot swap."""
    scope = payload.scope
    async with scope_switch_lock(request, scope):
        store = state_store(request)
        if scope == "image":
            if config_id == "default":
                await store.clear_active_model_config("image")
            else:
                config = await store.model_config(config_id)
                if config is None or config["kind"] != "image":
                    raise HTTPException(status_code=404, detail="未知的生图配置")
                await store.set_active_model_config("image", config_id)
            return {"status": "active", "scope": scope, "config_id": config_id}

        defaults = profile_defaults(scope)
        profile = await store.get_profile(scope, defaults)
        draft = dict(profile["draft"])
        config = None
        if config_id == "default":
            draft["base_url"] = ""
            draft["model"] = defaults["model"]
            draft["api_format"] = defaults["api_format"]
        else:
            config = await store.model_config(config_id)
            if config is None or config["kind"] != "chat":
                raise HTTPException(status_code=404, detail="未知的文字模型配置")
            draft["base_url"] = config["base_url"]
            draft["model"] = config["model"]
            draft["api_format"] = config.get("api_format") or defaults["api_format"]
        draft["profile_revision"] = profile["active_revision"] + 1
        container = request.app.state.container
        prepared = None
        forum_candidate = None
        try:
            if scope == "web" and hasattr(container, "prepare_runtime_profile"):
                prepared = await container.prepare_runtime_profile(
                    scope, draft, model_config=config
                )
            if scope == "forum" and hasattr(container, "prepare_forum_runtime_profile"):
                forum_candidate = await container.prepare_forum_runtime_profile(
                    draft, model_config=config
                )
        except MissingCustomChatKey as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("候选 %s Runtime 构建失败 (%s)", scope, type(exc).__name__)
            raise HTTPException(status_code=400, detail="Runtime 构建失败") from exc
        try:
            revision = await store.activate_model_config_profile(
                scope,
                draft,
                config_id,
                expected_revision=profile["active_revision"],
            )
        except BaseException as exc:
            if prepared is not None:
                await prepared[0].aclose()
            if forum_candidate is not None:
                await forum_candidate.aclose()
            if isinstance(exc, ValueError):
                raise HTTPException(
                    status_code=409, detail="配置已变化，请刷新后重试"
                ) from exc
            if isinstance(exc, LookupError):
                raise HTTPException(
                    status_code=404, detail="未知的文字模型配置"
                ) from exc
            raise
        if forum_candidate is not None:
            try:
                await forum_candidate.aclose()
            except Exception as exc:
                logger.warning("候选 Forum Runtime 关闭失败 (%s)", type(exc).__name__)
        if prepared is not None:
            await container.activate_prepared_runtime(prepared)
        return {
            "status": "active",
            "scope": scope,
            "config_id": config_id,
            "active_revision": revision,
        }
