"""Runtime profile (model + prompt + tool allowlist) CRUD and hot-swap."""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from shuiyuan_auto_reply.bootstrap import AppSettings
from shuiyuan_auto_reply.bootstrap.providers import (
    MissingCustomChatKey,
    official_deepseek_credential,
    profile_chat_secret_name,
)
from shuiyuan_auto_reply.bootstrap.settings import DeepSeekApiFormat
from shuiyuan_auto_reply.features.mention.tool_catalog import (
    OPT_IN_WEB_TOOL_NAMES,
    migrate_tool_names,
)
from shuiyuan_auto_reply.infrastructure.llm.deepseek import supports_deepseek_web_tools

from ..support import (
    DEEPSEEK_VISION_MODEL,
    normalized_base_url,
    profile_defaults,
    scope_switch_lock,
    state_store,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class ProfileDraftRequest(BaseModel):
    provider: str
    model: str | None = None
    api_format: DeepSeekApiFormat = Field(
        default_factory=lambda: AppSettings().providers.deepseek_api_format
    )
    fallback_model: str | None = None
    system_prompt: str = ""
    prompt_mode: Literal["managed", "legacy"] = "legacy"
    persona_id: str = "wolf_lumine"
    persona_text: str | None = None
    additional_instructions: str = ""
    enabled_tools: list[str] | None = None
    disabled_mcp_tools: list[str] = Field(default_factory=list)
    deepseek_web_tools: bool = True
    enabled_web_tools: list[str] = Field(default_factory=list)
    api_key: str | None = None
    official_api_key: str | None = None
    base_url: str | None = None


def _web_tools_metadata(profile_state: dict, *, deepseek_key_configured: bool) -> dict:
    server_supported = supports_deepseek_web_tools(
        profile_state.get("base_url"), profile_state.get("model")
    )
    server_enabled = bool(profile_state.get("deepseek_web_tools", True))
    server_active = server_supported and server_enabled
    enabled_manual = {
        name
        for name in (profile_state.get("enabled_web_tools") or [])
        if name in OPT_IN_WEB_TOOL_NAMES
    }
    return {
        "server_supported": server_supported,
        "server_enabled": server_enabled,
        "server_active": server_active,
        "server_tools": ["deepseek_web_search", "deepseek_read_url"],
        "deepseek_key_configured": deepseek_key_configured,
        "manual_tools": [
            {
                "name": "web_search",
                "description": "DeepSeek 官方网页搜索 API（/v1/tools/search）",
                "enabled": (not server_active) and ("web_search" in enabled_manual),
                "selected": "web_search" in enabled_manual,
                "locked": server_active,
            },
            {
                "name": "web_fetch",
                "description": "DeepSeek 官方网页抓取 API（/v1/tools/fetch，支持外链图片按需加载）",
                "enabled": (not server_active) and ("web_fetch" in enabled_manual),
                "selected": "web_fetch" in enabled_manual,
                "locked": server_active,
            },
        ],
    }


@router.get("/api/settings/profiles")
async def get_profiles(request: Request):
    store = state_store(request)
    profiles = [
        await store.get_profile(scope, profile_defaults(scope))
        for scope in ("forum", "web")
    ]
    from shuiyuan_auto_reply.infrastructure.prompts.profiles import profile_metadata

    for profile in profiles:
        active = {k: v for k, v in profile["active"].items() if k != "profile_revision"}
        profile["draft_changed"] = active != profile["draft"]
        profile["prompt_metadata"] = profile_metadata(active, profile["scope"])
        configured = migrate_tool_names(profile["draft"].get("enabled_tools"))
        profile["suggested_tools"] = [
            name
            for name in ("forum_search", "forum_read", "users")
            if configured is not None and name not in configured
        ]
    container = request.app.state.container
    vault = container.secret_vault
    for profile in profiles:
        for value in (profile["draft"], profile["active"]):
            value["provider"] = "deepseek"
            if not value.get("model"):
                value["model"] = DEEPSEEK_VISION_MODEL
            value["base_url"] = normalized_base_url(value.get("base_url"))
            value.setdefault(
                "api_format", AppSettings().providers.deepseek_api_format.value
            )
            value["fallback_model"] = None
            value.setdefault("deepseek_web_tools", True)
            value["enabled_web_tools"] = [
                name
                for name in dict.fromkeys(value.get("enabled_web_tools") or [])
                if name in OPT_IN_WEB_TOOL_NAMES
            ]
        key, source = await official_deepseek_credential(
            container.settings.providers, profile["scope"], vault
        )
        profile["secret"] = {
            "configured": bool(key),
            "source": source,
            "last_four": key[-4:] if key else None,
        }
        profile["web_tools"] = _web_tools_metadata(
            profile["draft"], deepseek_key_configured=bool(key)
        )
    return profiles


@router.put("/api/settings/profiles/{scope}/draft")
async def save_profile(scope: str, payload: ProfileDraftRequest, request: Request):
    if scope not in {"forum", "web"}:
        raise HTTPException(status_code=404, detail="未知应用")
    if payload.provider != "deepseek":
        raise HTTPException(
            status_code=400, detail="视觉流程固定使用 DeepSeek 兼容客户端"
        )
    model = (payload.model or DEEPSEEK_VISION_MODEL).strip()
    if not model:
        raise HTTPException(status_code=400, detail="模型名称不能为空")
    value = payload.model_dump(mode="json", exclude={"api_key", "official_api_key"})
    value["model"] = model
    value["base_url"] = normalized_base_url(payload.base_url)
    value["fallback_model"] = None
    value["enabled_web_tools"] = [
        name
        for name in dict.fromkeys(payload.enabled_web_tools)
        if name in OPT_IN_WEB_TOOL_NAMES
    ]
    async with scope_switch_lock(request, scope):
        await state_store(request).get_profile(scope, profile_defaults(scope))
        await state_store(request).save_profile_draft(scope, value)
        vault = request.app.state.container.secret_vault
        if payload.api_key and payload.api_key.strip():
            await vault.set(
                profile_chat_secret_name(scope, value["base_url"]),
                payload.api_key.strip(),
            )
        if payload.official_api_key and payload.official_api_key.strip():
            await vault.set(
                profile_chat_secret_name(scope), payload.official_api_key.strip()
            )
    return {"status": "saved"}


@router.post("/api/settings/profiles/{scope}/validate")
async def validate_profile(scope: str, request: Request):
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    draft = profile["draft"]
    errors = []
    if not draft.get("provider"):
        errors.append("Provider 不能为空")
    if (
        draft.get("prompt_mode") != "managed"
        and not str(draft.get("system_prompt", "")).strip()
    ):
        errors.append("System Prompt 不能为空")
    return {"valid": not errors, "errors": errors}


async def apply_scope_profile(scope: str, request: Request) -> int:
    """Build a candidate runtime for the saved draft, then make it active."""
    validation = await validate_profile(scope, request)
    if not validation["valid"]:
        raise HTTPException(status_code=400, detail=validation["errors"])
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    container = request.app.state.container
    selected = await state_store(request).active_model_config(scope)
    switch_to_default = bool(
        selected is not None
        and not profile["draft"].get("base_url")
        and profile["draft"].get("model") == DEEPSEEK_VISION_MODEL
    )
    candidate_options = {"model_config": None} if switch_to_default else {}
    prepared = None
    forum_candidate = None
    profile["draft"]["profile_revision"] = profile["active_revision"] + 1
    prepare_runtime = getattr(container, "prepare_runtime_profile", None)
    if scope == "web" and prepare_runtime is not None:
        try:
            prepared = await prepare_runtime(
                scope, profile["draft"], **candidate_options
            )
        except MissingCustomChatKey as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("候选 Web Runtime 构建失败 (%s)", type(exc).__name__)
            raise HTTPException(status_code=400, detail="Runtime 构建失败") from exc
    prepare_forum = getattr(container, "prepare_forum_runtime_profile", None)
    if scope == "forum" and prepare_forum is not None:
        try:
            forum_candidate = await prepare_forum(profile["draft"], **candidate_options)
        except MissingCustomChatKey as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("候选 Forum Runtime 构建失败 (%s)", type(exc).__name__)
            raise HTTPException(status_code=400, detail="Runtime 构建失败") from exc
    try:
        if switch_to_default:
            revision = await state_store(request).activate_model_config_profile(
                scope,
                profile["draft"],
                "default",
                expected_revision=profile["active_revision"],
            )
        else:
            revision = await state_store(request).apply_profile(scope)
    except Exception as exc:
        if prepared is not None:
            await prepared[0].aclose()
        if forum_candidate is not None:
            await forum_candidate.aclose()
        if isinstance(exc, ValueError):
            raise HTTPException(
                status_code=409, detail="配置已变化，请刷新后重试"
            ) from exc
        raise
    if forum_candidate is not None:
        try:
            await forum_candidate.aclose()
        except Exception as exc:
            logger.warning("候选 Forum Runtime 关闭失败 (%s)", type(exc).__name__)
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    if prepared is not None:
        await container.activate_prepared_runtime(prepared)
    else:
        apply_runtime = getattr(container, "apply_runtime_profile", None)
        if apply_runtime is not None and scope == "web":
            await apply_runtime(scope, profile["active"])
    return revision


@router.post("/api/settings/profiles/{scope}/apply")
async def apply_profile(scope: str, request: Request):
    if scope not in {"web", "forum"}:
        raise HTTPException(status_code=404, detail="未知应用")
    async with scope_switch_lock(request, scope):
        revision = await apply_scope_profile(scope, request)
    return {
        "status": "applied",
        "active_revision": revision,
    }


@router.post("/api/settings/profiles/{scope}/provider-test")
async def provider_test(scope: str, request: Request):
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    candidate = None
    handler = None
    try:
        container = request.app.state.container
        if scope == "web" and hasattr(container, "prepare_runtime_profile"):
            handler, _service = await container.prepare_runtime_profile(
                scope, profile["draft"]
            )
            candidate = getattr(getattr(handler, "_backend", None), "model", None)
        elif scope == "forum" and hasattr(container, "prepare_forum_runtime_profile"):
            candidate = await container.prepare_forum_runtime_profile(profile["draft"])
        if candidate is not None:
            await asyncio.wait_for(
                candidate.llm.ainvoke("Reply with exactly: OK"), timeout=45
            )
        return {"ok": True, "message": "Provider 连接测试成功"}
    except Exception as exc:
        logger.exception("Provider connection test failed")
        return {"ok": False, "message": f"Provider 连接失败: {str(exc)[:300]}"}
    finally:
        if handler is not None:
            await handler.aclose()
        elif candidate is not None:
            await candidate.aclose()


@router.post("/api/settings/profiles/{scope}/prompt-preview")
async def preview_prompt(scope: str, payload: ProfileDraftRequest):
    if scope not in {"forum", "web"}:
        raise HTTPException(status_code=404, detail="未知应用")
    from shuiyuan_auto_reply.infrastructure.prompts.profiles import (
        profile_metadata,
        render_profile,
    )

    value = payload.model_dump(exclude={"api_key", "official_api_key"})
    return {
        "template": render_profile(value, scope),
        **profile_metadata(value, scope),
    }


@router.post("/api/settings/profiles/{scope}/prompt-migrate")
async def migrate_prompt(scope: str, request: Request):
    if scope not in {"forum", "web"}:
        raise HTTPException(status_code=404, detail="未知应用")
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    draft = profile["draft"]
    draft.update(prompt_mode="managed", persona_text=None, additional_instructions="")
    await state_store(request).save_profile_draft(scope, draft)
    return {
        "status": "draft_updated",
        "message": "旧完整提示词已保留；请审阅人设并应用",
    }


@router.post("/api/settings/profiles/{scope}/restore-persona")
async def restore_persona(scope: str, request: Request):
    if scope not in {"forum", "web"}:
        raise HTTPException(status_code=404, detail="未知应用")
    profile = await state_store(request).get_profile(scope, profile_defaults(scope))
    draft = profile["draft"]
    draft["persona_text"] = None
    await state_store(request).save_profile_draft(scope, draft)
    return {"status": "draft_updated"}


@router.post("/api/settings/profiles/{scope}/restore-default")
async def restore_profile_default(scope: str, request: Request):
    if scope not in {"forum", "web"}:
        raise HTTPException(status_code=404, detail="未知应用")
    defaults = profile_defaults(scope)
    async with scope_switch_lock(request, scope):
        await state_store(request).get_profile(scope, defaults)
        await state_store(request).save_profile_draft(scope, defaults)
    return {"status": "restored"}
