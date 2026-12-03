"""Factories are the only bootstrap code deciding concrete chat providers."""

from dataclasses import replace
from typing import Any

from shuiyuan_auto_reply.application.ports.prompt import PromptScope
from shuiyuan_auto_reply.features.mention.mention_deepseek_model import (
    MentionDeepSeekModel,
)
from shuiyuan_auto_reply.infrastructure.llm.deepseek import (
    is_official_deepseek_endpoint,
)
from shuiyuan_auto_reply.infrastructure.persistence.model_configs import (
    secret_name as model_config_secret_name,
)

from .settings import DeepSeekApiFormat, ProviderSettings

USE_ACTIVE_MODEL_CONFIG = object()


def profile_chat_secret_name(scope: str, base_url: str | None = None) -> str:
    if is_official_deepseek_endpoint(base_url):
        return f"{scope}:deepseek:official"
    return f"{scope}:chat:{(base_url or '').strip().rstrip('/')}"


async def official_deepseek_credential(
    settings: ProviderSettings, scope: str, vault=None
) -> tuple[str | None, str | None]:
    """Resolve a key from a slot dedicated to the official API."""
    stored = (
        (await vault.get(profile_chat_secret_name(scope)) or "").strip()
        if vault is not None
        else ""
    )
    if stored:
        return stored, "ui"
    configured = (
        settings.deepseek_search_api_key or settings.deepseek_api_key or ""
    ).strip()
    return (configured, "environment") if configured else (None, None)


class MissingCustomChatKey(ValueError):
    """A configured chat gateway has no credential bound to its endpoint."""


async def apply_profile_endpoint(
    settings: ProviderSettings,
    scope: str,
    profile: dict,
    *,
    store=None,
    vault=None,
    model_config=USE_ACTIVE_MODEL_CONFIG,
) -> ProviderSettings:
    """Overlay the profile's endpoint, then whatever the active config pins.

    A stored configuration wins over the profile because switching one is meant
    to fully decide the endpoint, model, format and key for its scope.
    """
    overrides: dict[str, Any] = {
        "deepseek_model": (profile.get("model") or "").strip()
        or settings.deepseek_model,
        "mention_base_url": (profile.get("base_url") or "").strip() or None,
        "deepseek_api_format": DeepSeekApiFormat(
            profile.get("api_format") or settings.deepseek_api_format.value
        ),
    }
    active = model_config
    if active is USE_ACTIVE_MODEL_CONFIG:
        active = (
            await store.active_model_config(scope)
            if store is not None and scope in {"web", "forum"}
            else None
        )
    if active is not None:
        overrides["deepseek_model"] = active["model"] or overrides["deepseek_model"]
        overrides["mention_base_url"] = (
            active["base_url"] or overrides["mention_base_url"]
        )
        if active.get("api_format"):
            overrides["deepseek_api_format"] = DeepSeekApiFormat(active["api_format"])
    official_key, _ = await official_deepseek_credential(settings, scope, vault)
    overrides["deepseek_search_api_key"] = official_key
    base_url = overrides["mention_base_url"]
    secret_name = (
        model_config_secret_name(active["id"])
        if active is not None
        else profile_chat_secret_name(scope, base_url)
    )
    chat_key = (await vault.get(secret_name) or "").strip() if vault else ""
    overrides["deepseek_api_key"] = chat_key or (
        official_key if is_official_deepseek_endpoint(base_url) else None
    )
    return replace(settings, **overrides)


class MentionProviderFactory:
    _providers = {"deepseek": MentionDeepSeekModel}

    @classmethod
    def create(
        cls,
        forum_model,
        persona: str,
        settings: ProviderSettings,
        *,
        prompt_scope: PromptScope = PromptScope.FORUM,
        enabled_tools: set[str] | None = None,
        disabled_mcp_tools: set[str] | None = None,
        deepseek_web_tools: bool | None = None,
        enabled_web_tools: set[str] | None = None,
        state_store=None,
        system_prompt_override: str | None = None,
        prompt_profile: dict | None = None,
    ):
        from shuiyuan_auto_reply.infrastructure.prompts.profiles import render_profile

        if prompt_profile is not None:
            system_prompt_override = render_profile(prompt_profile, prompt_scope.value)
            if deepseek_web_tools is None and "deepseek_web_tools" in prompt_profile:
                deepseek_web_tools = prompt_profile.get("deepseek_web_tools")
            if enabled_web_tools is None and "enabled_web_tools" in prompt_profile:
                enabled_web_tools = set(prompt_profile.get("enabled_web_tools") or ())
        if not settings.deepseek_api_key and not is_official_deepseek_endpoint(
            settings.mention_base_url
        ):
            raise MissingCustomChatKey("请为自定义聊天端点配置专用 API Key")
        settings.validate_forum()
        model = cls._providers[settings.mention_provider](
            forum_model,
            username=persona,
            provider_settings=settings,
            prompt_scope=prompt_scope,
            enabled_tools=enabled_tools,
            disabled_mcp_tools=disabled_mcp_tools,
            deepseek_web_tools=deepseek_web_tools,
            enabled_web_tools=enabled_web_tools,
            state_store=state_store,
            system_prompt_override=system_prompt_override,
        )
        from langchain_core.prompts import (
            ChatPromptTemplate,
            MessagesPlaceholder,
            SystemMessagePromptTemplate,
        )

        from shuiyuan_auto_reply.infrastructure.prompts.profiles import (
            fingerprint,
            profile_metadata,
        )

        if prompt_profile and prompt_profile.get("prompt_mode") == "managed":
            effective_prompt = render_profile(
                prompt_profile,
                prompt_scope.value,
                multimodal=bool(model._get_multimodal_prompt_rules()),
            )
            model.prompt = ChatPromptTemplate.from_messages(
                [
                    SystemMessagePromptTemplate.from_template(effective_prompt),
                    MessagesPlaceholder("chat_history"),
                    MessagesPlaceholder("messages"),
                ]
            )
        else:
            effective_prompt = model.prompt.messages[0].prompt.template
        model.runtime_profile_metadata = profile_metadata(
            prompt_profile or {"system_prompt": effective_prompt},
            prompt_scope.value,
        )
        model.runtime_profile_metadata["prompt_hash"] = fingerprint(effective_prompt)
        model.runtime_profile_metadata["profile_revision"] = (prompt_profile or {}).get(
            "profile_revision"
        )
        return model
