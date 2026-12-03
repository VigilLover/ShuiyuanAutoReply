"""DeepSeek chat client construction and message-shape helpers.

Everything here is LangGraph-agnostic: building the ``ChatOpenAI`` client for
either API format, and converting stored image blocks into the shape each
format expects.  See https://api-docs.deepseek.com for the contracts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Iterable
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from shuiyuan_auto_reply.bootstrap.settings import DeepSeekApiFormat, ProviderSettings

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-flash"
# Connection-level retries only; the agent loop owns time budgets and never
# wants a silent second attempt after a slow request.
DEEPSEEK_DEFAULT_MAX_RETRIES = 1
DEEPSEEK_SERVER_WEB_TOOL_TYPES = frozenset({"deepseek_web_search", "deepseek_read_url"})
DEEPSEEK_SERVER_WEB_TOOLS: tuple[dict[str, str], ...] = (
    {"type": "deepseek_web_search"},
    {"type": "deepseek_read_url"},
)


def is_official_deepseek_endpoint(base_url: str | None) -> bool:
    """Return True when the endpoint targets DeepSeek's official API."""
    raw = (base_url or "").strip()
    if not raw:
        return True
    try:
        parsed = urlparse(raw)
        return (
            parsed.scheme == "https"
            and parsed.hostname == "api.deepseek.com"
            and parsed.port in {None, 443}
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def supports_deepseek_web_tools(base_url: str | None, model_name: str | None) -> bool:
    """DeepSeek server-side web tools require official api.deepseek.com + flash."""
    if not is_official_deepseek_endpoint(base_url):
        return False
    normalized = (model_name or "").strip().lower()
    return normalized in {
        "deepseek-flash",
        "deepseek-v4-flash",
    } or normalized.startswith("deepseek-v4-flash-")


def _summarize_web_sources(sources: Any) -> list[dict[str, Any]]:
    if not isinstance(sources, list):
        return []
    summarized: list[dict[str, Any]] = []
    for item in sources[:10]:
        if not isinstance(item, dict):
            continue
        entry = {
            key: item[key]
            for key in ("title", "url", "site_name", "published_at", "image_url")
            if isinstance(item.get(key), str) and item[key]
        }
        snippet = item.get("snippet")
        if snippet:
            entry["snippet"] = str(snippet)[:200]
        if entry:
            summarized.append(entry)
    return summarized


def _summarize_server_web_call(raw: dict[str, Any]) -> dict[str, Any]:
    """Summarize one server-side web tool call without persisting opaque signatures."""
    kind = str(raw.get("kind") or "")
    tool_name = (
        "deepseek_read_url"
        if raw.get("type") == "deepseek_read_url" or kind in {"read_link", "read_url"}
        else "deepseek_web_search"
    )
    summary: dict[str, Any] = {
        "name": tool_name,
        "status": str(raw.get("status") or "unknown"),
    }
    if raw.get("id"):
        summary["id"] = str(raw["id"])
    if kind:
        summary["kind"] = kind
    action = raw.get("action")
    if isinstance(action, dict) and action:
        summary["action"] = {
            k: v
            for k, v in action.items()
            if k in {"type", "query", "queries", "url", "pattern"} and v
        }
    queries = raw.get("queries")
    if isinstance(queries, list) and queries:
        summary["queries"] = [str(q) for q in queries[:10] if q]
    page = raw.get("page")
    if isinstance(page, dict):
        page_summary = {
            k: page[k]
            for k in ("url", "title", "published_at")
            if isinstance(page.get(k), str) and page[k]
        }
        if page_summary:
            summary["page"] = page_summary
    if isinstance(raw.get("error"), dict) and raw["error"].get("code"):
        summary["error"] = {"code": str(raw["error"]["code"])[:100]}
    sources = _summarize_web_sources(
        action["sources"]
        if isinstance(action, dict) and "sources" in action
        else raw.get("sources")
    )
    if sources:
        summary["sources"] = sources
    return summary


def extract_server_web_tool_calls(message: AIMessage) -> list[dict[str, Any]]:
    """Extract sanitized DeepSeek server web-tool calls for execution trace events."""
    calls: list[dict[str, Any]] = []
    if isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, dict) and block.get("type") == "web_search_call":
                calls.append(_summarize_server_web_call(block))
    server_tool_calls = message.additional_kwargs.get("server_tool_calls")
    if isinstance(server_tool_calls, list):
        for step in server_tool_calls:
            if not isinstance(step, dict) or not isinstance(step.get("calls"), list):
                continue
            calls.extend(
                _summarize_server_web_call(call)
                for call in step["calls"]
                if isinstance(call, dict)
            )
    return calls


def extract_reasoning_text(message: AIMessage) -> str:
    """Read provider reasoning without changing the message used for replay."""
    reasoning = message.additional_kwargs.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    if not isinstance(message.content, list):
        return ""
    parts: list[str] = []
    for block in message.content:
        if not isinstance(block, dict) or block.get("type") != "reasoning":
            continue
        for key in ("content", "summary"):
            texts = [
                part["text"]
                for part in block.get(key, []) or []
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if any(text.strip() for text in texts):
                parts.extend(texts)
                break
    return "\n\n".join(parts)


def as_responses_image_block(block: dict[str, Any]) -> dict[str, Any]:
    """Convert a stored Chat/Vision image block to Responses ``input_image``."""
    block_type = block.get("type")
    if block_type == "input_image":
        return dict(block)
    if block_type == "file":
        return {"type": "input_image", "file_id": block["file_id"]}
    if block_type == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, dict):
            result = {"type": "input_image", "image_url": image_url.get("url", "")}
            if image_url.get("detail"):
                result["detail"] = image_url["detail"]
            return result
        return {"type": "input_image", "image_url": image_url}
    raise ValueError(f"Unsupported DeepSeek image block: {block_type!r}")


def _image_label(index: int, image: Any) -> str:
    label = image.description or image.source_url
    handle = getattr(image, "handle", "")
    if handle:
        label = f"{label}；回复中展示此图时原样写 {handle}，不要写图片链接"
    return f"【图片 {index}：{label}】"


def build_deepseek_content(text: str, images: Iterable[Any]) -> list[dict[str, Any]]:
    """Chat Completions content: labeled images followed by the text."""
    content: list[dict[str, Any]] = []
    for index, image in enumerate(images, 1):
        content.append({"type": "text", "text": _image_label(index, image)})
        content.append(image.content_block)
    if text:
        content.append({"type": "text", "text": text})
    return content


def build_deepseek_responses_content(
    text: str, images: Iterable[Any]
) -> list[dict[str, Any]]:
    """Responses API content: labeled ``input_image`` parts followed by the text."""
    content: list[dict[str, Any]] = []
    for index, image in enumerate(images, 1):
        content.append({"type": "input_text", "text": _image_label(index, image)})
        content.append(as_responses_image_block(image.content_block))
    if text:
        content.append({"type": "input_text", "text": text})
    return content


def tool_output_blocks(content: Any) -> list[dict[str, Any]]:
    """Keep tool text while restricting output to Responses-compatible blocks."""
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                blocks.append({"type": "input_text", "text": item})
            elif isinstance(item, dict) and item.get("type") in {"text", "input_text"}:
                blocks.append({"type": "input_text", "text": str(item.get("text", ""))})
            elif isinstance(item, dict) and item.get("type") == "input_image":
                blocks.append(dict(item))
            else:
                blocks.append({"type": "input_text", "text": str(item)})
        return blocks
    return [{"type": "input_text", "text": str(content)}]


class DeepSeekChatOpenAI(ChatOpenAI):
    """ChatOpenAI variant that preserves DeepSeek thinking and web-tool metadata.

    * Passes through DeepSeek server-side web tools (``deepseek_web_search``,
      ``deepseek_read_url``) alongside function tools for both API formats.
    * In Chat Completions thinking mode, DeepSeek requires assistant
      ``reasoning_content`` and ``server_tool_calls`` to be sent back on later
      requests. LangChain's generic adapter drops those extension fields, so keep
      them in ``additional_kwargs`` and re-inject them into the payload.
    """

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict | str | bool | None = None,
        strict: bool | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> Runnable:
        server_tools: list[dict[str, Any]] = []
        client_tools: list[Any] = []
        for tool in tools:
            if (
                isinstance(tool, dict)
                and tool.get("type") in DEEPSEEK_SERVER_WEB_TOOL_TYPES
            ):
                server_tools.append(tool)
            else:
                client_tools.append(tool)

        if not server_tools:
            return super().bind_tools(
                client_tools,
                tool_choice=tool_choice,
                strict=strict,
                parallel_tool_calls=parallel_tool_calls,
                response_format=response_format,
                **kwargs,
            )

        for tool in client_tools:
            if isinstance(tool, dict) and tool.get("type") == "web_search":
                raise ValueError(
                    "deepseek_web_search cannot be mixed with legacy web_search"
                )
        if (
            isinstance(tool_choice, str)
            and tool_choice in DEEPSEEK_SERVER_WEB_TOOL_TYPES
        ):
            raise ValueError(
                f"tool_choice cannot target server web tool {tool_choice!r}"
            )
        if isinstance(tool_choice, dict):
            chosen_name = tool_choice.get("name") or (
                (tool_choice.get("function") or {}).get("name")
                if isinstance(tool_choice.get("function"), dict)
                else None
            )
            if (
                tool_choice.get("type") in DEEPSEEK_SERVER_WEB_TOOL_TYPES
                or chosen_name in DEEPSEEK_SERVER_WEB_TOOL_TYPES
            ):
                raise ValueError("tool_choice cannot target DeepSeek server web tools")

        bound = super().bind_tools(
            client_tools,
            tool_choice=tool_choice,
            strict=strict,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
            **kwargs,
        )
        formatted_server_tools = [
            (
                {"type": tool["type"]}
                if self.use_responses_api
                else {
                    "type": tool["type"],
                    "name": tool.get("name") or tool["type"],
                }
            )
            for tool in server_tools
        ]
        bound_kwargs = dict(bound.kwargs)
        bound_kwargs["tools"] = (
            list(bound_kwargs.get("tools") or []) + formatted_server_tools
        )
        return self.bind(**bound_kwargs)

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if self._use_responses_api({**self._default_params, **kwargs}):
            return payload

        if "max_completion_tokens" in payload:
            payload["max_tokens"] = payload.pop("max_completion_tokens")

        payload_messages = payload.get("messages", [])
        for source_message, payload_message in zip(
            messages, payload_messages, strict=False
        ):
            if isinstance(source_message, HumanMessage) and isinstance(
                source_message.content, list
            ):
                # DeepSeek's Vision endpoint accepts provider-specific ``file``
                # blocks that generic OpenAI adapters may otherwise normalize away.
                payload_message["content"] = source_message.content
            if not isinstance(source_message, AIMessage):
                continue
            for field_name in ("reasoning_content", "server_tool_calls"):
                value = source_message.additional_kwargs.get(field_name)
                if value and field_name not in payload_message:
                    payload_message[field_name] = value

        return payload

    def _create_chat_result(
        self,
        response: Any,
        generation_info: dict | None = None,
    ) -> ChatResult:
        response_dict = (
            response if isinstance(response, dict) else response.model_dump()
        )
        choices = response_dict.get("choices") or []
        chat_extras = [
            {
                key: (choice.get("message") or {}).get(key)
                for key in ("reasoning_content", "server_tool_calls", "annotations")
                if (choice.get("message") or {}).get(key)
            }
            for choice in choices
        ]

        result = super()._create_chat_result(response, generation_info)
        for generation, extras in zip(result.generations, chat_extras, strict=False):
            for key, value in extras.items():
                generation.message.additional_kwargs[key] = value
        return result


def build_chat_model(
    api_key: str,
    model_name: str,
    settings: ProviderSettings | None = None,
    *,
    effort: str | None = None,
) -> DeepSeekChatOpenAI:
    """Build the DeepSeek client for the configured API format.

    ``effort`` overrides the investigation effort from settings so the caller
    can hold one client per phase (tool planning vs. final answer).
    """
    current = settings or ProviderSettings()
    current.validate_deepseek_options()
    thinking = current.deepseek_thinking
    reasoning_effort = effort or current.deepseek_reasoning_effort
    max_tokens = current.deepseek_max_tokens

    common_kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "base_url": (current.mention_base_url or "").strip().rstrip("/")
        or DEEPSEEK_BASE_URL,
        "max_retries": DEEPSEEK_DEFAULT_MAX_RETRIES,
        "timeout": float(current.deepseek_request_timeout),
    }
    if DeepSeekApiFormat(current.deepseek_api_format) is DeepSeekApiFormat.RESPONSES:
        kwargs = {
            **common_kwargs,
            "use_responses_api": True,
            # Keep provider reasoning fields intact for inspection and replay.
            "output_version": "responses/v1",
            "reasoning": {
                "effort": reasoning_effort if thinking == "enabled" else "none"
            },
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return DeepSeekChatOpenAI(**kwargs)

    kwargs = {
        **common_kwargs,
        "extra_body": {"thinking": {"type": thinking}},
    }
    if thinking == "enabled":
        kwargs["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    return DeepSeekChatOpenAI(**kwargs)
