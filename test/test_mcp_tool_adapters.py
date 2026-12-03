import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from shuiyuan_auto_reply.application.tool_results import TurnResults, current_turn
from shuiyuan_auto_reply.features.mention.mention_chat_model import MentionChatModel
from shuiyuan_auto_reply.features.mention.tools_runtime import mcp_text_content
from shuiyuan_auto_reply.infrastructure.tools.deepseek_search import DeepSeekSearchError


def _model(search_client=None):
    model = MentionChatModel.__new__(MentionChatModel)
    model.provider_settings = SimpleNamespace(
        deepseek_search_api_key="sk-search",
        deepseek_api_key="sk-search",
        mention_base_url=None,
    )
    if search_client is not None:
        model._deepseek_search_client = search_client
    return model


def test_mcp_text_content_unwraps_langchain_blocks():
    assert (
        mcp_text_content(
            [
                {"type": "text", "text": "first", "id": "lc_1"},
                SimpleNamespace(type="text", text="second"),
            ]
        )
        == "first\nsecond"
    )


def test_consolidate_mcp_tools_ignores_legacy_web_and_keeps_chuangka():
    legacy_tools = [
        SimpleNamespace(name="web_search"),
        SimpleNamespace(name="image_search"),
        SimpleNamespace(name="fetch_webpage_content"),
        SimpleNamespace(name="get_system_time"),
        SimpleNamespace(name="get_chuangka_menu", ainvoke=AsyncMock()),
    ]
    consolidated = _model()._consolidate_mcp_tools(legacy_tools)
    assert [tool.name for tool in consolidated] == ["get_chuangka_menu"]


def test_builtin_web_search_formats_deepseek_results():
    client = SimpleNamespace(
        search=AsyncMock(
            return_value={
                "results": [
                    {
                        "title": "Example",
                        "url": "https://example.com/article",
                        "snippet": "short",
                        "summary": "Detailed model summary",
                        "site_name": "Example Site",
                        "date": "2026-10-17T00:00:00Z",
                    }
                ]
            }
        )
    )
    tools = {t.name: t for t in _model(client)._load_web_tools()}

    result = asyncio.run(
        tools["web_search"].coroutine(
            query="example", count=5, ori_question="what is example"
        )
    )

    assert result == {
        "status": "ok",
        "items": [
            {
                "ref": "https://example.com/article",
                "url": "https://example.com/article",
                "title": "Example",
                "text": "Detailed model summary",
                "site_name": "Example Site",
                "published_at": "2026-10-17T00:00:00Z",
            }
        ],
    }
    client.search.assert_awaited_once_with(
        query="example",
        count=5,
        ori_question="what is example",
        need_content=False,
    )


def test_builtin_web_search_surfaces_api_error_envelope():
    client = SimpleNamespace(
        search=AsyncMock(
            side_effect=DeepSeekSearchError(
                "rate limit", code="http_429", status_code=429, retryable=True
            )
        )
    )
    tools = {t.name: t for t in _model(client)._load_web_tools()}

    result = asyncio.run(tools["web_search"].coroutine(query="example"))
    assert result["status"] == "error"
    assert result["code"] == "http_429"
    assert result["retryable"] is True


def test_web_fetch_direct_image_is_loaded_only_when_requested():
    client = SimpleNamespace(fetch=AsyncMock())
    tools = {t.name: t for t in _model(client)._load_web_tools()}

    content, artifact = asyncio.run(
        tools["web_fetch"].coroutine(url="https://example.com/a.png")
    )
    assert json.loads(content)["items"][0]["media"][0]["loaded"] is False
    assert artifact is None
    client.fetch.assert_not_awaited()

    content, artifact = asyncio.run(
        tools["web_fetch"].coroutine(url="https://example.com/a.png", images="auto")
    )
    assert json.loads(content)["items"][0]["media"][0]["loaded"] is False
    assert artifact.image_urls == ["https://example.com/a.png"]
    client.fetch.assert_not_awaited()


def test_web_fetch_caches_page_for_cursor_pagination_without_double_fetch():
    client = SimpleNamespace(
        fetch=AsyncMock(
            return_value={
                "url": "https://example.com/long",
                "title": "长文章",
                "content": "A" * 10 + "B" * 5,
            }
        )
    )
    tools = {t.name: t for t in _model(client)._load_web_tools()}
    token = current_turn.set(TurnResults())
    try:
        first_raw, _ = asyncio.run(
            tools["web_fetch"].coroutine(url="https://example.com/long", max_length=10)
        )
        first = json.loads(first_raw)
        assert first["items"][0] == {
            "ref": "https://example.com/long",
            "url": "https://example.com/long",
            "title": "长文章",
            "content": "A" * 10,
            "page_start": 0,
        }
        cursor = first["next_cursor"]

        second_raw, _ = asyncio.run(
            tools["web_fetch"].coroutine(
                url="https://example.com/long", cursor=cursor, max_length=10
            )
        )
        second = json.loads(second_raw)
        assert second["items"][0]["content"] == "B" * 5
        assert second["items"][0]["page_start"] == 10
        assert "next_cursor" not in second
        client.fetch.assert_awaited_once_with("https://example.com/long")
    finally:
        current_turn.reset(token)


def test_web_fetch_rejects_conflicting_cursor_url():
    client = SimpleNamespace(
        fetch=AsyncMock(
            return_value={
                "url": "https://example.com/one",
                "title": "",
                "content": "0123456789",
            }
        )
    )
    tools = {t.name: t for t in _model(client)._load_web_tools()}
    token = current_turn.set(TurnResults())
    try:
        first_raw, _ = asyncio.run(
            tools["web_fetch"].coroutine(url="https://example.com/one", max_length=5)
        )
        cursor = json.loads(first_raw)["next_cursor"]

        conflict_raw, _ = asyncio.run(
            tools["web_fetch"].coroutine(url="https://example.com/two", cursor=cursor)
        )
        assert json.loads(conflict_raw)["code"] == "invalid_arguments"
    finally:
        current_turn.reset(token)


def test_web_fetch_refuses_forum_urls_with_a_hint():
    client = SimpleNamespace(fetch=AsyncMock())
    tools = {t.name: t for t in _model(client)._load_web_tools()}

    content, artifact = asyncio.run(
        tools["web_fetch"].coroutine(
            url="https://shuiyuan.sjtu.edu.cn.:443/secure-uploads/original/4X/a/b.jpeg"
        )
    )

    payload = json.loads(content)
    assert payload["status"] == "error"
    assert payload["code"] == "use_forum_tools"
    assert "forum_read" in payload["hint"]
    assert artifact is None
    client.fetch.assert_not_awaited()


def test_web_fetch_pages_are_distinct_full_evidence_for_finalizer():
    turn = TurnResults()
    first = {
        "status": "ok",
        "items": [
            {
                "ref": "https://example.com/long",
                "url": "https://example.com/long",
                "content": "first verified page",
                "page_start": 0,
            }
        ],
    }
    second = {
        "status": "ok",
        "items": [
            {
                "ref": "https://example.com/long",
                "url": "https://example.com/long",
                "content": "second verified page",
                "page_start": 6000,
            }
        ],
    }

    assert len(turn.observe(json.dumps(first), tool="web_fetch")) == 1
    assert len(turn.observe(json.dumps(second), tool="web_fetch")) == 1
    assert all(item["kind"] == "full" for item in turn.evidence.values())
    final = turn.final_evidence_text(6000)
    assert "first verified page" in final
    assert "second verified page" in final


def test_web_fetch_changed_content_at_same_offset_is_new_evidence():
    turn = TurnResults()

    def page(content):
        return {
            "status": "ok",
            "items": [
                {
                    "ref": "https://example.com/live",
                    "url": "https://example.com/live",
                    "content": content,
                    "page_start": 0,
                }
            ],
        }

    assert len(turn.observe(json.dumps(page("old content")), tool="web_fetch")) == 1
    assert len(turn.observe(json.dumps(page("new content")), tool="web_fetch")) == 1
    assert len(turn.observe(json.dumps(page("new content")), tool="web_fetch")) == 0


def test_chuangka_menu_decodes_envelope_and_uses_exact_cursor():
    source = "https://m.yk.fkw.com/api/product/list?aid=32677668&page=1"
    first = {
        "status": "ok",
        "fetched_at": "2026-09-16T12:00:00+08:00",
        "location": "zhutu",
        "category": "ice_cream",
        "query": None,
        "total_products": 188,
        "total_by_location": {"zhutu": 188},
        "matched_count": 9,
        "content": "# 创咖当前冰淇淋菜单\n- 香草圣代｜¥2.50",
        "start_index": 0,
        "truncated": True,
        "next_start_index": 24,
        "source_urls": [source],
        "failed_locations": [],
        "warnings": [],
    }
    second = {
        **first,
        "content": "- 香草吐冰｜¥3.50",
        "start_index": 24,
        "truncated": False,
        "next_start_index": None,
    }
    upstream = SimpleNamespace(
        name="get_chuangka_menu",
        ainvoke=AsyncMock(
            side_effect=[
                [{"type": "text", "text": json.dumps(first, ensure_ascii=False)}],
                [{"type": "text", "text": json.dumps(second, ensure_ascii=False)}],
            ]
        ),
    )
    tool = next(
        item
        for item in _model()._consolidate_mcp_tools([upstream])
        if item.name == "get_chuangka_menu"
    )
    token = current_turn.set(TurnResults())
    try:
        result = asyncio.run(tool.coroutine(location="zhutu", category="ice_cream"))
        assert result["items"][0] == {
            "ref": source,
            "url": source,
            "content": first["content"],
            "page_start": 0,
            "source_urls": [source],
        }
        cursor = result["next_cursor"]

        continued = asyncio.run(tool.coroutine(cursor=cursor, max_length=12000))

        assert continued["items"][0]["page_start"] == 24
        continued_args = upstream.ainvoke.call_args_list[-1].args[0]
        assert continued_args == {
            "location": "zhutu",
            "category": "ice_cream",
            "query": None,
            "max_length": 12000,
            "start_index": 24,
        }
    finally:
        current_turn.reset(token)


def test_chuangka_menu_is_full_final_evidence():
    turn = TurnResults()
    payload = {
        "status": "ok",
        "items": [
            {
                "ref": "https://m.yk.fkw.com/api/product/list?aid=32677668",
                "url": "https://m.yk.fkw.com/api/product/list?aid=32677668",
                "content": "- 香草圣代｜¥2.50",
                "page_start": 0,
            }
        ],
    }

    added = turn.observe(json.dumps(payload), tool="get_chuangka_menu")

    assert len(added) == 1
    evidence = turn.evidence[next(iter(added))]
    assert evidence["kind"] == "full"
    assert "香草圣代" in turn.final_evidence_text(1000)


def test_deepseek_search_client_http_transport_and_errors():
    import httpx
    import pytest

    from shuiyuan_auto_reply.infrastructure.tools.deepseek_search import (
        DeepSeekSearchClient,
    )

    seen_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        if request.url.path == "/v1/tools/search":
            q = seen_requests[-1]["body"]["query"]
            if q == "unauthorized":
                return httpx.Response(
                    401, json={"error": {"message": "bad key", "code": "invalid_key"}}
                )
            if q == "ratelimit":
                return httpx.Response(
                    429, json={"error": {"message": "too fast", "code": "rate_limit"}}
                )
            if q == "empty":
                return httpx.Response(200, json={"results": []})
            if q == "malformed":
                return httpx.Response(200, json={"results": {}})
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Result 1",
                            "url": "https://example.com/1",
                            "summary": "Summary 1",
                        }
                    ]
                },
            )
        if request.url.path == "/v1/tools/fetch":
            if seen_requests[-1]["body"]["url"].endswith("/empty"):
                return httpx.Response(200, json={"title": "Empty", "content": "  "})
            return httpx.Response(
                200,
                json={"title": "Fetched Title", "content": "# Hello\n\nBody"},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = DeepSeekSearchClient(api_key="sk-test", transport=transport)

    search_res = asyncio.run(
        client.search(
            "deepseek api",
            count=5,
            ori_question="what is deepseek",
            need_content=True,
        )
    )
    assert search_res["results"][0]["title"] == "Result 1"
    assert seen_requests[0]["url"] == "https://api.deepseek.com/v1/tools/search"
    assert seen_requests[0]["auth"] == "Bearer sk-test"
    assert seen_requests[0]["body"] == {
        "query": "deepseek api",
        "count": 5,
        "need_content": True,
        "ori_question": "what is deepseek",
    }

    fetch_res = asyncio.run(client.fetch("https://example.com/1"))
    assert fetch_res == {
        "url": "https://example.com/1",
        "title": "Fetched Title",
        "content": "# Hello\n\nBody",
    }

    with pytest.raises(DeepSeekSearchError) as exc_401:
        asyncio.run(client.search("unauthorized"))
    assert exc_401.value.status_code == 401
    assert exc_401.value.retryable is False

    with pytest.raises(DeepSeekSearchError) as exc_429:
        asyncio.run(client.search("ratelimit"))
    assert exc_429.value.status_code == 429
    assert exc_429.value.retryable is True

    assert asyncio.run(client.search("empty")) == {"results": []}
    with pytest.raises(DeepSeekSearchError) as exc_malformed:
        asyncio.run(client.search("malformed"))
    assert exc_malformed.value.code == "invalid_response"
    with pytest.raises(DeepSeekSearchError) as exc_empty:
        asyncio.run(client.fetch("https://example.com/empty"))
    assert exc_empty.value.code == "no_content"

    with pytest.raises(ValueError):
        asyncio.run(client.fetch("ftp://example.com/file"))
