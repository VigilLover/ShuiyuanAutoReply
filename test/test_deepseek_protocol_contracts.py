import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai.types.responses import Response

from shuiyuan_auto_reply.bootstrap.settings import (
    DeepSeekApiFormat,
    ProviderSettings,
)
from shuiyuan_auto_reply.domain import VisualMediaArtifact
from shuiyuan_auto_reply.features.mention.deepseek_vision import DeepSeekVisionInput
from shuiyuan_auto_reply.features.mention.mention_deepseek_model import (
    DEEPSEEK_DEFAULT_MODEL,
    DeepSeekChatOpenAI,
    MentionDeepSeekModel,
    _mk_deepseek_llm,
    build_deepseek_responses_content,
)
from shuiyuan_auto_reply.infrastructure.llm.deepseek import (
    DEEPSEEK_SERVER_WEB_TOOLS,
    extract_reasoning_text,
    extract_server_web_tool_calls,
    supports_deepseek_web_tools,
)


def _settings(
    api_format: DeepSeekApiFormat,
    *,
    thinking: str = "enabled",
    effort: str = "max",
    max_tokens: str | None = "2048",
) -> ProviderSettings:
    return ProviderSettings(
        deepseek_api_key="test-key",
        deepseek_api_format=api_format,
        deepseek_thinking=thinking,
        deepseek_reasoning_effort=effort,
        _deepseek_max_tokens=max_tokens,
    )


def _image(block: dict, source_url: str = "https://cdn.example/image.png"):
    artifact = VisualMediaArtifact(
        artifact_id="artifact-1",
        mime_type="image/png",
        local_path="/tmp/artifact-1.png",
        byte_count=10,
        source_kind="web_search",
        source_url=source_url,
    )
    return DeepSeekVisionInput(
        source_url=source_url,
        source_kind="web_search",
        content_block=block,
        artifact=artifact,
        description="测试图片",
    )


class DeepSeekRequestContractTests(unittest.TestCase):
    def test_reasoning_extraction_keeps_response_blocks_and_replay_unchanged(self):
        reasoning = {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": " first\nline "}],
            "summary": [{"type": "summary_text", "text": "duplicate summary"}],
        }
        message = AIMessage(
            content=[
                reasoning,
                {"type": "text", "text": "public answer"},
                {"type": "reasoning", "summary": [{"text": "second"}]},
                {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
            ]
        )
        before = message.model_dump()
        self.assertEqual(extract_reasoning_text(message), " first\nline \n\nsecond")
        self.assertEqual(message.model_dump(), before)
        message.content[0]["content"].append({"type": "reasoning_text", "text": "\n "})
        self.assertEqual(
            extract_reasoning_text(message), " first\nline \n\n\n \n\nsecond"
        )
        message.additional_kwargs["reasoning_content"] = " chat reasoning\n "
        self.assertEqual(extract_reasoning_text(message), " chat reasoning\n ")
        for empty in (
            AIMessage(content="answer"),
            AIMessage(content="", additional_kwargs={"reasoning_content": " \n"}),
        ):
            self.assertEqual(extract_reasoning_text(empty), "")

    def test_chat_response_reasoning_is_preserved_separately_from_public_text(self):
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.CHAT_COMPLETIONS),
        )
        result = (
            model._create_chat_result(
                {
                    "id": "fixture",
                    "model": DEEPSEEK_DEFAULT_MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "public answer",
                                "reasoning_content": "private reasoning",
                            },
                        }
                    ],
                }
            )
            .generations[0]
            .message
        )
        self.assertEqual(result.content, "public answer")
        self.assertEqual(extract_reasoning_text(result), "private reasoning")

    def test_chat_completions_payload_contract_is_preserved(self):
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.CHAT_COMPLETIONS),
        )
        content = [
            {"type": "text", "text": "看图"},
            {"type": "file", "file_id": "file_123"},
            {"type": "image_url", "image_url": {"url": "https://example/a.png"}},
        ]
        messages = [
            HumanMessage(content=content),
            AIMessage(
                content="",
                additional_kwargs={"reasoning_content": "provider reasoning"},
                tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "call_1"}],
            ),
        ]

        payload = model._get_request_payload(messages)

        self.assertIsInstance(model, DeepSeekChatOpenAI)
        self.assertEqual(payload["model"], DEEPSEEK_DEFAULT_MODEL)
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["messages"][0]["content"], content)
        self.assertEqual(
            payload["messages"][1]["reasoning_content"], "provider reasoning"
        )
        self.assertEqual(payload["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(payload["reasoning_effort"], "max")
        self.assertEqual(payload["max_tokens"], 2048)

    def test_responses_maps_reasoning_and_max_output_tokens(self):
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(
                DeepSeekApiFormat.RESPONSES,
                thinking="enabled",
                effort="high",
                max_tokens="4096",
            ),
        )

        payload = model._get_request_payload([HumanMessage(content="hello")])

        self.assertIsInstance(model, DeepSeekChatOpenAI)
        self.assertTrue(model.use_responses_api)
        self.assertEqual(payload["reasoning"], {"effort": "high"})
        self.assertEqual(payload["max_output_tokens"], 4096)
        self.assertIn("input", payload)
        self.assertNotIn("messages", payload)
        self.assertNotIn("previous_response_id", payload)
        self.assertNotIn("conversation", payload)
        self.assertNotIn("store", payload)

    def test_disabled_thinking_maps_to_none(self):
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(
                DeepSeekApiFormat.RESPONSES,
                thinking="disabled",
                max_tokens=None,
            ),
        )

        payload = model._get_request_payload([HumanMessage(content="hello")])

        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertNotIn("max_output_tokens", payload)

    def test_responses_supports_url_data_url_and_file_id_images(self):
        images = [
            _image(
                {
                    "type": "image_url",
                    "image_url": {"url": "https://cdn.example/url.png"},
                },
                "https://cdn.example/url.png",
            ),
            _image(
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
                "data:image/png;base64,AAAA",
            ),
            _image(
                {"type": "file", "file_id": "file_vision_1"},
                "artifact://file-vision-1",
            ),
        ]
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.RESPONSES),
        )

        content = build_deepseek_responses_content("描述图片", images)
        payload = model._get_request_payload([HumanMessage(content=content)])
        input_images = [
            block
            for block in payload["input"][0]["content"]
            if block["type"] == "input_image"
        ]

        self.assertEqual(
            input_images,
            [
                {"type": "input_image", "image_url": "https://cdn.example/url.png"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_image", "file_id": "file_vision_1"},
            ],
        )

    def test_reasoning_and_function_output_are_replayed_with_call_id(self):
        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.RESPONSES),
        )
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
        messages = [
            HumanMessage(content="call a tool"),
            AIMessage(
                content=[reasoning],
                tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
            ),
            ToolMessage(
                content=[
                    {"type": "input_text", "text": "tool text"},
                    {"type": "input_image", "file_id": "file_tool_1"},
                ],
                tool_call_id="call_1",
                name="lookup",
            ),
        ]

        payload = model._get_request_payload(messages)

        self.assertIn(reasoning, payload["input"])
        function_call = next(
            item for item in payload["input"] if item["type"] == "function_call"
        )
        function_output = next(
            item for item in payload["input"] if item["type"] == "function_call_output"
        )
        self.assertEqual(function_call["call_id"], "call_1")
        self.assertEqual(function_output["call_id"], "call_1")
        self.assertEqual(
            function_output["output"][-1],
            {"type": "input_image", "file_id": "file_tool_1"},
        )

    def test_final_text_excludes_reasoning_and_search_control_blocks(self):
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        raw = [
            {"type": "reasoning", "summary": [{"text": "hidden"}]},
            {"type": "web_search_call", "id": "ws_1", "status": "completed"},
            {"type": "output_text", "text": "公开回答"},
            {"type": "text", "text": "。"},
        ]

        self.assertEqual(model.parse_model_output(raw), "公开回答。")


class DeepSeekResponsesOutputContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_survives_client_conversion_and_replay(self):
        thought = "完整思考\n" * 1000
        parser = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        for field, part_type in (
            ("content", "reasoning_text"),
            ("summary", "summary_text"),
        ):
            with self.subTest(field=field):
                model = _mk_deepseek_llm(
                    "test-key",
                    DEEPSEEK_DEFAULT_MODEL,
                    _settings(DeepSeekApiFormat.RESPONSES),
                )
                reasoning = {
                    "type": "reasoning",
                    "id": "rs_fixture",
                    "summary": [],
                    field: [{"type": part_type, "text": thought}],
                }
                function_call = {
                    "type": "function_call",
                    "id": "fc_fixture",
                    "call_id": "call_fixture",
                    "name": "lookup",
                    "arguments": '{"q":"fixture"}',
                    "status": "completed",
                }
                response = Response.model_validate(
                    {
                        "id": "resp_fixture",
                        "object": "response",
                        "created_at": 0,
                        "error": None,
                        "incomplete_details": None,
                        "instructions": None,
                        "metadata": {},
                        "model": DEEPSEEK_DEFAULT_MODEL,
                        "output": [
                            reasoning,
                            function_call,
                            {
                                "type": "message",
                                "id": "msg_fixture",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "公开回答",
                                        "annotations": [],
                                    }
                                ],
                            },
                        ],
                        "parallel_tool_calls": True,
                        "temperature": 1,
                        "tool_choice": "auto",
                        "tools": [],
                        "top_p": 1,
                        "status": "completed",
                    }
                )
                raw = SimpleNamespace(parse=lambda: response)
                with patch.object(
                    model.root_async_client.responses.with_raw_response,
                    "create",
                    new=AsyncMock(return_value=raw),
                ):
                    message = await model.ainvoke([HumanMessage(content="问题")])

                before = message.model_dump()
                self.assertEqual(extract_reasoning_text(message), thought)
                self.assertEqual(message.model_dump(), before)
                self.assertEqual(
                    parser.parse_model_output(message.content),
                    "公开回答",
                )
                self.assertEqual(
                    message.tool_calls,
                    [
                        {
                            "type": "tool_call",
                            "id": "call_fixture",
                            "name": "lookup",
                            "args": {"q": "fixture"},
                        }
                    ],
                )
                payload = model._get_request_payload(
                    [
                        HumanMessage(content="问题"),
                        message,
                        ToolMessage(
                            content="查询结果",
                            tool_call_id="call_fixture",
                            name="lookup",
                        ),
                        HumanMessage(content="继续"),
                    ]
                )
                self.assertIn(reasoning, payload["input"])
                self.assertEqual(
                    [
                        item
                        for item in payload["input"]
                        if item["type"] == "function_call"
                    ],
                    [function_call],
                )
                self.assertEqual(
                    [
                        item
                        for item in payload["input"]
                        if item["type"] == "function_call_output"
                    ],
                    [
                        {
                            "type": "function_call_output",
                            "call_id": "call_fixture",
                            "output": "查询结果",
                        }
                    ],
                )


class DeepSeekToolImageContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_deepseek_binds_server_web_tools_and_suppresses_opt_in(self):
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.provider_settings = SimpleNamespace(
            mcp_server_url=None,
            mention_base_url=None,
            deepseek_api_key="sk-official",
            deepseek_search_api_key="sk-official",
        )
        model.enabled_tools = None
        model.disabled_mcp_tools = {
            "web_search",
            "image_search",
            "fetch_webpage_content",
        }
        model.uses_deepseek_web_tools = True
        model.enabled_web_tools = {"web_search", "web_fetch"}
        model.state_store = SimpleNamespace(replace_tool_catalog=AsyncMock())
        model.prompt_scope = SimpleNamespace(value="web")
        model._load_shuiyuan_tools = MagicMock(return_value=[])
        model.memory_model = SimpleNamespace(initialize=AsyncMock(), tools=[])
        model.llm = _mk_deepseek_llm(
            "sk-official",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.RESPONSES),
        )
        model._build_graph = MagicMock(return_value="graph")

        await model.initialize_agent()

        self.assertEqual([tool.name for tool in model.tools], ["load_web_image"])
        self.assertEqual(
            model.llm_with_tools.kwargs["tools"][1:],
            list(DEEPSEEK_SERVER_WEB_TOOLS),
        )
        self.assertEqual(
            model.llm_with_tools.kwargs["tools"][0]["function"]["name"],
            "load_web_image",
        )
        model.state_store.replace_tool_catalog.assert_awaited_once_with("web", [])

    async def test_custom_endpoint_never_binds_server_web_tools_and_supports_opt_in(
        self,
    ):
        self.assertTrue(supports_deepseek_web_tools(None, "deepseek-flash"))
        self.assertTrue(
            supports_deepseek_web_tools("https://api.deepseek.com", "deepseek-v4-flash")
        )
        self.assertFalse(
            supports_deepseek_web_tools("https://4router.example/v1", "deepseek-flash")
        )
        self.assertFalse(supports_deepseek_web_tools(None, "deepseek-v4-pro"))
        for url in (
            "http://api.deepseek.com",
            "https://api.deepseek.com:8443",
            "https://user@api.deepseek.com",
        ):
            self.assertFalse(supports_deepseek_web_tools(url, "deepseek-flash"))

        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.provider_settings = SimpleNamespace(
            mcp_server_url=None,
            mention_base_url="https://4router.example/v1",
            deepseek_api_key="sk-custom",
            deepseek_search_api_key="sk-official",
        )
        model.enabled_tools = None
        model.disabled_mcp_tools = set()
        model.uses_deepseek_web_tools = False
        model.enabled_web_tools = set()
        model.state_store = None
        model.prompt_scope = SimpleNamespace(value="web")
        model._load_shuiyuan_tools = MagicMock(return_value=[])
        model.memory_model = SimpleNamespace(initialize=AsyncMock(), tools=[])
        model.llm = SimpleNamespace(bind_tools=MagicMock(return_value="bound"))
        model._build_graph = MagicMock(return_value="graph")

        await model.initialize_agent()
        model.llm.bind_tools.assert_called_once_with([])

        model.enabled_web_tools = {"web_search", "web_fetch"}
        model.llm = SimpleNamespace(bind_tools=MagicMock(return_value="bound-opt-in"))
        await model.initialize_agent()
        self.assertEqual(
            [tool.name for tool in model.tools],
            ["web_search", "web_fetch"],
        )

    def test_chat_completions_binds_server_tools_and_replays_server_tool_calls(self):
        from langchain_core.tools import tool

        @tool
        def forum_search(query: str) -> str:
            """search"""
            return query

        model = _mk_deepseek_llm(
            "test-key",
            DEEPSEEK_DEFAULT_MODEL,
            _settings(DeepSeekApiFormat.CHAT_COMPLETIONS),
        )
        bound = model.bind_tools([forum_search, *DEEPSEEK_SERVER_WEB_TOOLS])
        self.assertEqual(
            [t["type"] for t in bound.kwargs["tools"]],
            ["function", "deepseek_web_search", "deepseek_read_url"],
        )
        self.assertEqual(bound.kwargs["tools"][1]["name"], "deepseek_web_search")

        server_calls = [
            {
                "index": 0,
                "reasoning_content": "step reasoning",
                "calls": [
                    {
                        "id": "call_ws_1",
                        "type": "deepseek_web_search",
                        "kind": "search",
                        "status": "completed",
                        "action": {"type": "search", "queries": ["DeepSeek API"]},
                        "sources": [
                            {"title": "Docs", "url": "https://api-docs.deepseek.com"}
                        ],
                    },
                    {
                        "id": "call_read_1",
                        "type": "deepseek_read_url",
                        "kind": "read_link",
                        "status": "failed",
                        "error": {"code": "unavailable"},
                        "signature": "opaque-secret-sig",
                    },
                ],
            }
        ]
        result = model._create_chat_result(
            {
                "id": "chat_1",
                "model": DEEPSEEK_DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "答案",
                            "reasoning_content": "思考过程",
                            "server_tool_calls": server_calls,
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://api-docs.deepseek.com",
                                }
                            ],
                        },
                    }
                ],
            }
        )
        ai_msg = result.generations[0].message
        self.assertEqual(ai_msg.additional_kwargs["server_tool_calls"], server_calls)
        self.assertEqual(len(ai_msg.additional_kwargs["annotations"]), 1)

        summaries = extract_server_web_tool_calls(ai_msg)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[0]["name"], "deepseek_web_search")
        self.assertEqual(summaries[0]["sources"][0]["title"], "Docs")
        self.assertEqual(summaries[1]["name"], "deepseek_read_url")
        self.assertEqual(summaries[1]["status"], "failed")
        self.assertEqual(summaries[1]["error"], {"code": "unavailable"})
        self.assertNotIn("step reasoning", str(summaries))
        self.assertNotIn("signature", str(summaries))

        payload = model._get_request_payload(
            [HumanMessage(content="hi"), ai_msg, HumanMessage(content="next")]
        )
        self.assertEqual(payload["messages"][1]["reasoning_content"], "思考过程")
        self.assertEqual(payload["messages"][1]["server_tool_calls"], server_calls)

    def test_extract_server_web_tool_calls_redacts_signature_in_responses(self):
        ai_msg = AIMessage(
            content=[
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed",
                    "kind": "read_link",
                    "page": {"url": "https://example.com", "title": "Example"},
                    "signature": "encrypted-page-body",
                },
                {
                    "type": "web_search_call",
                    "id": "ws_image",
                    "status": "completed",
                    "kind": "deep_image_search",
                    "action": {
                        "type": "search",
                        "sources": [
                            {
                                "url": "https://example.com/gallery",
                                "image_url": "https://cdn.example.com/image/42",
                            },
                            {"url": "https://example.com/other"},
                        ],
                    },
                },
                {"type": "output_text", "text": "done"},
            ]
        )
        summaries = extract_server_web_tool_calls(ai_msg)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[0]["name"], "deepseek_read_url")
        self.assertEqual(summaries[0]["page"]["url"], "https://example.com")
        self.assertNotIn("encrypted-page-body", str(summaries))
        self.assertEqual(
            summaries[1]["sources"],
            [
                {
                    "url": "https://example.com/gallery",
                    "image_url": "https://cdn.example.com/image/42",
                },
                {"url": "https://example.com/other"},
            ],
        )

    async def test_tool_image_replaces_matching_tool_message_not_user_message(self):
        image = _image({"type": "file", "file_id": "file_tool_1"})
        original = ToolMessage(
            content="tool text",
            tool_call_id="call_1",
            name="forum_read",
            artifact={"source": "fixture"},
            status="success",
        )
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.api_format = DeepSeekApiFormat.RESPONSES
        model.vision_media = SimpleNamespace(
            prepare_tool_output=AsyncMock(return_value=[image])
        )

        result = await model._collect_tool_output_images(
            {
                "image_inputs": [],
                "messages": [original],
                "conversation_id": "conversation-1",
            }
        )

        self.assertEqual(len(result["messages"]), 1)
        replacement = result["messages"][0]
        self.assertIsInstance(replacement, ToolMessage)
        self.assertEqual(replacement.id, original.id)
        self.assertEqual(replacement.tool_call_id, "call_1")
        self.assertEqual(replacement.name, "forum_read")
        self.assertEqual(replacement.status, "success")
        self.assertEqual(replacement.artifact, {"source": "fixture"})
        self.assertEqual(
            replacement.content[-1],
            {"type": "input_image", "file_id": "file_tool_1"},
        )
        self.assertFalse(
            any(isinstance(item, HumanMessage) for item in result["messages"])
        )
