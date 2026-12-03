import asyncio
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool

from shuiyuan_auto_reply.application import BotContext, BotService, HandlerRegistry
from shuiyuan_auto_reply.application.events import emit_event
from shuiyuan_auto_reply.bootstrap.container import (
    ApplicationContainer,
    _SwappableBotService,
)
from shuiyuan_auto_reply.bootstrap.settings import (
    AppSettings,
    DeepSeekApiFormat,
    ProviderSettings,
)
from shuiyuan_auto_reply.domain import (
    ActorRef,
    Channel,
    ConversationRef,
    DispatchMode,
    ReplyRequest,
    ReplyResult,
)
from shuiyuan_auto_reply.features.mention.image_generation import (
    ImageGenerationService,
)
from shuiyuan_auto_reply.features.mention.mention_chat_model import MentionChatModel
from shuiyuan_auto_reply.infrastructure.persistence import (
    LocalSecretVault,
    SQLiteExecutionObserver,
    SQLiteSessionRepository,
    SQLiteStateStore,
)
from shuiyuan_auto_reply.interfaces.api.app import create_app


class HistoryChat:
    name = "chat"
    priority = 40

    async def matches(self, _context: BotContext) -> bool:
        return True

    async def handle(self, context: BotContext) -> ReplyResult:
        return ReplyResult(f"history={len(context.history)}:{context.request.content}")


def web_request(external_id: str, content: str = "hello") -> ReplyRequest:
    return ReplyRequest(
        request_id=f"web:{external_id}:{content}",
        conversation=ConversationRef(
            Channel.WEB, external_id, "wolf_lumine", "wolf_lumine"
        ),
        actor=ActorRef(Channel.WEB, external_id, "web-user"),
        content=content,
        dispatch_mode=DispatchMode.AUTO,
    )


class SQLiteStageTwoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "state.sqlite3"
        self.store = SQLiteStateStore(self.path)
        await self.store.initialize()

    async def asyncTearDown(self):
        self.temp.cleanup()

    def service(self) -> BotService:
        return BotService(
            SQLiteSessionRepository(self.store),
            HandlerRegistry([HistoryChat()]),
            observer_factory=lambda: SQLiteExecutionObserver(self.store),
        )

    async def test_history_survives_store_recreation_and_epoch_clear(self):
        first = web_request("account-a", "one")
        await self.service().reply(first)

        reopened = SQLiteStateStore(self.path)
        await reopened.initialize()
        service = BotService(
            SQLiteSessionRepository(reopened), HandlerRegistry([HistoryChat()])
        )
        result = await service.reply(web_request("account-a", "two"))
        self.assertEqual(result.text, "history=2:two")

        await service.clear_conversation(first.conversation)
        self.assertEqual(
            await SQLiteSessionRepository(reopened).load(first.conversation), []
        )
        conversation = await reopened.ensure_conversation(first.conversation)
        records = await reopened.list_messages(conversation.id)
        self.assertEqual(records[-1].content, "上下文已清除")
        self.assertGreater(conversation.context_epoch + 1, 0)

    async def test_web_and_forum_namespaces_and_conversations_do_not_collide(self):
        web = web_request("42")
        forum_ref = ConversationRef(
            Channel.FORUM, "topic:42", "wolf_lumine", "wolf_lumine"
        )
        self.assertEqual(web.actor.memory_id, "web:42")
        self.assertNotEqual(web.conversation, forum_ref)
        web_record = await self.store.ensure_conversation(web.conversation)
        forum_record = await self.store.ensure_conversation(forum_ref)
        self.assertNotEqual(web_record.id, forum_record.id)

    async def test_execution_payloads_are_redacted(self):
        request = web_request("redaction")
        conversation = await self.store.ensure_conversation(request.conversation)
        run_id = await self.store.create_run(request.request_id, conversation.id)
        await self.store.append_event(
            run_id,
            "tool.started",
            {
                "api_key": "top-secret",
                "arguments": "data:image/png;base64,QUJDRA==",
                "authorization": "Bearer abc.def",
            },
        )
        event = (await self.store.list_events_for_request(request.request_id))[0]
        encoded = str(event.payload)
        self.assertNotIn("top-secret", encoded)
        self.assertNotIn("QUJDRA", encoded)
        self.assertNotIn("abc.def", encoded)

    async def test_tool_instruction_keeps_structured_arguments_for_trace_expansion(
        self,
    ):
        request = web_request("tool-inspection")
        conversation = await self.store.ensure_conversation(request.conversation)
        run_id = await self.store.create_run(request.request_id, conversation.id)
        command = "python -c " + "x" * 6000
        await self.store.append_event(
            run_id,
            "tool.started",
            {
                "name": "shell",
                "arguments": {
                    "command": command,
                    "api_key": "must-not-leak",
                },
            },
        )
        event = (await self.store.list_events_for_request(request.request_id))[0]
        self.assertEqual(event.payload["arguments"]["command"], command)
        self.assertEqual(event.payload["arguments"]["api_key"], "[REDACTED]")

    async def test_model_prompt_event_keeps_full_messages_and_redacts_embedded_data(
        self,
    ):
        request = web_request("prompt-inspection")
        conversation = await self.store.ensure_conversation(request.conversation)
        run_id = await self.store.create_run(request.request_id, conversation.id)
        long_prompt = "当前网页任务：" + "语料" * 3000
        await self.store.append_event(
            run_id,
            "model.prompt_prepared",
            {
                "scope": "web",
                "message_count": 2,
                "messages": [
                    {"role": "system", "content": long_prompt},
                    {
                        "role": "human",
                        "content": "data:image/png;base64,QUJDRA==",
                    },
                ],
            },
        )
        event = (await self.store.list_events_for_request(request.request_id))[0]
        self.assertEqual(event.payload["messages"][0]["content"], long_prompt)
        self.assertEqual(event.payload["messages"][1]["content"], "[DATA_URL_REDACTED]")

    async def test_reasoning_event_keeps_full_text_and_redacts_secrets(self):
        request = web_request("reasoning-inspection")
        conversation = await self.store.ensure_conversation(request.conversation)
        run_id = await self.store.create_run(request.request_id, conversation.id)
        text = "思考正文\n" * 60000
        await self.store.append_event(
            run_id,
            "model.reasoning",
            {
                "text": text + "Bearer private-token\ndata:image/png;base64,QUJDRA==",
                "api_key": "private-key",
            },
        )
        reopened = SQLiteStateStore(self.path)
        events = await reopened.list_events_for_conversation(conversation.id)
        self.assertEqual(
            events[0].payload["text"], text + "Bearer [REDACTED]\n[DATA_URL_REDACTED]"
        )
        self.assertEqual(events[0].payload["api_key"], "[REDACTED]")
        self.assertNotIn("truncated", events[0].payload)

    async def test_secret_vault_encrypts_values_and_only_exposes_metadata(self):
        vault = LocalSecretVault(self.store, Path(self.temp.name) / "master.key")
        await vault.set("web:deepseek", "sk-example-1234")
        self.assertEqual(await vault.get("web:deepseek"), "sk-example-1234")
        metadata = await vault.metadata("web:deepseek")
        self.assertEqual(metadata["last_four"], "1234")
        self.assertNotIn(b"sk-example-1234", self.path.read_bytes())
        self.assertEqual(
            (Path(self.temp.name) / "master.key").stat().st_mode & 0o777, 0o600
        )

    async def test_web_profile_defaults_to_fixed_deepseek_vision_model(self):
        settings = AppSettings(
            providers=ProviderSettings(
                deepseek_api_key="same-key",
                deepseek_model="deepseek-primary",
                deepseek_api_format=DeepSeekApiFormat.RESPONSES,
            )
        )
        defaults = ApplicationContainer._profile_defaults(settings)
        self.assertEqual(defaults["provider"], "deepseek")
        self.assertEqual(defaults["model"], "deepseek-flash")
        self.assertEqual(defaults["api_format"], "responses")
        self.assertIsNone(defaults["fallback_model"])
        container = ApplicationContainer(
            settings,
            SimpleNamespace(),
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            state_store=self.store,
            secret_vault=LocalSecretVault(
                self.store, Path(self.temp.name) / "profile-master.key"
            ),
        )
        effective = await container._settings_for_profile("web", defaults)
        self.assertEqual(effective.deepseek_api_key, "same-key")
        self.assertEqual(effective.deepseek_api_format, DeepSeekApiFormat.RESPONSES)
        response_effective = await container._settings_for_profile(
            "web", {**defaults, "api_format": "responses"}
        )
        self.assertEqual(
            response_effective.deepseek_api_format, DeepSeekApiFormat.RESPONSES
        )

    async def test_old_profiles_default_to_chat_and_scopes_switch_independently(self):
        old_defaults = {
            "provider": "deepseek",
            "model": "deepseek-flash",
            "system_prompt": "fixture",
        }
        await self.store.get_profile("web", old_defaults)
        await self.store.get_profile("forum", old_defaults)
        new_defaults = {
            **old_defaults,
            "api_format": DeepSeekApiFormat.CHAT_COMPLETIONS.value,
        }

        old_web = await self.store.get_profile("web", new_defaults)
        self.assertEqual(old_web["draft"]["api_format"], "chat_completions")
        self.assertEqual(old_web["active"]["api_format"], "chat_completions")

        web_draft = {**old_web["draft"], "api_format": "responses"}
        await self.store.save_profile_draft("web", web_draft)
        before_apply = await self.store.get_profile("web", new_defaults)
        forum = await self.store.get_profile("forum", new_defaults)
        self.assertEqual(before_apply["draft"]["api_format"], "responses")
        self.assertEqual(before_apply["active"]["api_format"], "chat_completions")
        self.assertEqual(forum["draft"]["api_format"], "chat_completions")

        await self.store.apply_profile("web")
        after_apply = await self.store.get_profile("web", new_defaults)
        self.assertEqual(after_apply["active"]["api_format"], "responses")

    async def test_web_handler_order_is_help_then_rua_then_chat(self):
        chat_model = SimpleNamespace(
            get_pumpkin_response=AsyncMock(return_value=("chat-body", ())),
            clear_session_history=lambda _key: None,
            aclose=AsyncMock(),
        )
        pet = SimpleNamespace(get_rua_response=AsyncMock(return_value="pet-body"))
        with patch(
            "shuiyuan_auto_reply.bootstrap.container.MentionPetModel",
            return_value=pet,
        ):
            handler, service = ApplicationContainer._build_web_service(
                chat_model, ProviderSettings(), self.store
            )
            help_result = await service.reply(
                web_request("handlers-help", "【帮助】【rua】")
            )
            self.assertIn("本地网页对话", help_result.text)
            pet.get_rua_response.assert_not_awaited()

            rua_result = await service.reply(web_request("handlers-rua", "【rua】轻轻"))
            self.assertEqual(rua_result.text, "pet-body")
            self.assertNotIn("data-signature", rua_result.text)

            chat_result = await service.reply(web_request("handlers-chat", "普通问题"))
            self.assertEqual(chat_result.text, "chat-body")
            call = chat_model.get_pumpkin_response.await_args
            self.assertIsNone(call.args[0])
            self.assertFalse(call.kwargs["load_forum_context"])
            await handler.aclose()


class ImageArtifactTests(unittest.IsolatedAsyncioTestCase):
    async def test_managed_generation_failure_obeys_content_and_artifact_contract(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {
                    "IMAGE_GEN_API_KEY": "",
                    "IMAGE_GEN_API_URL": "https://images.example/v1",
                },
                clear=False,
            ),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            await store.initialize()
            service = ImageGenerationService(SimpleNamespace(), store)
            tool = StructuredTool.from_function(
                coroutine=service.generate,
                name="generate_image",
                description="test managed image generation",
                response_format="content_and_artifact",
            )

            result = await tool.ainvoke({"prompt": "一幅足够详细的测试图片描述"})

            payload = json.loads(result)
            self.assertEqual(payload["status"], "error")
            self.assertEqual(payload["code"], "not_configured")
            self.assertIn("IMAGE_GEN_API_KEY", payload["message"])

    async def test_managed_generation_saves_artifact_without_forum_upload(self):
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {
                    "SHUIYUAN_STATE_DIR": temp,
                    "IMAGE_GEN_API_KEY": "test-key",
                    "IMAGE_GEN_API_URL": "https://images.example/v1",
                },
                clear=False,
            ),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            await store.initialize()
            forum = SimpleNamespace(upload_image=AsyncMock())
            service = ImageGenerationService(forum, store)
            with patch(
                "shuiyuan_auto_reply.features.mention.image_generation._request_image_bytes",
                new=AsyncMock(return_value=png),
            ):
                content, artifact = await service.generate("一幅足够详细的测试图片描述")
            self.assertEqual(json.loads(content)["image"], "[图1]")
            self.assertNotIn(artifact.uri, content)
            self.assertTrue(Path(artifact.local_path).is_file())
            forum.upload_image.assert_not_awaited()


class RuntimeSwitchTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_runtime_closes_only_after_its_inflight_request_finishes(self):
        started = asyncio.Event()
        release = asyncio.Event()

        class OldService:
            async def reply(self, _request):
                started.set()
                await release.wait()
                return ReplyResult("old")

            async def clear_conversation(self, _conversation):
                return None

        class NewService:
            async def reply(self, _request):
                return ReplyResult("new")

            async def clear_conversation(self, _conversation):
                return None

        old_handler = SimpleNamespace(aclose=AsyncMock())
        new_handler = SimpleNamespace(aclose=AsyncMock())
        proxy = _SwappableBotService(OldService(), old_handler)
        running = asyncio.create_task(proxy.reply(web_request("runtime")))
        await started.wait()
        await proxy.swap(NewService(), new_handler)
        old_handler.aclose.assert_not_awaited()
        self.assertEqual((await proxy.reply(web_request("runtime-new"))).text, "new")
        release.set()
        self.assertEqual((await running).text, "old")
        old_handler.aclose.assert_awaited_once()
        await proxy.aclose()
        new_handler.aclose.assert_awaited_once()


class McpConfigurationTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_tools_default_enabled_independently_of_builtin_allowlist(self):
        model = MentionChatModel.__new__(MentionChatModel)
        model.provider_settings = SimpleNamespace(mcp_server_url="http://mcp.test/sse")
        model.enabled_tools = {"builtin"}
        model.disabled_mcp_tools = set()
        model.state_store = None
        model.prompt_scope = SimpleNamespace(value="web")
        mcp_tool = SimpleNamespace(name="get_chuangka_menu")
        builtin_tool = SimpleNamespace(name="builtin")
        model._load_mcp_tools = AsyncMock(return_value=[mcp_tool])
        model._load_shuiyuan_tools = MagicMock(return_value=[builtin_tool])
        model.memory_model = SimpleNamespace(initialize=AsyncMock(), tools=[])
        model.llm = SimpleNamespace(bind_tools=MagicMock(return_value="bound"))
        model._build_graph = MagicMock(return_value="graph")

        await model.initialize_agent()

        bound_tools = model.llm.bind_tools.call_args.args[0]
        self.assertEqual(
            [tool.name for tool in bound_tools],
            ["get_chuangka_menu", "builtin"],
        )

    async def test_disabled_mcp_tool_is_not_bound(self):
        model = MentionChatModel.__new__(MentionChatModel)
        model.provider_settings = SimpleNamespace(mcp_server_url="http://mcp.test/sse")
        model.enabled_tools = None
        model.disabled_mcp_tools = {"get_chuangka_menu"}
        model.state_store = None
        model.prompt_scope = SimpleNamespace(value="web")
        mcp_tool = SimpleNamespace(name="get_chuangka_menu")
        model._load_mcp_tools = AsyncMock(return_value=[mcp_tool])
        model._load_shuiyuan_tools = MagicMock(return_value=[])
        model.memory_model = SimpleNamespace(initialize=AsyncMock(), tools=[])
        model.llm = SimpleNamespace(bind_tools=MagicMock(return_value="bound"))
        model._build_graph = MagicMock(return_value="graph")

        await model.initialize_agent()

        self.assertEqual(
            [tool.name for tool in model.llm.bind_tools.call_args.args[0]],
            [],
        )


class PromptInspectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_style_retrieval_failure_is_visible_and_degrades_to_empty_context(
        self,
    ):
        model = MentionChatModel.__new__(MentionChatModel)
        model.style_retriever = SimpleNamespace(
            search=AsyncMock(side_effect=ConnectionError("neo4j unavailable"))
        )
        with patch(
            "shuiyuan_auto_reply.features.mention.context.emit_event",
            new_callable=AsyncMock,
        ) as emit:
            result = await model._retrieve_style_context(
                {"persona": "wolf_lumine", "conversation": "当前网页任务"}
            )

        self.assertEqual(result, {"context": ""})
        emit.assert_awaited_once_with(
            "context.style_failed",
            {"error": "ConnectionError", "message": "neo4j unavailable"},
        )

    async def test_final_model_input_is_emitted_before_model_start(self):
        class FakeLLM:
            async def ainvoke(self, prompt):
                self.prompt = prompt
                return AIMessage(content="完成")

        model = MentionChatModel.__new__(MentionChatModel)
        model.llm_with_tools = FakeLLM()
        model.parse_model_output = lambda value: value
        model.prompt_scope = SimpleNamespace(value="web")
        model.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "历史发言片段：{context}"),
                MessagesPlaceholder("chat_history"),
                MessagesPlaceholder("messages"),
            ]
        )
        state = {
            "topic_id": None,
            "reply_to_post_number": None,
            "user": SimpleNamespace(id="web:1", username="web-user", name=None),
            "context": "可供模仿的历史发言",
            "long_term_memory": "无相关长期记忆",
            "chat_history": [],
            "recent_msgs": "无近期回帖记录",
            "messages": [HumanMessage(content="当前网页任务")],
        }

        with patch(
            "shuiyuan_auto_reply.features.mention.mention_chat_model.emit_event",
            new_callable=AsyncMock,
        ) as emit:
            await model._call_model(state)

        event_types = [call.args[0] for call in emit.await_args_list]
        self.assertEqual(
            event_types[:3],
            ["model.prompt_prepared", "model.started", "model.completed"],
        )
        payload = emit.await_args_list[0].args[1]
        self.assertIn("可供模仿的历史发言", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][-1]["content"], "当前网页任务")


class ManagedApiTests(unittest.TestCase):
    def test_failed_stream_drains_tail_events_and_history_keeps_reasoning(self):
        with tempfile.TemporaryDirectory() as temp:
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())
            text = "完整思考\n" * 20000

            class FailingChat(HistoryChat):
                async def handle(self, context):
                    await emit_event("model.prompt_prepared", {})
                    await emit_event("model.started", {})
                    await emit_event("model.reasoning", {"text": text})
                    await emit_event("model.failed", {"error": "empty final response"})
                    raise RuntimeError("模型未生成有效正文，重试后仍失败")

            service = BotService(
                SQLiteSessionRepository(store),
                HandlerRegistry([FailingChat()]),
                observer_factory=lambda: SQLiteExecutionObserver(store),
            )
            finished = asyncio.Event()

            async def reply(request):
                try:
                    return await service.reply(request)
                finally:
                    finished.set()

            container = SimpleNamespace(
                state_store=store,
                bot_service=SimpleNamespace(reply=reply),
                aclose=AsyncMock(),
            )

            async def factory():
                return container

            original_list = store.list_events_for_request
            polls = 0

            async def poll(request_id):
                nonlocal polls
                polls += 1
                if polls == 1:
                    await finished.wait()
                    return []
                return await original_list(request_id)

            with (
                TestClient(create_app(factory)) as client,
                patch.object(store, "list_events_for_request", side_effect=poll),
            ):
                conversation_id = client.post("/api/conversations", json={}).json()[
                    "id"
                ]
                response = client.post(
                    f"/api/conversations/{conversation_id}/messages/stream",
                    json={"message": "hello"},
                )
                events = []
                for block in response.text.strip().split("\n\n"):
                    kind, data = block.split("\n", 1)
                    events.append(
                        (
                            kind.removeprefix("event: "),
                            json.loads(data.removeprefix("data: ")),
                        )
                    )
                kinds = [kind for kind, _ in events]
                self.assertEqual(kinds[-1], "stream.error")
                self.assertLess(
                    kinds.index("model.reasoning"), kinds.index("run.failed")
                )
                self.assertNotIn("message.completed", kinds)
                self.assertEqual(
                    next(
                        data["text"]
                        for kind, data in events
                        if kind == "model.reasoning"
                    ),
                    text,
                )
                detail = client.get(f"/api/conversations/{conversation_id}").json()
                self.assertEqual(detail["messages"][-1]["status"], "failed")
                self.assertEqual(detail["messages"][-1]["role"], "system")
                self.assertFalse(
                    any(
                        message["role"] == "assistant" for message in detail["messages"]
                    )
                )
                self.assertEqual(
                    next(
                        event["payload"]["text"]
                        for event in detail["events"]
                        if event["type"] == "model.reasoning"
                    ),
                    text,
                )

    def test_open_web_chat_clear_and_forum_read_only(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {
                    "SHUIYUAN_STATE_DIR": temp,
                    "DEEPSEEK_MENTION_API_FORMAT": "chat_completions",
                },
                clear=False,
            ),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())

            app_settings = AppSettings(
                providers=ProviderSettings(mcp_server_url="http://localhost:58000/sse")
            )

            class Container:
                settings = app_settings
                chat_handler = SimpleNamespace(_backend=SimpleNamespace(model=None))
                state_store = store
                secret_vault = LocalSecretVault(store, Path(temp) / "master.key")
                bot_service = BotService(
                    SQLiteSessionRepository(store), HandlerRegistry([HistoryChat()])
                )

                async def aclose(self):
                    return None

            async def factory():
                return Container()

            app = create_app(factory)
            with TestClient(app) as client:
                bootstrap = client.get("/api/bootstrap")
                self.assertEqual(bootstrap.status_code, 200)
                self.assertTrue(bootstrap.json()["web_enabled"])
                self.assertNotIn("/api/admin/login", client.app.openapi()["paths"])
                profiles = client.get("/api/settings/profiles").json()
                web_profile = next(p for p in profiles if p["scope"] == "web")
                self.assertEqual(web_profile["active"]["provider"], "deepseek")
                self.assertEqual(
                    web_profile["active"]["api_format"], "chat_completions"
                )
                # Reply-irrelevant MCP utilities are removed from the catalog.
                self.assertEqual(
                    web_profile["active"]["disabled_mcp_tools"],
                    [],
                )
                response_draft = {
                    **web_profile["draft"],
                    "api_format": "responses",
                }
                saved = client.put(
                    "/api/settings/profiles/web/draft", json=response_draft
                )
                self.assertEqual(saved.status_code, 200)
                refreshed = client.get("/api/settings/profiles").json()
                refreshed_web = next(p for p in refreshed if p["scope"] == "web")
                self.assertEqual(refreshed_web["draft"]["api_format"], "responses")
                self.assertEqual(
                    refreshed_web["active"]["api_format"], "chat_completions"
                )
                invalid = client.put(
                    "/api/settings/profiles/web/draft",
                    json={**response_draft, "api_format": "legacy"},
                )
                self.assertEqual(invalid.status_code, 422)
                chat_draft = {
                    **response_draft,
                    "api_format": "chat_completions",
                }
                self.assertEqual(
                    client.put(
                        "/api/settings/profiles/web/draft", json=chat_draft
                    ).status_code,
                    200,
                )
                with patch.dict(
                    os.environ,
                    {"DEEPSEEK_MENTION_API_FORMAT": "responses"},
                ):
                    restored = client.post("/api/settings/profiles/web/restore-default")
                    self.assertEqual(restored.status_code, 200)
                    restored_profiles = client.get("/api/settings/profiles").json()
                restored_web = next(p for p in restored_profiles if p["scope"] == "web")
                self.assertEqual(restored_web["draft"]["api_format"], "responses")
                self.assertEqual(
                    restored_web["active"]["api_format"], "chat_completions"
                )
                discovered = [
                    SimpleNamespace(name="get_system_time", description="查询时间"),
                    SimpleNamespace(
                        name="get_chuangka_menu", description="读取创咖菜单"
                    ),
                ]
                with patch(
                    "shuiyuan_auto_reply.interfaces.api.routes.tools.MentionChatModel._load_mcp_tools",
                    new=AsyncMock(return_value=discovered),
                ):
                    mcp = client.get("/api/settings/mcp/web").json()
                self.assertTrue(mcp["connected"])
                self.assertEqual(mcp["url"], "http://localhost:58000/sse")
                self.assertEqual(
                    mcp["tools"],
                    [
                        {
                            "name": "get_chuangka_menu",
                            "description": "读取交图、交环创咖当前菜单或冰淇淋菜单",
                            "enabled": True,
                        }
                    ],
                )
                create_response = client.post("/api/conversations", json={})
                self.assertEqual(create_response.status_code, 200)
                created = create_response.json()
                response = client.post(
                    f"/api/conversations/{created['id']}/messages/stream",
                    json={"message": "hello"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("message.completed", response.text)
                detail = client.get(f"/api/conversations/{created['id']}").json()
                self.assertEqual(
                    [m["role"] for m in detail["messages"]], ["user", "assistant"]
                )
                client.post(f"/api/conversations/{created['id']}/clear")
                detail = client.get(f"/api/conversations/{created['id']}").json()
                self.assertEqual(detail["messages"][-1]["content"], "上下文已清除")

                forum_ref = ConversationRef(
                    Channel.FORUM, "topic:9", "wolf_lumine", "wolf_lumine"
                )
                forum_record = asyncio.run(store.ensure_conversation(forum_ref))
                forbidden = client.post(
                    f"/api/conversations/{forum_record.id}/messages/stream",
                    json={"message": "must not publish"},
                )
                self.assertEqual(forbidden.status_code, 403)

    def test_web_pagination_compact_events_event_fetch_batch_artifacts_and_gzip(self):
        with tempfile.TemporaryDirectory() as temp:
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())

            class InstrumentedChat(HistoryChat):
                async def handle(self, context):
                    await emit_event(
                        "model.prompt_prepared",
                        {
                            "scope": "web",
                            "message_count": 3,
                            "messages": [
                                {"role": "system", "content": "S" * 3000},
                                {"role": "human", "content": context.request.content},
                            ],
                        },
                    )
                    await emit_event("model.started", {})
                    await emit_event("model.reasoning", {"text": "思考" * 1200})
                    await emit_event(
                        "tool.started",
                        {"name": "forum_search", "arguments": {"query": "Q" * 1500}},
                    )
                    await emit_event(
                        "tool.completed",
                        {"name": "forum_search", "output": "O" * 1500},
                    )
                    await emit_event(
                        "model.completed",
                        {
                            "usage": {"input_tokens": 120, "output_tokens": 30},
                            "elapsed_seconds": 1.2,
                        },
                    )
                    return ReplyResult(f"reply:{context.request.content}")

            service = BotService(
                SQLiteSessionRepository(store),
                HandlerRegistry([InstrumentedChat()]),
                observer_factory=lambda: SQLiteExecutionObserver(store),
            )
            container = SimpleNamespace(
                settings=AppSettings(),
                state_store=store,
                bot_service=service,
                aclose=AsyncMock(),
            )

            async def factory():
                return container

            async def seed():
                conv_a = await store.ensure_conversation(
                    ConversationRef(Channel.WEB, "ext-a", "wolf_lumine", "wolf_lumine")
                )
                conv_b = await store.ensure_conversation(
                    ConversationRef(Channel.WEB, "ext-b", "wolf_lumine", "wolf_lumine")
                )
                for idx in range(3):
                    await service.reply(web_request("ext-a", f"turn-{idx}"))
                await service.reply(web_request("ext-b", "other-turn"))

                img = Path(temp) / "pic.png"
                img.write_bytes(b"png")
                await store.register_artifact(
                    artifact_id="art-1",
                    local_path=str(img),
                    mime_type="image/png",
                    byte_count=3,
                    conversation_id=conv_a.id,
                )
                await store.append_message(
                    conv_a.id, "user", "with image", attachments=("art-1",)
                )
                before_access = (await store.get_artifacts(["art-1"]))[
                    "art-1"
                ].last_accessed_at
                return conv_a.id, conv_b.id, before_access

            conv_a_id, conv_b_id, before_access = asyncio.run(seed())

            with TestClient(create_app(factory)) as client:
                # Default detail remains full for backward compatibility.
                full = client.get(f"/api/conversations/{conv_a_id}").json()
                self.assertFalse(any(e.get("payload_deferred") for e in full["events"]))

                # Compact + windowed timeline returns latest entries and defers heavy payloads.
                page1 = client.get(
                    f"/api/conversations/{conv_a_id}?limit=3&compact_events=1",
                    headers={"Accept-Encoding": "gzip"},
                )
                self.assertEqual(page1.status_code, 200)
                data1 = page1.json()
                self.assertTrue(data1["has_more"])
                self.assertIsNotNone(data1["next_cursor"])
                self.assertEqual(len(data1["messages"]), 3)
                deferred = {
                    e["type"]: e for e in data1["events"] if e.get("payload_deferred")
                }
                self.assertIn("model.prompt_prepared", deferred)
                self.assertIn("model.reasoning", deferred)
                self.assertIn("tool.started", deferred)
                self.assertIn("tool.completed", deferred)
                self.assertNotIn(
                    "messages", deferred["model.prompt_prepared"]["payload"]
                )
                self.assertEqual(
                    deferred["model.prompt_prepared"]["payload"]["message_count"], 3
                )
                self.assertGreater(
                    deferred["model.reasoning"]["payload"]["text_length"], 1000
                )
                # Summary stats stay inline.
                completed = next(
                    e for e in data1["events"] if e["type"] == "model.completed"
                )
                self.assertFalse(completed.get("payload_deferred", False))
                self.assertEqual(completed["payload"]["usage"]["input_tokens"], 120)

                # On-demand single event fetch returns full payload with immutable caching.
                prompt_id = deferred["model.prompt_prepared"]["id"]
                ev_resp = client.get(
                    f"/api/conversations/{conv_a_id}/events/{prompt_id}"
                )
                self.assertEqual(ev_resp.status_code, 200)
                self.assertIn("immutable", ev_resp.headers["cache-control"])
                self.assertEqual(
                    ev_resp.json()["payload"]["messages"][0]["content"], "S" * 3000
                )
                # Cross-conversation access is rejected.
                self.assertEqual(
                    client.get(
                        f"/api/conversations/{conv_b_id}/events/{prompt_id}"
                    ).status_code,
                    404,
                )

                # Batch artifact lookup did not mutate last_accessed_at.
                after_access = asyncio.run(store.get_artifacts(["art-1"]))[
                    "art-1"
                ].last_accessed_at
                self.assertEqual(after_access, before_access)

                # Selective GZip skips SSE streams (both /stream endpoints and text/event-stream Accept).
                from shuiyuan_auto_reply.interfaces.api.limits import (
                    SelectiveGZipMiddleware,
                )

                called_direct = False

                async def dummy_app(scope, receive, send):
                    nonlocal called_direct
                    called_direct = True

                middleware = SelectiveGZipMiddleware(dummy_app)
                asyncio.run(
                    middleware(
                        {
                            "type": "http",
                            "path": "/api/forum/events/stream",
                            "headers": [(b"accept-encoding", b"gzip")],
                        },
                        AsyncMock(),
                        AsyncMock(),
                    )
                )
                self.assertTrue(called_direct)

                with client.stream(
                    "POST",
                    f"/api/conversations/{conv_a_id}/messages/stream",
                    json={"message": "stream-check"},
                    headers={"Accept-Encoding": "gzip"},
                ) as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertNotIn("content-encoding", stream_resp.headers)
                    body = "".join(stream_resp.iter_text())
                    self.assertIn("message.completed", body)

                # Incremental event polling returns only events strictly after after_id.
                all_events = asyncio.run(
                    store.list_events_for_request(f"web:ext-a:turn-0")
                )
                self.assertGreaterEqual(len(all_events), 3)
                cutoff = all_events[1].id
                tail_events = asyncio.run(
                    store.list_events_for_request(f"web:ext-a:turn-0", after_id=cutoff)
                )
                self.assertTrue(all(ev.id > cutoff for ev in tail_events))
                self.assertEqual(
                    [ev.id for ev in tail_events],
                    [ev.id for ev in all_events if ev.id > cutoff],
                )

                # New SQLite indexes exist and active_run_counts aggregates per conversation.
                import sqlite3

                with sqlite3.connect(store.path) as raw_db:
                    index_names = {
                        row[0]
                        for row in raw_db.execute(
                            "SELECT name FROM sqlite_master WHERE type='index'"
                        ).fetchall()
                    }
                self.assertTrue(
                    {
                        "idx_conversations_channel_updated",
                        "idx_runs_conversation_started",
                        "idx_runs_status_conversation",
                        "idx_runs_request",
                        "idx_events_type_id",
                    }.issubset(index_names)
                )

                async def seed_forum_counts():
                    forum_ref = ConversationRef(
                        Channel.FORUM, "topic:count-check", "wolf_lumine", "wolf_lumine"
                    )
                    req = ReplyRequest(
                        request_id="forum:count-1",
                        conversation=forum_ref,
                        actor=ActorRef(Channel.FORUM, "u1", "alice", None),
                        content="hi",
                        dispatch_mode=DispatchMode.AUTO,
                    )
                    # accept_forum_run requires forum_context, so create run directly.
                    conv = await store.ensure_conversation(forum_ref)
                    await store.create_run("forum:count-1", conv.id)
                    return conv.id, await store.active_run_counts([conv.id, conv_a_id])

                forum_cid, counts = asyncio.run(seed_forum_counts())
                self.assertEqual(
                    counts[forum_cid], {"queued_count": 0, "running_count": 1}
                )
                self.assertEqual(
                    counts[conv_a_id], {"queued_count": 0, "running_count": 0}
                )

                # /api/bootstrap exposes active_models for web and forum and reflects overrides.
                boot = client.get("/api/bootstrap").json()
                self.assertEqual(boot["active_models"]["web"]["id"], "default")
                self.assertEqual(boot["active_models"]["forum"]["id"], "default")

                async def activate_custom():
                    cid = await store.save_model_config(
                        {
                            "kind": "chat",
                            "name": "Custom Fast",
                            "base_url": "https://example.invalid/v1",
                            "model": "deepseek-custom",
                            "api_format": "chat_completions",
                        }
                    )
                    await store.set_active_model_config("web", cid)
                    return cid

                custom_id = asyncio.run(activate_custom())
                boot2 = client.get("/api/bootstrap").json()
                self.assertEqual(
                    boot2["active_models"]["web"],
                    {
                        "id": custom_id,
                        "name": "Custom Fast",
                        "model": "deepseek-custom",
                    },
                )
