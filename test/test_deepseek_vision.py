import asyncio
import io
import json
import socket
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from PIL import Image

from shuiyuan_auto_reply.application import BotContext, BotService, HandlerRegistry
from shuiyuan_auto_reply.application.image_handles import render_image_placeholders
from shuiyuan_auto_reply.application.tool_results import TurnResults, current_turn
from shuiyuan_auto_reply.bootstrap.settings import (
    DeepSeekApiFormat,
)
from shuiyuan_auto_reply.domain import (
    Channel,
    ConversationRef,
    ReplyResult,
    VisualMediaArtifact,
)
from shuiyuan_auto_reply.features.mention.deepseek_vision import (
    DeepSeekVisionInput,
    DeepSeekVisionMediaManager,
    VisionMediaError,
    extract_public_image_urls,
    sniff_image,
)
from shuiyuan_auto_reply.features.mention.mention_chat_model import MentionChatModel
from shuiyuan_auto_reply.features.mention.mention_deepseek_model import (
    MentionDeepSeekModel,
)
from shuiyuan_auto_reply.infrastructure.llm.legacy_chat import (
    canonicalize_web_artifact_images,
)
from shuiyuan_auto_reply.infrastructure.persistence import (
    SQLiteSessionRepository,
    SQLiteStateStore,
)
from shuiyuan_auto_reply.infrastructure.tools.public_http import (
    PublicResolver,
    download_public,
    public_host,
)
from shuiyuan_auto_reply.interfaces.api.app import create_app


def png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (4, 3), "#5c86e8").save(output, format="PNG")
    return output.getvalue()


class VisionContractTests(unittest.TestCase):
    def test_web_image_references_are_canonicalized_without_promoting_links(self):
        artifact = VisualMediaArtifact(
            artifact_id="asset-1",
            mime_type="image/png",
            local_path="/tmp/asset-1.png",
            byte_count=10,
            source_kind="web_search",
            source_url="https://cdn.example/asset-1.png",
        )
        text = (
            "正文前 ![搜索结果](https://cdn.example/asset-1.png) 正文后\n"
            "[原始页面](https://cdn.example/asset-1.png)"
        )

        canonical = canonicalize_web_artifact_images(text, (artifact,))

        self.assertIn("![搜索结果](artifact://asset-1)", canonical)
        self.assertIn("[原始页面](https://cdn.example/asset-1.png)", canonical)

    def test_image_extractor_only_returns_explicit_supported_urls(self):
        value = [
            {"type": "text", "text": "![a](https://cdn.example/a.png)"},
            '<img src="https://cdn.example/b.webp">',
            "page https://example.com/not-an-image",
        ]
        self.assertEqual(
            extract_public_image_urls(value),
            ["https://cdn.example/a.png", "https://cdn.example/b.webp"],
        )

    def test_markdown_image_with_cdn_transform_path_is_not_duplicated(self):
        url = "https://cdn.example/original.png/_image_transform.jpg"
        self.assertEqual(extract_public_image_urls(f"![result]({url})"), [url])

    def test_json_escaped_image_urls_are_decoded_and_originals_are_preferred(self):
        value = (
            r'{"preview_url":"https:\/\/safebooru.org\/thumbnails\/1\/thumbnail_a.jpg",'
            r'"sample_url":"https:\u002F\u002Fsafebooru.org\u002Fsamples\u002F1\u002Fsample_a.jpg",'
            r'"file_url":"https:\/\/safebooru.org\/images\/1\/a.jpg"}'
        )

        self.assertEqual(
            extract_public_image_urls(value),
            [
                "https://safebooru.org/images/1/a.jpg",
                "https://safebooru.org/samples/1/sample_a.jpg",
                "https://safebooru.org/thumbnails/1/thumbnail_a.jpg",
            ],
        )

    def test_sniff_image_uses_bytes_not_claimed_content_type(self):
        mime_type, width, height = sniff_image(png_bytes())
        self.assertEqual((mime_type, width, height), ("image/png", 4, 3))
        with self.assertRaises(VisionMediaError):
            sniff_image(b"not an image")

    def test_prompt_trace_redacts_deepseek_file_ids(self):
        value = MentionChatModel._prompt_event_value(
            {"type": "file", "file_id": "file_secret"}
        )
        self.assertEqual(value["file_id"], "[REDACTED]")

    def test_deepseek_tool_catalog_has_no_inspect_image_tool(self):
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.model = MagicMock()
        model.supports_multimodal = True
        model.uses_inspect_image_tool = False
        model.state_store = None
        names = {tool.name for tool in model._load_shuiyuan_tools()}
        self.assertNotIn("inspect_image", names)


class VisionAgentNodeTests(unittest.IsolatedAsyncioTestCase):
    def _public_download(self, data):
        return patch(
            "shuiyuan_auto_reply.features.mention.deepseek_vision.download_public",
            new=AsyncMock(return_value=(data, "image/png")),
        )

    async def test_public_dns_passes_only_validated_numeric_addresses_to_connector(
        self,
    ):
        loop = asyncio.get_running_loop()
        public = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        private = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=[public])):
            rows = await PublicResolver().resolve("cdn.example", 443)
        self.assertEqual(rows[0]["host"], public[4][0])
        self.assertEqual(rows[0]["flags"], socket.AI_NUMERICHOST)
        with patch.object(
            loop, "getaddrinfo", new=AsyncMock(return_value=[public, private])
        ):
            with self.assertRaisesRegex(ValueError, "非公网地址"):
                await PublicResolver().resolve("cdn.example", 443)

    def test_public_url_rejects_noncanonical_ip_literals(self):
        with self.assertRaisesRegex(ValueError, "IP 地址格式无效"):
            public_host("http://1.2/image.png")
        self.assertEqual(
            public_host("https://café.example./image.png"), "xn--caf-dma.example"
        )

    async def test_public_image_redirect_validates_destination_before_request(self):
        response = SimpleNamespace(
            status=302, headers={"Location": "https://forum.example.:443/image"}
        )
        session = MagicMock()
        session.__aenter__.return_value = session
        session.get.return_value.__aenter__.return_value = response
        with patch(
            "shuiyuan_auto_reply.infrastructure.tools.public_http.aiohttp.ClientSession",
            return_value=session,
        ) as session_factory:
            with self.assertRaisesRegex(ValueError, "论坛工具"):
                await download_public(
                    "https://cdn.example/image",
                    max_bytes=1024,
                    headers={},
                    blocked_hosts={"forum.example"},
                )
        session.get.assert_called_once()
        self.assertFalse(session_factory.call_args.kwargs["trust_env"])

    async def test_small_public_image_is_sent_inline_at_low_detail(self):
        data = png_bytes()
        artifact = VisualMediaArtifact(
            artifact_id="asset-public",
            mime_type="image/png",
            local_path="/tmp/asset-public.png",
            byte_count=len(data),
            source_kind="web_search",
            source_url="https://cdn.example/result.png",
        )
        manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
        manager._register_bytes = AsyncMock(return_value=artifact)
        manager.ensure_file_id = AsyncMock(return_value="file_asset_public")
        with self._public_download(data):
            result = await manager.prepare_public_url(
                "https://cdn.example/result.png",
                conversation_id="conversation-1",
            )

        manager.ensure_file_id.assert_not_awaited()
        self.assertEqual(result.content_block["type"], "image_url")
        self.assertEqual(result.content_block["image_url"]["detail"], "low")
        self.assertTrue(
            result.content_block["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
        )

    async def test_large_public_image_uses_files_api(self):
        output = io.BytesIO()
        Image.new("RGB", (1400, 900), "#5c86e8").save(output, format="PNG")
        data = output.getvalue()
        artifact = VisualMediaArtifact(
            artifact_id="asset-large",
            mime_type="image/png",
            local_path="/tmp/asset-large.png",
            byte_count=len(data),
            source_kind="web_search",
            source_url="https://cdn.example/large.png",
            width=1400,
            height=900,
        )
        manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
        manager._register_bytes = AsyncMock(return_value=artifact)
        manager.ensure_file_id = AsyncMock(return_value="file_asset_large")
        with self._public_download(data):
            result = await manager.prepare_public_url(
                "https://cdn.example/large.png",
                conversation_id="conversation-1",
            )

        manager.ensure_file_id.assert_awaited_once_with(artifact)
        self.assertEqual(
            result.content_block, {"type": "file", "file_id": "file_asset_large"}
        )

    async def test_selected_native_web_image_can_be_included_in_the_reply(self):
        source_url = "https://cdn.example/image/42"
        data = png_bytes()
        artifact = VisualMediaArtifact(
            artifact_id="native-web-image",
            mime_type="image/png",
            local_path="/tmp/native-web-image.png",
            byte_count=len(data),
            source_kind="web_search",
            source_url=source_url,
        )
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.vision_media = DeepSeekVisionMediaManager.__new__(
            DeepSeekVisionMediaManager
        )
        model.vision_media._register_bytes = AsyncMock(return_value=artifact)
        model.vision_media.content_block = AsyncMock(
            return_value={"type": "file", "file_id": "file_native_web"}
        )
        tool = model._load_web_image_tool()
        call = {
            "name": tool.name,
            "id": "image_call",
            "type": "tool_call",
            "args": {"url": source_url},
        }
        message = await tool.ainvoke(call)
        self.assertFalse(json.loads(message.content)["items"][0]["media"][0]["loaded"])
        for api_format in DeepSeekApiFormat:
            with self.subTest(api_format=api_format):
                model.api_format = api_format
                turn = TurnResults()
                token = current_turn.set(turn)
                try:
                    with self._public_download(data) as download:
                        await model._collect_tool_output_images(
                            {"messages": [AIMessage(content="Native search results")]}
                        )
                        download.assert_not_awaited()
                        result = await model._collect_tool_output_images(
                            {"messages": [message]}
                        )
                        download.assert_awaited_once()
                    updated = result["messages"][0].content
                    if api_format is DeepSeekApiFormat.RESPONSES:
                        self.assertEqual(updated[-1]["file_id"], "file_native_web")
                        updated = updated[0]["text"]
                    media = json.loads(updated)["items"][0]["media"][0]
                    self.assertEqual(media["ref"], "[图1]")
                    self.assertTrue(media["loaded"])
                    self.assertIn(
                        artifact.uri,
                        render_image_placeholders("[图1]", turn.images).text,
                    )
                finally:
                    current_turn.reset(token)

    async def test_unavailable_web_image_does_not_create_a_display_handle(self):
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.vision_media = SimpleNamespace(
            prepare_tool_output=AsyncMock(return_value=[])
        )
        tool = model._load_web_image_tool()
        message = await tool.ainvoke(
            {
                "name": tool.name,
                "id": "image_call",
                "type": "tool_call",
                "args": {"url": "https://cdn.example/image/42"},
            }
        )
        result = await model._collect_tool_output_images({"messages": [message]})
        self.assertEqual(result["response_visual_artifacts"], [])
        self.assertEqual(result["messages"][0].status, "error")
        self.assertEqual(
            json.loads(result["messages"][0].content)["code"], "image_unavailable"
        )

    async def test_generated_image_is_previewed_back_to_the_model(self):
        from shuiyuan_auto_reply.domain import GeneratedImageArtifact

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generated.png"
            Image.new("RGB", (1024, 1024), "#ff8800").save(path, format="PNG")
            artifact = GeneratedImageArtifact(
                "generated-1", "image/png", str(path), path.stat().st_size, 1024, 1024
            )
            manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
            preview = manager.prepare_generated(artifact)

            self.assertEqual(preview.source_kind, "generated")
            self.assertEqual(preview.content_block["image_url"]["detail"], "low")
            self.assertNotIn("artifact://", preview.description)

            model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
            model.api_format = DeepSeekApiFormat.RESPONSES
            model.vision_media = manager
            message = ToolMessage(
                content='{"status": "ok", "artifact": "artifact://generated-1"}',
                tool_call_id="call-gen",
                name="generate_image",
                artifact=artifact,
            )
            result = await model._collect_tool_output_images(
                {"image_inputs": [], "messages": [message], "conversation_id": "c"}
            )

        replacement = result["messages"][0]
        self.assertEqual(replacement.content[-1]["type"], "input_image")
        self.assertTrue(replacement.content[-1]["image_url"].startswith("data:"))
        self.assertEqual(replacement.content[-1]["detail"], "low")
        # Previews never become response attachments; generated_artifacts carry them.
        self.assertEqual(result["response_visual_artifacts"], [])

    async def test_json_escaped_tool_image_in_text_is_not_loaded(self):
        artifact = VisualMediaArtifact(
            artifact_id="asset-json",
            mime_type="image/jpeg",
            local_path="/tmp/asset-json.jpg",
            byte_count=10,
            source_kind="web_search",
            source_url="https://safebooru.org/images/1/a.jpg",
        )
        image = DeepSeekVisionInput(
            source_url="https://safebooru.org/images/1/a.jpg",
            source_kind="web_search",
            content_block={
                "type": "image_url",
                "image_url": {"url": "https://safebooru.org/images/1/a.jpg"},
            },
            artifact=artifact,
        )
        manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
        manager.prepare_public_url = AsyncMock(return_value=image)
        content = (
            "Contents of https://safebooru.org/api/posts:\n"
            r'{"file_url":"https:\/\/safebooru.org\/images\/1\/a.jpg"}'
        )

        result = await manager.prepare_tool_output(
            [
                ToolMessage(
                    content=content,
                    tool_call_id="call-json",
                    name="fetch_webpage_content",
                )
            ],
            conversation_id="conversation-1",
            existing_urls=set(),
            limit=4,
        )

        self.assertEqual(result, [])
        manager.prepare_public_url.assert_not_awaited()

    async def test_nested_mcp_text_does_not_trigger_image_loading(self):
        artifact = VisualMediaArtifact(
            artifact_id="asset-referer",
            mime_type="image/webp",
            local_path="/tmp/asset-referer.webp",
            byte_count=10,
            source_kind="web_search",
            source_url="https://media.example/result.webp",
        )
        image = DeepSeekVisionInput(
            source_url="https://media.example/result.webp",
            source_kind="web_search",
            content_block={
                "type": "image_url",
                "image_url": {"url": "https://media.example/result.webp"},
            },
            artifact=artifact,
        )
        manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
        manager.prepare_public_url = AsyncMock(return_value=image)
        content = [
            {
                "type": "text",
                "text": (
                    "Contents of https://news.example/article:\n"
                    "![result](https://media.example/result.webp)"
                ),
            }
        ]

        result = await manager.prepare_tool_output(
            [
                ToolMessage(
                    content=content,
                    tool_call_id="call-referer",
                    name="fetch_webpage_content",
                )
            ],
            conversation_id="conversation-1",
            existing_urls=set(),
            limit=4,
        )

        self.assertEqual(result, [])
        manager.prepare_public_url.assert_not_awaited()

    async def test_forum_emoji_is_not_loaded_as_public_tool_image(self):
        manager = DeepSeekVisionMediaManager.__new__(DeepSeekVisionMediaManager)
        manager.prepare_public_url = AsyncMock()
        manager.prepare_forum_url = AsyncMock()
        artifact = SimpleNamespace(
            raw=":wolf:",
            cooked=(
                '<img class="emoji" '
                'src="https://shuiyuan.sjtu.edu.cn/images/emoji/noto/wolf.png">'
            ),
            image_urls=[],
        )

        result = await manager.prepare_tool_output(
            [
                ToolMessage(
                    content="post",
                    tool_call_id="call-emoji",
                    name="forum_read",
                    artifact=[artifact],
                )
            ],
            conversation_id="conversation-1",
            existing_urls=set(),
            limit=4,
        )

        self.assertEqual(result, [])
        manager.prepare_forum_url.assert_not_awaited()
        manager.prepare_public_url.assert_not_awaited()

    async def test_tool_images_are_appended_as_synthetic_user_message(self):
        artifact = VisualMediaArtifact(
            artifact_id="asset-1",
            mime_type="image/png",
            local_path="/tmp/asset-1.png",
            byte_count=10,
            source_kind="web_search",
            source_url="https://cdn.example/a.png",
        )
        image = DeepSeekVisionInput(
            source_url="https://cdn.example/a.png",
            source_kind="web_search",
            content_block={"type": "file", "file_id": "file_asset_1"},
            artifact=artifact,
        )
        model = MentionDeepSeekModel.__new__(MentionDeepSeekModel)
        model.vision_media = SimpleNamespace(
            prepare_tool_output=AsyncMock(return_value=[image])
        )
        state = {
            "image_inputs": [],
            "messages": [
                ToolMessage(
                    content="result",
                    tool_call_id="call-1",
                    name="web_fetch",
                    artifact=SimpleNamespace(image_urls=["https://cdn.example/a.png"]),
                )
            ],
            "conversation_id": "conversation-1",
        }

        turn = TurnResults()
        token = current_turn.set(turn)
        try:
            result = await model._collect_tool_output_images(state)
        finally:
            current_turn.reset(token)

        message = result["messages"][0]
        self.assertIsInstance(message, HumanMessage)
        self.assertIn("[图1]", message.content[0]["text"])
        self.assertNotIn("artifact://", message.content[0]["text"])
        self.assertIs(turn.images.resolve_display(1).artifact, artifact)
        self.assertEqual(message.content[1]["type"], "file")
        self.assertEqual(result["response_visual_artifacts"], [artifact])


class _EchoHandler:
    name = "chat"
    priority = 40

    async def matches(self, _context: BotContext) -> bool:
        return True

    async def handle(self, context: BotContext) -> ReplyResult:
        return ReplyResult(f"images={len(context.request.attachments)}")


class VisionUploadApiTests(unittest.TestCase):
    def test_existing_v1_artifact_table_is_migrated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.sqlite3"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE schema_version (version INTEGER NOT NULL);
                    INSERT INTO schema_version(version) VALUES (1);
                    CREATE TABLE artifacts (
                      id TEXT PRIMARY KEY, conversation_id TEXT, run_id TEXT,
                      local_path TEXT NOT NULL, mime_type TEXT NOT NULL,
                      byte_count INTEGER NOT NULL, width INTEGER, height INTEGER,
                      forum_short_path TEXT, created_at TEXT NOT NULL
                    );
                    """)
            store = SQLiteStateStore(path)
            asyncio.run(store.initialize())
            with sqlite3.connect(path) as db:
                columns = {row[1] for row in db.execute("PRAGMA table_info(artifacts)")}
                version = db.execute("SELECT version FROM schema_version").fetchone()[0]
            self.assertTrue(
                {"source_kind", "source_url", "filename", "sha256", "last_accessed_at"}
                <= columns
            )
            self.assertEqual(version, 2)

    def test_multipart_image_only_message_is_persisted_and_renderable(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", {"SHUIYUAN_STATE_DIR": temp}),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())
            service = BotService(
                SQLiteSessionRepository(store), HandlerRegistry([_EchoHandler()])
            )
            container = SimpleNamespace(
                state_store=store,
                bot_service=service,
                aclose=lambda: asyncio.sleep(0),
            )

            async def factory():
                return container

            with TestClient(create_app(factory)) as client:
                conversation = client.post("/api/conversations", json={}).json()
                response = client.post(
                    f"/api/conversations/{conversation['id']}/messages/stream",
                    data={"message": ""},
                    files=[("images", ("sample.png", png_bytes(), "image/png"))],
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("message.completed", response.text)
                detail = client.get(f"/api/conversations/{conversation['id']}").json()
                self.assertEqual(detail["messages"][0]["role"], "user")
                attachment = detail["messages"][0]["attachments"][0]
                self.assertEqual(attachment["source_kind"], "user_upload")
                self.assertEqual(attachment["filename"], "sample.png")
                self.assertEqual(attachment["mime_type"], "image/png")
                image = client.get(attachment["url"])
                self.assertEqual(image.status_code, 200)
                self.assertEqual(image.content, png_bytes())

    def test_forum_reply_upload_markdown_maps_to_its_local_artifact(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", {"SHUIYUAN_STATE_DIR": temp}),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())
            forum = asyncio.run(
                store.ensure_conversation(
                    ConversationRef(
                        Channel.FORUM,
                        "topic:42",
                        "wolf_lumine",
                        "wolf_lumine",
                    )
                )
            )
            image_path = Path(temp) / "forum-image.png"
            image_path.write_bytes(png_bytes())
            asyncio.run(
                store.register_artifact(
                    artifact_id="forum-image",
                    local_path=str(image_path),
                    mime_type="image/png",
                    byte_count=len(png_bytes()),
                    conversation_id=forum.id,
                    source_kind="web_search",
                )
            )
            asyncio.run(
                store.set_forum_short_path("forum-image", "upload://forum-image.png")
            )
            run_id = asyncio.run(store.create_run("forum-image-request", forum.id))
            asyncio.run(
                store.append_event(run_id, "run.accepted", {"content": "画一张图片"})
            )
            asyncio.run(
                store.append_message(forum.id, "user", "画一张图片", run_id=run_id)
            )
            asyncio.run(
                store.append_message(
                    forum.id,
                    "assistant",
                    "之前\n\n![img](upload://forum-image.png)\n\n之后",
                    run_id=run_id,
                    attachments=("forum-image",),
                )
            )
            container = SimpleNamespace(
                state_store=store,
                bot_service=BotService(
                    SQLiteSessionRepository(store), HandlerRegistry([_EchoHandler()])
                ),
                aclose=lambda: asyncio.sleep(0),
            )

            async def factory():
                return container

            with TestClient(create_app(factory)) as client:
                detail = client.get(f"/api/conversations/{forum.id}?limit=1").json()
                self.assertEqual(len(detail["runs"]), 1)
                self.assertEqual(len(detail["messages"]), 2)
                message = detail["messages"][1]
                self.assertEqual(message["run_id"], run_id)
                self.assertEqual(
                    message["content"],
                    "之前\n\n![img](/api/artifacts/forum-image)\n\n之后",
                )
                self.assertEqual(
                    message["attachments"][0]["url"],
                    "/api/artifacts/forum-image",
                )
                self.assertEqual(message["attachments"][0]["source_kind"], "web_search")
                image = client.get(message["attachments"][0]["url"])
                self.assertEqual(image.status_code, 200)
                self.assertEqual(image.content, png_bytes())

    def test_upload_count_and_actual_image_validation(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", {"SHUIYUAN_STATE_DIR": temp}),
        ):
            store = SQLiteStateStore(Path(temp) / "state.sqlite3")
            asyncio.run(store.initialize())
            container = SimpleNamespace(
                state_store=store,
                bot_service=BotService(
                    SQLiteSessionRepository(store), HandlerRegistry([_EchoHandler()])
                ),
                aclose=lambda: asyncio.sleep(0),
            )

            async def factory():
                return container

            with TestClient(create_app(factory)) as client:
                conversation = client.post("/api/conversations", json={}).json()
                endpoint = f"/api/conversations/{conversation['id']}/messages/stream"
                too_many = client.post(
                    endpoint,
                    data={"message": "images"},
                    files=[
                        ("images", (f"{index}.png", png_bytes(), "image/png"))
                        for index in range(21)
                    ],
                )
                self.assertEqual(too_many.status_code, 400)
                invalid = client.post(
                    endpoint,
                    data={"message": "fake"},
                    files=[("images", ("fake.png", b"not-image", "image/png"))],
                )
                self.assertEqual(invalid.status_code, 400)
                self.assertIn("无法识别图片", invalid.json()["detail"])
