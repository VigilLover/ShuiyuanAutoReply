"""Annual recap generation within an already admitted forum run."""

import asyncio
import re
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from time import monotonic

from PIL import Image

from shuiyuan_auto_reply.application import BotContext
from shuiyuan_auto_reply.application.annual_recap import SHANGHAI, AnnualRecapService
from shuiyuan_auto_reply.application.events import current_run_id, emit_event
from shuiyuan_auto_reply.application.ports.annual_recap import AnnualRecapRenderer
from shuiyuan_auto_reply.domain import GeneratedImageArtifact, ReplyGenerationError
from shuiyuan_auto_reply.infrastructure.forum import (
    ForumOutputFormatter,
    ForumReplyMediaPublisher,
)
from shuiyuan_auto_reply.infrastructure.persistence.annual_recap import (
    SQLiteAnnualInteractionRepository,
)
from shuiyuan_auto_reply.infrastructure.persistence.state import SQLiteStateStore
from shuiyuan_auto_reply.shuiyuan.shuiyuan_model import ShuiyuanModel


def parse_year(raw: str, current: int, bot: str) -> int:
    cleaned = ShuiyuanModel.remove_shuiyuan_signature(raw)
    after_trigger = cleaned.partition("【年度总结】")[2]
    first_line = after_trigger.split("\r", 1)[0].split("\n", 1)[0].strip()
    suffix = re.sub(rf"\s*@{re.escape(bot)}$", "", first_line, flags=re.I).strip()
    if not suffix:
        return current
    if not re.fullmatch("[1-9][0-9]{3}", suffix):
        raise ValueError(
            "请使用【年度总结】或【年度总结】加四位年份，例如【年度总结】2026。"
        )
    if int(suffix) > current:
        raise ValueError("这一年还没到来，请选择今年或过去的年份。")
    return int(suffix)


def save_png(directory: Path, data: bytes) -> GeneratedImageArtifact:
    with Image.open(BytesIO(data), formats=["PNG"]) as img:
        width, height = img.size
        img.verify()
    directory.mkdir(parents=True, exist_ok=True)
    key = uuid.uuid4().hex
    path = directory / f"{key}.png"
    temp = path.with_suffix(".tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return GeneratedImageArtifact(key, "image/png", str(path), len(data), width, height)


class AnnualRecapFeature:
    def __init__(
        self,
        store: SQLiteStateStore | None,
        publisher: ForumReplyMediaPublisher,
        formatter: ForumOutputFormatter,
        renderer: AnnualRecapRenderer,
        nickname: str = "小狼bot",
    ) -> None:
        self.store = store
        self.publisher = publisher
        self.formatter = formatter
        self.renderer = renderer
        self.nickname = nickname

    async def handle(self, context: BotContext) -> str:
        request = context.request
        today = datetime.now(SHANGHAI).date()
        try:
            year = parse_year(request.content, today.year, request.conversation.bot_id)
        except ValueError as exc:
            return self.formatter.format_chat(str(exc), self.nickname)
        fallback = "小狼暂时没能整理好年度记录，请稍后再试。"
        stage = "aggregate"
        try:
            start = monotonic()
            run = current_run_id()
            if not self.store or not run:
                raise RuntimeError("年度总结需要论坛运行记录")
            service = AnnualRecapService(
                SQLiteAnnualInteractionRepository(self.store.path)
            )
            recap = await service.summarize(
                year, request.actor, request.conversation, today
            )
            await emit_event(
                "annual_recap.aggregated",
                dict(year=year, ms=int((monotonic() - start) * 1000)),
            )
            stage = "render"
            fallback = "年度总结图片制作失败，请稍后再试。"
            start = monotonic()
            conversation = await self.store.ensure_conversation(request.conversation)
            png = await asyncio.to_thread(self.renderer.render, recap)
            artifact = await asyncio.to_thread(
                save_png, self.store.path.parent / "artifacts", png
            )
            try:
                await self.store.register_artifact(
                    artifact_id=artifact.artifact_id,
                    local_path=artifact.local_path,
                    mime_type=artifact.mime_type,
                    byte_count=artifact.byte_count,
                    width=artifact.width,
                    height=artifact.height,
                    source_kind="generated",
                    filename=f"annual-recap-{year}.png",
                    conversation_id=conversation.id,
                    run_id=run,
                )
            except Exception:
                await asyncio.to_thread(
                    Path(artifact.local_path).unlink, missing_ok=True
                )
                raise
            await emit_event(
                "annual_recap.rendered",
                dict(
                    artifact_id=artifact.artifact_id,
                    width=artifact.width,
                    height=artifact.height,
                    ms=int((monotonic() - start) * 1000),
                ),
            )
            stage = "upload"
            fallback = "年度总结图片上传失败，请稍后再试。"
            publication = await self.publisher.publish(
                f"![{year} 年度总结]({artifact.uri})", (artifact,)
            )
            if (
                publication.failures
                or not publication.published
                or not re.search(
                    r"!\[[^\]]+\]\(upload://[A-Za-z0-9][A-Za-z0-9._-]*\)",
                    publication.text,
                )
            ):
                raise RuntimeError("未收到有效的论坛图片地址")
            await emit_event("annual_recap.uploaded", dict(year=year))
            return self.formatter.format_chat(publication.text, self.nickname)
        except Exception as exc:
            await emit_event("annual_recap.failed", dict(year=year, stage=stage))
            raise ReplyGenerationError(
                f"annual recap {stage} failed: {exc}",
                fallback_text=self.formatter.format_chat(fallback, self.nickname),
            ) from exc
