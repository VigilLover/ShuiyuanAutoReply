import asyncio
import sqlite3
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from annual_helpers import seed, store_at
from PIL import ImageFont

from shuiyuan_auto_reply.application.annual_recap import SHANGHAI
from shuiyuan_auto_reply.features.mention.annual_recap import parse_year
from shuiyuan_auto_reply.features.mention.mention_model import MentionModel


def test_year():
    for raw in [
        "【年度总结】",
        "【年度总结】 2026",
        "【小狼】【年度总结】2026 @bot",
        "@bot 【年度总结】\n<div data-signature>\n\n---\n用户签名\n</div>",
        "@bot 【年度总结】2026\n<div data-signature>签名</div>",
        (
            "@bot 【年度总结】\n\n---\n[right]\n"
            "[color=#696969]𝑰'𝒅 𝒈𝒐 𝒃𝒂𝒄𝒌 𝒕𝒐 𝑫𝒆𝒄𝒆𝒎𝒃𝒆𝒓<br>"
            "𝒕𝒖𝒓𝒏 𝒂𝒓𝒐𝒖𝒏𝒅 𝒂𝒏𝒅 𝒎𝒂𝒌𝒆 𝒊𝒕 𝒂𝒍𝒍 𝒓𝒊𝒈𝒉𝒕[/color]\n[/right]"
        ),
        "@bot 【年度总结】   \r\n---\n签名档内容",
        "@bot 【年度总结】\n2025\n后续正文不应被解析",
    ]:
        assert parse_year(raw, 2026, "bot") == 2026
    assert (
        parse_year("@bot 【年度总结】2025\n\n---\n[right]签名[/right]", 2026, "bot")
        == 2025
    )
    for raw in ["20266", "2027", "@someone", "0000", "2026.5", "20266\n---\n签名"]:
        with pytest.raises(ValueError):
            parse_year("【年度总结】" + raw, 2026, "bot")


@pytest.mark.parametrize("failure", ["", "upload", "render", "register", "missing"])
def test_forum_lifecycle(tmp_path, failure):
    store = store_at(tmp_path)
    year = datetime.now(SHANGHAI).year
    with sqlite3.connect(store.path) as db:
        for i in range(1, 4):
            seed(db, i, stamp=f"{year}-02-01T00:00:00+00:00")
        if failure == "missing":
            db.execute("DROP TABLE annual_recap_archive")
    post = SimpleNamespace(
        raw="【年度总结】",
        topic_id=1,
        id=60,
        post_number=11,
        reply_to_post_number=None,
        user_id=7,
        username="user",
        name="名字",
    )
    forum = SimpleNamespace(
        get_post_details=AsyncMock(return_value=post),
        get_topic_details=AsyncMock(return_value=SimpleNamespace(title="标题")),
        upload_image=AsyncMock(
            return_value=SimpleNamespace(short_path="upload://abc.png")
        ),
        reply_to_post=AsyncMock(),
    )
    model = Mock()
    with patch("shuiyuan_auto_reply.features.mention.mention_model.MentionPetModel"):
        mention = MentionModel(forum, "bot", "wolf_lumine", model, state_store=store)
    renderer = mention.annual_recap.renderer
    renderer.font = lambda size, bold: ImageFont.load_default(size=size)
    renderer.render = Mock(wraps=renderer.render)
    if failure == "upload":
        forum.upload_image.side_effect = RuntimeError("upload")
    if failure == "render":
        renderer.render.side_effect = RuntimeError("font")
    if failure == "register":
        store.register_artifact = AsyncMock(side_effect=RuntimeError("disk"))
    mention.bot_service._sessions = AsyncMock()

    async def execute():
        assert await mention._prepare_action(SimpleNamespace(post_id=60)) is None
        post.raw = "@bot 【小狼】【年度总结】"
        for pid in ([60] if failure else [60, 61]):
            post.id = pid
            await mention._new_action_routine(SimpleNamespace(post_id=pid))

    asyncio.run(execute())
    assert not model.mock_calls and not mention.bot_service._sessions.mock_calls
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 3
        statuses = db.execute(
            "SELECT status FROM runs WHERE request_id IN ('forum:60','forum:61')"
        ).fetchall()
        assert db.execute(
            """SELECT count(*) FROM run_events WHERE event_type='run.accepted' AND json_extract(payload_json,'$.acting_user_id')=7 AND json_extract(payload_json,'$.acting_username')='user'"""
        ).fetchone()[0] == len(statuses)
        if failure:
            assert statuses == [("failed",)]
            reply_text = forum.reply_to_post.call_args.args[0]
            assert "请稍后再试" in reply_text
            assert "<div data-signature>" in reply_text
            assert "这里是AI小狼" in reply_text
            if failure == "register":
                assert not list((tmp_path / "artifacts").iterdir())
        else:
            assert statuses == [("completed",)] * 2
            assert [
                call.args[0].total_calls for call in renderer.render.call_args_list
            ] == [3, 3]
            assert (
                db.execute(
                    """SELECT count(*) FROM artifacts a JOIN runs r ON a.run_id=r.id AND a.conversation_id=r.conversation_id WHERE a.width=1040 AND a.height=1146"""
                ).fetchone()[0]
                == 2
            )
            assert forum.reply_to_post.await_count == 2
            assert all(
                "upload://abc.png" in c.args[0]
                and "<div data-signature>" in c.args[0]
                and "这里是AI小狼" in c.args[0]
                for c in forum.reply_to_post.call_args_list
            )
