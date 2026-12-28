import asyncio
import json

from shuiyuan_auto_reply.infrastructure.persistence.state import SQLiteStateStore

STAMP = "2026-08-24T15:00:00+00:00"


def store_at(tmp_path):
    store = SQLiteStateStore(tmp_path / "test.db")
    asyncio.run(store.initialize(migrate=True))
    return store


def seed(
    db,
    i,
    *,
    channel="forum",
    handler="chat",
    status="completed",
    pid=None,
    uid=7,
    legacy=False,
    body="你好![图](upload://a.png)",
    stamp=STAMP,
):
    db.execute(
        """INSERT OR IGNORE INTO conversations
    (id,channel,external_id,bot_id,persona_id,title,created_at,updated_at,context_epoch)
    VALUES(?,?,'topic:1','bot','wolf_lumine','标题',?,?,5)""",
        (channel, channel, STAMP, STAMP),
    )
    db.execute(
        "INSERT INTO runs(id,request_id,conversation_id,status,started_at,finished_at) VALUES (?,?,?,?,?,?)",
        (str(i), f"forum:{pid or i}", channel, status, stamp, stamp),
    )
    if body is not None:
        db.execute(
            """INSERT INTO messages(id,conversation_id,epoch,role,content,run_id,created_at)
        VALUES(?,?,0,'assistant',?,?,?)""",
            (str(i), channel, body, str(i), stamp),
        )
    if legacy:
        event = "model.prompt_prepared"
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "其他 user_id=300\n【当前用户长期记忆】\n<memory>\nuser_id=7 无相关长期记忆\n最终只输出给用户【User】看的回帖正文。",
                }
            ]
        }
    else:
        event = "run.accepted"
        payload = dict(handler=handler, acting_user_id=uid, username="User")
    db.execute(
        "INSERT INTO run_events(run_id,event_type,payload_json,created_at) VALUES(?,?,?,?)",
        (str(i), event, json.dumps(payload), stamp),
    )
