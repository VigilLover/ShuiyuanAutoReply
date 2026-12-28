"""Forum-only snapshot shared by live statistics and offline archive operations."""

import asyncio
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from shuiyuan_auto_reply.application.annual_recap import (
    measure_assistant_reply,
    positive_id,
)
from shuiyuan_auto_reply.domain.annual_recap import AnnualInteraction


@contextmanager
def snapshot(
    path: Path, *, write: bool = False, archive: bool = True
) -> Iterator[sqlite3.Connection]:
    mode = "rw" if write else "ro"
    with (
        closing(
            sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True)
        ) as db,
        db,
    ):
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        if archive:
            try:
                db.execute(
                    """SELECT post_id,bot_id,persona_id,acting_user_id,acting_username,topic_id,
                topic_title,topic_updated_at,occurred_at,reply_chars,image_count,stats_version,imported_at
                FROM annual_recap_archive LIMIT 0"""
                )
            except sqlite3.OperationalError as exc:
                raise RuntimeError(
                    "年度归档表缺失或不完整，请执行 shuiyuan-ops db migrate"
                ) from exc
        yield db


_LIVE = """
SELECT r.id,r.request_id,r.started_at,c.external_id,c.title,c.updated_at,
 (SELECT m.id FROM messages m WHERE m.run_id=r.id AND m.conversation_id=c.id
  AND m.role='assistant' AND m.status='completed' ORDER BY m.created_at DESC,m.rowid DESC LIMIT 1) message_id,
 (SELECT json_object('acting_user_id',json_extract(e.payload_json,'$.acting_user_id'),
            'acting_username',json_extract(e.payload_json,'$.acting_username'),
            'username',json_extract(e.payload_json,'$.username'))
  FROM run_events e WHERE e.run_id=r.id AND e.event_type='run.accepted'
  ORDER BY e.id DESC LIMIT 1) accepted,
 (SELECT json_object('acting_user_id',json_extract(e.payload_json,'$.acting_user_id'),
            'acting_username',json_extract(e.payload_json,'$.acting_username'),
            'username',json_extract(e.payload_json,'$.username'))
  FROM run_events e WHERE e.run_id=r.id AND e.event_type='run.started'
  ORDER BY e.id DESC LIMIT 1) started
FROM runs r JOIN conversations c ON c.id=r.conversation_id
WHERE c.channel='forum' AND c.bot_id=? AND c.persona_id=? AND r.status='completed'
 AND r.started_at>=? AND r.started_at<?
 AND NOT EXISTS (SELECT 1 FROM run_events e WHERE e.run_id=r.id
   AND e.event_type IN ('run.accepted','run.started')
   AND json_extract(e.payload_json,'$.handler') <> 'chat')
ORDER BY r.finished_at DESC,r.started_at DESC,r.id DESC
"""


def live_rows(
    db: sqlite3.Connection,
    bot: str,
    persona: str,
    start: str,
    end: str,
    *,
    strict: bool = False,
) -> Iterator[dict]:
    jobs = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='forum_jobs'"
    ).fetchone()
    seen = set()
    for row in db.execute(_LIVE, (bot, persona, start, end)):
        post = re.fullmatch(r"forum:([0-9]+)", row["request_id"])
        topic = re.fullmatch(r"topic:([0-9]+)", row["external_id"])
        pid = positive_id(post[1]) if post else None
        tid = positive_id(topic[1]) if topic else None
        if not pid or not tid or not row["message_id"]:
            if strict:
                raise ValueError(
                    f"run {row['id']}: invalid post/topic or missing assistant"
                )
            continue
        if not strict and pid in seen:
            continue
        seen.add(pid)
        accepted = json.loads(row["accepted"] or "{}")
        started = json.loads(row["started"] or "{}")
        sources = [accepted, started]
        if jobs and (
            not positive_id(accepted.get("acting_user_id"))
            or not accepted.get("acting_username")
        ):
            job = db.execute(
                "SELECT payload FROM forum_jobs WHERE username=? AND post_id=?",
                (bot, pid),
            ).fetchone()
            if job:
                sources.append(json.loads(job[0]))
        uid = next(
            (v for item in sources if (v := positive_id(item.get("acting_user_id")))),
            None,
        )
        name = next(
            (
                item["acting_username"]
                for item in sources
                if item.get("acting_username")
            ),
            accepted.get("username") or "",
        )
        yield dict(
            post_id=pid,
            bot_id=bot,
            persona_id=persona,
            acting_user_id=uid,
            acting_username=name,
            topic_id=tid,
            topic_title=row["title"],
            topic_updated_at=row["updated_at"],
            occurred_at=row["started_at"],
            run_id=row["id"],
            message_id=row["message_id"],
        )


def measure_message(db: sqlite3.Connection, message_id: str) -> tuple[int, int]:
    content = db.execute(
        "SELECT content FROM messages WHERE id=?", (message_id,)
    ).fetchone()[0]
    return measure_assistant_reply(content)


def merged_rows(
    db: sqlite3.Connection, bot: str, persona: str, start: str, end: str
) -> tuple[dict, dict]:
    live = {r["post_id"]: r for r in live_rows(db, bot, persona, start, end)}
    archived = {
        r["post_id"]: dict(r)
        for r in db.execute(
            """SELECT * FROM annual_recap_archive
    WHERE bot_id=? AND persona_id=? AND occurred_at>=? AND occurred_at<?""",
            (bot, persona, start, end),
        )
    }
    # Old runs may have no job or acceptance event. Reuse only the
    # offline identity for the same post, keeping the live message and time.
    for pid in live.keys() & archived.keys():
        current, old = live[pid], archived[pid]
        if not current["acting_user_id"] and not current["acting_username"]:
            current["acting_user_id"] = old["acting_user_id"]
            current["acting_username"] = old["acting_username"]
    return live, archived


class SQLiteAnnualInteractionRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    async def list_interactions(
        self,
        *,
        bot_id: str,
        persona_id: str,
        acting_user_id: int | None,
        acting_username: str,
        start_utc: str,
        end_utc: str,
    ) -> tuple[AnnualInteraction, ...]:
        def read():
            with snapshot(self.path) as db:
                live, archive = merged_rows(db, bot_id, persona_id, start_utc, end_utc)
                titles = {}
                for r in sorted(
                    archive.values(),
                    key=lambda r: r["topic_updated_at"] or r["occurred_at"],
                ):
                    if r["topic_title"].strip():
                        titles[r["topic_id"]] = r["topic_title"]
                for row in db.execute(
                    """SELECT external_id,title FROM conversations WHERE channel='forum'
                AND bot_id=? AND persona_id=? AND trim(title)<>''""",
                    (bot_id, persona_id),
                ):
                    if row[0].startswith("topic:"):
                        titles[positive_id(row[0][6:])] = row[1]
                results = []
                for pid, r in (archive | live).items():
                    uid = r["acting_user_id"]
                    if uid and acting_user_id:
                        if uid != acting_user_id:
                            continue
                    elif (
                        not acting_username
                        or r["acting_username"].casefold() != acting_username.casefold()
                    ):
                        continue
                    chars, images = (
                        measure_message(db, r["message_id"])
                        if pid in live
                        else (r["reply_chars"], r["image_count"])
                    )
                    tid = r["topic_id"]
                    results.append(
                        AnnualInteraction(
                            pid,
                            tid,
                            titles.get(tid, ""),
                            r["occurred_at"],
                            chars,
                            images,
                        )
                    )
                return tuple(results)

        return await asyncio.to_thread(read)
