"""Strict v1 JSONL exchange. Only offline export may inspect prepared prompts."""

import json
import os
import re
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

from shuiyuan_auto_reply.application.annual_recap import midnight, year_bounds
from shuiyuan_auto_reply.infrastructure.persistence.annual_recap import (
    live_rows,
    measure_message,
    merged_rows,
    snapshot,
)
from shuiyuan_auto_reply.infrastructure.persistence.state import utc_now

FIELDS = "post_id bot_id persona_id acting_user_id acting_username topic_id topic_title topic_updated_at occurred_at reply_chars image_count stats_version".split()


def legacy_identity(db: sqlite3.Connection, run_id: str) -> tuple[int, str]:
    row = db.execute(
        """SELECT payload_json FROM run_events WHERE run_id=? AND event_type='model.prompt_prepared' ORDER BY id LIMIT 1""",
        (run_id,),
    ).fetchone()
    try:
        messages = json.loads(row[0])["messages"] if row else []
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        if not isinstance(system, str):
            raise ValueError("invalid system message")
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"run {run_id}: invalid prompt structure") from exc
    names = re.findall(r"最终只输出给用户【([^】\r\n]+)】", system)
    ids = re.findall(
        r"【当前用户长期记忆】\s*(?:<[^>]+>\s*)?user_id\s*=\s*(\d+)\b", system
    )
    if not ids:
        ids = re.findall(
            r"(?:当前用户\s*|最终只输出给用户【[^】\r\n]+】[ （(，,]*?)user_id\s*[:=：]\s*(\d+)\b",
            system,
        )
    if len(names) != 1 or len(ids) != 1:
        raise ValueError(f"run {run_id}: ambiguous or missing target identity")
    return int(ids[0]), names[0]


def validate(row: dict) -> dict:
    if not isinstance(row, dict) or set(row) != set(FIELDS) | {"format_version"}:
        raise ValueError("unexpected archive fields")
    for field in (
        "format_version",
        "stats_version",
        "post_id",
        "topic_id",
        "acting_user_id",
        "reply_chars",
        "image_count",
    ):
        value = row[field]
        if field == "acting_user_id" and value is None:
            continue
        minimum = 0 if field in ("reply_chars", "image_count") else 1
        if type(value) != int or not minimum <= value < 2**63:
            raise ValueError(field)
    if row["format_version"] != 1 or row["stats_version"] != 1:
        raise ValueError("unsupported version")
    for field in ("bot_id", "persona_id", "acting_username", "topic_title"):
        if not isinstance(row[field], str) or (
            field != "topic_title" and not row[field].strip()
        ):
            raise ValueError(field)
    for field in ("occurred_at", "topic_updated_at"):
        if field == "topic_updated_at" and row[field] is None:
            continue
        stamp = datetime.fromisoformat(row[field])
        if stamp.tzinfo is None or stamp.utcoffset() != UTC.utcoffset(None):
            raise ValueError(field)
        row[field] = stamp.isoformat()
    return row


def expect(count: int, expected: int | None) -> None:
    if expected is not None and count != expected:
        raise ValueError(f"expected {expected}, got {count}")


def export_archive(
    path: Path,
    output: Path,
    bot: str,
    persona: str,
    start: date,
    end: date,
    expected: int | None = None,
) -> dict:
    if start >= end:
        raise ValueError("invalid date interval")
    rows = {}
    with snapshot(path, archive=False) as db:
        for row in live_rows(
            db, bot, persona, midnight(start), midnight(end), strict=True
        ):
            run = row.pop("run_id")
            if not row["acting_user_id"] or not row["acting_username"]:
                uid, name = legacy_identity(db, run)
                if row["acting_user_id"] not in (None, uid) or row[
                    "acting_username"
                ].casefold() not in ("", name.casefold()):
                    raise ValueError(f"run {run}: conflicting identity")
                row.update(acting_user_id=uid, acting_username=name)
            chars, images = measure_message(db, row.pop("message_id"))
            if not chars and not images:
                raise ValueError(f"run {run}: empty assistant reply")
            row.update(
                format_version=1, stats_version=1, reply_chars=chars, image_count=images
            )
            pid = row["post_id"]
            try:
                validate(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"run {run}: invalid record") from exc
            if rows.setdefault(pid, row) != row:
                raise ValueError(f"conflicting post {pid}")
    expect(len(rows), expected)
    with os.fdopen(
        os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
        "w",
        encoding="utf8",
    ) as out:
        for pid in sorted(rows):
            out.write(json.dumps(rows[pid], ensure_ascii=False) + "\n")
    return {"exported": len(rows)}


def import_archive(
    path: Path, source: Path, dry_run: bool = False, expected: int | None = None
) -> dict:
    rows = []
    for number, line in enumerate(source.read_text(encoding="utf8").splitlines(), 1):
        try:
            rows.append(validate(json.loads(line)))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid=1 line {number}") from exc
    expect(len(rows), expected)
    report = dict(
        input_rows=len(rows),
        inserted=0,
        already_exists=0,
        conflicts=0,
        invalid=0,
        overlap_with_live=0,
    )
    with snapshot(path, write=not dry_run) as db:
        pending = {}
        live = {}
        for row in rows:
            pid = row["post_id"]
            scope = row["bot_id"], row["persona_id"]
            if scope not in live:
                live[scope] = {r["post_id"] for r in live_rows(db, *scope, "", "9999")}
            report["overlap_with_live"] += pid in live[scope]
            old = (
                pending.get(pid)
                or db.execute(
                    "SELECT * FROM annual_recap_archive WHERE post_id=?", (pid,)
                ).fetchone()
            )
            if old:
                if any(old[k] != row[k] for k in FIELDS):
                    raise ValueError(f"conflicts=1 post_id={pid}")
                report["already_exists"] += 1
            else:
                pending[pid] = row
        if dry_run:
            report["would_insert"] = len(pending)
        else:
            sql = f"INSERT INTO annual_recap_archive ({','.join(FIELDS)},imported_at) VALUES ({','.join(':'+k for k in FIELDS)},:now)"
            report["inserted"] = db.executemany(
                sql, (dict(r, now=utc_now()) for r in pending.values())
            ).rowcount
            expect(report["inserted"], len(pending))
    return report


def check_archive(path: Path, year: int, bot: str, persona: str) -> dict:
    with snapshot(path) as db:
        live, archive = merged_rows(db, bot, persona, *year_bounds(year))
        return dict(
            live=len(live),
            archive=len(archive),
            overlap=len(live.keys() & archive.keys()),
            total=len(live | archive),
        )
