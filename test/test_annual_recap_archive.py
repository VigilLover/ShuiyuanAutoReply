import asyncio
import json
import sqlite3
from datetime import date

import pytest
from annual_helpers import seed, store_at

from shuiyuan_auto_reply.application.annual_recap import year_bounds
from shuiyuan_auto_reply.infrastructure.operations.annual_recap_archive import (
    check_archive,
    export_archive,
    import_archive,
)
from shuiyuan_auto_reply.infrastructure.persistence.annual_recap import (
    SQLiteAnnualInteractionRepository,
)
from shuiyuan_auto_reply.interfaces.cli.ops import parser


def test_round_trip(tmp_path):
    old = store_at(tmp_path)
    with sqlite3.connect(old.path) as db:
        for i in range(1, 54):
            seed(db, i, legacy=True)
        seed(db, 54, channel="web")
        seed(db, 55, handler="help")
        db.execute("DROP TABLE annual_recap_archive")
    out = tmp_path / "export"
    args = (old.path, out, "bot", "wolf_lumine", date(2026, 1, 1), date(2027, 1, 1))
    with pytest.raises(ValueError):
        export_archive(*args, 52)
    assert not out.exists()
    assert export_archive(*args, 53) == {"exported": 53}
    assert out.stat().st_mode & 0o777 == 0o600
    record = json.loads(out.read_text().splitlines()[0])
    assert record["acting_user_id"] == 7 and record["acting_username"] == "User"
    assert not any(k in record for k in ["messages", "content", "run_id"])
    target = store_at(tmp_path / "new")
    with sqlite3.connect(target.path) as db:
        seed(db, 1, body="new reply", legacy=True)
        seed(db, 54, channel="web")
    assert import_archive(target.path, out, True)["would_insert"] == 53
    assert import_archive(target.path, out, expected=53)["inserted"] == 53
    assert import_archive(target.path, out)["already_exists"] == 53
    assert check_archive(target.path, 2026, "bot", "wolf_lumine") == dict(
        live=1, archive=53, overlap=1, total=53
    )
    start, end = year_bounds(2026)
    rows = asyncio.run(
        SQLiteAnnualInteractionRepository(target.path).list_interactions(
            bot_id="bot",
            persona_id="wolf_lumine",
            acting_user_id=7,
            acting_username="renamed",
            start_utc=start,
            end_utc=end,
        )
    )
    assert len(rows) == 53
    assert next(r for r in rows if r.post_id == 1).reply_chars == 8
    for bad in [
        "{",
        "{}",
        json.dumps(dict(record, reply_chars=-1)),
        json.dumps(dict(record, occurred_at="bad")),
        json.dumps(dict(record, acting_user_id=9)),
    ]:
        out.write_text(json.dumps(dict(record, post_id=100)) + "\n" + bad)
        with pytest.raises(ValueError):
            import_archive(target.path, out)
        assert check_archive(target.path, 2026, "bot", "wolf_lumine")["archive"] == 53
    assert (
        parser()
        .parse_args(["annual-recap", "import", "--input", str(out), "--dry-run"])
        .dry_run
    )


def test_missing_identity(tmp_path):
    store = store_at(tmp_path)
    with sqlite3.connect(store.path) as db:
        seed(db, 1, legacy=True)
        db.execute("UPDATE run_events SET payload_json='{}'")
    with pytest.raises(ValueError, match="run 1"):
        export_archive(
            store.path,
            tmp_path / "file",
            "bot",
            "wolf_lumine",
            date(2026, 1, 1),
            date(2027, 1, 1),
        )
