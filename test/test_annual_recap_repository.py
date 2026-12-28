import asyncio
import sqlite3

from annual_helpers import seed, store_at

from shuiyuan_auto_reply.application.annual_recap import year_bounds
from shuiyuan_auto_reply.infrastructure.persistence.annual_recap import (
    SQLiteAnnualInteractionRepository,
)


def test_forum_only_and_identity(tmp_path):
    store = store_at(tmp_path)
    start, end = year_bounds(2026)
    with sqlite3.connect(store.path) as db:
        seed(db, 1, stamp=start)
        seed(db, 2, stamp=end)
        seed(db, 3, channel="web")
        seed(db, 4, channel="api")
        seed(db, 5, uid=8)
        seed(db, 6, uid=None, handler=None)
        seed(db, 7, body=None)
        seed(db, 8, pid=1, body="old", stamp="2025-12-31T16:00:00+00:00")
        db.execute("update runs set finished_at='2026-02-02' where id='1'")
        seed(db, 9, legacy=True)
        db.executescript("""CREATE TABLE forum_jobs(username,post_id INTEGER,payload);
        INSERT INTO forum_jobs VALUES('bot',9,'{"acting_user_id":7,"acting_username":"old"}');
        INSERT INTO run_events(run_id,event_type,payload_json,created_at) VALUES
        ('9','run.started','{}',''),('1','run.started','{"handler":"chat"}','');""")
        for i, status in enumerate(
            ["failed", "interrupted", "publishing", "needs_review"], 10
        ):
            seed(db, i, status=status)
        for i, handler in enumerate(
            ["help", "rua", "clear", "annual_recap", "dice", "poll", "future", ""], 20
        ):
            seed(db, i, handler=handler)
        seed(db, 30, handler=None)
        db.execute(
            """INSERT INTO run_events(run_id,event_type,payload_json,created_at) VALUES('30','run.started','{"handler":"help"}','')"""
        )
        seed(db, 31)
        db.execute("UPDATE messages SET status='failed' WHERE id='31'")
    repo = SQLiteAnnualInteractionRepository(store.path)

    def read(uid, name):
        return {
            r.post_id: r.reply_chars
            for r in asyncio.run(
                repo.list_interactions(
                    bot_id="bot",
                    persona_id="wolf_lumine",
                    acting_user_id=uid,
                    acting_username=name,
                    start_utc=start,
                    end_utc=end,
                )
            )
        }

    assert read(7, "renamed") == {1: 2, 9: 2}
    assert read(7, "USER") == {1: 2, 6: 2, 9: 2}
    assert read(None, "user") == {1: 2, 5: 2, 6: 2}
