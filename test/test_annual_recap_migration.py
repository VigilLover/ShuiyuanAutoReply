import asyncio
import sqlite3
from unittest.mock import patch

import pytest
from annual_helpers import seed, store_at

from shuiyuan_auto_reply.infrastructure.operations.annual_recap_archive import (
    check_archive,
)


def test_upgrade(tmp_path):
    store = store_at(tmp_path)
    with sqlite3.connect(store.path) as db:
        seed(db, 1)
        db.execute("DROP TABLE annual_recap_archive")
    with patch("shuiyuan_auto_reply.bootstrap.deployment.get_deployment") as config:
        config.return_value.section.return_value = {"auto_migrate": False}
        asyncio.run(store.initialize())
        with pytest.raises(RuntimeError, match="db migrate"):
            check_archive(store.path, 2026, "bot", "wolf_lumine")
        asyncio.run(store.initialize(migrate=True))
        with sqlite3.connect(store.path) as db:
            db.execute(
                """INSERT INTO annual_recap_archive VALUES(2,'bot','wolf_lumine',7,'User',1,'',NULL,'2026-03-01T00:00:00+00:00',1,0,1,'')"""
            )
            assert db.execute("select version from schema_version").fetchone() == (2,)
            assert db.execute("select count(*) from messages").fetchone() == (1,)
        asyncio.run(store.initialize())
        asyncio.run(store.initialize(migrate=True))
        assert check_archive(store.path, 2026, "bot", "wolf_lumine")["total"] == 2
