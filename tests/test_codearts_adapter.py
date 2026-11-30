"""Tests for CodeArts Doer CLI SQLite adapter (PRD v1.4 F1.3)."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from adapters.codearts import CodeArtsAdapter
from core.schema import SpanKind
from core.storage import TraceStorage


def _create_mock_opencode_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, title TEXT, time_created INTEGER, time_updated INTEGER);
        CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
        CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
        """
    )
    conn.execute(
        "INSERT INTO session VALUES ('s1', '/Users/snowlin/codearts-demo', 'CodeArts 测试会话', 1796013000000, 1796013060000)"
    )
    conn.execute(
        "INSERT INTO message VALUES ('m1', 's1', 1796013000000, 1796013000000, ?)",
        (json.dumps({"role": "user"}),),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p1', 'm1', 's1', 1796013000000, 1796013000000, ?)",
        (json.dumps({"type": "text", "text": "Inspect main.py"}),),
    )
    conn.execute(
        "INSERT INTO message VALUES ('m2', 's1', 1796013005000, 1796013010000, ?)",
        (
            json.dumps({
                "role": "assistant",
                "modelID": "codearts-pro",
                "tokens": {"input": 5000, "output": 300, "cache": {"read": 45000, "write": 0}},
            }),
        ),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p2', 'm2', 's1', 1796013006000, 1796013006000, ?)",
        (json.dumps({"type": "reasoning", "text": "Reading main.py first."}),),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p3', 'm2', 's1', 1796013007000, 1796013008000, ?)",
        (
            json.dumps({
                "type": "tool",
                "tool": "read_file",
                "callID": "ca_tc_1",
                "state": {"status": "completed", "input": {"path": "main.py"}, "output": "print('hello codearts')\n" * 5},
            }),
        ),
    )
    conn.execute(
        "INSERT INTO part VALUES ('p4', 'm2', 's1', 1796013009000, 1796013009000, ?)",
        (json.dumps({"type": "text", "text": "Finished reading main.py."}),),
    )
    conn.commit()
    conn.close()


class TestCodeArtsAdapter(unittest.TestCase):
    def test_codearts_sqlite_incremental_ingestion_and_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ca_db = root / "opencode.db"
            _create_mock_opencode_db(ca_db)

            storage = TraceStorage(root / "traces.db")
            adapter = CodeArtsAdapter(storage, db_paths=[ca_db])

            r1 = adapter.scan_all()
            self.assertEqual(r1["inserted_spans"], 6)
            # Repeat scan adds zero duplicates
            r2 = adapter.scan_all()
            self.assertEqual(r2["inserted_spans"], 0)
            self.assertEqual(r2["files_skipped_unchanged"], 1)

            detail = storage.get_session_detail("codearts_s1")
            assert detail is not None
            self.assertEqual(detail["session"]["source_type"], "local_codearts")
            self.assertEqual(detail["session"]["title"], "CodeArts 测试会话")
            # Normalized input: 5000 uncached + 45000 cache read = 50000 (90% cache hit)
            self.assertEqual(detail["session"]["total_input_tokens"], 50000)
            self.assertAlmostEqual(detail["session"]["cache_hit_ratio"], 0.90, places=4)

            spans = detail["turns"][0]["spans"]
            tc = [s for s in spans if s["kind"] == SpanKind.TOOL_CALL][0]
            tr = [s for s in spans if s["kind"] == SpanKind.TOOL_RESULT][0]
            self.assertEqual(tr["parent_span_id"], tc["span_id"])
            self.assertEqual(tr["name"], "read_file")


if __name__ == "__main__":
    unittest.main()
