"""Tests for WorkBuddy local JSONL adapter (PRD v1.4 F1.4)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adapters.workbuddy import WorkBuddyAdapter
from core.schema import SpanKind
from core.storage import TraceStorage


class TestWorkBuddyAdapter(unittest.TestCase):
    def test_workbuddy_parsing_dedup_and_shared_analytics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_file = root / "Users-snowlin-proj" / "wb-sess-001.jsonl"
            log_file.parent.mkdir(parents=True)
            repeated_out = "Stdout: /Users/snowlin/demo/file.py\n" + ("line content repeated across turns\n" * 4)
            records = [
                {"type": "session-meta", "id": "m0", "sessionId": "wb-sess-001", "timestamp": 1796013319000},
                {
                    "type": "message",
                    "role": "user",
                    "id": "u1",
                    "timestamp": 1796013319100,
                    "cwd": "/Users/snowlin/demo",
                    "providerData": {"startsNewUserRequest": True},
                    "content": [{"type": "input_text", "text": "<system-reminder>ctx</system-reminder>\nAnalyze chrome extension"}],
                },
                {"type": "ai-title", "id": "t0", "timestamp": 1796013319200, "aiTitle": "Chrome 扩展排查"},
                {
                    "type": "reasoning",
                    "id": "r1",
                    "timestamp": 1796013319500,
                    "providerData": {"messageId": "msg_1", "model": "deepseek-v4.1-flash"},
                    "content": [],
                    "rawContent": [{"type": "reasoning_text", "text": "Let us inspect extension directory."}],
                },
                # Two tool calls sharing the same messageId must produce ONLY ONE model_call span!
                {
                    "type": "function_call",
                    "id": "fc1",
                    "callId": "call_1",
                    "name": "Bash",
                    "arguments": json.dumps({"command": "ls /Users/snowlin/demo"}),
                    "timestamp": 1796013320000,
                    "providerData": {"messageId": "msg_1", "model": "deepseek-v4.1-flash", "stepSeq": 1},
                    "message": {"usage": {"input_tokens": 40000, "output_tokens": 200, "total_tokens": 40200, "cache_read_input_tokens": 36000}},
                },
                {
                    "type": "function_call",
                    "id": "fc2",
                    "callId": "call_2",
                    "name": "Read",
                    "arguments": json.dumps({"path": "/Users/snowlin/demo/app.js"}),
                    "timestamp": 1796013320100,
                    "providerData": {"messageId": "msg_1", "model": "deepseek-v4.1-flash", "stepSeq": 1},
                    "message": {"usage": {"input_tokens": 40000, "output_tokens": 200, "total_tokens": 40200, "cache_read_input_tokens": 36000}},
                },
                {
                    "type": "function_call_result",
                    "id": "fr1",
                    "callId": "call_1",
                    "name": "Bash",
                    "status": "completed",
                    "timestamp": 1796013321000,
                    "output": {"type": "text", "text": repeated_out},
                },
                {
                    "type": "function_call_result",
                    "id": "fr2",
                    "callId": "call_2",
                    "name": "Read",
                    "status": "completed",
                    "timestamp": 1796013321200,
                    "output": {"type": "text", "text": "console.log('hi');"},
                },
                # Turn 2: Cache Cliff (90% -> 25%) + repeated Bash command & output
                {
                    "type": "message",
                    "role": "user",
                    "id": "u2",
                    "timestamp": 1796013330000,
                    "providerData": {"startsNewUserRequest": True},
                    "content": [{"type": "input_text", "text": "Run ls again"}],
                },
                {
                    "type": "function_call",
                    "id": "fc3",
                    "callId": "call_3",
                    "name": "Bash",
                    "arguments": json.dumps({"command": "ls /Users/snowlin/demo"}),
                    "timestamp": 1796013331000,
                    "providerData": {"messageId": "msg_2", "model": "deepseek-v4.1-flash", "stepSeq": 2},
                    "message": {"usage": {"input_tokens": 50000, "output_tokens": 300, "total_tokens": 50300, "cache_read_input_tokens": 12500}},
                },
                {
                    "type": "function_call_result",
                    "id": "fr3",
                    "callId": "call_3",
                    "name": "Bash",
                    "status": "completed",
                    "timestamp": 1796013331500,
                    "output": {"type": "text", "text": repeated_out},
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "a2",
                    "status": "completed",
                    "timestamp": 1796013332000,
                    "providerData": {"messageId": "msg_2", "model": "deepseek-v4.1-flash"},
                    "content": [{"type": "output_text", "text": "Done checking."}],
                },
            ]
            log_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

            storage = TraceStorage(root / "wb.db")
            adapter = WorkBuddyAdapter(storage, roots=[root])
            r1 = adapter.scan_all()
            self.assertEqual(r1["errors_logged"], 0)
            self.assertEqual(adapter.scan_all()["inserted_spans"], 0)

            sessions = storage.list_sessions(source_type="local_workbuddy")
            self.assertEqual(len(sessions), 1)
            detail = storage.get_session_detail(sessions[0]["session_id"])
            assert detail is not None

            # Title from ai-title, workspace from cwd, model from providerData
            self.assertEqual(detail["session"]["title"], "Chrome 扩展排查")
            self.assertEqual(detail["session"]["workspace"], "/Users/snowlin/demo")
            self.assertEqual(detail["session"]["model"], "deepseek-v4.1-flash")

            # Deduplicated model calls: 2 total (NOT 3!)
            series = detail["analysis"]["model_call_series"]
            self.assertEqual(len(series), 2)
            self.assertEqual([pt["input_tokens"] for pt in series], [40000, 50000])
            self.assertAlmostEqual(series[0]["cache_hit_ratio"], 0.90, places=4)
            self.assertAlmostEqual(series[1]["cache_hit_ratio"], 0.25, places=4)
            self.assertEqual(detail["session"]["total_input_tokens"], 90000)
            self.assertEqual(detail["session"]["peak_context_tokens"], 50000)

            # Shared Cache Cliff detected (90% -> 25%, -65pp)
            self.assertEqual(len(detail["analysis"]["cache_cliffs"]), 1)
            self.assertEqual(detail["analysis"]["cache_cliffs"][0]["drop_pp"], 65.0)

            # Shared cross-turn repetition detected on WorkBuddy with zero adapter code!
            rep = detail["analysis"]["repetition"]
            self.assertEqual(len(rep["repeated_reads"]), 1)
            self.assertTrue(rep["repeated_reads"][0]["is_cross_turn"])
            self.assertEqual(len(rep["repeated_materials"]), 1)
            self.assertTrue(rep["repeated_materials"][0]["is_cross_turn"])

            # Verify reasoning & tool call pairing
            t1_spans = detail["turns"][0]["spans"]
            thinking = [s for s in t1_spans if s["kind"] == SpanKind.THINKING]
            self.assertEqual(len(thinking), 1)
            self.assertIn("extension directory", thinking[0]["payload"]["content"])


if __name__ == "__main__":
    unittest.main()
