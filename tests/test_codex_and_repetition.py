"""Stage 2 tests: Codex Desktop/CLI adapter reuse & cross-turn repetition analysis (PRD v1.4 Section 6)."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from adapters.antigravity import AntigravityAdapter
from adapters.codex import CodexAdapter
from core.schema import Confidence, SpanKind
from core.storage import TraceStorage


def _write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")


class TestCodexAdapterAndRepetition(unittest.TestCase):
    def test_codex_rollout_parsing_token_normalization_and_rate_limit_dedup(self) -> None:
        """Verify Codex rollout parsing, OpenAI input-includes-cached ratio, and heartbeat dedup."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rollout = root / "sessions" / "2026" / "11" / "30" / "rollout-2026-11-30T06-00-00-abcd1234.jsonl"
            shared_content = "def compute_trace_metrics(x):\n    return x * 2  # repeated module body for testing\n" * 2
            records = [
                {
                    "timestamp": "2026-11-30T06:00:00Z",
                    "type": "session_meta",
                    "payload": {"id": "abcd1234", "cwd": "/Users/snowlin/demo", "originator": "Codex Desktop"},
                },
                {
                    "timestamp": "2026-11-30T06:00:00Z",
                    "type": "turn_context",
                    "payload": {"cwd": "/Users/snowlin/demo", "model": "gpt-5.3-codex"},
                },
                # Turn 1
                {
                    "timestamp": "2026-11-30T06:00:01Z",
                    "type": "event_msg",
                    "payload": {"type": "user_message", "message": "Inspect metrics.py and check bugs"},
                },
                # Duplicate response_item user message with identical text must NOT start a second turn
                {
                    "timestamp": "2026-11-30T06:00:01Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Inspect metrics.py and check bugs"}],
                    },
                },
                # Model call 1: input_tokens=100000 ALREADY includes cached_input_tokens=90000 (90% hit)
                {
                    "timestamp": "2026-11-30T06:00:03Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {"input_tokens": 100000, "cached_input_tokens": 90000, "output_tokens": 400, "total_tokens": 100400},
                            "last_token_usage": {"input_tokens": 100000, "cached_input_tokens": 90000, "output_tokens": 400, "total_tokens": 100400},
                            "model_context_window": 258400,
                        },
                    },
                },
                # Rate-limit re-emission with IDENTICAL total_token_usage MUST be deduplicated!
                {
                    "timestamp": "2026-11-30T06:00:04Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {"input_tokens": 100000, "cached_input_tokens": 90000, "output_tokens": 400, "total_tokens": 100400},
                            "last_token_usage": {"input_tokens": 100000, "cached_input_tokens": 90000, "output_tokens": 400, "total_tokens": 100400},
                        },
                    },
                },
                # Rate-limit heartbeat with info=null MUST be ignored
                {
                    "timestamp": "2026-11-30T06:00:04Z",
                    "type": "event_msg",
                    "payload": {"type": "token_count", "info": None},
                },
                {
                    "timestamp": "2026-11-30T06:00:05Z",
                    "type": "response_item",
                    "payload": {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Read metrics.py first."}]},
                },
                {
                    "timestamp": "2026-11-30T06:00:05Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "read_file",
                        "call_id": "fc_1",
                        "arguments": json.dumps({"path": "/Users/snowlin/demo/metrics.py"}),
                    },
                },
                {
                    "timestamp": "2026-11-30T06:00:06Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "call_id": "fc_1",
                        "output": shared_content,
                    },
                },
                {
                    "timestamp": "2026-11-30T06:00:07Z",
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Read metrics.py cleanly."}],
                    },
                },
                # Turn 2: re-reads the EXACT same file and suffers a Cache Cliff (90% -> 40%)
                {
                    "timestamp": "2026-11-30T06:01:00Z",
                    "type": "event_msg",
                    "payload": {"type": "user_message", "message": "Double check metrics.py again"},
                },
                {
                    "timestamp": "2026-11-30T06:01:02Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {"input_tokens": 220000, "cached_input_tokens": 138000, "output_tokens": 700, "total_tokens": 220700},
                            "last_token_usage": {"input_tokens": 120000, "cached_input_tokens": 48000, "output_tokens": 300, "total_tokens": 120300},
                        },
                    },
                },
                {
                    "timestamp": "2026-11-30T06:01:03Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "read_file",
                        "call_id": "fc_2",
                        "arguments": json.dumps({"path": "/Users/snowlin/demo/metrics.py"}),
                    },
                },
                {
                    "timestamp": "2026-11-30T06:01:04Z",
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "call_id": "fc_2",
                        "output": shared_content,
                    },
                },
                # Short noisy result (<64B) repeated twice must NOT pollute repeated_materials
                {
                    "timestamp": "2026-11-30T06:01:05Z",
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "call_id": "fc_short1", "output": "OK"},
                },
                {
                    "timestamp": "2026-11-30T06:01:06Z",
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "call_id": "fc_short2", "output": "OK"},
                },
            ]
            _write_jsonl(rollout, records)

            storage = TraceStorage(root / "codex.db")
            adapter = CodexAdapter(storage, roots=[root / "sessions"])

            r1 = adapter.scan_all()
            self.assertGreater(r1["inserted_spans"], 0)
            self.assertEqual(r1["errors_logged"], 0)

            # Repeat scan reuses BaseLogAdapter -> zero duplicates
            r2 = adapter.scan_all()
            self.assertEqual(r2["inserted_spans"], 0)
            self.assertEqual(r2["files_skipped_unchanged"], 1)

            sessions = storage.list_sessions(source_type="local_codex")
            self.assertEqual(len(sessions), 1)
            sid = sessions[0]["session_id"]
            detail = storage.get_session_detail(sid)
            assert detail is not None

            # Verify 2 turns, 2 deduplicated model calls (heartbeat NOT double-counted!)
            self.assertEqual(len(detail["turns"]), 2)
            series = detail["analysis"]["model_call_series"]
            self.assertEqual(len(series), 2)
            self.assertEqual([pt["input_tokens"] for pt in series], [100000, 120000])
            self.assertEqual([pt["cache_read_tokens"] for pt in series], [90000, 48000])
            self.assertAlmostEqual(series[0]["cache_hit_ratio"], 0.90, places=4)
            self.assertAlmostEqual(series[1]["cache_hit_ratio"], 0.40, places=4)
            self.assertEqual(detail["session"]["total_input_tokens"], 220000)
            self.assertEqual(detail["session"]["peak_context_tokens"], 120000)
            self.assertEqual(detail["session"]["workspace"], "/Users/snowlin/demo")

            # Shared Cache Cliff detection works out-of-the-box on Codex! (90% -> 40%, -50pp)
            cliffs = detail["analysis"]["cache_cliffs"]
            self.assertEqual(len(cliffs), 1)
            self.assertEqual(cliffs[0]["drop_pp"], 50.0)

            # Tool call <-> tool result pairing via call_id
            t1_spans = detail["turns"][0]["spans"]
            tc1 = [s for s in t1_spans if s["kind"] == SpanKind.TOOL_CALL][0]
            tr1 = [s for s in t1_spans if s["kind"] == SpanKind.TOOL_RESULT][0]
            self.assertEqual(tr1["parent_span_id"], tc1["span_id"])
            self.assertEqual(tr1["name"], "read_file")

            # Stage 2 Shared Cross-Turn Repetition Analysis (F3.3 Layers 1 & 2)
            rep = detail["analysis"]["repetition"]
            self.assertIn("不代表模型调用输入中必然存在多份拷贝", rep["disclaimer"])
            self.assertEqual(len(rep["repeated_reads"]), 1)
            rr = rep["repeated_reads"][0]
            self.assertEqual(rr["tool_name"], "read_file")
            self.assertEqual(rr["target"], "/Users/snowlin/demo/metrics.py")
            self.assertEqual(rr["read_count"], 2)
            self.assertTrue(rr["is_cross_turn"])
            self.assertEqual(rr["turns"], [1, 2])

            self.assertEqual(len(rep["repeated_materials"]), 1)
            rm = rep["repeated_materials"][0]
            self.assertEqual(rm["occurrence_count"], 2)
            self.assertTrue(rm["is_cross_turn"])
            self.assertEqual(rm["turns"], [1, 2])
            self.assertEqual(rm["byte_size_confidence"], Confidence.MEASURED)
            self.assertEqual(rm["single_byte_size"], len(shared_content.encode("utf-8")))

    def test_codex_state_sqlite_discovery_and_incremental_base_reuse(self) -> None:
        """Verify Codex Desktop state_5.sqlite rollout_path discovery + BaseLogAdapter dirty-line recovery."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            codex_home = root / ".codex"
            codex_home.mkdir()
            custom_rollout = root / "custom_dir" / "rollout-desktop-xyz.jsonl"
            custom_rollout.parent.mkdir(parents=True)

            line0 = json.dumps({"timestamp": "2026-11-30T06:00:00Z", "type": "event_msg", "payload": {"type": "user_message", "message": "From desktop state db"}})
            dirty = "{corrupted_line_already_terminated"
            half = '{"timestamp": "2026-11-30T06:00:02Z", "type": "response_item"'
            custom_rollout.write_text(f"{line0}\n{dirty}\n{half}", encoding="utf-8")

            # Create mock Codex Desktop state_5.sqlite with threads.rollout_path
            state_db = codex_home / "state_5.sqlite"
            conn = sqlite3.connect(str(state_db))
            conn.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT)")
            conn.execute("INSERT INTO threads (id, rollout_path) VALUES ('t1', ?)", (str(custom_rollout),))
            conn.commit()
            conn.close()

            storage = TraceStorage(root / "traces.db")
            adapter = CodexAdapter(storage, codex_home=codex_home)
            res = adapter.scan_all()
            self.assertEqual(res["files_discovered"], 1)
            self.assertEqual(res["inserted_spans"], 1)
            self.assertEqual(res["errors_logged"], 1)  # dirty line logged, half line paused

    def test_antigravity_shares_same_cross_turn_repetition_analysis(self) -> None:
        """Verify Antigravity & Codex reuse the exact same repetition analysis with zero adapter code."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_file = root / "agy-rep" / ".system_generated" / "logs" / "transcript.jsonl"
            body = "class Engine:\n    pass  # repeated file contents across two Antigravity turns\n" * 2
            _write_jsonl(log_file, [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T01:00:00Z", "content": "Turn 1"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:00:01Z", "model": "gemini-4", "input_tokens": 1000, "cache_read_tokens": 0, "output_tokens": 50, "tool_calls": [{"name": "read_file", "args": {"Path": '"/repo/engine.py"'}}]},
                {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T01:00:02Z", "content": body},
                {"step_index": 3, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T01:01:00Z", "content": "Turn 2"},
                {"step_index": 4, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:01:01Z", "model": "gemini-4", "input_tokens": 200, "cache_read_tokens": 1000, "output_tokens": 50, "tool_calls": [{"name": "read_file", "args": {"Path": '"/repo/engine.py"'}}]},
                {"step_index": 5, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T01:01:02Z", "content": body},
            ])

            storage = TraceStorage(root / "agy.db")
            AntigravityAdapter(storage, roots=[root]).scan_all()
            detail = storage.get_session_detail("agy_agy-rep")
            assert detail is not None
            rep = detail["analysis"]["repetition"]
            self.assertEqual(len(rep["repeated_reads"]), 1)
            self.assertEqual(rep["repeated_reads"][0]["target"], "/repo/engine.py")
            self.assertEqual(len(rep["repeated_materials"]), 1)
            self.assertTrue(rep["repeated_materials"][0]["is_cross_turn"])


if __name__ == "__main__":
    unittest.main()
