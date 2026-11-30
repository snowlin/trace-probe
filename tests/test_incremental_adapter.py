"""Tests for BaseLogAdapter F1.6 incremental contract & AntigravityAdapter (PRD v1.4 F1.1/F1.6/F7)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from adapters.antigravity import AntigravityAdapter
from adapters.base import read_raw_line_at_offset
from core.schema import EvidenceStatus, SpanKind
from core.storage import TraceStorage


def _write_jsonl(path: Path, records: list, trailing_newline: bool = True) -> None:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    if trailing_newline and text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


class TestIncrementalContractAndAntigravity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "traces.db"
        self.storage = TraceStorage(self.db_path)
        self.log_dir = self.root / "conv-abc" / ".system_generated" / "logs"
        self.log_dir.mkdir(parents=True)
        self.log_file = self.log_dir / "transcript.jsonl"
        self.full_file = self.log_dir / "transcript_full.jsonl"
        self.adapter = AntigravityAdapter(self.storage, roots=[self.root])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_repeat_scan_idempotent_and_multi_tool_same_offset(self) -> None:
        """F1.6 #4 & Section 7: multiple tool calls on one line share offset; repeat scan adds 0 duplicates."""
        records = [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "<USER_REQUEST>Check files</USER_REQUEST>"},
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-11-30T02:00:02Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 2846,
                "cache_read_tokens": 70616,
                "output_tokens": 500,
                "thinking": "Need to read two files.",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": "a.py"}},
                    {"name": "read_file", "args": {"Path": "b.py"}},
                    {"name": "run_command", "args": {"CommandLine": "ls"}},
                ],
                "content": "Checking now.",
            },
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T02:00:03Z", "content": "file A body"},
            {"step_index": 3, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T02:00:04Z", "content": "file B body"},
        ]
        _write_jsonl(self.log_file, records)

        r1 = self.adapter.scan_all()
        # 1 user + (1 model_call + 1 thinking + 3 tool_calls + 1 assistant) + 2 tool_results = 9 spans
        self.assertEqual(r1["inserted_spans"], 9)

        # Repeat scan must skip unchanged and keep counts identical
        r2 = self.adapter.scan_all()
        self.assertEqual(r2["inserted_spans"], 0)
        self.assertEqual(r2["files_skipped_unchanged"], 1)

        detail = self.storage.get_session_detail("agy_conv-abc")
        assert detail is not None
        spans = detail["turns"][0]["spans"]
        self.assertEqual(len(spans), 9)

        # Verify all 3 tool_calls share the same source_offset and parent_span_id == model_call.span_id
        mc = [s for s in spans if s["kind"] == SpanKind.MODEL_CALL][0]
        tcs = [s for s in spans if s["kind"] == SpanKind.TOOL_CALL]
        trs = [s for s in spans if s["kind"] == SpanKind.TOOL_RESULT]
        self.assertEqual(len(tcs), 3)
        self.assertEqual(len({s["source_offset"] for s in tcs}), 1)
        self.assertEqual(len({s["span_id"] for s in tcs}), 3)
        self.assertTrue(all(s["parent_span_id"] == mc["span_id"] for s in tcs))
        self.assertTrue(all(s["call_id"] == mc["call_id"] for s in tcs))
        self.assertEqual(trs[0]["parent_span_id"], tcs[0]["span_id"])
        self.assertEqual(trs[0]["name"], "read_file")

        # Verify normalized tokens: 2846 + 70616 = 73462
        self.assertEqual(detail["session"]["total_input_tokens"], 73462)
        self.assertAlmostEqual(detail["session"]["cache_hit_ratio"], 70616 / 73462, places=4)

        # Verify source offset traceability
        raw = read_raw_line_at_offset(mc["source_file"], mc["source_offset"])
        self.assertIsNotNone(raw)
        assert raw is not None
        self.assertEqual(json.loads(raw)["step_index"], 1)

    def test_eof_half_line_retries_while_dirty_line_skips_without_blocking(self) -> None:
        """F1.6 #3 (v1.4): EOF incomplete half-line waits; completed malformed line logs error & advances."""
        line0 = json.dumps({"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "Hi"})
        dirty = "{broken json line that already ended with newline"
        line2 = json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T02:00:01Z", "model": "gemini-4", "input_tokens": 100, "cache_read_tokens": 0, "output_tokens": 10, "content": "Ok"})
        half_eof = '{"step_index": 2, "type": "GENERIC", "status": "DO'  # No newline, incomplete

        self.log_file.write_text(f"{line0}\n{dirty}\n{line2}\n{half_eof}", encoding="utf-8")

        res1 = self.adapter.scan_all()
        self.assertEqual(res1["errors_logged"], 1)  # dirty line logged
        # line0 (1 user) + line2 (1 model_call + 1 assistant) = 3 spans; half_eof NOT skipped yet
        self.assertEqual(res1["inserted_spans"], 3)

        cursor1 = self.storage.get_cursor(str(self.log_file.resolve()))
        assert cursor1 is not None
        # Cursor must point right before half_eof
        self.assertEqual(cursor1.byte_offset, len(f"{line0}\n{dirty}\n{line2}\n".encode("utf-8")))

        # Complete the half_eof line now
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write('NE", "content": "completed tool output"}\n')

        res2 = self.adapter.scan_all()
        self.assertEqual(res2["inserted_spans"], 1)
        self.assertEqual(res2["errors_logged"], 0)
        detail = self.storage.get_session_detail("agy_conv-abc")
        assert detail is not None
        self.assertEqual(len(detail["turns"][0]["spans"]), 4)

    def test_file_truncation_marks_stale_and_recovers(self) -> None:
        """F1.6 #2: truncated log marks old evidence stale_source and rescans from offset 0."""
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "Long first message " * 30},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T02:00:01Z", "model": "gemini-4", "input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 20, "content": "Reply"},
        ])
        self.adapter.scan_all()

        # Truncate to a smaller brand-new log
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T03:00:00Z", "content": "Fresh"},
        ])
        res = self.adapter.scan_all()
        self.assertEqual(res["files_reset"], 1)
        self.assertEqual(res["inserted_spans"], 1)

        detail = self.storage.get_session_detail("agy_conv-abc")
        assert detail is not None
        stale_spans = [s for s in detail["turns"][0]["spans"] if s["evidence_status"] == EvidenceStatus.STALE_SOURCE]
        valid_spans = [s for s in detail["turns"][0]["spans"] if s["evidence_status"] == EvidenceStatus.VALID]
        self.assertGreaterEqual(len(stale_spans), 1)
        self.assertEqual(len(valid_spans), 1)

    def test_file_recreation_and_source_deletion_lifecycle(self) -> None:
        """F1.6 #1 & Section 7: recreated file resets & marks stale; deleted file marks session stale_source."""
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "Original A"},
        ])
        self.adapter.scan_all()

        # Recreate file with completely different first line (even larger size)
        self.log_file.unlink()
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T04:00:00Z", "content": "Recreated B with more text"},
        ])
        res = self.adapter.scan_all()
        self.assertEqual(res["files_reset"], 1)

        # Now delete the file completely -> next scan marks evidence stale_source
        self.log_file.unlink()
        res_del = self.adapter.scan_all()
        self.assertGreaterEqual(res_del["stale_spans_marked"], 1)
        detail = self.storage.get_session_detail("agy_conv-abc")
        assert detail is not None
        self.assertEqual(detail["session"]["evidence_status"], EvidenceStatus.STALE_SOURCE)

    def test_same_second_mtime_still_detects_append(self) -> None:
        """F1.6 #6: identical mtime_ns must NOT skip scanning when file size/tail changed."""
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "One"},
        ])
        orig_stat = self.log_file.stat()
        self.adapter.scan_all()

        # Append line and restore exact original mtime_ns
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 1, "type": "GENERIC", "status": "DONE", "content": "Two"}) + "\n")
        os.utime(self.log_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

        res = self.adapter.scan_all()
        self.assertEqual(res["inserted_spans"], 1)

    def test_mid_write_failure_rolls_back_atomically(self) -> None:
        """F1.6 #5: failure mid-commit leaves zero partial spans AND does not advance cursor."""
        _write_jsonl(self.log_file, [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "Atomic"},
        ])
        with self.assertRaises(RuntimeError):
            self.adapter.scan_all(simulate_failure_after_spans=True)

        self.assertIsNone(self.storage.get_cursor(str(self.log_file.resolve())))
        self.assertEqual(self.storage.list_sessions(), [])

        # Subsequent normal scan succeeds cleanly
        res = self.adapter.scan_all()
        self.assertEqual(res["inserted_spans"], 1)

    def test_lazy_hydration_updates_inplace_and_refreshes_ranking(self) -> None:
        """F1.1 / F3.3: lazy loading from transcript_full.jsonl updates span in-place & refreshes Top N."""
        trunc_records = [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T02:00:00Z", "content": "Run"},
            {"step_index": 1, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T02:00:01Z", "content": "medium output " * 100},
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T02:00:02Z", "content": "short preview...", "truncated_fields": ["content"]},
        ]
        full_records = [
            trunc_records[0],
            trunc_records[1],
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T02:00:02Z", "content": "HUGE FULL CONTENT " * 1000},
        ]
        _write_jsonl(self.log_file, trunc_records)
        _write_jsonl(self.full_file, full_records)
        self.adapter.scan_all()

        detail_before = self.storage.get_session_detail("agy_conv-abc")
        assert detail_before is not None
        top_before = detail_before["analysis"]["top_materials"]
        # Before hydration: step 1 (1400B) ranks #1; step 2 (16B, truncated) ranks #2 and marked 部分内容
        self.assertEqual(top_before[0]["step_index"], 1)
        self.assertEqual(top_before[1]["step_index"], 2)
        self.assertTrue(top_before[1]["is_truncated"])
        self.assertEqual(top_before[1]["truncation_label"], "部分内容")
        self.assertIsNone(top_before[1]["estimated_tokens"])

        span_count_before = len(detail_before["turns"][0]["spans"])
        target_span = self.storage.get_span(top_before[1]["span_id"])
        assert target_span is not None

        hydrated = self.adapter.hydrate_span(target_span)
        self.assertIsNotNone(hydrated)

        detail_after = self.storage.get_session_detail("agy_conv-abc")
        assert detail_after is not None
        # In-place update: span count MUST NOT increase!
        self.assertEqual(len(detail_after["turns"][0]["spans"]), span_count_before)
        top_after = detail_after["analysis"]["top_materials"]
        # After hydration: step 2 (18000B) rises to #1 and is no longer truncated!
        self.assertEqual(top_after[0]["step_index"], 2)
        self.assertFalse(top_after[0]["is_truncated"])
        self.assertEqual(top_after[0]["byte_size"], len(("HUGE FULL CONTENT " * 1000).encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
