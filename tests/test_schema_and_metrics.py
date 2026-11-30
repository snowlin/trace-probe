"""Tests for Unified Trace Schema, 3-layer metrics, confidence, and Cache Cliff (PRD v1.4 F7)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adapters.antigravity import AntigravityAdapter
from core.schema import (
    Confidence,
    compute_cache_hit_ratio,
    detect_cache_cliffs,
    estimate_auxiliary_tokens,
)
from core.storage import TraceStorage


class TestSchemaAndMetrics(unittest.TestCase):
    def test_three_layer_metric_reconciliation_no_double_counting(self) -> None:
        """PRD 3.2: 3 model calls (100k, 120k, 140k) => Turn sum=360k, Turn peak=140k, delta=+40k."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_file = tmp_path / "sess1" / ".system_generated" / "logs" / "transcript.jsonl"
            log_file.parent.mkdir(parents=True)
            lines = [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T01:00:00Z", "content": "Analyze context"},
                # Call 1: raw_in=100000, cache=0 => total_in=100000
                {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:00:02Z", "model": "gemini-4", "input_tokens": 100000, "cache_read_tokens": 0, "output_tokens": 500, "tool_calls": [{"name": "read_file", "args": {"Path": "a.py"}}]},
                {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T01:00:03Z", "content": "a" * 2000},
                # Call 2: raw_in=20000, cache=100000 => total_in=120000
                {"step_index": 3, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:00:05Z", "model": "gemini-4", "input_tokens": 20000, "cache_read_tokens": 100000, "output_tokens": 600, "tool_calls": [{"name": "read_file", "args": {"Path": "b.py"}}]},
                {"step_index": 4, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T01:00:06Z", "content": "b" * 5000},
                # Call 3: raw_in=20000, cache=120000 => total_in=140000
                {"step_index": 5, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:00:08Z", "model": "gemini-4", "input_tokens": 20000, "cache_read_tokens": 120000, "output_tokens": 700, "content": "Done."},
            ]
            log_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            storage = TraceStorage(tmp_path / "test.db")
            adapter = AntigravityAdapter(storage, roots=[tmp_path])
            adapter.scan_all()

            detail = storage.get_session_detail("agy_sess1")
            self.assertIsNotNone(detail)
            assert detail is not None
            session = detail["session"]
            turns = detail["turns"]
            self.assertEqual(len(turns), 1)
            t = turns[0]

            # Model call layer
            series = detail["analysis"]["model_call_series"]
            self.assertEqual([pt["input_tokens"] for pt in series], [100000, 120000, 140000])
            self.assertEqual([pt["cache_read_tokens"] for pt in series], [0, 100000, 120000])

            # Turn layer: accumulated sum vs computed peak
            self.assertEqual(t["model_call_count"], 3)
            self.assertEqual(t["input_tokens"], 360000)
            self.assertEqual(t["cache_read_tokens"], 220000)
            self.assertEqual(t["output_tokens"], 1800)
            self.assertEqual(t["peak_context_tokens"], 140000)
            self.assertEqual(t["last_context_tokens"], 140000)
            self.assertEqual(t["context_delta_tokens"], 40000)

            # Session layer
            self.assertEqual(session["total_input_tokens"], 360000)
            self.assertEqual(session["total_cached_tokens"], 220000)
            self.assertEqual(session["total_output_tokens"], 1800)
            self.assertEqual(session["peak_context_tokens"], 140000)

            # Top N materials sorted strictly by measured byte_size DESC
            top = detail["analysis"]["top_materials"]
            self.assertEqual(len(top), 2)
            self.assertEqual(top[0]["byte_size"], 5000)
            self.assertEqual(top[1]["byte_size"], 2000)
            self.assertEqual(top[0]["byte_size_confidence"], Confidence.MEASURED)

    def test_missing_metrics_remain_none_not_zero(self) -> None:
        """PRD Section 7: unavailable fields must remain NULL/unavailable, never coerced to 0."""
        self.assertIsNone(compute_cache_hit_ratio(None, 100))
        self.assertIsNone(compute_cache_hit_ratio(100, None))
        self.assertIsNone(compute_cache_hit_ratio(0, 0))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_file = tmp_path / "sess_miss" / ".system_generated" / "logs" / "transcript.jsonl"
            log_file.parent.mkdir(parents=True)
            lines = [
                {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T01:00:00Z", "content": "Hello"},
                # Missing input_tokens & cache_read_tokens
                {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T01:00:01Z", "model": "gemini-4", "content": "Hi"},
            ]
            log_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            storage = TraceStorage(tmp_path / "test.db")
            AntigravityAdapter(storage, roots=[tmp_path]).scan_all()
            detail = storage.get_session_detail("agy_sess_miss")
            assert detail is not None
            self.assertIsNone(detail["session"]["total_input_tokens"])
            self.assertIsNone(detail["session"]["total_cached_tokens"])
            self.assertIsNone(detail["session"]["cache_hit_ratio"])
            self.assertIsNone(detail["turns"][0]["input_tokens"])
            mc = detail["analysis"]["model_call_series"][0]
            self.assertEqual(mc["input_confidence"], Confidence.UNAVAILABLE)
            self.assertEqual(mc["cache_confidence"], Confidence.UNAVAILABLE)

            overview = storage.get_overview_stats()["runtime_metrics"]
            self.assertIsNone(overview["avg_ttft_ms"])
            self.assertEqual(overview["avg_ttft_confidence"], Confidence.UNAVAILABLE)
            self.assertIsNone(overview["aggregate_cache_hit_ratio"])
            self.assertEqual(overview["aggregate_cache_confidence"], Confidence.UNAVAILABLE)

    def test_cache_cliff_thresholds_and_comparability_v14(self) -> None:
        """PRD v1.4 F3.4/F7:
        - 19pp / 20pp do NOT trigger; 21pp with curr < 80% DOES trigger.
        - Turn 1 0% -> Turn 2 90% does NOT trigger (no special first-turn rule needed).
        - Turn 1 95% -> Turn 2 50% MUST trigger (verifies v1.3 wrong rule was withdrawn).
        - Unavailable or unnormalized cross-provider pairs are skipped.
        """
        # 1. Threshold boundaries: 90% -> 71% (19pp), 90% -> 70% (20pp), 90% -> 69% (21pp), 100% -> 80% (20pp & not <80)
        pts_boundary = [
            {"id": "c1", "label": "C1", "cache_hit_ratio": 0.90, "model": "gemini-4"},
            {"id": "c2", "label": "C2", "cache_hit_ratio": 0.71, "model": "gemini-4"},  # -19pp -> no
            {"id": "c3", "label": "C3", "cache_hit_ratio": 0.90, "model": "gemini-4"},
            {"id": "c4", "label": "C4", "cache_hit_ratio": 0.70, "model": "gemini-4"},  # -20pp (not >20) -> no
            {"id": "c5", "label": "C5", "cache_hit_ratio": 0.90, "model": "gemini-4"},
            {"id": "c6", "label": "C6", "cache_hit_ratio": 0.69, "model": "gemini-4"},  # -21pp & <80 -> YES
            {"id": "c7", "label": "C7", "cache_hit_ratio": 1.00, "model": "gemini-4"},
            {"id": "c8", "label": "C8", "cache_hit_ratio": 0.80, "model": "gemini-4"},  # curr==80% (not <80) -> no
        ]
        cliffs = detect_cache_cliffs(pts_boundary)
        self.assertEqual([c["to_id"] for c in cliffs], ["c6"])

        # 2. First turn 0% -> second turn 90%: rising, must NOT trigger
        pts_cold = [
            {"id": "t1", "label": "T1", "cache_hit_ratio": 0.0, "model": "gemini-4"},
            {"id": "t2", "label": "T2", "cache_hit_ratio": 0.90, "model": "gemini-4"},
        ]
        self.assertEqual(detect_cache_cliffs(pts_cold), [])

        # 3. First turn 95% -> second turn 50%: real cliff on 1->2, MUST trigger!
        pts_first_cliff = [
            {"id": "t1", "label": "T1", "cache_hit_ratio": 0.95, "model": "gemini-4"},
            {"id": "t2", "label": "T2", "cache_hit_ratio": 0.50, "model": "gemini-4"},
        ]
        cliffs_first = detect_cache_cliffs(pts_first_cliff)
        self.assertEqual(len(cliffs_first), 1)
        self.assertEqual(cliffs_first[0]["drop_pp"], 45.0)

        # 4. Unavailable cache ratio skipped
        pts_unavail = [
            {"id": "u1", "label": "U1", "cache_hit_ratio": 0.95, "model": "gemini-4"},
            {"id": "u2", "label": "U2", "cache_hit_ratio": None, "cache_confidence": Confidence.UNAVAILABLE, "model": "gemini-4"},
        ]
        self.assertEqual(detect_cache_cliffs(pts_unavail), [])

        # 5. Unnormalized cross-provider switch skipped
        pts_cross = [
            {"id": "p1", "label": "P1", "cache_hit_ratio": 0.95, "model": "gemini-4", "cache_normalized": False},
            {"id": "p2", "label": "P2", "cache_hit_ratio": 0.40, "model": "claude-4", "cache_normalized": False},
        ]
        self.assertEqual(detect_cache_cliffs(pts_cross), [])

    def test_byte_first_auxiliary_estimator_prefers_omit(self) -> None:
        """PRD v1.4 F3.3: omit token estimate on truncated or base64/binary payloads."""
        tok, conf, _ = estimate_auxiliary_tokens("hello world " * 20, 240, is_truncated=True)
        self.assertIsNone(tok)
        self.assertEqual(conf, Confidence.UNAVAILABLE)

        b64_blob = "QWxhZGRpbjpvcGVuIHNlc2FtZQ==" * 20
        tok2, conf2, _ = estimate_auxiliary_tokens(b64_blob, len(b64_blob), is_truncated=False)
        self.assertIsNone(tok2)
        self.assertEqual(conf2, Confidence.UNAVAILABLE)

        tok3, conf3, _ = estimate_auxiliary_tokens("def foo(): return 42\n" * 10, 210, is_truncated=False)
        self.assertIsNotNone(tok3)
        self.assertEqual(conf3, Confidence.ESTIMATED)


if __name__ == "__main__":
    unittest.main()
