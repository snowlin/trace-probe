"""Real Antigravity log verification & >50MB large-log incremental benchmark (PRD v1.4 F1.5/Section 7)."""
from __future__ import annotations

import json
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from adapters.antigravity import AntigravityAdapter
from adapters.base import read_raw_line_at_offset
from core.exporter import export_session_html
from core.storage import TraceStorage

# Phase 1 performance baselines (verified on local Apple Silicon / Python 3.9 stdlib)
# - Unchanged poll on >50MB file: < 50 ms, peak memory < 10 MB
# - Incremental append (5 lines x 50KB) on >50MB file: < 500 ms, peak memory < 25 MB
BENCH_UNCHANGED_MAX_MS = 50.0
BENCH_INC_APPEND_MAX_MS = 500.0
BENCH_INC_PEAK_MEM_MB = 25.0


class TestRealLogAndBenchmark(unittest.TestCase):
    def test_large_50mb_log_incremental_append_baseline(self) -> None:
        """PRD F1.5 & Section 7: >50MB log continuous append memory & scan latency within baseline."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            big_dir = tmp_p / "big-conv" / ".system_generated" / "logs"
            big_dir.mkdir(parents=True)
            big_log = big_dir / "transcript.jsonl"
            chunk = "A" * 50000
            with open(big_log, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "status": "DONE",
                            "created_at": "2026-11-30T01:00:00Z",
                            "content": "Big benchmark",
                        }
                    )
                    + "\n"
                )
                for i in range(1, 1060):
                    fh.write(
                        json.dumps(
                            {
                                "step_index": i,
                                "type": "GENERIC",
                                "status": "DONE",
                                "created_at": "2026-11-30T01:00:01Z",
                                "content": chunk,
                            }
                        )
                        + "\n"
                    )
            size_mb = big_log.stat().st_size / (1024 * 1024)
            self.assertGreater(size_mb, 50.0)

            storage = TraceStorage(tmp_p / "big.db")
            adapter = AntigravityAdapter(storage, roots=[tmp_p])

            tracemalloc.start()
            t0 = time.perf_counter()
            r_init = adapter.scan_all()
            init_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_init = tracemalloc.get_traced_memory()
            self.assertEqual(r_init["inserted_spans"], 1060)

            # Append 5 new 50KB records onto the >50MB file
            with open(big_log, "a", encoding="utf-8") as fh:
                for i in range(1060, 1065):
                    fh.write(
                        json.dumps(
                            {
                                "step_index": i,
                                "type": "GENERIC",
                                "status": "DONE",
                                "created_at": "2026-11-30T01:00:02Z",
                                "content": chunk,
                            }
                        )
                        + "\n"
                    )
            tracemalloc.reset_peak()
            t1 = time.perf_counter()
            r_inc = adapter.scan_all()
            inc_ms = (time.perf_counter() - t1) * 1000.0
            _, peak_inc = tracemalloc.get_traced_memory()
            self.assertEqual(r_inc["inserted_spans"], 5)

            # Unchanged poll on >50MB file
            tracemalloc.reset_peak()
            t2 = time.perf_counter()
            r_skip = adapter.scan_all()
            skip_ms = (time.perf_counter() - t2) * 1000.0
            _, peak_skip = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(r_skip["files_skipped_unchanged"], 1)
            self.assertLess(skip_ms, BENCH_UNCHANGED_MAX_MS)
            self.assertLess(inc_ms, BENCH_INC_APPEND_MAX_MS)
            self.assertLess(peak_inc / (1024 * 1024), BENCH_INC_PEAK_MEM_MB)

            print(
                f"\n[BENCHMARK >50MB ({size_mb:.1f} MB)] "
                f"init={init_ms:.1f}ms (peak={peak_init/1024/1024:.2f}MB) | "
                f"inc_5={inc_ms:.1f}ms (peak={peak_inc/1024/1024:.2f}MB) | "
                f"unchanged_poll={skip_ms:.2f}ms (peak={peak_skip/1024/1024:.2f}MB)"
            )

    def test_real_local_antigravity_transcript_if_accessible(self) -> None:
        """Verify ingestion, traceability, Cache Cliff, hydration, and export against real local log."""
        candidates = sorted(
            Path.home().glob(".gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl")
        )
        # Fallback to current conversation log if sibling listing is restricted
        fallback = Path(
            "/Users/snowlin/.gemini/antigravity/brain/"
            "5194e5d6-d454-4b7e-b43f-0d161b983474/.system_generated/logs/transcript.jsonl"
        )
        if not candidates and fallback.is_file():
            candidates = [fallback]
        if not candidates:
            self.skipTest("No accessible local Antigravity transcript.jsonl found")

        real_log = candidates[0]
        with tempfile.TemporaryDirectory() as tmp:
            storage = TraceStorage(Path(tmp) / "real.db")
            adapter = AntigravityAdapter(storage, roots=[], explicit_files=[real_log])

            t0 = time.perf_counter()
            r1 = adapter.scan_all()
            scan_ms = (time.perf_counter() - t0) * 1000.0
            r2 = adapter.scan_all()

            self.assertGreater(r1["inserted_spans"], 0)
            self.assertEqual(r1["errors_logged"], 0)
            self.assertEqual(r2["inserted_spans"], 0)

            sessions = storage.list_sessions()
            self.assertEqual(len(sessions), 1)
            detail = storage.get_session_detail(sessions[0]["session_id"])
            assert detail is not None
            s = detail["session"]
            an = detail["analysis"]

            # Verify source offset traceability for every Top N material
            for m in an["top_materials"]:
                raw = read_raw_line_at_offset(m["source_file"], m["source_offset"])
                self.assertIsNotNone(raw)
                assert raw is not None
                self.assertEqual(json.loads(raw)["step_index"], m["step_index"])

            # Verify hydration on a truncated span if present
            hydrated_msg = "none"
            trunc_items = [m for m in an["top_materials"] if m["is_truncated"]]
            if trunc_items:
                sp = storage.get_span(trunc_items[0]["span_id"])
                assert sp is not None
                before_b = sp["byte_size"]
                upd = adapter.hydrate_span(sp)
                self.assertIsNotNone(upd)
                assert upd is not None
                self.assertEqual(upd["is_truncated"], 0)
                self.assertGreaterEqual(upd["byte_size"], before_b)
                hydrated_msg = f"step={sp['step_index']} {before_b}B->{upd['byte_size']}B"

            # Verify redacted HTML snapshot export (check template script outside untrusted JSON data block)
            html_doc, meta = export_session_html(detail, redact=True)
            self.assertGreater(meta["html_bytes"], 5000)
            template_only = html_doc.split('<script id="trace-probe-data"', 1)[0] + html_doc.split("</script>", 1)[1]
            self.assertNotIn("innerHTML", template_only)

            ratio_str = f"{s['cache_hit_ratio']*100:.1f}%" if s["cache_hit_ratio"] is not None else "unavailable"
            print(
                f"\n[REAL LOG] file={real_log.name} scan={scan_ms:.1f}ms "
                f"spans={r1['inserted_spans']} turns={len(detail['turns'])} "
                f"calls={len(an['model_call_series'])} total_in={s['total_input_tokens']} "
                f"peak_ctx={s['peak_context_tokens']} cache={ratio_str} "
                f"cliffs={len(an['cache_cliffs'])} hydrated=({hydrated_msg}) "
                f"export_bytes={meta['html_bytes']}"
            )


if __name__ == "__main__":
    unittest.main()
