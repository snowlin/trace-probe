"""Tests for /api/ingest web real-time layer, F2.5 capability boundaries, and dual metrics."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.schema import Confidence
from core.storage import TraceStorage
from server import TraceProbeApp
from tests.test_server_api import _dispatch


class TestWebIngestApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = TraceStorage(self.root / "web.db")
        self.app = TraceProbeApp(storage=self.storage, adapters=[], poll_interval=0.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_web_ingest_idempotent_headers_stripped_and_unavailable_not_zero(self) -> None:
        payload = {
            "runtime_metrics_delta": {
                "captured_requests": 12,
                "excluded_noise_requests": 11,
                "valid_sessions_parsed": 1,
                "parse_errors": 0,
                "degraded_cancellations": 1,
            },
            "events": [
                {
                    "source_type": "web_chatgpt",
                    "session_id": "conv-web-1",
                    "request_id": "req_001",
                    "turn_index": 1,
                    "url": "https://chatgpt.com/backend-api/conversation",
                    "title": "ChatGPT Web Test",
                    "model": "gpt-4o",
                    "user_input": "Explain ReadableStream.tee()",
                    "assistant_output": "ReadableStream.tee() splits a stream into two branches.",
                    "ttft_ms": 420.5,
                    "duration_ms": 1850.0,
                    "chunk_count": 18,
                    "degraded": False,
                    "started_at": "2026-11-30T07:00:00Z",
                    "ended_at": "2026-11-30T07:00:02Z",
                    "response_headers": {
                        "Content-Type": "text/event-stream",
                        "Authorization": "Bearer secret-must-be-dropped",
                        "Set-Cookie": "sid=secret-cookie",
                    },
                }
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Origin": "chrome-extension://abcdefghijklmnop",
        }
        st, _, resp = _dispatch(self.app, "POST", "/api/ingest", body, headers=headers)
        self.assertEqual(st, 200)
        res = json.loads(resp)
        self.assertEqual(res["accepted_events"], 1)
        self.assertEqual(res["inserted_spans"], 3)

        # Idempotent retry inserts 0 duplicate spans
        st2, _, resp2 = _dispatch(self.app, "POST", "/api/ingest", body, headers=headers)
        self.assertEqual(st2, 200)
        self.assertEqual(json.loads(resp2)["inserted_spans"], 0)

        # Verify F2.5 capability boundaries: tokens & cache_hit_ratio MUST be NULL/unavailable (NEVER 0)
        sid = res["sessions"][0]
        detail = self.storage.get_session_detail(sid)
        assert detail is not None
        self.assertIsNone(detail["session"]["total_input_tokens"])
        self.assertIsNone(detail["session"]["total_cached_tokens"])
        self.assertIsNone(detail["session"]["cache_hit_ratio"])
        self.assertEqual(detail["turns"][0]["ttft_ms"], 420.5)
        cap_fields = detail["session"]["capability_profile"]["fields"]
        self.assertEqual(cap_fields["input_tokens"], Confidence.UNAVAILABLE)
        self.assertEqual(cap_fields["cache_hit_ratio"], Confidence.UNAVAILABLE)
        self.assertEqual(cap_fields["ttft_ms"], Confidence.MEASURED)

        # Verify sensitive headers stripped
        sse_span = [s for s in detail["turns"][0]["spans"] if s["kind"] == "sse_meta"][0]
        self.assertEqual(sse_span["payload"]["response_headers"], {"content-type": "text/event-stream"})

        # Verify overview separates real-time web metrics from offline eval metrics
        st3, _, ov_body = _dispatch(self.app, "GET", "/api/overview")
        self.assertEqual(st3, 200)
        ov = json.loads(ov_body)
        self.assertEqual(ov["web_runtime_metrics"]["captured_requests"], 24)
        self.assertEqual(ov["web_runtime_metrics"]["excluded_noise_requests"], 22)
        self.assertEqual(ov["offline_eval_metrics"]["status"], "pending_human_annotation")
        self.assertIsNone(ov["offline_eval_metrics"]["precision"])
        self.assertIsNone(ov["offline_eval_metrics"]["recall"])

        # Cross-site evil Origin rejected with 403
        st4, _, _ = _dispatch(
            self.app,
            "POST",
            "/api/ingest",
            body,
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        self.assertEqual(st4, 403)


if __name__ == "__main__":
    unittest.main()
