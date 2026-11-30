"""Tests for F4 redaction, \\u003c XSS-safe HTML export, F5 deletion/VACUUM, and Host/Origin security."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from adapters.antigravity import AntigravityAdapter
from core.exporter import EXPORT_SIZE_WARN_BYTES, estimate_export_size, export_session_html
from core.redactor import Redactor, filter_allowed_headers
from core.sanitizer import safe_inline_json
from core.storage import TraceStorage
from server import is_allowed_host_header, is_allowed_origin_header, validate_bind_host


class TestSecurityAndExport(unittest.TestCase):
    def test_redactor_credentials_and_localized_pii(self) -> None:
        r = Redactor()
        # Valid GB 11643-1999 checksum ID: 11010519491231002X
        # Valid Luhn bank card: 6222021234567890127 (let's verify via known Luhn 6222021001123456789 -> compute exact)
        # Luhn-valid 16-digit Visa test number: 4532015112830366
        sample = (
            "key=sk-proj-AbCdEfGhIjKlMnOpQrStUv1234\n"
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
            "Cookie: sessionid=supersecretcookie123\n"
            "email: alice.chen@example.com\n"
            "path: /Users/snowlin/Documents/secret.txt and C:\\Users\\snowlin\\a.env\n"
            "mobile: 13812345678\n"
            "cn_id: 11010519491231002X\n"
            "bank: 4532015112830366\n"
            "safe_timestamp: 170000000012345678\n"
        )
        redacted = r.redact_text(sample)
        self.assertNotIn("sk-proj-AbCdEfGhIjKlMnOpQrStUv1234", redacted)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", redacted)
        self.assertNotIn("supersecretcookie123", redacted)
        self.assertNotIn("alice.chen@example.com", redacted)
        self.assertNotIn("/Users/snowlin/", redacted)
        self.assertNotIn("C:\\Users\\snowlin\\", redacted)
        self.assertNotIn("13812345678", redacted)
        self.assertIn("138****5678", redacted)
        self.assertNotIn("11010519491231002X", redacted)
        self.assertNotIn("4532015112830366", redacted)
        # Non-PII 18-digit number (invalid ID & Luhn) must stay untouched
        self.assertIn("170000000012345678", redacted)

    def test_header_whitelist_drops_credentials(self) -> None:
        filtered = filter_allowed_headers({
            "Authorization": "Bearer secret",
            "Cookie": "sid=123",
            "X-Api-Key": "sk-123",
            "Content-Type": "text/event-stream",
            "X-Request-Id": "req-42",
        })
        self.assertEqual(filtered, {"content-type": "text/event-stream", "x-request-id": "req-42"})

    def test_inline_json_xss_breakout_and_byte_exact_roundtrip(self) -> None:
        """PRD v1.4 F4.2: all 4 verification requirements for \\u003c serialization."""
        malicious_payload = (
            "Normal <div>HTML</div> & code: if (a < b) { return c; }\n"
            "Breakout attempt: </script><script>window.__pwned=1;alert('xss')</script>\n"
            "Comment breakout: <!-- hidden -->\n"
            "Unicode: 中文测试 🚀 \u2028 line-sep"
        )
        encoded = safe_inline_json({"text": malicious_payload})
        # Must NOT contain raw '<' anywhere (so </script>, <script>, <!-- are impossible)
        self.assertNotIn("<", encoded)
        self.assertNotIn("</script>", encoded.lower())
        # Standard JSON.parse equivalent recovers byte-for-byte identical content
        decoded = json.loads(encoded)
        self.assertEqual(decoded["text"], malicious_payload)

        # Full HTML export verification
        detail = {
            "session": {
                "session_id": "xss_test",
                "source_type": "local_agy",
                "title": "</script><img src=x onerror=alert(1)>",
                "model": "gemini-4",
                "total_input_tokens": 100,
                "total_cached_tokens": 50,
                "total_output_tokens": 20,
                "peak_context_tokens": 100,
                "cache_hit_ratio": 0.5,
                "evidence_status": "valid",
                "capability_profile": {"fields": {"input_tokens": "measured"}},
            },
            "turns": [
                {
                    "turn_id": "t1",
                    "turn_index": 1,
                    "model_call_count": 1,
                    "input_tokens": 100,
                    "peak_context_tokens": 100,
                    "spans": [
                        {
                            "span_id": "sp1",
                            "kind": "tool_result",
                            "name": "read_file",
                            "step_index": 1,
                            "byte_size": len(malicious_payload.encode("utf-8")),
                            "is_truncated": False,
                            "payload": {"content": malicious_payload},
                            "payload_json": json.dumps({"content": malicious_payload}),
                        }
                    ],
                }
            ],
            "analysis": {"top_materials": [], "cache_cliffs": [], "model_call_series": []},
        }
        html_doc, _ = export_session_html(detail, redact=False)
        self.assertNotIn("innerHTML", html_doc)

        # Extract the embedded JSON script block exactly as an HTML parser would
        m = re.search(
            r'<script id="trace-probe-data" type="application/json">(.*?)</script>',
            html_doc,
            re.DOTALL,
        )
        self.assertIsNotNone(m)
        assert m is not None
        embedded_json = m.group(1)
        self.assertNotIn("<", embedded_json)
        parsed = json.loads(embedded_json)
        restored = parsed["trace"]["turns"][0]["spans"][0]["payload"]["content"]
        self.assertEqual(restored, malicious_payload)

        # Size estimation & summary stripping
        est = estimate_export_size(detail, redact=True)
        self.assertEqual(est["warn_threshold_bytes"], EXPORT_SIZE_WARN_BYTES)
        self.assertFalse(est["exceeds_warn_threshold"])

    def test_deletion_cursor_preservation_and_vacuum_shrink(self) -> None:
        """PRD v1.4 F5 & Section 7: delete does not re-import on normal scan; VACUUM shrinks DB."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "traces.db"
            log_file = root / "sess_big" / ".system_generated" / "logs" / "transcript.jsonl"
            log_file.parent.mkdir(parents=True)
            big_text = "X" * 300_000
            log_file.write_text(
                "\n".join([
                    json.dumps({"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T01:00:00Z", "content": "Big test"}),
                    json.dumps({"step_index": 1, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T01:00:01Z", "content": big_text}),
                ]) + "\n",
                encoding="utf-8",
            )
            storage = TraceStorage(db_path)
            adapter = AntigravityAdapter(storage, roots=[root])
            adapter.scan_all()
            size_before = db_path.stat().st_size

            # Purge large payloads with VACUUM -> DB must actually shrink while preserving metadata & byte_size
            purge_res = storage.purge_large_payloads(min_bytes=100_000, vacuum=True)
            self.assertEqual(purge_res["purged_spans"], 1)
            self.assertTrue(purge_res["vacuum_executed"])
            size_after_purge = db_path.stat().st_size
            self.assertLess(size_after_purge, size_before)

            detail = storage.get_session_detail("agy_sess_big")
            assert detail is not None
            tr_span = [s for s in detail["turns"][0]["spans"] if s["kind"] == "tool_result"][0]
            self.assertEqual(tr_span["byte_size"], 300_000)
            self.assertTrue(tr_span["payload"].get("purged"))

            # Delete local session copy -> host file intact, normal scan MUST NOT re-import!
            del_res = storage.delete_session("agy_sess_big", vacuum=True)
            self.assertEqual(del_res["deleted_sessions"], 1)
            self.assertTrue(log_file.exists())
            self.assertEqual(storage.list_sessions(), [])

            rescan_normal = adapter.scan_all()
            self.assertEqual(rescan_normal["inserted_spans"], 0)
            self.assertEqual(storage.list_sessions(), [])

            # Explicit reset_cursors_for_rescan DOES re-import
            storage.reset_cursors_for_rescan()
            rescan_explicit = adapter.scan_all()
            self.assertEqual(rescan_explicit["inserted_spans"], 2)
            self.assertEqual(len(storage.list_sessions()), 1)

    def test_network_security_guards(self) -> None:
        self.assertEqual(validate_bind_host("127.0.0.1"), "127.0.0.1")
        with self.assertRaises(ValueError):
            validate_bind_host("0.0.0.0")
        with self.assertRaises(ValueError):
            validate_bind_host("192.168.1.5")

        self.assertTrue(is_allowed_host_header("127.0.0.1:8765", 8765))
        self.assertFalse(is_allowed_host_header("evil.com:8765", 8765))
        self.assertTrue(is_allowed_origin_header("http://127.0.0.1:8765", 8765))
        self.assertTrue(is_allowed_origin_header("chrome-extension://abcdef", 8765))
        self.assertFalse(is_allowed_origin_header("https://evil.example", 8765))


if __name__ == "__main__":
    unittest.main()
