"""End-to-end integration tests: real filesystem mutations + live ThreadingHTTPServer (PRD v1.4 Section 5.2)."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from server import create_server


class TestE2EFilesystemAndServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "e2e.db"
        self.log_dir = self.root / "live-conv" / ".system_generated" / "logs"
        self.log_dir.mkdir(parents=True)
        self.log_file = self.log_dir / "transcript.jsonl"
        self.full_file = self.log_dir / "transcript_full.jsonl"

        self._write_initial()
        self.srv = create_server(
            host="127.0.0.1",
            port=0,  # OS assigns free loopback port
            db_path=self.db_path,
            agy_roots=[self.root],
            codex_roots=[],
            workbuddy_roots=[],
            codearts_dbs=[],
            poll_interval=0.0,
            initial_scan=True,
        )
        self.port = self.srv.server_address[1]
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self._thread.join(timeout=2.0)
        self._tmp.cleanup()

    def _write_initial(self) -> None:
        trunc = [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T05:00:00Z", "content": "<USER_REQUEST>Inspect repo</USER_REQUEST>"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T05:00:02Z", "model": "gemini-4-neon-high", "input_tokens": 5000, "cache_read_tokens": 45000, "output_tokens": 300, "tool_calls": [{"name": "read_file", "args": {"Path": "README.md"}}]},
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T05:00:03Z", "content": "preview...", "truncated_fields": ["content"]},
        ]
        full = [
            trunc[0],
            trunc[1],
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T05:00:03Z", "content": "FULL CONTENT </script><script>alert(1)</script> " + ("Z" * 4000)},
        ]
        self.log_file.write_text("\n".join(json.dumps(x) for x in trunc) + "\n", encoding="utf-8")
        self.full_file.write_text("\n".join(json.dumps(x) for x in full) + "\n", encoding="utf-8")

    def _request(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: dict | None = None,
    ) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        req_headers = {"Host": f"127.0.0.1:{self.port}"}
        if headers:
            req_headers.update(headers)
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        status = resp.status
        conn.close()
        return status, data

    def test_full_http_lifecycle_and_security_guards(self) -> None:
        # 1. Serve UI
        st, body = self._request("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"Trace-Probe", body)

        # 2. Overview & sessions list
        st, body = self._request("GET", "/api/sessions")
        self.assertEqual(st, 200)
        sessions = json.loads(body)["sessions"]
        self.assertEqual(len(sessions), 1)
        sid = sessions[0]["session_id"]

        # 3. Session detail & source line lookup & lazy hydration
        st, body = self._request("GET", f"/api/sessions/{sid}")
        self.assertEqual(st, 200)
        detail = json.loads(body)
        top0 = detail["analysis"]["top_materials"][0]
        self.assertTrue(top0["is_truncated"])

        st, src_body = self._request("GET", f"/api/spans/{top0['span_id']}/source")
        self.assertEqual(st, 200)
        src_data = json.loads(src_body)
        self.assertTrue(src_data["available"])
        self.assertIn("preview...", src_data["raw_line"])

        st, hyd_body = self._request("POST", f"/api/spans/{top0['span_id']}/hydrate")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(hyd_body)["span"]["is_truncated"], 0)

        # 4. Append a Cache Cliff model call on real disk & trigger incremental scan
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-11-30T05:00:05Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 52000,
                "cache_read_tokens": 0,
                "output_tokens": 200,
                "content": "Finished.",
            }) + "\n")
        st, scan_body = self._request("POST", "/api/scan", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(scan_body)["adapters"][0]["inserted_spans"], 2)

        st, detail_body2 = self._request("GET", f"/api/sessions/{sid}")
        detail2 = json.loads(detail_body2)
        self.assertEqual(len(detail2["analysis"]["cache_cliffs"]), 1)

        # 5. Export HTML snapshot and verify safe \u003c escaping
        st, html_bytes = self._request("GET", f"/api/sessions/{sid}/export?redact=1")
        self.assertEqual(st, 200)
        html_text = html_bytes.decode("utf-8")
        self.assertIn("FULL CONTENT", html_text)
        self.assertNotIn("<script>alert(1)</script>", html_text)

        # 6. Cross-origin mutating request MUST be blocked with 403
        st, _ = self._request(
            "POST",
            "/api/scan",
            b"{}",
            {"Content-Type": "application/json", "Origin": "https://attacker.example"},
        )
        self.assertEqual(st, 403)

        # 7. Unconfirmed full rescan returns 409 warning (F5)
        st, _ = self._request(
            "POST",
            "/api/scan",
            json.dumps({"rescan": True}).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        self.assertEqual(st, 409)

        # 8. Delete session -> normal scan does NOT re-import
        st, del_body = self._request("DELETE", f"/api/sessions/{sid}?vacuum=1")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(del_body)["cursor_preserved"])
        self._request("POST", "/api/scan", b"{}", {"Content-Type": "application/json"})
        st, list_body = self._request("GET", "/api/sessions")
        self.assertEqual(json.loads(list_body)["sessions"], [])


if __name__ == "__main__":
    unittest.main()
