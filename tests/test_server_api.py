"""In-process HTTP handler & routing/security tests (runs without opening TCP sockets)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional, Tuple

from adapters.antigravity import AntigravityAdapter
from core.storage import TraceStorage
from server import TraceProbeApp, TraceProbeHandler


class _DummyServer:
    def __init__(self, app: TraceProbeApp, port: int = 8765) -> None:
        self.app = app
        self.server_address = ("127.0.0.1", port)


class _MockSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, buffering: int = -1):
        if "r" in mode:
            return self._in
        return self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def response_bytes(self) -> bytes:
        return self._out.getvalue()


def _dispatch(
    app: TraceProbeApp,
    method: str,
    path: str,
    body: bytes = b"",
    headers: Optional[Dict[str, str]] = None,
    port: int = 8765,
) -> Tuple[int, Dict[str, str], bytes]:
    hdrs = {"Host": f"127.0.0.1:{port}"}
    if body:
        hdrs["Content-Length"] = str(len(body))
    if headers:
        hdrs.update(headers)
    req_lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
    raw = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + body
    sock = _MockSocket(raw)
    TraceProbeHandler(sock, ("127.0.0.1", 54321), _DummyServer(app, port))  # type: ignore[arg-type]
    resp = sock.response_bytes()
    head_bytes, _, resp_body = resp.partition(b"\r\n\r\n")
    head_lines = head_bytes.decode("iso-8859-1").split("\r\n")
    status_code = int(head_lines[0].split(" ")[1])
    resp_headers: Dict[str, str] = {}
    for ln in head_lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, resp_body


class TestServerApiInProcess(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.storage = TraceStorage(self.root / "api.db")
        log_dir = self.root / "sess-http" / ".system_generated" / "logs"
        log_dir.mkdir(parents=True)
        self.log_file = log_dir / "transcript.jsonl"
        self.full_file = log_dir / "transcript_full.jsonl"

        trunc = [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-30T05:00:00Z", "content": "<USER_REQUEST>Test API</USER_REQUEST>"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-30T05:00:02Z", "model": "gemini-4-neon-high", "input_tokens": 2000, "cache_read_tokens": 18000, "output_tokens": 150, "tool_calls": [{"name": "read_file", "args": {"Path": "x.py"}}]},
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T05:00:03Z", "content": "short...", "truncated_fields": ["content"]},
        ]
        full = [
            trunc[0],
            trunc[1],
            {"step_index": 2, "type": "GENERIC", "status": "DONE", "created_at": "2026-11-30T05:00:03Z", "content": "EXPANDED </script><script>alert(1)</script> " + ("M" * 2000)},
        ]
        self.log_file.write_text("\n".join(json.dumps(x) for x in trunc) + "\n", encoding="utf-8")
        self.full_file.write_text("\n".join(json.dumps(x) for x in full) + "\n", encoding="utf-8")

        self.app = TraceProbeApp(
            storage=self.storage,
            adapters=[AntigravityAdapter(self.storage, roots=[self.root])],
            poll_interval=0.0,
        )
        self.app.scan_once()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_api_routes_and_security_controls(self) -> None:
        # 1. Root UI
        st, hdrs, body = _dispatch(self.app, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"Trace-Probe", body)

        # 2. Overview & sessions
        st, _, body = _dispatch(self.app, "GET", "/api/overview")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["runtime_metrics"]["session_count"], 1)

        st, _, body = _dispatch(self.app, "GET", "/api/sessions?source_type=local_agy")
        self.assertEqual(st, 200)
        sid = json.loads(body)["sessions"][0]["session_id"]

        # 3. Detail + source lookup + hydrate
        st, _, body = _dispatch(self.app, "GET", f"/api/sessions/{sid}")
        self.assertEqual(st, 200)
        detail = json.loads(body)
        top0 = detail["analysis"]["top_materials"][0]
        self.assertTrue(top0["is_truncated"])

        st, _, src_body = _dispatch(self.app, "GET", f"/api/spans/{top0['span_id']}/source")
        self.assertEqual(st, 200)
        self.assertIn("short...", json.loads(src_body)["raw_line"])

        st, _, hyd_body = _dispatch(self.app, "POST", f"/api/spans/{top0['span_id']}/hydrate")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(hyd_body)["span"]["is_truncated"], 0)

        # 4. Export estimate & HTML download
        st, _, est_body = _dispatch(self.app, "GET", f"/api/sessions/{sid}/export-estimate?redact=1")
        self.assertEqual(st, 200)
        self.assertIn("estimated_bytes", json.loads(est_body))

        st, hdrs, exp_body = _dispatch(self.app, "GET", f"/api/sessions/{sid}/export?redact=1")
        self.assertEqual(st, 200)
        self.assertIn("attachment;", hdrs.get("content-disposition", ""))
        self.assertNotIn(b"<script>alert(1)</script>", exp_body)
        self.assertIn(b"EXPANDED", exp_body)

        # 5. Security: forged Host and cross-origin POST rejected with 403
        st, _, _ = _dispatch(self.app, "GET", "/api/sessions", headers={"Host": "evil.example:8765"})
        self.assertEqual(st, 403)
        st, _, _ = _dispatch(
            self.app,
            "POST",
            "/api/scan",
            b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        self.assertEqual(st, 403)

        # 6. Unconfirmed rescan returns 409 warning
        st, _, _ = _dispatch(
            self.app,
            "POST",
            "/api/scan",
            json.dumps({"rescan": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 409)

        # 7. Delete session -> normal scan does not re-import
        st, _, del_body = _dispatch(self.app, "DELETE", f"/api/sessions/{sid}?vacuum=1")
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(del_body)["cursor_preserved"])
        _dispatch(self.app, "POST", "/api/scan", b"{}", headers={"Content-Type": "application/json"})
        st, _, list_body = _dispatch(self.app, "GET", "/api/sessions")
        self.assertEqual(json.loads(list_body)["sessions"], [])


if __name__ == "__main__":
    unittest.main()
