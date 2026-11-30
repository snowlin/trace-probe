#!/usr/bin/env python3
"""Trace-Probe local server (pure Python stdlib ThreadingHTTPServer, PRD v1.4 Section 5)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from adapters.antigravity import AntigravityAdapter
from adapters.base import BaseLogAdapter, read_raw_line_at_offset
from adapters.codearts import CodeArtsAdapter
from adapters.codex import CodexAdapter
from adapters.workbuddy import WorkBuddyAdapter
from core.exporter import estimate_export_size, export_session_html
from core.ingest import ingest_web_payload
from core.storage import DEFAULT_DB_PATH, TraceStorage

ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024  # 2 MB cap on control API JSON payloads


def validate_bind_host(host: str) -> str:
    """Enforce loopback-only binding; refuse 0.0.0.0 or external interfaces (PRD F5)."""
    if host not in ALLOWED_BIND_HOSTS:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r}. Trace-Probe only allows 127.0.0.1 / localhost."
        )
    return "127.0.0.1"


def is_allowed_host_header(host_header: str, port: int) -> bool:
    if not host_header:
        return False
    h = host_header.strip().lower()
    allowed = {
        "127.0.0.1",
        "localhost",
        f"127.0.0.1:{port}",
        f"localhost:{port}",
    }
    return h in allowed


def is_allowed_origin_header(origin_header: Optional[str], port: int) -> bool:
    """Check Origin allowlist on mutating endpoints (PRD F5)."""
    if not origin_header:
        return True  # Same-origin or direct local curl/CLI requests without Origin
    o = origin_header.strip().lower()
    allowed = {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        "http://127.0.0.1",
        "http://localhost",
    }
    if o in allowed:
        return True
    if o.startswith("chrome-extension://"):
        return True
    return False


class TraceProbeApp:
    """Application container wiring TraceStorage, registered local adapters, and poller."""

    def __init__(
        self,
        storage: TraceStorage,
        adapters: Optional[Sequence[BaseLogAdapter]] = None,
        poll_interval: float = 2.0,
    ) -> None:
        self.storage = storage
        self.adapters: List[BaseLogAdapter] = list(adapters) if adapters is not None else [
            AntigravityAdapter(storage)
        ]
        self.adapter_map: Dict[str, BaseLogAdapter] = {a.adapter_type: a for a in self.adapters}
        self.poll_interval = max(0.0, float(poll_interval))
        self._scan_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._poller_thread: Optional[threading.Thread] = None
        self.last_scan_summary: Dict[str, Any] = {}

    def scan_once(self) -> Dict[str, Any]:
        with self._scan_lock:
            results = []
            for adapter in self.adapters:
                results.append(adapter.scan_all())
            summary = {
                "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "adapters": results,
            }
            self.last_scan_summary = summary
            return summary

    def hydrate_span(self, span_id: str) -> Optional[Dict[str, Any]]:
        span = self.storage.get_span(span_id)
        if span is None:
            return None
        for adapter in self.adapters:
            updated = adapter.hydrate_span(span)
            if updated is not None:
                return updated
        return None

    def start_poller(self) -> None:
        if self.poll_interval <= 0:
            return
        if self._poller_thread is not None and self._poller_thread.is_alive():
            return

        def _loop() -> None:
            while not self._stop_event.wait(self.poll_interval):
                try:
                    self.scan_once()
                except Exception as exc:
                    sys.stderr.write(f"[trace-probe] background scan error: {exc}\n")

        self._poller_thread = threading.Thread(
            target=_loop,
            name="trace-probe-poller",
            daemon=True,
        )
        self._poller_thread.start()

    def stop_poller(self) -> None:
        self._stop_event.set()
        if self._poller_thread is not None:
            self._poller_thread.join(timeout=2.0)


class TraceProbeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple, app: TraceProbeApp) -> None:
        self.app = app
        super().__init__(server_address, TraceProbeHandler)


class TraceProbeHandler(BaseHTTPRequestHandler):
    server: TraceProbeHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet concise logs to stderr
        sys.stderr.write("[http] " + (format % args) + "\n")

    def _port(self) -> int:
        return int(self.server.server_address[1])

    def _check_security(self, mutating: bool = False) -> bool:
        host = self.headers.get("Host", "")
        if not is_allowed_host_header(host, self._port()):
            self._send_json({"error": "Forbidden Host header"}, HTTPStatus.FORBIDDEN)
            return False
        if mutating:
            origin = self.headers.get("Origin")
            if not is_allowed_origin_header(origin, self._port()):
                self._send_json({"error": "Forbidden Origin header"}, HTTPStatus.FORBIDDEN)
                return False
        return True

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            raise ValueError("Invalid Content-Length")
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            raise ValueError("Request body exceeds maximum allowed size")
        if length == 0:
            return {}
        data = self.rfile.read(length)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _send_json(self, obj: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(
        self,
        html_text: str,
        status: HTTPStatus = HTTPStatus.OK,
        download_filename: Optional[str] = None,
    ) -> None:
        body = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if download_filename:
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{download_filename}"',
            )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._check_security(mutating=False):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.is_file():
                self._send_json({"error": "web/index.html not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_html(index_file.read_text(encoding="utf-8"))
            return

        if path == "/api/overview":
            data = self.server.app.storage.get_overview_stats()
            data["last_scan_summary"] = self.server.app.last_scan_summary
            self._send_json(data)
            return

        if path == "/api/sessions":
            source_type = _qs_first(qs, "source_type")
            model = _qs_first(qs, "model")
            since = _qs_first(qs, "since")
            until = _qs_first(qs, "until")
            limit = _qs_int(qs, "limit", 200, min_val=1, max_val=1000)
            sessions = self.server.app.storage.list_sessions(
                source_type=source_type,
                model=model,
                since=since,
                until=until,
                limit=limit,
            )
            self._send_json({"sessions": sessions})
            return

        # /api/sessions/<id>/export-estimate
        if path.startswith("/api/sessions/") and path.endswith("/export-estimate"):
            sid = unquote(path[len("/api/sessions/") : -len("/export-estimate")])
            detail = self.server.app.storage.get_session_detail(sid)
            if detail is None:
                self._send_json({"error": "Session not found"}, HTTPStatus.NOT_FOUND)
                return
            redact = _qs_first(qs, "redact", "1") != "0"
            self._send_json(estimate_export_size(detail, redact=redact))
            return

        # /api/sessions/<id>/export
        if path.startswith("/api/sessions/") and path.endswith("/export"):
            sid = unquote(path[len("/api/sessions/") : -len("/export")])
            detail = self.server.app.storage.get_session_detail(sid)
            if detail is None:
                self._send_json({"error": "Session not found"}, HTTPStatus.NOT_FOUND)
                return
            redact = _qs_first(qs, "redact", "1") != "0"
            summary = _qs_first(qs, "summary", "0") == "1"
            html_doc, _meta = export_session_html(detail, redact=redact, summary_only=summary)
            safe_name = "".join(c for c in sid if c.isalnum() or c in ("-", "_"))[:64] or "snapshot"
            self._send_html(html_doc, download_filename=f"trace-probe-{safe_name}.html")
            return

        # /api/sessions/<id>
        if path.startswith("/api/sessions/"):
            sid = unquote(path[len("/api/sessions/") :])
            if "/" in sid or not sid:
                self._send_json({"error": "Invalid session_id"}, HTTPStatus.BAD_REQUEST)
                return
            top_n = _qs_int(qs, "top_n", 5, min_val=1, max_val=50)
            cliff_drop = _qs_float(qs, "cliff_drop_pp", 20.0)
            cliff_ceil = _qs_float(qs, "cliff_ceiling_pct", 80.0)
            detail = self.server.app.storage.get_session_detail(
                sid,
                top_n=top_n,
                cliff_drop_pp=cliff_drop,
                cliff_ceiling_pct=cliff_ceil,
            )
            if detail is None:
                self._send_json({"error": "Session not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(detail)
            return

        # /api/spans/<span_id>/source
        if path.startswith("/api/spans/") and path.endswith("/source"):
            span_id = unquote(path[len("/api/spans/") : -len("/source")])
            span = self.server.app.storage.get_span(span_id)
            if span is None:
                self._send_json({"error": "Span not found"}, HTTPStatus.NOT_FOUND)
                return
            raw_line = read_raw_line_at_offset(span["source_file"], int(span["source_offset"]))
            self._send_json({
                "span_id": span_id,
                "source_file": span["source_file"],
                "source_offset": span["source_offset"],
                "source_line": span["source_line"],
                "evidence_status": span["evidence_status"],
                "available": raw_line is not None,
                "raw_line": raw_line,
            })
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._check_security(mutating=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/ingest":
            try:
                res = ingest_web_payload(self.server.app.storage, body)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(res, HTTPStatus.OK)
            return

        if path == "/api/scan":
            if body.get("rescan"):
                if not body.get("confirmed"):
                    self._send_json(
                        {
                            "error": "重新全量扫描可能重新导入此前删除的历史会话，需携带 confirmed=true 显式确认。",
                            "requires_confirmation": True,
                        },
                        HTTPStatus.CONFLICT,
                    )
                    return
                self.server.app.storage.reset_cursors_for_rescan()
            summary = self.server.app.scan_once()
            self._send_json(summary)
            return

        if path.startswith("/api/spans/") and path.endswith("/hydrate"):
            span_id = unquote(path[len("/api/spans/") : -len("/hydrate")])
            updated = self.server.app.hydrate_span(span_id)
            if updated is None:
                self._send_json(
                    {"error": "Span not found or full transcript unavailable"},
                    HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json({"span": updated})
            return

        if path == "/api/cleanup":
            action = str(body.get("action") or "")
            vacuum = bool(body.get("vacuum", False))
            if action == "purge_large_payloads":
                min_bytes = max(1024, int(body.get("min_bytes", 100 * 1024)))
                res = self.server.app.storage.purge_large_payloads(min_bytes=min_bytes, vacuum=vacuum)
                self._send_json(res)
                return
            if action == "delete_older_than":
                days = max(0, int(body.get("days", 30)))
                res = self.server.app.storage.delete_older_than(days=days, vacuum=vacuum)
                self._send_json(res)
                return
            self._send_json({"error": f"Unsupported cleanup action: {action!r}"}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        if not self._check_security(mutating=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path.startswith("/api/sessions/"):
            sid = unquote(path[len("/api/sessions/") :])
            if "/" in sid or not sid:
                self._send_json({"error": "Invalid session_id"}, HTTPStatus.BAD_REQUEST)
                return
            vacuum = _qs_first(qs, "vacuum", "0") == "1"
            res = self.server.app.storage.delete_session(sid, vacuum=vacuum)
            if res["deleted_sessions"] == 0:
                self._send_json({"error": "Session not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(res)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def _qs_first(qs: Dict[str, List[str]], key: str, default: Optional[str] = None) -> Optional[str]:
    vals = qs.get(key)
    return vals[0] if vals else default


def _qs_int(qs: Dict[str, List[str]], key: str, default: int, min_val: int, max_val: int) -> int:
    raw = _qs_first(qs, key)
    if raw is None:
        return default
    try:
        val = int(raw)
        return max(min_val, min(max_val, val))
    except ValueError:
        return default


def _qs_float(qs: Dict[str, List[str]], key: str, default: float) -> float:
    raw = _qs_first(qs, key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Optional[Path] = None,
    agy_roots: Optional[Sequence[Path]] = None,
    agy_files: Optional[Sequence[Path]] = None,
    codex_roots: Optional[Sequence[Path]] = None,
    codex_files: Optional[Sequence[Path]] = None,
    workbuddy_roots: Optional[Sequence[Path]] = None,
    workbuddy_files: Optional[Sequence[Path]] = None,
    codearts_dbs: Optional[Sequence[Path]] = None,
    poll_interval: float = 2.0,
    initial_scan: bool = True,
) -> TraceProbeHTTPServer:
    safe_host = validate_bind_host(host)
    storage = TraceStorage(db_path=db_path or DEFAULT_DB_PATH)
    adapters: List[BaseLogAdapter] = [
        AntigravityAdapter(storage=storage, roots=agy_roots, explicit_files=agy_files),
        CodexAdapter(storage=storage, roots=codex_roots, explicit_files=codex_files),
        WorkBuddyAdapter(storage=storage, roots=workbuddy_roots, explicit_files=workbuddy_files),
        CodeArtsAdapter(storage=storage, db_paths=codearts_dbs),
    ]
    app = TraceProbeApp(storage=storage, adapters=adapters, poll_interval=poll_interval)
    if initial_scan:
        app.scan_once()
    srv = TraceProbeHTTPServer((safe_host, port), app)
    return srv


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Trace-Probe local observability server")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (127.0.0.1 only)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--agy-root", type=Path, action="append", default=None, help="Custom Antigravity brain root")
    parser.add_argument("--agy-file", type=Path, action="append", default=None, help="Explicit Antigravity transcript.jsonl path")
    parser.add_argument("--codex-root", type=Path, action="append", default=None, help="Custom Codex sessions root")
    parser.add_argument("--codex-file", type=Path, action="append", default=None, help="Explicit Codex rollout JSONL path")
    parser.add_argument("--workbuddy-root", type=Path, action="append", default=None, help="Custom WorkBuddy projects root")
    parser.add_argument("--workbuddy-file", type=Path, action="append", default=None, help="Explicit WorkBuddy session JSONL path")
    parser.add_argument("--codearts-db", type=Path, action="append", default=None, help="Explicit CodeArts opencode.db path")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Background poll interval seconds (0=off)")
    parser.add_argument("--no-initial-scan", action="store_true", help="Skip synchronous startup scan")
    args = parser.parse_args(argv)

    srv = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        agy_roots=args.agy_root,
        agy_files=args.agy_file,
        codex_roots=args.codex_root,
        codex_files=args.codex_file,
        workbuddy_roots=args.workbuddy_root,
        workbuddy_files=args.workbuddy_file,
        codearts_dbs=args.codearts_db,
        poll_interval=args.poll_interval,
        initial_scan=not args.no_initial_scan,
    )
    srv.app.start_poller()
    actual_port = srv.server_address[1]
    print(f"Trace-Probe listening on http://127.0.0.1:{actual_port} (DB: {srv.app.storage.db_path})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.app.stop_poller()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
