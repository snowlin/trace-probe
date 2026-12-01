"""SQLite persistence layer, atomic cursor commits, cleanup semantics, and shared analytics (PRD v1.4)."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.schema import (
    Confidence,
    EvidenceStatus,
    FileCursor,
    ScanError,
    SessionRecord,
    SpanKind,
    SpanRecord,
    TurnRecord,
    analyze_repetitions,
    compute_cache_hit_ratio,
    detect_cache_cliffs,
    estimate_auxiliary_tokens,
)

DEFAULT_DB_PATH = Path.home() / ".trace-probe" / "traces.db"
DB_SIZE_WARN_BYTES = 200 * 1024 * 1024  # 200 MB soft warning threshold (F5)


_SKILL_MD_RE = re.compile(r"skills[/\\]([a-zA-Z0-9._-]{1,64})[/\\]SKILL\.md", re.IGNORECASE)
_SKILL_SUBFILE_RE = re.compile(
    r"skills[/\\]([a-zA-Z0-9._-]{1,64})[/\\]((?:playbooks|gates|principles|references|scripts|examples|resources)[/\\][a-zA-Z0-9._/-]{1,96})",
    re.IGNORECASE,
)
_SLASH_CMD_META_RE = re.compile(r"^/([a-zA-Z0-9_-]{1,64})\s+is a \[Slash Command\]", re.MULTILINE)
_SKILL_TAG_RE = re.compile(r"<skill>\s*<name>([a-zA-Z0-9._-]{1,64})</name>", re.IGNORECASE)
_USER_SLASH_SKILL_RE = re.compile(r"(?:^|\s)/([a-zA-Z][a-zA-Z0-9_-]{1,48})(?=\s|$)")
_USER_DOLLAR_SKILL_RE = re.compile(r"(?:^|\s)\$([a-z][a-z0-9_-]{1,48})(?=\s|$)")
_SKILL_TOOL_NAMES = frozenset({"skill", "use_skill", "load_skill", "invoke_skill"})


def _append_unique(target: List[str], seen: set, name: str) -> None:
    clean = name.strip()
    if clean and clean not in seen:
        seen.add(clean)
        target.append(clean)


def _extract_skills_from_user_text(raw_text: str, user_input: str = "") -> List[str]:
    """Extract invoked skill names from raw user prompt / host metadata / explicit triggers."""
    skills: List[str] = []
    seen: set = set()
    for text in (raw_text, user_input):
        if not text:
            continue
        for m in _SKILL_MD_RE.finditer(text):
            _append_unique(skills, seen, m.group(1))
        for m in _SLASH_CMD_META_RE.finditer(text):
            _append_unique(skills, seen, m.group(1))
        for m in _SKILL_TAG_RE.finditer(text):
            _append_unique(skills, seen, m.group(1))
    # Explicit /skill or $skill triggers in clean user_input
    if user_input:
        for m in _USER_SLASH_SKILL_RE.finditer(user_input):
            _append_unique(skills, seen, m.group(1))
        for m in _USER_DOLLAR_SKILL_RE.finditer(user_input):
            _append_unique(skills, seen, m.group(1))
    return skills


def _extract_skills_from_tool_call(name: str, payload: Any, payload_json: str) -> List[str]:
    """Extract skill names loaded via dedicated Skill tools or SKILL.md file reads/commands."""
    skills: List[str] = []
    seen: set = set()
    lname = (name or "").strip().lower()
    if lname in _SKILL_TOOL_NAMES and isinstance(payload, dict):
        args = payload.get("arguments")
        if isinstance(args, str):
            args = _safe_json_loads(args)
        candidates = [args, payload]
        for obj in candidates:
            if isinstance(obj, dict):
                for key in ("skill", "skill_name", "name"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        _append_unique(skills, seen, val.strip().lstrip("/$"))
                        break
    raw = payload_json or ""
    if not raw and isinstance(payload, dict):
        raw = json.dumps(payload, ensure_ascii=False)
    for m in _SKILL_MD_RE.finditer(raw):
        _append_unique(skills, seen, m.group(1))
    for m in _SKILL_SUBFILE_RE.finditer(raw):
        sub = m.group(2).replace("\\", "/").strip("/")
        if sub.lower().endswith(".md"):
            sub = sub[:-3]
        if sub:
            _append_unique(skills, seen, f"{m.group(1)}:{sub}")
    return skills


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    title TEXT DEFAULT '',
    workspace TEXT DEFAULT '',
    model TEXT DEFAULT '',
    started_at TEXT DEFAULT '',
    updated_at TEXT DEFAULT '',
    total_input_tokens INTEGER,
    total_cached_tokens INTEGER,
    total_output_tokens INTEGER,
    capability_profile TEXT NOT NULL DEFAULT '{}',
    source_file TEXT DEFAULT '',
    evidence_status TEXT NOT NULL DEFAULT 'valid'
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    user_input TEXT DEFAULT '',
    model TEXT DEFAULT '',
    input_tokens INTEGER,
    cache_read_tokens INTEGER,
    output_tokens INTEGER,
    cache_hit_ratio REAL,
    ttft_ms REAL,
    duration_ms REAL,
    created_at TEXT DEFAULT '',
    model_call_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    kind TEXT NOT NULL,
    name TEXT DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    byte_size INTEGER NOT NULL DEFAULT 0,
    is_truncated INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL,
    status TEXT DEFAULT 'DONE',
    created_at TEXT DEFAULT '',
    source_file TEXT DEFAULT '',
    source_offset INTEGER NOT NULL DEFAULT 0,
    parent_span_id TEXT,
    call_id TEXT,
    confidence TEXT,
    source_line INTEGER NOT NULL DEFAULT 0,
    sub_index INTEGER NOT NULL DEFAULT 0,
    evidence_status TEXT NOT NULL DEFAULT 'valid',
    FOREIGN KEY (turn_id) REFERENCES turns(turn_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_cursors (
    source_file TEXT PRIMARY KEY,
    adapter_type TEXT NOT NULL,
    session_id TEXT NOT NULL,
    inode INTEGER NOT NULL DEFAULT 0,
    ctime_ns INTEGER NOT NULL DEFAULT 0,
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    file_size INTEGER NOT NULL DEFAULT 0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    line_number INTEGER NOT NULL DEFAULT 0,
    first_line_hash TEXT NOT NULL DEFAULT '',
    last_line_hash TEXT NOT NULL DEFAULT '',
    updated_at TEXT DEFAULT '',
    parser_state_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS scan_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    adapter_type TEXT NOT NULL,
    byte_offset INTEGER NOT NULL,
    line_number INTEGER NOT NULL,
    error_type TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS web_runtime_metrics (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    captured_requests INTEGER NOT NULL DEFAULT 0,
    excluded_noise_requests INTEGER NOT NULL DEFAULT 0,
    valid_sessions_parsed INTEGER NOT NULL DEFAULT 0,
    parse_errors INTEGER NOT NULL DEFAULT 0,
    degraded_cancellations INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_turns_session_idx ON turns(session_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_spans_turn_step ON spans(turn_id, step_index, sub_index);
CREATE INDEX IF NOT EXISTS idx_spans_source ON spans(source_file, source_offset);
CREATE INDEX IF NOT EXISTS idx_spans_kind_size ON spans(turn_id, kind, byte_size DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_source_updated ON sessions(source_type, updated_at DESC);
"""


class TraceStorage:
    """Thread-safe SQLite storage with WAL mode, busy_timeout, and atomic cursor commits."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
            finally:
                conn.close()
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    # --- Cursor Management ---

    def get_cursor(self, source_file: str) -> Optional[FileCursor]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM file_cursors WHERE source_file = ?",
                (source_file,),
            ).fetchone()
            if row is None:
                return None
            return FileCursor(
                source_file=row["source_file"],
                adapter_type=row["adapter_type"],
                session_id=row["session_id"],
                inode=row["inode"],
                ctime_ns=row["ctime_ns"],
                mtime_ns=row["mtime_ns"],
                file_size=row["file_size"],
                byte_offset=row["byte_offset"],
                line_number=row["line_number"],
                first_line_hash=row["first_line_hash"],
                last_line_hash=row["last_line_hash"],
                updated_at=row["updated_at"],
                parser_state_json=row["parser_state_json"],
            )
        finally:
            conn.close()

    def list_cursors(self, adapter_type: Optional[str] = None) -> List[FileCursor]:
        conn = self._connect()
        try:
            if adapter_type:
                rows = conn.execute(
                    "SELECT * FROM file_cursors WHERE adapter_type = ?",
                    (adapter_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM file_cursors").fetchall()
            return [
                FileCursor(
                    source_file=r["source_file"],
                    adapter_type=r["adapter_type"],
                    session_id=r["session_id"],
                    inode=r["inode"],
                    ctime_ns=r["ctime_ns"],
                    mtime_ns=r["mtime_ns"],
                    file_size=r["file_size"],
                    byte_offset=r["byte_offset"],
                    line_number=r["line_number"],
                    first_line_hash=r["first_line_hash"],
                    last_line_hash=r["last_line_hash"],
                    updated_at=r["updated_at"],
                    parser_state_json=r["parser_state_json"],
                )
                for r in rows
            ]
        finally:
            conn.close()

    def mark_source_stale(
        self,
        source_file: str,
        reason: str = "",
        adapter_type: str = "",
    ) -> int:
        """Mark already-ingested sessions/spans from source_file as stale_source (PRD Section 7)."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                c1 = conn.execute(
                    "UPDATE spans SET evidence_status = ? WHERE source_file = ? AND evidence_status != ?",
                    (EvidenceStatus.STALE_SOURCE, source_file, EvidenceStatus.STALE_SOURCE),
                ).rowcount
                conn.execute(
                    "UPDATE sessions SET evidence_status = ? WHERE source_file = ? AND evidence_status != ?",
                    (EvidenceStatus.STALE_SOURCE, source_file, EvidenceStatus.STALE_SOURCE),
                )
                if reason:
                    conn.execute(
                        "INSERT INTO scan_errors (source_file, adapter_type, byte_offset, line_number, error_type, message, created_at) "
                        "VALUES (?, ?, 0, 0, 'source_evidence_stale', ?, ?)",
                        (source_file, adapter_type or "unknown", reason, _utc_now_iso()),
                    )
                conn.execute("COMMIT")
                return c1
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    # --- Atomic Incremental Ingestion Commit ---

    def commit_file_batch(
        self,
        session: Optional[SessionRecord],
        turns: Sequence[TurnRecord],
        spans: Sequence[SpanRecord],
        cursor: FileCursor,
        errors: Sequence[ScanError] = (),
        mark_existing_stale: bool = False,
        stale_reason: str = "",
        simulate_failure_after_spans: bool = False,
    ) -> Dict[str, int]:
        """Atomically persist data + recompute aggregates + advance cursor in ONE SQLite tx (F1.6 #5)."""
        inserted_spans = 0
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")

                if mark_existing_stale:
                    conn.execute(
                        "UPDATE spans SET evidence_status = ? WHERE source_file = ?",
                        (EvidenceStatus.STALE_SOURCE, cursor.source_file),
                    )
                    conn.execute(
                        "UPDATE sessions SET evidence_status = ? WHERE source_file = ?",
                        (EvidenceStatus.STALE_SOURCE, cursor.source_file),
                    )
                    if stale_reason:
                        conn.execute(
                            "INSERT INTO scan_errors (source_file, adapter_type, byte_offset, line_number, error_type, message, created_at) "
                            "VALUES (?, ?, 0, 0, 'source_reset', ?, ?)",
                            (cursor.source_file, cursor.adapter_type, stale_reason, _utc_now_iso()),
                        )

                if session is not None:
                    cap_json = json.dumps(session.capability_profile, ensure_ascii=False)
                    conn.execute(
                        """
                        INSERT INTO sessions (
                            session_id, source_type, title, workspace, model,
                            started_at, updated_at, total_input_tokens,
                            total_cached_tokens, total_output_tokens,
                            capability_profile, source_file, evidence_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                            workspace = CASE WHEN excluded.workspace != '' THEN excluded.workspace ELSE sessions.workspace END,
                            model = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                            started_at = CASE
                                WHEN sessions.started_at = '' THEN excluded.started_at
                                WHEN excluded.started_at != '' AND excluded.started_at < sessions.started_at THEN excluded.started_at
                                ELSE sessions.started_at
                            END,
                            updated_at = CASE
                                WHEN excluded.updated_at > sessions.updated_at THEN excluded.updated_at
                                ELSE sessions.updated_at
                            END,
                            capability_profile = excluded.capability_profile,
                            source_file = CASE WHEN excluded.source_file != '' THEN excluded.source_file ELSE sessions.source_file END,
                            evidence_status = CASE
                                WHEN ? THEN sessions.evidence_status
                                ELSE excluded.evidence_status
                            END
                        """,
                        (
                            session.session_id,
                            session.source_type,
                            session.title,
                            session.workspace,
                            session.model,
                            session.started_at,
                            session.updated_at,
                            session.total_input_tokens,
                            session.total_cached_tokens,
                            session.total_output_tokens,
                            cap_json,
                            session.source_file,
                            session.evidence_status,
                            1 if mark_existing_stale else 0,
                        ),
                    )

                affected_turn_ids = set()
                for turn in turns:
                    affected_turn_ids.add(turn.turn_id)
                    conn.execute(
                        """
                        INSERT INTO turns (
                            turn_id, session_id, turn_index, user_input, model,
                            input_tokens, cache_read_tokens, output_tokens,
                            cache_hit_ratio, ttft_ms, duration_ms, created_at,
                            model_call_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(turn_id) DO UPDATE SET
                            user_input = CASE WHEN excluded.user_input != '' THEN excluded.user_input ELSE turns.user_input END,
                            model = CASE WHEN excluded.model != '' THEN excluded.model ELSE turns.model END,
                            created_at = CASE WHEN turns.created_at = '' THEN excluded.created_at ELSE turns.created_at END
                        """,
                        (
                            turn.turn_id,
                            turn.session_id,
                            turn.turn_index,
                            turn.user_input,
                            turn.model,
                            turn.input_tokens,
                            turn.cache_read_tokens,
                            turn.output_tokens,
                            turn.cache_hit_ratio,
                            turn.ttft_ms,
                            turn.duration_ms,
                            turn.created_at,
                            turn.model_call_count,
                        ),
                    )

                for sp in spans:
                    affected_turn_ids.add(sp.turn_id)
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO spans (
                            span_id, turn_id, step_index, kind, name, payload_json,
                            byte_size, is_truncated, duration_ms, status, created_at,
                            source_file, source_offset, parent_span_id, call_id,
                            confidence, source_line, sub_index, evidence_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sp.span_id,
                            sp.turn_id,
                            sp.step_index,
                            sp.kind,
                            sp.name,
                            sp.payload_json,
                            sp.byte_size,
                            1 if sp.is_truncated else 0,
                            sp.duration_ms,
                            sp.status,
                            sp.created_at,
                            sp.source_file,
                            sp.source_offset,
                            sp.parent_span_id,
                            sp.call_id,
                            sp.confidence,
                            sp.source_line,
                            sp.sub_index,
                            sp.evidence_status,
                        ),
                    )
                    inserted_spans += cur.rowcount

                if simulate_failure_after_spans:
                    raise RuntimeError("Simulated write failure mid-transaction")

                if session is not None and affected_turn_ids:
                    self._recompute_aggregates_tx(conn, session.session_id, list(affected_turn_ids))

                for err in errors:
                    conn.execute(
                        """
                        INSERT INTO scan_errors (
                            source_file, adapter_type, byte_offset, line_number,
                            error_type, message, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            err.source_file,
                            err.adapter_type,
                            err.byte_offset,
                            err.line_number,
                            err.error_type,
                            err.message,
                            err.created_at or _utc_now_iso(),
                        ),
                    )

                conn.execute(
                    """
                    INSERT INTO file_cursors (
                        source_file, adapter_type, session_id, inode, ctime_ns,
                        mtime_ns, file_size, byte_offset, line_number,
                        first_line_hash, last_line_hash, updated_at, parser_state_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_file) DO UPDATE SET
                        adapter_type = excluded.adapter_type,
                        session_id = excluded.session_id,
                        inode = excluded.inode,
                        ctime_ns = excluded.ctime_ns,
                        mtime_ns = excluded.mtime_ns,
                        file_size = excluded.file_size,
                        byte_offset = excluded.byte_offset,
                        line_number = excluded.line_number,
                        first_line_hash = excluded.first_line_hash,
                        last_line_hash = excluded.last_line_hash,
                        updated_at = excluded.updated_at,
                        parser_state_json = excluded.parser_state_json
                    """,
                    (
                        cursor.source_file,
                        cursor.adapter_type,
                        cursor.session_id,
                        cursor.inode,
                        cursor.ctime_ns,
                        cursor.mtime_ns,
                        cursor.file_size,
                        cursor.byte_offset,
                        cursor.line_number,
                        cursor.first_line_hash,
                        cursor.last_line_hash,
                        cursor.updated_at or _utc_now_iso(),
                        cursor.parser_state_json,
                    ),
                )

                conn.execute("COMMIT")
                return {
                    "inserted_spans": inserted_spans,
                    "errors_logged": len(errors),
                }
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _recompute_aggregates_tx(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        turn_ids: Sequence[str],
    ) -> None:
        """Recompute Turn and Session aggregates strictly from valid model_call spans (PRD 3.2).

        - Turn.input_tokens = sum of single-call input_tokens (cost accumulation)
        - Missing (None) metrics are NEVER treated as 0 if all calls lack them (remain NULL).
        - Session.total_* = sum of non-NULL Turn totals (NULL if all turns lack them).
        """
        for tid in turn_ids:
            ts_row = conn.execute(
                """
                SELECT MIN(created_at) AS min_ts, MAX(created_at) AS max_ts
                FROM spans
                WHERE turn_id = ? AND evidence_status = ? AND created_at != ''
                """,
                (tid, EvidenceStatus.VALID),
            ).fetchone()

            mc_rows = conn.execute(
                """
                SELECT payload_json
                FROM spans
                WHERE turn_id = ? AND evidence_status = ? AND kind = ?
                ORDER BY step_index ASC, sub_index ASC
                """,
                (tid, EvidenceStatus.VALID, SpanKind.MODEL_CALL),
            ).fetchall()

            mc_count = len(mc_rows)
            in_vals: List[int] = []
            cache_vals: List[int] = []
            out_vals: List[int] = []
            last_model = ""

            for r in mc_rows:
                try:
                    payload = json.loads(r["payload_json"] or "{}")
                except json.JSONDecodeError:
                    payload = {}
                if payload.get("model"):
                    last_model = str(payload["model"])
                if payload.get("input_tokens") is not None:
                    in_vals.append(int(payload["input_tokens"]))
                if payload.get("cache_read_tokens") is not None:
                    cache_vals.append(int(payload["cache_read_tokens"]))
                if payload.get("output_tokens") is not None:
                    out_vals.append(int(payload["output_tokens"]))

            t_in = sum(in_vals) if in_vals else None
            t_cache = sum(cache_vals) if cache_vals else None
            t_out = sum(out_vals) if out_vals else None
            # Only compute turn-level ratio if every model_call with input also had cache metric
            t_ratio = (
                compute_cache_hit_ratio(t_in, t_cache)
                if (in_vals and len(cache_vals) == len(in_vals))
                else None
            )

            dur_ms: Optional[float] = None
            if ts_row and ts_row["min_ts"] and ts_row["max_ts"] and ts_row["min_ts"] != ts_row["max_ts"]:
                dur_ms = _iso_diff_ms(ts_row["min_ts"], ts_row["max_ts"])

            conn.execute(
                """
                UPDATE turns
                SET model = CASE WHEN ? != '' THEN ? ELSE model END,
                    input_tokens = ?,
                    cache_read_tokens = ?,
                    output_tokens = ?,
                    cache_hit_ratio = ?,
                    duration_ms = COALESCE(?, duration_ms),
                    model_call_count = ?
                WHERE turn_id = ?
                """,
                (last_model, last_model, t_in, t_cache, t_out, t_ratio, dur_ms, mc_count, tid),
            )

        # Session totals = sum of turns (preserving NULL when no turn has data)
        t_rows = conn.execute(
            """
            SELECT input_tokens, cache_read_tokens, output_tokens, model, created_at
            FROM turns
            WHERE session_id = ?
            ORDER BY turn_index ASC
            """,
            (session_id,),
        ).fetchall()

        s_in_vals = [int(r["input_tokens"]) for r in t_rows if r["input_tokens"] is not None]
        s_cache_vals = [int(r["cache_read_tokens"]) for r in t_rows if r["cache_read_tokens"] is not None]
        s_out_vals = [int(r["output_tokens"]) for r in t_rows if r["output_tokens"] is not None]
        latest_model = ""
        for r in t_rows:
            if r["model"]:
                latest_model = r["model"]

        conn.execute(
            """
            UPDATE sessions
            SET total_input_tokens = ?,
                total_cached_tokens = ?,
                total_output_tokens = ?,
                model = CASE WHEN ? != '' THEN ? ELSE model END
            WHERE session_id = ?
            """,
            (
                sum(s_in_vals) if s_in_vals else None,
                sum(s_cache_vals) if s_cache_vals else None,
                sum(s_out_vals) if s_out_vals else None,
                latest_model,
                latest_model,
                session_id,
            ),
        )

    # --- In-place Lazy Hydration (F1.1 / Section 3.4 / F3.3) ---

    def update_span_full_content(
        self,
        span_id: str,
        new_payload: Dict[str, Any],
        new_byte_size: int,
    ) -> Optional[Dict[str, Any]]:
        """Update a truncated span in-place with full content and refresh byte_size (never appends)."""
        payload_str = json.dumps(new_payload, ensure_ascii=False)
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT span_id, confidence FROM spans WHERE span_id = ?",
                    (span_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return None
                new_conf = None if row["confidence"] == Confidence.ESTIMATED else row["confidence"]
                conn.execute(
                    """
                    UPDATE spans
                    SET payload_json = ?,
                        byte_size = ?,
                        is_truncated = 0,
                        confidence = ?
                    WHERE span_id = ?
                    """,
                    (payload_str, new_byte_size, new_conf, span_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return self.get_span(span_id)

    def get_span(self, span_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM spans WHERE span_id = ?", (span_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # --- Query & Shared Analysis Layer ---

    def list_sessions(
        self,
        source_type: Optional[str] = None,
        model: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if source_type:
            clauses.append("s.source_type = ?")
            params.append(source_type)
        if model:
            clauses.append("s.model LIKE ?")
            params.append(f"%{model}%")
        if since:
            clauses.append("s.updated_at >= ?")
            params.append(since)
        if until:
            clauses.append("s.updated_at <= ?")
            params.append(until)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)

        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT
                    s.*,
                    (SELECT COUNT(*) FROM turns t WHERE t.session_id = s.session_id) AS turn_count,
                    (SELECT COALESCE(SUM(t.model_call_count), 0) FROM turns t WHERE t.session_id = s.session_id) AS model_call_count
                FROM sessions s
                {where_sql}
                ORDER BY s.updated_at DESC, s.started_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["capability_profile"] = _safe_json_loads(item.get("capability_profile"))
                item["cache_hit_ratio"] = compute_cache_hit_ratio(
                    item.get("total_input_tokens"),
                    item.get("total_cached_tokens"),
                )
                out.append(item)
            return out
        finally:
            conn.close()

    def get_session_detail(
        self,
        session_id: str,
        top_n: int = 5,
        cliff_drop_pp: float = 20.0,
        cliff_ceiling_pct: float = 80.0,
    ) -> Optional[Dict[str, Any]]:
        """Return full session trace + 3-layer context analysis + Cache Cliff signals."""
        conn = self._connect()
        try:
            s_row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if s_row is None:
                return None

            session = dict(s_row)
            cap = _safe_json_loads(session.get("capability_profile"))
            session["capability_profile"] = cap
            field_defaults = cap.get("fields", {}) if isinstance(cap, dict) else {}
            cache_normalized = bool(cap.get("cache_normalized", True)) if isinstance(cap, dict) else True

            t_rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_index ASC",
                (session_id,),
            ).fetchall()
            sp_rows = conn.execute(
                """
                SELECT sp.*
                FROM spans sp
                JOIN turns t ON sp.turn_id = t.turn_id
                WHERE t.session_id = ?
                ORDER BY t.turn_index ASC, sp.step_index ASC, sp.sub_index ASC
                """,
                (session_id,),
            ).fetchall()

            spans_by_turn: Dict[str, List[Dict[str, Any]]] = {}
            all_tool_results: List[Dict[str, Any]] = []
            model_call_series: List[Dict[str, Any]] = []
            call_seq = 0

            for r in sp_rows:
                sp = dict(r)
                sp["is_truncated"] = bool(sp["is_truncated"])
                payload = _safe_json_loads(sp.get("payload_json"))
                sp["payload"] = payload
                spans_by_turn.setdefault(sp["turn_id"], []).append(sp)

            turns_out: List[Dict[str, Any]] = []
            turn_cliff_points: List[Dict[str, Any]] = []
            session_skills: List[str] = []
            session_skills_seen: set = set()

            for tr in t_rows:
                turn = dict(tr)
                t_spans = spans_by_turn.get(turn["turn_id"], [])
                turn["spans"] = t_spans
                turn_skills: List[str] = []
                turn_skills_seen: set = set()

                for sk in _extract_skills_from_user_text("", str(turn.get("user_input") or "")):
                    _append_unique(turn_skills, turn_skills_seen, sk)

                mc_inputs: List[int] = []
                for sp in t_spans:
                    if sp["kind"] == SpanKind.USER:
                        p = sp["payload"] if isinstance(sp["payload"], dict) else {}
                        raw_u = str(p.get("content") or sp.get("payload_json") or "")
                        for sk in _extract_skills_from_user_text(raw_u, str(turn.get("user_input") or "")):
                            _append_unique(turn_skills, turn_skills_seen, sk)
                    elif sp["kind"] == SpanKind.TOOL_CALL:
                        sp_skills = _extract_skills_from_tool_call(
                            str(sp.get("name") or ""),
                            sp.get("payload"),
                            str(sp.get("payload_json") or ""),
                        )
                        if sp_skills:
                            sp["skills"] = sp_skills
                            for sk in sp_skills:
                                if ":" in sk:
                                    _append_unique(turn_skills, turn_skills_seen, sk.split(":", 1)[0])
                                _append_unique(turn_skills, turn_skills_seen, sk)
                    if sp["kind"] == SpanKind.MODEL_CALL and sp["evidence_status"] == EvidenceStatus.VALID:
                        call_seq += 1
                        p = sp["payload"] if isinstance(sp["payload"], dict) else {}
                        inp = p.get("input_tokens")
                        cr = p.get("cache_read_tokens")
                        out_tok = p.get("output_tokens")
                        ratio = compute_cache_hit_ratio(inp, cr)
                        eff_conf = sp["confidence"] or field_defaults.get("input_tokens", Confidence.UNAVAILABLE)
                        cache_conf = sp["confidence"] or field_defaults.get("cache_hit_ratio", Confidence.UNAVAILABLE)
                        if inp is not None:
                            mc_inputs.append(int(inp))
                        model_call_series.append({
                            "id": sp["span_id"],
                            "seq": call_seq,
                            "label": f"T{turn['turn_index']}.C{call_seq}",
                            "turn_id": turn["turn_id"],
                            "turn_index": turn["turn_index"],
                            "step_index": sp["step_index"],
                            "call_id": sp["call_id"],
                            "model": p.get("model") or turn.get("model"),
                            "input_tokens": inp,
                            "uncached_input_tokens": p.get("uncached_input_tokens"),
                            "cache_read_tokens": cr,
                            "output_tokens": out_tok,
                            "cache_hit_ratio": ratio,
                            "input_confidence": eff_conf if inp is not None else Confidence.UNAVAILABLE,
                            "cache_confidence": cache_conf if ratio is not None else Confidence.UNAVAILABLE,
                            "cache_normalized": cache_normalized,
                            "created_at": sp["created_at"],
                            "granularity": "model_call",
                        })
                    elif sp["kind"] == SpanKind.TOOL_RESULT and sp["evidence_status"] == EvidenceStatus.VALID:
                        p = sp["payload"] if isinstance(sp["payload"], dict) else {}
                        raw_text = p.get("content") if isinstance(p.get("content"), str) else sp["payload_json"]
                        est_tok, est_conf, est_note = estimate_auxiliary_tokens(
                            raw_text,
                            sp["byte_size"],
                            is_truncated=sp["is_truncated"],
                        )
                        all_tool_results.append({
                            "span_id": sp["span_id"],
                            "turn_id": turn["turn_id"],
                            "turn_index": turn["turn_index"],
                            "step_index": sp["step_index"],
                            "call_id": sp["call_id"],
                            "name": sp["name"] or "tool_result",
                            "byte_size": sp["byte_size"],
                            "byte_size_confidence": Confidence.MEASURED,
                            "is_truncated": sp["is_truncated"],
                            "truncation_label": "部分内容" if sp["is_truncated"] else "完整内容",
                            "estimated_tokens": est_tok,
                            "estimated_tokens_confidence": est_conf,
                            "estimated_tokens_note": est_note,
                            "source_file": sp["source_file"],
                            "source_offset": sp["source_offset"],
                            "source_line": sp["source_line"],
                            "evidence_status": sp["evidence_status"],
                        })

                # Computed peak & delta on query (NOT stored redundantly in turns table — PRD 3.2)
                turn["peak_context_tokens"] = max(mc_inputs) if mc_inputs else None
                turn["first_context_tokens"] = mc_inputs[0] if mc_inputs else None
                turn["last_context_tokens"] = mc_inputs[-1] if mc_inputs else None
                turn["context_delta_tokens"] = (
                    (mc_inputs[-1] - mc_inputs[0]) if len(mc_inputs) >= 2 else None
                )
                turn["skills"] = turn_skills
                for sk in turn_skills:
                    _append_unique(session_skills, session_skills_seen, sk)
                turns_out.append(turn)

                turn_cliff_points.append({
                    "id": turn["turn_id"],
                    "label": f"Turn {turn['turn_index']}",
                    "turn_index": turn["turn_index"],
                    "model": turn.get("model"),
                    "cache_hit_ratio": turn.get("cache_hit_ratio"),
                    "cache_confidence": (
                        field_defaults.get("cache_hit_ratio", Confidence.UNAVAILABLE)
                        if turn.get("cache_hit_ratio") is not None
                        else Confidence.UNAVAILABLE
                    ),
                    "cache_normalized": cache_normalized,
                    "granularity": "turn",
                })

            # Top N tool_results ranked strictly by measured byte_size DESC (PRD F3.3)
            all_tool_results.sort(key=lambda x: (-x["byte_size"], x["turn_index"], x["step_index"]))
            top_materials = all_tool_results[: max(1, top_n)]

            # Cache Cliff prefers model_call granularity, falls back to turn only if missing (PRD 3.2/F3.4)
            cliff_source = model_call_series if model_call_series else turn_cliff_points
            cache_cliffs = detect_cache_cliffs(
                cliff_source,
                drop_threshold_pp=cliff_drop_pp,
                absolute_ceiling_pct=cliff_ceiling_pct,
            )

            # Session-level peak context across all model calls
            all_mc_in = [pt["input_tokens"] for pt in model_call_series if pt["input_tokens"] is not None]
            session["peak_context_tokens"] = max(all_mc_in) if all_mc_in else None
            session["cache_hit_ratio"] = compute_cache_hit_ratio(
                session.get("total_input_tokens"),
                session.get("total_cached_tokens"),
            )
            session["skills"] = session_skills

            # Stage 2 shared cross-turn repetition analysis (F3.3 Layers 1 & 2)
            repetition = analyze_repetitions(turns_out)

            return {
                "session": session,
                "turns": turns_out,
                "analysis": {
                    "model_call_series": model_call_series,
                    "top_materials": top_materials,
                    "top_materials_disclaimer": (
                        "以下为「原始材料统计（measured 字节数）」层级的体积最大候选项，"
                        "仅反映日志可见字节大小，不构成因果归因；是否实际造成上下文膨胀需结合材料是否完整进入上下文判断。"
                        "标有「部分内容」的截断条目请勿与完整条目直接等同比较，懒加载完整内容后排行会自动刷新。"
                    ),
                    "cache_cliffs": cache_cliffs,
                    "cache_cliff_granularity": "model_call" if model_call_series else "turn",
                    "cache_normalized": cache_normalized,
                    "repetition": repetition,
                },
            }
        finally:
            conn.close()

    def get_overview_stats(self) -> Dict[str, Any]:
        """Real-time runtime metrics (strictly separated from offline eval metrics — PRD F2.3/F3.5)."""
        conn = self._connect()
        try:
            s_count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            t_count = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            sp_count = conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
            err_count = conn.execute("SELECT COUNT(*) FROM scan_errors").fetchone()[0]
            stale_count = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE evidence_status = ?",
                (EvidenceStatus.STALE_SOURCE,),
            ).fetchone()[0]

            # Aggregate only over turns where metrics are actually present (never coerce NULL to 0)
            ttft_row = conn.execute(
                "SELECT AVG(ttft_ms) AS avg_ttft, COUNT(ttft_ms) AS n FROM turns WHERE ttft_ms IS NOT NULL"
            ).fetchone()
            cache_row = conn.execute(
                """
                SELECT
                    SUM(input_tokens) AS sum_in,
                    SUM(cache_read_tokens) AS sum_cr,
                    COUNT(*) AS n
                FROM turns
                WHERE input_tokens IS NOT NULL AND cache_read_tokens IS NOT NULL
                """
            ).fetchone()
            recent_errors = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        e.*,
                        (
                            SELECT s.session_id FROM sessions s
                            WHERE s.source_file = e.source_file
                            ORDER BY s.updated_at DESC LIMIT 1
                        ) AS session_id,
                        (
                            SELECT s.title FROM sessions s
                            WHERE s.source_file = e.source_file
                            ORDER BY s.updated_at DESC LIMIT 1
                        ) AS session_title
                    FROM scan_errors e
                    ORDER BY e.id DESC LIMIT 20
                    """
                ).fetchall()
            ]
            stale_sessions = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT session_id, title, source_type, source_file, updated_at
                    FROM sessions
                    WHERE evidence_status = ?
                    ORDER BY updated_at DESC
                    LIMIT 20
                    """,
                    (EvidenceStatus.STALE_SOURCE,),
                ).fetchall()
            ]
            web_row = conn.execute("SELECT * FROM web_runtime_metrics WHERE id = 1").fetchone()
            web_metrics = (
                dict(web_row)
                if web_row
                else {
                    "captured_requests": 0,
                    "excluded_noise_requests": 0,
                    "valid_sessions_parsed": 0,
                    "parse_errors": 0,
                    "degraded_cancellations": 0,
                    "updated_at": "",
                }
            )
        finally:
            conn.close()

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        avg_ttft = round(ttft_row["avg_ttft"], 2) if (ttft_row["n"] and ttft_row["avg_ttft"] is not None) else None
        agg_cache_ratio = (
            compute_cache_hit_ratio(cache_row["sum_in"], cache_row["sum_cr"])
            if cache_row["n"]
            else None
        )

        return {
            "runtime_metrics": {
                "session_count": s_count,
                "turn_count": t_count,
                "span_count": sp_count,
                "stale_session_count": stale_count,
                "scan_error_count": err_count,
                "avg_ttft_ms": avg_ttft,
                "avg_ttft_confidence": Confidence.MEASURED if avg_ttft is not None else Confidence.UNAVAILABLE,
                "avg_ttft_sample_turns": ttft_row["n"],
                "aggregate_cache_hit_ratio": agg_cache_ratio,
                "aggregate_cache_confidence": Confidence.MEASURED if agg_cache_ratio is not None else Confidence.UNAVAILABLE,
                "aggregate_cache_sample_turns": cache_row["n"],
                "db_size_bytes": db_size,
                "db_size_warn": db_size >= DB_SIZE_WARN_BYTES,
                "db_size_warn_threshold_bytes": DB_SIZE_WARN_BYTES,
            },
            "web_runtime_metrics": web_metrics,
            "offline_eval_metrics": {
                "status": "pending_human_annotation",
                "precision": None,
                "recall": None,
                "labeled_sample_size": 0,
                "coverage_sites": ["chatgpt.com", "claude.ai", "gemini.google.com"],
                "updated_at": None,
                "note": (
                    "离线质量验收指标（采集准确率 / 有效请求召回率）依赖人工标注样本定期产出，"
                    "绝不以实时排除比例代替准确率。"
                ),
            },
            "recent_scan_errors": recent_errors,
            "stale_sessions": stale_sessions,
        }

    # --- Web Real-Time Ingestion Writes (PRD v1.4 F1.7) ---

    def record_web_runtime_delta(
        self,
        captured: int = 0,
        excluded_noise: int = 0,
        valid_sessions: int = 0,
        parse_errors: int = 0,
        degraded_cancellations: int = 0,
    ) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO web_runtime_metrics (
                        id, captured_requests, excluded_noise_requests,
                        valid_sessions_parsed, parse_errors, degraded_cancellations, updated_at
                    ) VALUES (1, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        captured_requests = captured_requests + excluded.captured_requests,
                        excluded_noise_requests = excluded_noise_requests + excluded.excluded_noise_requests,
                        valid_sessions_parsed = valid_sessions_parsed + excluded.valid_sessions_parsed,
                        parse_errors = parse_errors + excluded.parse_errors,
                        degraded_cancellations = degraded_cancellations + excluded.degraded_cancellations,
                        updated_at = excluded.updated_at
                    """,
                    (
                        max(0, captured),
                        max(0, excluded_noise),
                        max(0, valid_sessions),
                        max(0, parse_errors),
                        max(0, degraded_cancellations),
                        _utc_now_iso(),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def upsert_web_trace(
        self,
        session: SessionRecord,
        turn: TurnRecord,
        spans: Sequence[SpanRecord],
    ) -> int:
        """Idempotently persist a browser-ingested turn & spans (no file_cursors involved)."""
        inserted = 0
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cap_json = json.dumps(session.capability_profile, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, source_type, title, workspace, model,
                        started_at, updated_at, total_input_tokens,
                        total_cached_tokens, total_output_tokens,
                        capability_profile, source_file, evidence_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        title = CASE WHEN sessions.title = '' THEN excluded.title ELSE sessions.title END,
                        model = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                        updated_at = CASE WHEN excluded.updated_at > sessions.updated_at THEN excluded.updated_at ELSE sessions.updated_at END,
                        capability_profile = excluded.capability_profile
                    """,
                    (
                        session.session_id,
                        session.source_type,
                        session.title,
                        session.workspace,
                        session.model,
                        session.started_at,
                        session.updated_at,
                        cap_json,
                        session.source_file,
                        session.evidence_status,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO turns (
                        turn_id, session_id, turn_index, user_input, model,
                        input_tokens, cache_read_tokens, output_tokens,
                        cache_hit_ratio, ttft_ms, duration_ms, created_at,
                        model_call_count
                    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?, ?, ?, ?)
                    ON CONFLICT(turn_id) DO UPDATE SET
                        user_input = CASE WHEN excluded.user_input != '' THEN excluded.user_input ELSE turns.user_input END,
                        model = CASE WHEN excluded.model != '' THEN excluded.model ELSE turns.model END,
                        ttft_ms = COALESCE(excluded.ttft_ms, turns.ttft_ms),
                        duration_ms = COALESCE(excluded.duration_ms, turns.duration_ms)
                    """,
                    (
                        turn.turn_id,
                        turn.session_id,
                        turn.turn_index,
                        turn.user_input,
                        turn.model,
                        turn.ttft_ms,
                        turn.duration_ms,
                        turn.created_at,
                        turn.model_call_count,
                    ),
                )
                for sp in spans:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO spans (
                            span_id, turn_id, step_index, kind, name, payload_json,
                            byte_size, is_truncated, duration_ms, status, created_at,
                            source_file, source_offset, parent_span_id, call_id,
                            confidence, source_line, sub_index, evidence_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sp.span_id,
                            sp.turn_id,
                            sp.step_index,
                            sp.kind,
                            sp.name,
                            sp.payload_json,
                            sp.byte_size,
                            1 if sp.is_truncated else 0,
                            sp.duration_ms,
                            sp.status,
                            sp.created_at,
                            sp.source_file,
                            sp.source_offset,
                            sp.parent_span_id,
                            sp.call_id,
                            sp.confidence,
                            sp.source_line,
                            sp.sub_index,
                            sp.evidence_status,
                        ),
                    )
                    inserted += cur.rowcount
                conn.execute("COMMIT")
                return inserted
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    # --- F5 Deletion & Cleanup Semantics ---

    def delete_session(self, session_id: str, vacuum: bool = False) -> Dict[str, Any]:
        """Delete local SQLite copy ONLY; preserve file_cursors so background polling won't re-import."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                deleted = conn.execute(
                    "DELETE FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).rowcount
                conn.execute("COMMIT")
                if vacuum and deleted:
                    conn.execute("VACUUM")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {
            "deleted_sessions": deleted,
            "cursor_preserved": True,
            "host_log_untouched": True,
            "vacuum_executed": bool(vacuum and deleted),
            "note": (
                "已仅删除本地 SQLite 采集副本，未改动宿主原始日志文件，且保留扫描进度以避免正常轮询重复导入。"
                + ("已执行 VACUUM 回收磁盘空间。" if (vacuum and deleted) else "未执行 VACUUM，数据库文件体积不会立即缩小。")
            ),
        }

    def purge_large_payloads(
        self,
        min_bytes: int,
        vacuum: bool = False,
    ) -> Dict[str, Any]:
        """Release bulky payload_json while keeping span_id, metadata, byte_size, and source offset (F5)."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    "SELECT span_id, byte_size, kind FROM spans WHERE LENGTH(payload_json) >= ? AND kind != ?",
                    (min_bytes, SpanKind.MODEL_CALL),
                ).fetchall()
                purged = 0
                for r in rows:
                    stub = json.dumps(
                        {
                            "purged": True,
                            "original_byte_size": r["byte_size"],
                            "note": "大体积 payload 已按清理策略释放，可通过 source_file/source_offset 溯源原始日志",
                        },
                        ensure_ascii=False,
                    )
                    conn.execute(
                        "UPDATE spans SET payload_json = ? WHERE span_id = ?",
                        (stub, r["span_id"]),
                    )
                    purged += 1
                conn.execute("COMMIT")
                if vacuum and purged:
                    conn.execute("VACUUM")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {
            "purged_spans": purged,
            "vacuum_executed": bool(vacuum and purged),
        }

    def delete_older_than(self, days: int, vacuum: bool = False) -> Dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                deleted = conn.execute(
                    "DELETE FROM sessions WHERE updated_at != '' AND updated_at < ?",
                    (cutoff,),
                ).rowcount
                conn.execute("COMMIT")
                if vacuum and deleted:
                    conn.execute("VACUUM")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {
            "deleted_sessions": deleted,
            "cutoff_utc": cutoff,
            "cursor_preserved": True,
            "vacuum_executed": bool(vacuum and deleted),
        }

    def reset_cursors_for_rescan(self) -> int:
        """Explicitly clear file cursors for manual full rescan (caller must warn user per F5)."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                count = conn.execute("DELETE FROM file_cursors").rowcount
                conn.execute("COMMIT")
                return count
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()


def _safe_json_loads(raw: Optional[str]) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}


def _iso_diff_ms(start_iso: str, end_iso: str) -> Optional[float]:
    try:
        s = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        e = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
        diff = (e - s).total_seconds() * 1000.0
        return round(diff, 2) if diff >= 0 else None
    except ValueError:
        return None
