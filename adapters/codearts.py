"""CodeArts Doer CLI SQLite adapter (~/.codeartsdoer/cli-data/opencode.db, PRD v1.4 F1.3).

Spike findings (2026-11-30):
- Local path: `~/.codeartsdoer/cli-data/opencode.db` (unencrypted SQLite, Drizzle/OpenCode schema).
- Tables: `session` (id, directory, title, time_created, time_updated),
  `message` (id, session_id, time_created, time_updated, data JSON),
  `part` (id, message_id, session_id, time_created, time_updated, data JSON).
- Because CodeArts uses SQLite rather than JSONL, this adapter reads the DB strictly in
  read-only URI mode (`mode=ro`) and tracks incremental `last_msg_rowid` / `last_part_rowid`
  atomically in Trace-Probe's `file_cursors` table — reusing the exact same unified
  `sessions / turns / spans` contract, analytics, and UI.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from adapters.base import BaseLogAdapter, ParseContext
from core.schema import (
    Confidence,
    EvidenceStatus,
    FileCursor,
    SessionRecord,
    SpanKind,
    SpanRecord,
    TurnRecord,
    compute_cache_hit_ratio,
    make_span_id,
    make_turn_id,
)
from core.storage import TraceStorage

DEFAULT_CODEARTS_DB = Path.home() / ".codeartsdoer" / "cli-data" / "opencode.db"


def _utc_iso_from_ms(val: Any) -> str:
    if val is None or val == "":
        return ""
    if isinstance(val, (int, float)):
        secs = val / 1000.0 if val > 1e11 else float(val)
        try:
            return datetime.fromtimestamp(secs, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return ""
    return str(val)


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


class CodeArtsAdapter(BaseLogAdapter):
    """Read-only SQLite incremental adapter for CodeArts Doer CLI (`opencode.db`)."""

    adapter_type = "local_codearts"

    def __init__(
        self,
        storage: TraceStorage,
        db_paths: Optional[Sequence[Path]] = None,
    ) -> None:
        super().__init__(storage)
        self.db_paths = [Path(p) for p in db_paths] if db_paths is not None else [DEFAULT_CODEARTS_DB]

    def discover_files(self) -> List[Path]:
        found: List[Path] = []
        seen = set()
        for p in self.db_paths:
            try:
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
            except OSError:
                continue
        return found

    def session_id_for_file(self, path: Path) -> str:
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
        return f"codearts_db_{digest}"

    def capability_profile(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter_type,
            "adapter_label": "CodeArts Doer 本地 SQLite 日志",
            "version": "1.0",
            "token_normalization": "opencode_input_plus_cache_read",
            "cache_normalized": True,
            "fields": {
                "user_input": Confidence.MEASURED,
                "assistant_output": Confidence.MEASURED,
                "tool_calls": Confidence.MEASURED,
                "tool_results": Confidence.MEASURED,
                "thinking": Confidence.MEASURED,
                "model_input_full": Confidence.UNAVAILABLE,
                "input_tokens": Confidence.MEASURED,
                "cache_read_tokens": Confidence.MEASURED,
                "output_tokens": Confidence.MEASURED,
                "cache_hit_ratio": Confidence.MEASURED,
                "ttft_ms": Confidence.UNAVAILABLE,
                "duration_ms": Confidence.ESTIMATED,
                "server_internal_chain": Confidence.UNAVAILABLE,
            },
            "notes": (
                "通过只读模式扫描 ~/.codeartsdoer/cli-data/opencode.db（session / message / part 表），"
                "OpenCode 口径的 tokens.input 为未缓存输入，归一化为 input + cache.read。"
            ),
        }

    def parse_record(
        self,
        record: Dict[str, Any],
        ctx: ParseContext,
        source_offset: int,
        line_number: int,
    ) -> Tuple[List[TurnRecord], List[SpanRecord]]:
        # SQLite-backed adapter overrides scan_file directly.
        return [], []

    def scan_file(
        self,
        path: Path,
        simulate_failure_after_spans: bool = False,
    ) -> Dict[str, Any]:
        resolved = path.resolve()
        source_file = str(resolved)
        if not resolved.is_file():
            self.storage.mark_source_stale(
                source_file,
                reason="CodeArts opencode.db 不存在或已移除",
                adapter_type=self.adapter_type,
            )
            return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

        st = resolved.stat()
        inode = getattr(st, "st_ino", 0)
        mtime_ns = getattr(st, "st_mtime_ns", 0)
        file_size = st.st_size
        cursor = self.storage.get_cursor(source_file)
        state = cursor.parser_state() if cursor else {}
        last_msg_rowid = int(state.get("last_msg_rowid", 0))
        last_part_rowid = int(state.get("last_part_rowid", 0))
        generation = int(state.get("generation", 0))
        mark_stale = False
        stale_reason = ""

        if cursor is not None and cursor.inode and inode and cursor.inode != inode:
            mark_stale = True
            stale_reason = "检测到 CodeArts opencode.db 被重建，已重置水位线并标记旧证据"
            last_msg_rowid = 0
            last_part_rowid = 0
            generation += 1
            state = {"generation": generation}

        try:
            conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error:
            return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

        try:
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if not {"session", "message", "part"}.issubset(tables):
                return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

            max_msg = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM message").fetchone()[0]
            max_part = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM part").fetchone()[0]
            if not mark_stale and max_msg == last_msg_rowid and max_part == last_part_rowid:
                return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}
            if max_msg < last_msg_rowid or max_part < last_part_rowid:
                mark_stale = True
                stale_reason = "检测到 CodeArts opencode.db 行数回退（疑似清空重建），已重置水位线"
                last_msg_rowid = 0
                last_part_rowid = 0
                generation += 1

            sess_rows = {
                r["id"]: dict(r)
                for r in conn.execute("SELECT * FROM session").fetchall()
            }
            new_msgs = conn.execute(
                "SELECT rowid, id, session_id, time_created, time_updated, data "
                "FROM message WHERE rowid > ? ORDER BY rowid ASC",
                (last_msg_rowid,),
            ).fetchall()
            new_parts = conn.execute(
                "SELECT rowid, id, message_id, session_id, time_created, time_updated, data "
                "FROM part WHERE rowid > ? ORDER BY rowid ASC",
                (last_part_rowid,),
            ).fetchall()
        finally:
            conn.close()

        if not new_msgs and not new_parts and not mark_stale:
            return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

        # Group records by session_id and map to unified SessionRecord / TurnRecord / SpanRecord
        turn_idx_by_sess: Dict[str, int] = dict(state.get("turn_idx_by_sess") or {})
        msg_turn_map: Dict[str, Tuple[int, str, str]] = dict(state.get("msg_turn_map") or {})  # msg_id -> (turn_idx, turn_id, call_id)
        per_sess_turns: Dict[str, Dict[str, TurnRecord]] = {}
        per_sess_spans: Dict[str, List[SpanRecord]] = {}
        per_sess_model: Dict[str, str] = {}

        gen_key = source_file if generation == 0 else f"{source_file}#gen{generation}"

        for m in new_msgs:
            raw_sid = str(m["session_id"])
            sid = f"codearts_{raw_sid}"
            mid = str(m["id"])
            m_rowid = int(m["rowid"])
            created_at = _utc_iso_from_ms(m["time_created"])
            try:
                mdata = json.loads(m["data"] or "{}")
            except json.JSONDecodeError:
                mdata = {}
            role = str(mdata.get("role") or "")
            model = str(mdata.get("modelID") or mdata.get("model") or "")
            if model:
                per_sess_model[sid] = model

            if role == "user":
                t_idx = int(turn_idx_by_sess.get(sid, 0)) + 1
                turn_idx_by_sess[sid] = t_idx
                tid = make_turn_id(sid, t_idx)
                per_sess_turns.setdefault(sid, {})[tid] = TurnRecord(
                    turn_id=tid,
                    session_id=sid,
                    turn_index=t_idx,
                    model=model,
                    created_at=created_at,
                )
                msg_turn_map[mid] = (t_idx, tid, "")
            else:
                t_idx = max(1, int(turn_idx_by_sess.get(sid, 1)))
                turn_idx_by_sess[sid] = t_idx
                tid = make_turn_id(sid, t_idx)
                per_sess_turns.setdefault(sid, {}).setdefault(
                    tid,
                    TurnRecord(turn_id=tid, session_id=sid, turn_index=t_idx, model=model, created_at=created_at),
                )
                call_id = f"ca_{generation}_{mid}"
                msg_turn_map[mid] = (t_idx, tid, call_id)

                tokens = mdata.get("tokens")
                if isinstance(tokens, dict):
                    raw_in = tokens.get("input")
                    cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
                    cache_read = cache.get("read")
                    out_tok = tokens.get("output")
                    mc_conf: Optional[str] = None
                    if raw_in is not None:
                        c_val = int(cache_read) if cache_read is not None else 0
                        total_in: Optional[int] = int(raw_in) + c_val
                        uncached_in: Optional[int] = int(raw_in)
                    else:
                        total_in = None
                        c_val = int(cache_read) if cache_read is not None else None
                        uncached_in = None
                        mc_conf = Confidence.UNAVAILABLE
                    out_val = int(out_tok) if out_tok is not None else None
                    ratio = compute_cache_hit_ratio(total_in, c_val)
                    mc_payload = {
                        "model": model,
                        "input_tokens": total_in,
                        "uncached_input_tokens": uncached_in,
                        "cache_read_tokens": c_val,
                        "output_tokens": out_val,
                        "cache_hit_ratio": ratio,
                        "token_normalization": "opencode_input_plus_cache_read",
                    }
                    mc_json = json.dumps(mc_payload, ensure_ascii=False)
                    mc_span_id = make_span_id(gen_key, m_rowid, 0, SpanKind.MODEL_CALL)
                    per_sess_spans.setdefault(sid, []).append(
                        SpanRecord(
                            span_id=mc_span_id,
                            turn_id=tid,
                            step_index=m_rowid,
                            kind=SpanKind.MODEL_CALL,
                            name=model or "model_call",
                            payload_json=mc_json,
                            byte_size=_utf8_bytes(mc_json),
                            status="DONE",
                            created_at=created_at,
                            source_file=source_file,
                            source_offset=m_rowid,
                            call_id=call_id,
                            confidence=mc_conf,
                            source_line=m_rowid,
                            sub_index=0,
                        )
                    )

        for p in new_parts:
            raw_sid = str(p["session_id"])
            sid = f"codearts_{raw_sid}"
            mid = str(p["message_id"])
            p_rowid = int(p["rowid"])
            created_at = _utc_iso_from_ms(p["time_created"])
            try:
                pdata = json.loads(p["data"] or "{}")
            except json.JSONDecodeError:
                pdata = {}
            ptype = str(pdata.get("type") or "")

            info = msg_turn_map.get(mid)
            if info is None:
                t_idx = max(1, int(turn_idx_by_sess.get(sid, 1)))
                tid = make_turn_id(sid, t_idx)
                call_id = ""
            else:
                t_idx, tid, call_id = info
            per_sess_turns.setdefault(sid, {}).setdefault(
                tid,
                TurnRecord(turn_id=tid, session_id=sid, turn_index=t_idx, created_at=created_at),
            )

            if ptype == "text":
                txt = str(pdata.get("text") or "")
                if not txt:
                    continue
                is_user_msg = not bool(call_id)
                kind = SpanKind.USER if is_user_msg else SpanKind.ASSISTANT
                if is_user_msg:
                    per_sess_turns[sid][tid].user_input = txt[:4000]
                per_sess_spans.setdefault(sid, []).append(
                    SpanRecord(
                        span_id=make_span_id(gen_key, p_rowid, 1, kind),
                        turn_id=tid,
                        step_index=p_rowid,
                        kind=kind,
                        name="user_input" if is_user_msg else "assistant",
                        payload_json=json.dumps({"content": txt, "user_text": txt} if is_user_msg else {"content": txt}, ensure_ascii=False),
                        byte_size=_utf8_bytes(txt),
                        status="DONE",
                        created_at=created_at,
                        source_file=source_file,
                        source_offset=p_rowid,
                        call_id=call_id or None,
                        source_line=p_rowid,
                        sub_index=1,
                    )
                )
            elif ptype == "reasoning":
                txt = str(pdata.get("text") or "")
                if not txt:
                    continue
                per_sess_spans.setdefault(sid, []).append(
                    SpanRecord(
                        span_id=make_span_id(gen_key, p_rowid, 1, SpanKind.THINKING),
                        turn_id=tid,
                        step_index=p_rowid,
                        kind=SpanKind.THINKING,
                        name="thinking",
                        payload_json=json.dumps({"content": txt}, ensure_ascii=False),
                        byte_size=_utf8_bytes(txt),
                        status="DONE",
                        created_at=created_at,
                        source_file=source_file,
                        source_offset=p_rowid,
                        call_id=call_id or None,
                        source_line=p_rowid,
                        sub_index=1,
                    )
                )
            elif ptype == "tool":
                t_name = str(pdata.get("tool") or "tool")
                t_state = pdata.get("state") if isinstance(pdata.get("state"), dict) else {}
                tc_span_id = make_span_id(gen_key, p_rowid, 1, SpanKind.TOOL_CALL)
                tc_payload = {
                    "name": t_name,
                    "args": t_state.get("input"),
                    "tool_call_id": pdata.get("callID"),
                }
                tc_json = json.dumps(tc_payload, ensure_ascii=False)
                per_sess_spans.setdefault(sid, []).append(
                    SpanRecord(
                        span_id=tc_span_id,
                        turn_id=tid,
                        step_index=p_rowid,
                        kind=SpanKind.TOOL_CALL,
                        name=t_name,
                        payload_json=tc_json,
                        byte_size=_utf8_bytes(tc_json),
                        status=str(t_state.get("status") or "DONE").upper(),
                        created_at=created_at,
                        source_file=source_file,
                        source_offset=p_rowid,
                        call_id=call_id or None,
                        source_line=p_rowid,
                        sub_index=1,
                    )
                )
                out_val = t_state.get("output")
                if out_val is not None:
                    out_str = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
                    per_sess_spans.setdefault(sid, []).append(
                        SpanRecord(
                            span_id=make_span_id(gen_key, p_rowid, 2, SpanKind.TOOL_RESULT),
                            turn_id=tid,
                            step_index=p_rowid,
                            kind=SpanKind.TOOL_RESULT,
                            name=t_name,
                            payload_json=json.dumps({"content": out_str, "tool_call_id": pdata.get("callID")}, ensure_ascii=False),
                            byte_size=_utf8_bytes(out_str),
                            status=str(t_state.get("status") or "DONE").upper(),
                            created_at=created_at,
                            source_file=source_file,
                            source_offset=p_rowid,
                            parent_span_id=tc_span_id,
                            call_id=call_id or None,
                            source_line=p_rowid,
                            sub_index=2,
                        )
                    )

        # Persist each touched session and advance SQLite watermark cursor
        new_state = {
            "generation": generation,
            "last_msg_rowid": int(max_msg),
            "last_part_rowid": int(max_part),
            "turn_idx_by_sess": turn_idx_by_sess,
            "msg_turn_map": {k: list(v) for k, v in list(msg_turn_map.items())[-512:]},
        }
        new_cursor = FileCursor(
            source_file=source_file,
            adapter_type=self.adapter_type,
            session_id=self.session_id_for_file(resolved),
            inode=inode,
            mtime_ns=mtime_ns,
            file_size=file_size,
            byte_offset=int(max_part),
            line_number=int(max_msg),
            parser_state_json=json.dumps(new_state, ensure_ascii=False),
        )

        total_inserted = 0
        all_sids = sorted(set(per_sess_turns.keys()) | set(per_sess_spans.keys()))
        if not all_sids:
            self.storage.commit_file_batch(
                session=None,
                turns=[],
                spans=[],
                cursor=new_cursor,
                mark_existing_stale=mark_stale,
                stale_reason=stale_reason,
            )
            return {"skipped": False, "reset": mark_stale, "inserted_spans": 0, "errors_logged": 0}

        for idx, sid in enumerate(all_sids):
            raw_sid = sid[len("codearts_") :]
            smeta = sess_rows.get(raw_sid, {})
            srec = SessionRecord(
                session_id=sid,
                source_type=self.adapter_type,
                title=str(smeta.get("title") or sid),
                workspace=str(smeta.get("directory") or ""),
                model=per_sess_model.get(sid, ""),
                started_at=_utc_iso_from_ms(smeta.get("time_created")),
                updated_at=_utc_iso_from_ms(smeta.get("time_updated")),
                capability_profile=self.capability_profile(),
                source_file=source_file,
                evidence_status=EvidenceStatus.VALID,
            )
            res = self.storage.commit_file_batch(
                session=srec,
                turns=list(per_sess_turns.get(sid, {}).values()),
                spans=per_sess_spans.get(sid, []),
                cursor=new_cursor,
                mark_existing_stale=(mark_stale and idx == 0),
                stale_reason=(stale_reason if idx == 0 else ""),
                simulate_failure_after_spans=simulate_failure_after_spans,
            )
            total_inserted += res["inserted_spans"]

        return {
            "skipped": False,
            "reset": mark_stale,
            "inserted_spans": total_inserted,
            "errors_logged": 0,
        }
