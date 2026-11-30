"""Codex Desktop / CLI rollout JSONL adapter (PRD v1.4 Stage 2 / F1.2).

Reuses BaseLogAdapter completely for incremental offset tracking, deduplication,
file truncation/recreation recovery, half-line retry, dirty-line skipping, and
atomic SQLite commits — implementing ONLY Codex-specific discovery & single-line parsing.

Verified token semantics (OpenAI Codex Responses API):
- `event_msg` (`payload.type == "token_count"`) carries `info.total_token_usage`
  (cumulative session snapshot) and `info.last_token_usage` (single model call).
- In OpenAI usage accounting, `input_tokens` ALREADY includes `cached_input_tokens`
  (unlike Antigravity where raw `input_tokens` is uncached only).
- Rate-limit updates may re-emit identical `total_token_usage` snapshots; this
  adapter deduplicates via `last_total_token_usage` in parser_state so identical
  snapshots are never double-counted as extra model calls.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from adapters.base import BaseLogAdapter, ParseContext
from core.schema import (
    Confidence,
    SpanKind,
    SpanRecord,
    TurnRecord,
    compute_cache_hit_ratio,
    make_span_id,
    make_turn_id,
)
from core.storage import TraceStorage

DEFAULT_CODEX_HOME = Path.home() / ".codex"


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _make_gen_span_id(
    source_file: str,
    generation: int,
    source_offset: int,
    sub_index: int,
    kind: str,
) -> str:
    key = source_file if generation == 0 else f"{source_file}#gen{generation}"
    return make_span_id(key, source_offset, sub_index, kind)


def _extract_message_text(content: Any) -> str:
    """Extract readable text from Codex response_item.message content blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: List[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            txt = block.get("text") or block.get("input_text") or block.get("output_text")
            if isinstance(txt, str) and txt:
                parts.append(txt)
    return "\n".join(parts)


def _extract_reasoning_text(payload: Dict[str, Any]) -> str:
    summary = payload.get("summary")
    if isinstance(summary, list):
        parts = [
            str(item.get("text") or "")
            for item in summary
            if isinstance(item, dict) and item.get("text")
        ]
        if parts:
            return "\n".join(parts)
    if isinstance(payload.get("text"), str):
        return payload["text"]
    return ""


def _parse_args_maybe_json(raw_args: Any) -> Any:
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return raw_args
    return raw_args


def _is_injected_user_wrapper(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("<environment_context>") or stripped.startswith("<permissions instructions>")


class CodexAdapter(BaseLogAdapter):
    """Local adapter for Codex Desktop App & Codex CLI rollout JSONL logs."""

    adapter_type = "local_codex"

    def __init__(
        self,
        storage: TraceStorage,
        roots: Optional[Sequence[Path]] = None,
        explicit_files: Optional[Sequence[Path]] = None,
        codex_home: Optional[Path] = None,
    ) -> None:
        super().__init__(storage)
        self.codex_home = Path(codex_home) if codex_home is not None else DEFAULT_CODEX_HOME
        if roots is not None:
            self.roots = [Path(r) for r in roots]
            self._check_state_db = False
        else:
            self.roots = [
                self.codex_home / "sessions",
                self.codex_home / "archived_sessions",
            ]
            self._check_state_db = True
        self.explicit_files = [Path(f) for f in explicit_files] if explicit_files else []

    def discover_files(self) -> List[Path]:
        found: List[Path] = []
        seen = set()

        def _add(p: Path) -> None:
            try:
                if p.is_file() and p.suffix == ".jsonl":
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
            except OSError:
                pass

        for f in self.explicit_files:
            _add(f)

        for root in self.roots:
            try:
                if not root.exists():
                    continue
                if root.is_file():
                    _add(root)
                    continue
                for p in root.rglob("*.jsonl"):
                    _add(p)
            except OSError:
                continue

        # Also inspect Codex Desktop state_5.sqlite threads.rollout_path (read-only)
        if self._check_state_db:
            state_db = self.codex_home / "state_5.sqlite"
            if state_db.is_file():
                try:
                    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True, timeout=1.0)
                    try:
                        rows = conn.execute(
                            "SELECT rollout_path FROM threads WHERE rollout_path IS NOT NULL AND rollout_path != ''"
                        ).fetchall()
                        for (rp_str,) in rows:
                            _add(Path(str(rp_str)))
                    finally:
                        conn.close()
                except (sqlite3.Error, OSError):
                    pass

        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found

    def session_id_for_file(self, path: Path) -> str:
        stem = path.stem
        if stem.startswith("rollout-"):
            digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
            tail = stem[-16:]
            safe_tail = "".join(c for c in tail if c.isalnum() or c in ("-", "_"))
            return f"codex_{safe_tail}_{digest}"
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]
        return f"codex_{digest}"

    def capability_profile(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter_type,
            "adapter_label": "Codex 桌面版 / CLI 本地日志",
            "version": "1.0",
            "token_normalization": "openai_input_includes_cached",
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
                "Codex rollout JSONL 中 OpenAI 口径的 input_tokens 已包含 cached_input_tokens，"
                "本适配器据此归一化 cache_hit_ratio = cached_input_tokens / input_tokens，"
                "并对限流心跳重复上报的相同 total_token_usage 快照自动去重。"
            ),
        }

    def parse_record(
        self,
        record: Dict[str, Any],
        ctx: ParseContext,
        source_offset: int,
        line_number: int,
    ) -> Tuple[List[TurnRecord], List[SpanRecord]]:
        state = ctx.parser_state
        rec_type = str(record.get("type") or "")
        timestamp = str(record.get("timestamp") or "")
        payload = record.get("payload")
        if not isinstance(payload, dict):
            payload = {}

        if timestamp:
            if not ctx.started_at or timestamp < ctx.started_at:
                ctx.started_at = timestamp
            if not ctx.updated_at or timestamp > ctx.updated_at:
                ctx.updated_at = timestamp

        turns_out: List[TurnRecord] = []
        spans_out: List[SpanRecord] = []

        def ensure_turn(user_text: str = "", start_new: bool = False) -> Tuple[int, str]:
            cur_idx = int(state.get("current_turn_index", 0))
            if start_new:
                cur_idx += 1
                state["current_turn_index"] = cur_idx
                state["active_call_id"] = None
                state["active_mc_span_id"] = None
            elif cur_idx <= 0:
                cur_idx = 1
                state["current_turn_index"] = cur_idx

            tid = make_turn_id(ctx.session_id, cur_idx)
            turns_out.append(
                TurnRecord(
                    turn_id=tid,
                    session_id=ctx.session_id,
                    turn_index=cur_idx,
                    user_input=user_text,
                    model=str(state.get("current_model") or ctx.session_model or ""),
                    created_at=timestamp,
                )
            )
            return cur_idx, tid

        # 1. Session & Turn metadata
        if rec_type == "session_meta":
            cwd = str(payload.get("cwd") or "")
            if cwd:
                ctx.session_workspace = cwd
                state["workspace"] = cwd
            model = str(payload.get("model") or "")
            if model:
                ctx.session_model = model
                state["current_model"] = model
            return turns_out, spans_out

        if rec_type == "turn_context":
            cwd = str(payload.get("cwd") or "")
            if cwd:
                ctx.session_workspace = cwd
            model = str(payload.get("model") or "")
            if model:
                ctx.session_model = model
                state["current_model"] = model
            return turns_out, spans_out

        # 2. Event messages (user_message, agent_reasoning, token_count)
        if rec_type == "event_msg":
            ev_type = str(payload.get("type") or "")

            if ev_type == "user_message":
                msg = str(payload.get("message") or "").strip()
                if not msg:
                    return turns_out, spans_out
                # Avoid duplicate user turn if response_item:message(user) just emitted same text
                if state.get("last_user_msg_hash") == hashlib.sha1(msg.encode("utf-8")).hexdigest()[:16]:
                    return turns_out, spans_out
                state["last_user_msg_hash"] = hashlib.sha1(msg.encode("utf-8")).hexdigest()[:16]
                _, tid = ensure_turn(user_text=msg[:4000], start_new=True)
                if not ctx.session_title:
                    ctx.session_title = msg.splitlines()[0][:120]
                u_payload = {"content": msg, "user_text": msg, "event_type": ev_type}
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.USER),
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.USER,
                        name="user_input",
                        payload_json=json.dumps(u_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(msg),
                        status="DONE",
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            if ev_type == "agent_reasoning":
                txt = str(payload.get("text") or "").strip()
                if not txt:
                    return turns_out, spans_out
                _, tid = ensure_turn(start_new=False)
                t_payload = {"content": txt, "event_type": ev_type}
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.THINKING),
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.THINKING,
                        name="thinking",
                        payload_json=json.dumps(t_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(txt),
                        status="DONE",
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=state.get("active_mc_span_id"),
                        call_id=state.get("active_call_id"),
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            if ev_type == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict):
                    return turns_out, spans_out
                total_u = info.get("total_token_usage")
                last_u = info.get("last_token_usage")

                # Deduplicate rate-limit heartbeat re-emissions carrying identical total_token_usage
                prev_total = state.get("last_total_token_usage")
                if isinstance(total_u, dict):
                    curr_sig = [
                        total_u.get("input_tokens"),
                        total_u.get("cached_input_tokens"),
                        total_u.get("output_tokens"),
                        total_u.get("total_tokens"),
                    ]
                    if prev_total == curr_sig:
                        return turns_out, spans_out
                    state["last_total_token_usage"] = curr_sig

                usage = last_u if isinstance(last_u, dict) else None
                if usage is None and isinstance(total_u, dict):
                    # Derive delta from previous total snapshot when last_token_usage is omitted
                    if isinstance(prev_total, list) and len(prev_total) == 4 and prev_total[0] is not None:
                        usage = {
                            "input_tokens": max(0, int(total_u.get("input_tokens", 0)) - int(prev_total[0] or 0)),
                            "cached_input_tokens": max(0, int(total_u.get("cached_input_tokens", 0)) - int(prev_total[1] or 0)),
                            "output_tokens": max(0, int(total_u.get("output_tokens", 0)) - int(prev_total[2] or 0)),
                        }
                    else:
                        usage = total_u

                if not isinstance(usage, dict):
                    return turns_out, spans_out

                raw_in = usage.get("input_tokens")
                cached_in = usage.get("cached_input_tokens")
                out_tok = usage.get("output_tokens")

                mc_conf: Optional[str] = None
                if raw_in is not None:
                    total_in: Optional[int] = int(raw_in)
                    cache_val: Optional[int] = int(cached_in) if cached_in is not None else None
                    uncached_in: Optional[int] = (
                        max(0, total_in - cache_val) if cache_val is not None else None
                    )
                    if cache_val is None:
                        mc_conf = Confidence.ESTIMATED
                else:
                    total_in = None
                    cache_val = int(cached_in) if cached_in is not None else None
                    uncached_in = None
                    mc_conf = Confidence.UNAVAILABLE

                out_val = int(out_tok) if out_tok is not None else None
                ratio = compute_cache_hit_ratio(total_in, cache_val)

                _, tid = ensure_turn(start_new=False)
                call_seq = int(state.get("call_seq", 0)) + 1
                state["call_seq"] = call_seq
                call_id = f"codex_call_{ctx.generation}_{call_seq}"
                mc_span_id = _make_gen_span_id(
                    ctx.source_file, ctx.generation, source_offset, 0, SpanKind.MODEL_CALL
                )
                state["active_call_id"] = call_id
                state["active_mc_span_id"] = mc_span_id

                model = str(state.get("current_model") or ctx.session_model or "")
                mc_payload = {
                    "model": model,
                    "input_tokens": total_in,
                    "uncached_input_tokens": uncached_in,
                    "cache_read_tokens": cache_val,
                    "output_tokens": out_val,
                    "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                    "cache_hit_ratio": ratio,
                    "model_context_window": info.get("model_context_window"),
                    "token_normalization": "openai_input_includes_cached",
                }
                mc_json = json.dumps(mc_payload, ensure_ascii=False)
                spans_out.append(
                    SpanRecord(
                        span_id=mc_span_id,
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.MODEL_CALL,
                        name=model or "model_call",
                        payload_json=mc_json,
                        byte_size=_utf8_bytes(mc_json),
                        status="DONE",
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        call_id=call_id,
                        confidence=mc_conf,
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            return turns_out, spans_out

        # 3. Response items (messages, reasoning, function/custom tool calls & outputs)
        if rec_type == "response_item":
            item_type = str(payload.get("type") or "")

            if item_type == "message":
                role = str(payload.get("role") or "")
                text = _extract_message_text(payload.get("content")).strip()
                if not text:
                    return turns_out, spans_out

                if role == "user":
                    if _is_injected_user_wrapper(text):
                        return turns_out, spans_out
                    sig = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
                    if state.get("last_user_msg_hash") == sig:
                        return turns_out, spans_out
                    state["last_user_msg_hash"] = sig
                    _, tid = ensure_turn(user_text=text[:4000], start_new=True)
                    if not ctx.session_title:
                        ctx.session_title = text.splitlines()[0][:120]
                    spans_out.append(
                        SpanRecord(
                            span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.USER),
                            turn_id=tid,
                            step_index=line_number,
                            kind=SpanKind.USER,
                            name="user_input",
                            payload_json=json.dumps({"content": text, "user_text": text}, ensure_ascii=False),
                            byte_size=_utf8_bytes(text),
                            status="DONE",
                            created_at=timestamp,
                            source_file=ctx.source_file,
                            source_offset=source_offset,
                            source_line=line_number,
                            sub_index=0,
                        )
                    )
                    return turns_out, spans_out

                if role == "assistant":
                    _, tid = ensure_turn(start_new=False)
                    spans_out.append(
                        SpanRecord(
                            span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.ASSISTANT),
                            turn_id=tid,
                            step_index=line_number,
                            kind=SpanKind.ASSISTANT,
                            name="assistant",
                            payload_json=json.dumps({"content": text}, ensure_ascii=False),
                            byte_size=_utf8_bytes(text),
                            status="DONE",
                            created_at=timestamp,
                            source_file=ctx.source_file,
                            source_offset=source_offset,
                            parent_span_id=state.get("active_mc_span_id"),
                            call_id=state.get("active_call_id"),
                            source_line=line_number,
                            sub_index=0,
                        )
                    )
                    return turns_out, spans_out

            if item_type == "reasoning":
                txt = _extract_reasoning_text(payload).strip()
                if not txt:
                    return turns_out, spans_out
                _, tid = ensure_turn(start_new=False)
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.THINKING),
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.THINKING,
                        name="thinking",
                        payload_json=json.dumps({"content": txt}, ensure_ascii=False),
                        byte_size=_utf8_bytes(txt),
                        status="DONE",
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=state.get("active_mc_span_id"),
                        call_id=state.get("active_call_id"),
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            if item_type in ("function_call", "custom_tool_call", "local_shell_call"):
                _, tid = ensure_turn(start_new=False)
                tc_name = str(payload.get("name") or ("local_shell" if item_type == "local_shell_call" else "tool_call"))
                raw_call_id = str(payload.get("call_id") or payload.get("id") or "")
                raw_args = (
                    payload.get("arguments")
                    if "arguments" in payload
                    else payload.get("input", payload.get("action"))
                )
                parsed_args = _parse_args_maybe_json(raw_args)
                tc_payload = {
                    "name": tc_name,
                    "args": parsed_args,
                    "tool_call_id": raw_call_id,
                    "raw_item_type": item_type,
                }
                tc_json = json.dumps(tc_payload, ensure_ascii=False)
                tc_span_id = _make_gen_span_id(
                    ctx.source_file, ctx.generation, source_offset, 0, SpanKind.TOOL_CALL
                )
                if raw_call_id:
                    tc_map = dict(state.get("tool_call_map") or {})
                    tc_map[raw_call_id] = {
                        "span_id": tc_span_id,
                        "call_id": state.get("active_call_id"),
                        "name": tc_name,
                    }
                    # Cap state size while preserving recent tool call linkage
                    if len(tc_map) > 128:
                        for old_k in list(tc_map.keys())[:-128]:
                            tc_map.pop(old_k, None)
                    state["tool_call_map"] = tc_map

                spans_out.append(
                    SpanRecord(
                        span_id=tc_span_id,
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.TOOL_CALL,
                        name=tc_name,
                        payload_json=tc_json,
                        byte_size=_utf8_bytes(tc_json),
                        status=str(payload.get("status") or "DONE").upper(),
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=state.get("active_mc_span_id"),
                        call_id=state.get("active_call_id"),
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            if item_type in ("function_call_output", "custom_tool_call_output"):
                _, tid = ensure_turn(start_new=False)
                raw_call_id = str(payload.get("call_id") or "")
                output_val = payload.get("output")
                out_str = output_val if isinstance(output_val, str) else json.dumps(output_val, ensure_ascii=False)
                tc_map = state.get("tool_call_map") or {}
                matched = tc_map.get(raw_call_id) if raw_call_id else None

                tr_payload = {
                    "content": out_str,
                    "tool_call_id": raw_call_id,
                    "raw_item_type": item_type,
                }
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(
                            ctx.source_file, ctx.generation, source_offset, 0, SpanKind.TOOL_RESULT
                        ),
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.TOOL_RESULT,
                        name=(matched["name"] if matched else "tool_result"),
                        payload_json=json.dumps(tr_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(out_str),
                        status="DONE",
                        created_at=timestamp,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=(matched["span_id"] if matched else state.get("active_mc_span_id")),
                        call_id=(matched["call_id"] if matched else state.get("active_call_id")),
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

        return turns_out, spans_out
