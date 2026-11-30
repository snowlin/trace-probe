"""WorkBuddy local projects/*.jsonl adapter (PRD v1.4 F1.4).

Reuses BaseLogAdapter completely for incremental offset tracking, deduplication,
truncation/recreation recovery, half-line retry, dirty-line skipping, and atomic commits.

Verified real-log semantics (~/.workbuddy/projects/*/*.jsonl, 2026-11-30):
- Timestamps are integer epoch milliseconds (converted to canonical UTC ISO-8601).
- `ai-title` supplies human-readable `aiTitle`; `session-meta` & `cwd` give metadata.
- `message` (`role == "user"`) with `providerData.startsNewUserRequest` starts a Turn.
- `reasoning` carries thinking blocks in `rawContent` (or `content`).
- `function_call` / assistant `message` carry `message.usage` (with `input_tokens`,
  `cache_read_input_tokens`, `output_tokens`, `total_tokens`) where `input_tokens`
  ALREADY includes `cache_read_input_tokens`.
- `providerData.messageId` groups reasoning + tool calls + usage of a single model call
  and prevents duplicate `model_call` spans if multiple items share the same messageId.
- `function_call_result` matches `function_call` via `callId`.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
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

DEFAULT_WORKBUDDY_PROJECTS_ROOT = Path.home() / ".workbuddy" / "projects"
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder\b[^>]*>.*?</system-reminder>", re.DOTALL | re.IGNORECASE)


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _ts_to_utc_iso(raw_ts: Any) -> str:
    if raw_ts is None or raw_ts == "":
        return ""
    if isinstance(raw_ts, (int, float)):
        secs = raw_ts / 1000.0 if raw_ts > 1e11 else float(raw_ts)
        try:
            return datetime.fromtimestamp(secs, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return ""
    return str(raw_ts)


def _extract_blocks_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        txt = val.get("text") or val.get("content")
        return str(txt) if isinstance(txt, str) else json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        parts: List[str] = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _strip_system_reminders(text: str) -> str:
    cleaned = _SYSTEM_REMINDER_RE.sub("", text).strip()
    return cleaned if cleaned else text.strip()


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, str):
        s = raw.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return raw
    return raw


def _make_gen_span_id(
    source_file: str,
    generation: int,
    source_offset: int,
    sub_index: int,
    kind: str,
) -> str:
    key = source_file if generation == 0 else f"{source_file}#gen{generation}"
    return make_span_id(key, source_offset, sub_index, kind)


class WorkBuddyAdapter(BaseLogAdapter):
    """Local adapter for WorkBuddy ~/.workbuddy/projects/*/*.jsonl sessions."""

    adapter_type = "local_workbuddy"

    def __init__(
        self,
        storage: TraceStorage,
        roots: Optional[Sequence[Path]] = None,
        explicit_files: Optional[Sequence[Path]] = None,
    ) -> None:
        super().__init__(storage)
        self.roots = [Path(r) for r in roots] if roots is not None else [DEFAULT_WORKBUDDY_PROJECTS_ROOT]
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

        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found

    def session_id_for_file(self, path: Path) -> str:
        stem = "".join(c for c in path.stem if c.isalnum() or c in ("-", "_"))[:48]
        if stem:
            return f"wb_{stem}"
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]
        return f"wb_{digest}"

    def capability_profile(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter_type,
            "adapter_label": "WorkBuddy 本地日志",
            "version": "1.0",
            "token_normalization": "workbuddy_input_includes_cache_read",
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
                "已实测核实：WorkBuddy projects/*/*.jsonl 中 message.usage.input_tokens "
                "已包含 cache_read_input_tokens，本适配器按 providerData.messageId 聚合并去重单次模型调用，"
                "归一化 cache_hit_ratio = cache_read_input_tokens / input_tokens。"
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
        created_at = _ts_to_utc_iso(record.get("timestamp"))
        pd = record.get("providerData") if isinstance(record.get("providerData"), dict) else {}
        cwd = str(record.get("cwd") or "")

        if cwd and not ctx.session_workspace:
            ctx.session_workspace = cwd
        if created_at:
            if not ctx.started_at or created_at < ctx.started_at:
                ctx.started_at = created_at
            if not ctx.updated_at or created_at > ctx.updated_at:
                ctx.updated_at = created_at

        model = str(pd.get("model") or pd.get("requestModelName") or pd.get("requestModelId") or "")
        if model:
            ctx.session_model = model
            state["current_model"] = model
        else:
            model = str(state.get("current_model") or ctx.session_model or "")

        turns_out: List[TurnRecord] = []
        spans_out: List[SpanRecord] = []

        # Title & non-trace snapshots
        if rec_type == "ai-title":
            ai_title = str(record.get("aiTitle") or "").strip()
            if ai_title:
                ctx.session_title = ai_title[:120]
            return turns_out, spans_out

        if rec_type in ("session-meta", "file-history-snapshot"):
            return turns_out, spans_out

        def ensure_turn(user_text: str = "", start_new: bool = False) -> Tuple[int, str]:
            cur_idx = int(state.get("current_turn_index", 0))
            if start_new:
                cur_idx += 1
                state["current_turn_index"] = cur_idx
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
                    model=model,
                    created_at=created_at,
                )
            )
            return cur_idx, tid

        def resolve_call_id() -> Optional[str]:
            mid = pd.get("messageId")
            if mid:
                return f"wb_{ctx.generation}_{mid}"
            return state.get("active_call_id")

        def maybe_emit_model_call(tid: str) -> Tuple[Optional[str], Optional[str]]:
            """Emit a single deduplicated model_call span when usage is present for this messageId."""
            msg_obj = record.get("message") if isinstance(record.get("message"), dict) else {}
            usage = msg_obj.get("usage") or pd.get("usage")
            call_id = resolve_call_id()
            emitted_map: Dict[str, str] = dict(state.get("mc_by_call_id") or {})

            if call_id and call_id in emitted_map:
                state["active_call_id"] = call_id
                state["active_mc_span_id"] = emitted_map[call_id]
                return call_id, emitted_map[call_id]

            if not isinstance(usage, dict):
                return call_id, state.get("active_mc_span_id")

            raw_in = usage.get("input_tokens")
            cache_read = usage.get("cache_read_input_tokens")
            if cache_read is None:
                cache_read = usage.get("cached_input_tokens")
            out_tok = usage.get("output_tokens")

            mc_conf: Optional[str] = None
            if raw_in is not None:
                total_in: Optional[int] = int(raw_in)
                cache_val: Optional[int] = int(cache_read) if cache_read is not None else 0
                uncached_in: Optional[int] = max(0, total_in - cache_val)
            else:
                total_in = None
                cache_val = int(cache_read) if cache_read is not None else None
                uncached_in = None
                mc_conf = Confidence.UNAVAILABLE

            out_val = int(out_tok) if out_tok is not None else None
            ratio = compute_cache_hit_ratio(total_in, cache_val)

            if not call_id:
                seq = int(state.get("call_seq", 0)) + 1
                state["call_seq"] = seq
                call_id = f"wb_{ctx.generation}_seq{seq}"

            mc_span_id = _make_gen_span_id(
                ctx.source_file, ctx.generation, source_offset, 0, SpanKind.MODEL_CALL
            )
            mc_payload = {
                "model": model,
                "input_tokens": total_in,
                "uncached_input_tokens": uncached_in,
                "cache_read_tokens": cache_val,
                "output_tokens": out_val,
                "cache_hit_ratio": ratio,
                "step_seq": pd.get("stepSeq"),
                "token_normalization": "workbuddy_input_includes_cache_read",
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
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    call_id=call_id,
                    confidence=mc_conf,
                    source_line=line_number,
                    sub_index=0,
                )
            )
            emitted_map[call_id] = mc_span_id
            if len(emitted_map) > 256:
                for old_k in list(emitted_map.keys())[:-256]:
                    emitted_map.pop(old_k, None)
            state["mc_by_call_id"] = emitted_map
            state["active_call_id"] = call_id
            state["active_mc_span_id"] = mc_span_id
            return call_id, mc_span_id

        # 1. Messages (user / assistant)
        if rec_type == "message":
            role = str(record.get("role") or "")
            raw_text = _extract_blocks_text(record.get("content"))
            if role == "user":
                cleaned = _strip_system_reminders(raw_text)
                starts_new = bool(pd.get("startsNewUserRequest", True))
                _, tid = ensure_turn(user_text=cleaned[:4000], start_new=starts_new)
                if not ctx.session_title and cleaned:
                    ctx.session_title = cleaned.splitlines()[0][:120]
                u_payload = {"content": raw_text, "user_text": cleaned}
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.USER),
                        turn_id=tid,
                        step_index=line_number,
                        kind=SpanKind.USER,
                        name="user_input",
                        payload_json=json.dumps(u_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(raw_text),
                        status="DONE",
                        created_at=created_at,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        source_line=line_number,
                        sub_index=0,
                    )
                )
                return turns_out, spans_out

            if role == "assistant":
                _, tid = ensure_turn(start_new=False)
                call_id, mc_span_id = maybe_emit_model_call(tid)
                if raw_text:
                    spans_out.append(
                        SpanRecord(
                            span_id=_make_gen_span_id(
                                ctx.source_file, ctx.generation, source_offset, 1, SpanKind.ASSISTANT
                            ),
                            turn_id=tid,
                            step_index=line_number,
                            kind=SpanKind.ASSISTANT,
                            name="assistant",
                            payload_json=json.dumps({"content": raw_text}, ensure_ascii=False),
                            byte_size=_utf8_bytes(raw_text),
                            status=str(record.get("status") or "DONE").upper(),
                            created_at=created_at,
                            source_file=ctx.source_file,
                            source_offset=source_offset,
                            parent_span_id=mc_span_id,
                            call_id=call_id,
                            source_line=line_number,
                            sub_index=1,
                        )
                    )
                return turns_out, spans_out

        # 2. Reasoning
        if rec_type == "reasoning":
            txt = _extract_blocks_text(record.get("rawContent")) or _extract_blocks_text(record.get("content"))
            txt = txt.strip()
            if not txt:
                return turns_out, spans_out
            _, tid = ensure_turn(start_new=False)
            call_id = resolve_call_id()
            emitted_map = state.get("mc_by_call_id") or {}
            mc_span_id = emitted_map.get(call_id) if call_id else state.get("active_mc_span_id")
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
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    parent_span_id=mc_span_id,
                    call_id=call_id,
                    source_line=line_number,
                    sub_index=0,
                )
            )
            return turns_out, spans_out

        # 3. Function Call
        if rec_type == "function_call":
            _, tid = ensure_turn(start_new=False)
            call_id, mc_span_id = maybe_emit_model_call(tid)
            tc_name = str(record.get("name") or "tool_call")
            raw_call_id = str(record.get("callId") or record.get("id") or "")
            parsed_args = _parse_json_maybe(record.get("arguments"))
            tc_payload = {
                "name": tc_name,
                "args": parsed_args,
                "tool_call_id": raw_call_id,
            }
            tc_json = json.dumps(tc_payload, ensure_ascii=False)
            tc_span_id = _make_gen_span_id(
                ctx.source_file, ctx.generation, source_offset, 1, SpanKind.TOOL_CALL
            )
            if raw_call_id:
                tc_map = dict(state.get("tool_call_map") or {})
                tc_map[raw_call_id] = {
                    "span_id": tc_span_id,
                    "call_id": call_id,
                    "name": tc_name,
                }
                if len(tc_map) > 256:
                    for old_k in list(tc_map.keys())[:-256]:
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
                    status="DONE",
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    parent_span_id=mc_span_id,
                    call_id=call_id,
                    source_line=line_number,
                    sub_index=1,
                )
            )
            return turns_out, spans_out

        # 4. Function Call Result
        if rec_type == "function_call_result":
            _, tid = ensure_turn(start_new=False)
            raw_call_id = str(record.get("callId") or "")
            out_text = _extract_blocks_text(record.get("output"))
            tc_map = state.get("tool_call_map") or {}
            matched = tc_map.get(raw_call_id) if raw_call_id else None
            raw_status = str(record.get("status") or "DONE").upper()
            norm_status = "DONE" if raw_status in ("COMPLETED", "SUCCESS", "OK", "DONE") else raw_status

            tr_payload = {
                "content": out_text,
                "tool_call_id": raw_call_id,
                "raw_status": record.get("status"),
            }
            spans_out.append(
                SpanRecord(
                    span_id=_make_gen_span_id(
                        ctx.source_file, ctx.generation, source_offset, 0, SpanKind.TOOL_RESULT
                    ),
                    turn_id=tid,
                    step_index=line_number,
                    kind=SpanKind.TOOL_RESULT,
                    name=(matched["name"] if matched else str(record.get("name") or "tool_result")),
                    payload_json=json.dumps(tr_payload, ensure_ascii=False),
                    byte_size=_utf8_bytes(out_text),
                    status=norm_status,
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    parent_span_id=(matched["span_id"] if matched else state.get("active_mc_span_id")),
                    call_id=(matched["call_id"] if matched else resolve_call_id()),
                    source_line=line_number,
                    sub_index=0,
                )
            )
            return turns_out, spans_out

        return turns_out, spans_out
