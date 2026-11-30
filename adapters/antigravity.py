"""Antigravity local transcript.jsonl / transcript_full.jsonl adapter (PRD v1.4 F1.1)."""
from __future__ import annotations

import hashlib
import json
import re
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

DEFAULT_AGY_ROOT = Path.home() / ".gemini" / "antigravity" / "brain"
_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _clean_user_text(raw: str) -> str:
    m = _USER_REQ_RE.search(raw)
    return m.group(1).strip() if m else raw.strip()


def _make_gen_span_id(
    source_file: str,
    generation: int,
    source_offset: int,
    sub_index: int,
    kind: str,
) -> str:
    key = source_file if generation == 0 else f"{source_file}#gen{generation}"
    return make_span_id(key, source_offset, sub_index, kind)


class AntigravityAdapter(BaseLogAdapter):
    """Parser for Antigravity brain/*/.system_generated/logs/transcript.jsonl.

    Verified real-log token semantics (2026-11-30):
    - Each PLANNER_RESPONSE represents a SINGLE model call (not cumulative snapshot).
    - Raw `input_tokens` is UNCACHED input tokens only; `cache_read_tokens` is cached input.
    - Normalized single-call `input_tokens = raw_input_tokens + cache_read_tokens`.
    - Normalized `cache_hit_ratio = cache_read_tokens / (raw_input_tokens + cache_read_tokens)`.
    """

    adapter_type = "local_agy"

    def __init__(
        self,
        storage: TraceStorage,
        roots: Optional[Sequence[Path]] = None,
        explicit_files: Optional[Sequence[Path]] = None,
    ) -> None:
        super().__init__(storage)
        self.roots = [Path(r) for r in roots] if roots is not None else [DEFAULT_AGY_ROOT]
        self.explicit_files = [Path(f) for f in explicit_files] if explicit_files else []

    def discover_files(self) -> List[Path]:
        found: List[Path] = []
        seen = set()

        for f in self.explicit_files:
            if f.is_file():
                rf = f.resolve()
                if rf not in seen:
                    seen.add(rf)
                    found.append(rf)

        for root in self.roots:
            if not root.exists():
                continue
            if root.is_file() and root.name == "transcript.jsonl":
                rf = root.resolve()
                if rf not in seen:
                    seen.add(rf)
                    found.append(rf)
                continue
            try:
                candidates = list(root.glob("*/.system_generated/logs/transcript.jsonl"))
                direct = root / ".system_generated" / "logs" / "transcript.jsonl"
                if direct.is_file():
                    candidates.append(direct)
                for p in candidates:
                    if p.is_file():
                        rp = p.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            found.append(rp)
            except OSError:
                # Gracefully ignore permission-restricted parent directories
                continue

        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return found

    def session_id_for_file(self, path: Path) -> str:
        parts = path.parts
        try:
            idx = parts.index(".system_generated")
            if idx >= 1:
                return f"agy_{parts[idx - 1]}"
        except ValueError:
            pass
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]
        return f"agy_{digest}"

    def capability_profile(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter_type,
            "adapter_label": "Antigravity 本地日志",
            "version": "1.0",
            "token_normalization": "antigravity_uncached_plus_cache_read",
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
                "已实测核实：Antigravity 原始 PLANNER_RESPONSE 为单次模型调用，"
                "原始 input_tokens 为未命中缓存输入，本适配器已归一化为 "
                "total_input_tokens = raw_input_tokens + cache_read_tokens。"
                "原始日志未提供 TTFT 与完整模型组装输入。"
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
        step_index = int(record.get("step_index", line_number))
        status = str(record.get("status") or "DONE")
        created_at = str(record.get("created_at") or "")
        truncated_fields = set(record.get("truncated_fields") or [])

        if created_at:
            if not ctx.started_at or created_at < ctx.started_at:
                ctx.started_at = created_at
            if not ctx.updated_at or created_at > ctx.updated_at:
                ctx.updated_at = created_at

        turns_out: List[TurnRecord] = []
        spans_out: List[SpanRecord] = []

        # Helper to ensure an active turn exists even if log starts mid-turn
        def ensure_turn(user_text: str = "", start_new: bool = False) -> Tuple[int, str]:
            cur_idx = int(state.get("current_turn_index", 0))
            last_user_step = state.get("last_user_step_index")
            has_model_call_in_turn = bool(state.get("turn_has_model_call", False))

            if start_new:
                # Deduplicate consecutive retried USER_INPUT with identical step_index before any model call
                if cur_idx > 0 and last_user_step == step_index and not has_model_call_in_turn:
                    tid = make_turn_id(ctx.session_id, cur_idx)
                else:
                    cur_idx += 1
                    state["current_turn_index"] = cur_idx
                    state["last_user_step_index"] = step_index
                    state["turn_has_model_call"] = False
                    state["pending_tool_calls"] = []
                    tid = make_turn_id(ctx.session_id, cur_idx)
            else:
                if cur_idx <= 0:
                    cur_idx = 1
                    state["current_turn_index"] = cur_idx
                    state["turn_has_model_call"] = False
                    state["pending_tool_calls"] = []
                tid = make_turn_id(ctx.session_id, cur_idx)

            turns_out.append(
                TurnRecord(
                    turn_id=tid,
                    session_id=ctx.session_id,
                    turn_index=cur_idx,
                    user_input=user_text,
                    model=str(record.get("model") or ""),
                    created_at=created_at,
                )
            )
            return cur_idx, tid

        if rec_type == "USER_INPUT":
            raw_content = str(record.get("content") or "")
            cleaned = _clean_user_text(raw_content)
            turn_idx, turn_id = ensure_turn(user_text=cleaned[:4000], start_new=True)
            if not ctx.session_title and cleaned:
                ctx.session_title = cleaned.splitlines()[0][:120]

            payload = {
                "content": raw_content,
                "user_text": cleaned,
                "source": record.get("source"),
                "truncated_fields": sorted(truncated_fields),
            }
            is_trunc = "content" in truncated_fields
            spans_out.append(
                SpanRecord(
                    span_id=_make_gen_span_id(ctx.source_file, ctx.generation, source_offset, 0, SpanKind.USER),
                    turn_id=turn_id,
                    step_index=step_index,
                    kind=SpanKind.USER,
                    name="user_input",
                    payload_json=json.dumps(payload, ensure_ascii=False),
                    byte_size=_utf8_bytes(raw_content),
                    is_truncated=is_trunc,
                    status=status,
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    confidence=Confidence.ESTIMATED if is_trunc else None,
                    source_line=line_number,
                    sub_index=0,
                )
            )
            return turns_out, spans_out

        if rec_type == "PLANNER_RESPONSE":
            turn_idx, turn_id = ensure_turn(start_new=False)
            state["turn_has_model_call"] = True

            model = str(record.get("model") or "")
            if model:
                ctx.session_model = model

            raw_in = record.get("input_tokens")
            cache_read = record.get("cache_read_tokens")
            out_tok = record.get("output_tokens")

            # Verified Antigravity normalization: total_input = uncached_input + cache_read
            mc_confidence: Optional[str] = None
            if raw_in is not None and cache_read is not None:
                total_in: Optional[int] = int(raw_in) + int(cache_read)
                uncached_in: Optional[int] = int(raw_in)
                cache_val: Optional[int] = int(cache_read)
            elif raw_in is not None:
                total_in = int(raw_in)
                uncached_in = int(raw_in)
                cache_val = None
                mc_confidence = Confidence.ESTIMATED
            else:
                total_in = None
                uncached_in = None
                cache_val = int(cache_read) if cache_read is not None else None
                mc_confidence = Confidence.UNAVAILABLE

            out_val = int(out_tok) if out_tok is not None else None
            ratio = compute_cache_hit_ratio(total_in, cache_val)

            call_id = f"call_{ctx.generation}_{step_index}_{line_number}"
            mc_span_id = _make_gen_span_id(
                ctx.source_file, ctx.generation, source_offset, 0, SpanKind.MODEL_CALL
            )
            tool_calls = record.get("tool_calls") or []
            if not isinstance(tool_calls, list):
                tool_calls = []

            mc_payload = {
                "model": model,
                "input_tokens": total_in,
                "uncached_input_tokens": uncached_in,
                "cache_read_tokens": cache_val,
                "output_tokens": out_val,
                "cache_hit_ratio": ratio,
                "tool_call_count": len(tool_calls),
                "token_normalization": "raw_input_plus_cache_read",
            }
            mc_json = json.dumps(mc_payload, ensure_ascii=False)
            spans_out.append(
                SpanRecord(
                    span_id=mc_span_id,
                    turn_id=turn_id,
                    step_index=step_index,
                    kind=SpanKind.MODEL_CALL,
                    name=model or "model_call",
                    payload_json=mc_json,
                    byte_size=_utf8_bytes(mc_json),
                    is_truncated=False,
                    status=status,
                    created_at=created_at,
                    source_file=ctx.source_file,
                    source_offset=source_offset,
                    parent_span_id=None,
                    call_id=call_id,
                    confidence=mc_confidence,
                    source_line=line_number,
                    sub_index=0,
                )
            )

            sub_idx = 1
            thinking = record.get("thinking")
            if isinstance(thinking, str) and thinking:
                is_t_trunc = "thinking" in truncated_fields
                t_payload = {
                    "content": thinking,
                    "truncated_fields": ["thinking"] if is_t_trunc else [],
                }
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(
                            ctx.source_file, ctx.generation, source_offset, sub_idx, SpanKind.THINKING
                        ),
                        turn_id=turn_id,
                        step_index=step_index,
                        kind=SpanKind.THINKING,
                        name="thinking",
                        payload_json=json.dumps(t_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(thinking),
                        is_truncated=is_t_trunc,
                        status=status,
                        created_at=created_at,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=mc_span_id,
                        call_id=call_id,
                        confidence=Confidence.ESTIMATED if is_t_trunc else None,
                        source_line=line_number,
                        sub_index=sub_idx,
                    )
                )
                sub_idx += 1

            pending_tcs: List[Dict[str, Any]] = list(state.get("pending_tool_calls") or [])
            is_tc_trunc = "tool_calls" in truncated_fields
            for tc_i, tc in enumerate(tool_calls):
                tc_name = str(tc.get("name") or f"tool_{tc_i}") if isinstance(tc, dict) else f"tool_{tc_i}"
                tc_args = tc.get("args") if isinstance(tc, dict) else tc
                tc_payload = {
                    "name": tc_name,
                    "args": tc_args,
                    "tool_call_index": tc_i,
                    "truncated_fields": ["tool_calls"] if is_tc_trunc else [],
                }
                tc_json = json.dumps(tc_payload, ensure_ascii=False)
                tc_span_id = _make_gen_span_id(
                    ctx.source_file, ctx.generation, source_offset, sub_idx, SpanKind.TOOL_CALL
                )
                spans_out.append(
                    SpanRecord(
                        span_id=tc_span_id,
                        turn_id=turn_id,
                        step_index=step_index,
                        kind=SpanKind.TOOL_CALL,
                        name=tc_name,
                        payload_json=tc_json,
                        byte_size=_utf8_bytes(tc_json),
                        is_truncated=is_tc_trunc,
                        status=status,
                        created_at=created_at,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=mc_span_id,
                        call_id=call_id,
                        confidence=Confidence.ESTIMATED if is_tc_trunc else None,
                        source_line=line_number,
                        sub_index=sub_idx,
                    )
                )
                pending_tcs.append({"span_id": tc_span_id, "call_id": call_id, "name": tc_name})
                sub_idx += 1
            state["pending_tool_calls"] = pending_tcs[-64:]

            content = record.get("content")
            if isinstance(content, str) and content:
                is_c_trunc = "content" in truncated_fields
                a_payload = {
                    "content": content,
                    "truncated_fields": ["content"] if is_c_trunc else [],
                }
                spans_out.append(
                    SpanRecord(
                        span_id=_make_gen_span_id(
                            ctx.source_file, ctx.generation, source_offset, sub_idx, SpanKind.ASSISTANT
                        ),
                        turn_id=turn_id,
                        step_index=step_index,
                        kind=SpanKind.ASSISTANT,
                        name="assistant",
                        payload_json=json.dumps(a_payload, ensure_ascii=False),
                        byte_size=_utf8_bytes(content),
                        is_truncated=is_c_trunc,
                        status=status,
                        created_at=created_at,
                        source_file=ctx.source_file,
                        source_offset=source_offset,
                        parent_span_id=mc_span_id,
                        call_id=call_id,
                        confidence=Confidence.ESTIMATED if is_c_trunc else None,
                        source_line=line_number,
                        sub_index=sub_idx,
                    )
                )

            return turns_out, spans_out

        # GENERIC or other tool output records
        turn_idx, turn_id = ensure_turn(start_new=False)
        pending_tcs = list(state.get("pending_tool_calls") or [])
        parent_tc = pending_tcs.pop(0) if pending_tcs else None
        state["pending_tool_calls"] = pending_tcs

        raw_content = str(record.get("content") or "")
        err_text = str(record.get("error") or "")
        display_text = raw_content if raw_content else err_text
        is_trunc = "content" in truncated_fields or "error" in truncated_fields

        tr_payload = {
            "content": raw_content,
            "error": err_text if err_text else None,
            "raw_type": rec_type,
            "source": record.get("source"),
            "truncated_fields": sorted(truncated_fields),
        }
        spans_out.append(
            SpanRecord(
                span_id=_make_gen_span_id(
                    ctx.source_file, ctx.generation, source_offset, 0, SpanKind.TOOL_RESULT
                ),
                turn_id=turn_id,
                step_index=step_index,
                kind=SpanKind.TOOL_RESULT,
                name=(parent_tc["name"] if parent_tc else (rec_type or "tool_result")),
                payload_json=json.dumps(tr_payload, ensure_ascii=False),
                byte_size=_utf8_bytes(display_text),
                is_truncated=is_trunc,
                status=status,
                created_at=created_at,
                source_file=ctx.source_file,
                source_offset=source_offset,
                parent_span_id=parent_tc["span_id"] if parent_tc else None,
                call_id=parent_tc["call_id"] if parent_tc else None,
                confidence=Confidence.ESTIMATED if is_trunc else None,
                source_line=line_number,
                sub_index=0,
            )
        )
        return turns_out, spans_out

    def hydrate_span(self, span: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Lazy-load full record from sibling transcript_full.jsonl and update span in-place (F1.1/F3.3)."""
        source_file = span.get("source_file") or ""
        if not source_file:
            return None
        full_path = Path(source_file).parent / "transcript_full.jsonl"
        if not full_path.is_file():
            return None

        target_line = int(span.get("source_line", -1))
        target_step = int(span.get("step_index", -1))
        full_rec = _read_jsonl_line_by_index(full_path, target_line, expected_step=target_step)
        if full_rec is None:
            return None

        kind = span.get("kind")
        try:
            old_payload = json.loads(span.get("payload_json") or "{}")
            if not isinstance(old_payload, dict):
                old_payload = {}
        except json.JSONDecodeError:
            old_payload = {}

        if kind in (SpanKind.TOOL_RESULT, SpanKind.USER, SpanKind.ASSISTANT):
            full_content = str(full_rec.get("content") or "")
            new_payload = dict(old_payload)
            new_payload["content"] = full_content
            if kind == SpanKind.USER:
                new_payload["user_text"] = _clean_user_text(full_content)
            new_payload["truncated_fields"] = []
            new_payload["hydrated_from"] = str(full_path)
            new_size = _utf8_bytes(full_content)
        elif kind == SpanKind.THINKING:
            full_thinking = str(full_rec.get("thinking") or "")
            new_payload = dict(old_payload)
            new_payload["content"] = full_thinking
            new_payload["truncated_fields"] = []
            new_payload["hydrated_from"] = str(full_path)
            new_size = _utf8_bytes(full_thinking)
        elif kind == SpanKind.TOOL_CALL:
            tcs = full_rec.get("tool_calls") or []
            tc_idx = int(old_payload.get("tool_call_index", 0))
            if not isinstance(tcs, list) or tc_idx >= len(tcs):
                return None
            tc = tcs[tc_idx]
            new_payload = dict(old_payload)
            new_payload["args"] = tc.get("args") if isinstance(tc, dict) else tc
            new_payload["truncated_fields"] = []
            new_payload["hydrated_from"] = str(full_path)
            new_size = _utf8_bytes(json.dumps(new_payload, ensure_ascii=False))
        else:
            return None

        return self.storage.update_span_full_content(
            span_id=span["span_id"],
            new_payload=new_payload,
            new_byte_size=new_size,
        )


def _read_jsonl_line_by_index(
    path: Path,
    line_index: int,
    expected_step: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if line_index < 0:
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx == line_index:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        return None
                    if expected_step is not None and obj.get("step_index") != expected_step:
                        # Fallback linear scan for step_index match
                        break
                    return obj
        # Fallback if line numbers drifted
        if expected_step is not None:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("step_index") == expected_step:
                        return obj
    except (OSError, json.JSONDecodeError):
        return None
    return None
