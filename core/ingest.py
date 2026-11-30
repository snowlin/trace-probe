"""Web real-time message ingestion layer for Chrome MV3 extension (PRD v1.4 F1.7 / F2.5 / F5).

Intentionally separate from BaseLogAdapter (F1.7): browser network streams arrive
asynchronously via POST /api/ingest and have no local file or byte-offset concept.
Reuses unified sessions/turns/spans tables, idempotent span_id writes, and shared analytics.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.redactor import filter_allowed_headers
from core.schema import (
    Confidence,
    EvidenceStatus,
    SessionRecord,
    SpanKind,
    SpanRecord,
    TurnRecord,
    make_turn_id,
)
from core.storage import TraceStorage

ALLOWED_WEB_SOURCES = {
    "web_chatgpt": "ChatGPT 网页 SSE 旁路",
    "web_claude": "Claude 网页 SSE 旁路",
    "web_gemini": "Gemini 网页 SSE 旁路",
    "web_yuanbao": "腾讯元宝网页 SSE 旁路",
    "web_custom": "自定义 Web LLM SSE 旁路",
}

MAX_WEB_FIELD_CHARS = 512 * 1024  # 512 KB per message field safety cap


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _web_span_id(source_type: str, session_id: str, request_id: str, kind: str, sub_idx: int) -> str:
    raw = f"web:{source_type}:{session_id}:{request_id}:{kind}:{sub_idx}"
    return "wsp_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def web_capability_profile(source_type: str, has_thinking: bool = False, has_tools: bool = False) -> Dict[str, Any]:
    """Explicit F2.5 web network-layer capability boundary declaration."""
    return {
        "adapter": source_type,
        "adapter_label": ALLOWED_WEB_SOURCES.get(source_type, source_type),
        "version": "1.0",
        "token_normalization": "web_network_bypass_unavailable",
        "cache_normalized": False,
        "fields": {
            "user_input": Confidence.MEASURED,
            "assistant_output": Confidence.MEASURED,
            "tool_calls": Confidence.MEASURED if has_tools else Confidence.UNAVAILABLE,
            "tool_results": Confidence.UNAVAILABLE,
            "thinking": Confidence.MEASURED if has_thinking else Confidence.UNAVAILABLE,
            "model_input_full": Confidence.UNAVAILABLE,
            "input_tokens": Confidence.UNAVAILABLE,
            "cache_read_tokens": Confidence.UNAVAILABLE,
            "output_tokens": Confidence.UNAVAILABLE,
            "cache_hit_ratio": Confidence.UNAVAILABLE,
            "ttft_ms": Confidence.MEASURED,
            "duration_ms": Confidence.MEASURED,
            "server_internal_chain": Confidence.UNAVAILABLE,
        },
        "notes": (
            "浏览器网络层旁路仅可见客户端收到的网络响应流，不等于 AI 服务端真实运行链路。"
            "完整模型输入、真实 Token 消耗、缓存命中率与服务端内部执行链均标记为数据源未提供（unavailable），绝不填零。"
        ),
    }


def _safe_str(val: Any, max_len: int = MAX_WEB_FIELD_CHARS) -> str:
    if val is None:
        return ""
    s = str(val)
    return s[:max_len] if len(s) > max_len else s


def ingest_web_payload(storage: TraceStorage, body: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and persist a batch or single web trace payload + runtime metrics."""
    if not isinstance(body, dict):
        raise ValueError("Ingest body must be a JSON object")

    metrics_delta = body.get("runtime_metrics_delta")
    if isinstance(metrics_delta, dict):
        storage.record_web_runtime_delta(
            captured=int(metrics_delta.get("captured_requests", 0)),
            excluded_noise=int(metrics_delta.get("excluded_noise_requests", 0)),
            valid_sessions=int(metrics_delta.get("valid_sessions_parsed", 0)),
            parse_errors=int(metrics_delta.get("parse_errors", 0)),
            degraded_cancellations=int(metrics_delta.get("degraded_cancellations", 0)),
        )

    events = body.get("events")
    if events is None:
        if body.get("source_type"):
            events = [body]
        else:
            events = []
    if not isinstance(events, list):
        raise ValueError("'events' must be a list")
    if len(events) > 50:
        raise ValueError("Batch size exceeds limit (50 events)")

    inserted_total = 0
    ingested_sessions: List[str] = []

    for ev in events:
        if not isinstance(ev, dict):
            raise ValueError("Each event must be an object")
        source_type = str(ev.get("source_type") or "")
        if source_type not in ALLOWED_WEB_SOURCES:
            raise ValueError(f"Unsupported web source_type: {source_type!r}")

        raw_sid = _safe_str(ev.get("session_id"), 128).strip()
        if not raw_sid:
            raise ValueError("Missing session_id")
        session_id = raw_sid if raw_sid.startswith("web_") else f"{source_type}_{raw_sid}"

        request_id = _safe_str(ev.get("request_id"), 128).strip() or hashlib.sha1(
            f"{session_id}:{ev.get('started_at', '')}:{ev.get('turn_index', 1)}".encode("utf-8")
        ).hexdigest()[:16]

        turn_index = max(1, int(ev.get("turn_index") or 1))
        turn_id = make_turn_id(session_id, turn_index)
        started_at = _safe_str(ev.get("started_at"), 64) or _utc_now_iso()
        ended_at = _safe_str(ev.get("ended_at"), 64) or started_at
        model = _safe_str(ev.get("model"), 128)
        url = _safe_str(ev.get("url"), 1024)
        user_input = _safe_str(ev.get("user_input"))
        assistant_output = _safe_str(ev.get("assistant_output"))
        thinking = _safe_str(ev.get("thinking"))
        title = _safe_str(ev.get("title"), 120) or (user_input.splitlines()[0][:120] if user_input else session_id)
        ttft_ms = float(ev["ttft_ms"]) if ev.get("ttft_ms") is not None else None
        duration_ms = float(ev["duration_ms"]) if ev.get("duration_ms") is not None else None
        chunk_count = int(ev.get("chunk_count") or 0)
        degraded = bool(ev.get("degraded", False))
        degraded_reason = _safe_str(ev.get("degraded_reason"), 256)
        safe_headers = filter_allowed_headers(ev.get("response_headers") or {}) if isinstance(ev.get("response_headers"), dict) else {}

        spans: List[SpanRecord] = []
        call_id = f"web_req_{request_id}"

        if user_input:
            spans.append(
                SpanRecord(
                    span_id=_web_span_id(source_type, session_id, request_id, SpanKind.USER, 0),
                    turn_id=turn_id,
                    step_index=turn_index * 10,
                    kind=SpanKind.USER,
                    name="user_input",
                    payload_json=json.dumps({"content": user_input, "user_text": user_input}, ensure_ascii=False),
                    byte_size=_utf8_bytes(user_input),
                    status="DONE",
                    created_at=started_at,
                    source_file=url,
                    source_offset=0,
                    source_line=0,
                    sub_index=0,
                )
            )

        # SSE metadata span (records measured TTFT, duration, chunk count, degraded status — NO fake tokens)
        sse_meta_payload = {
            "url": url,
            "model": model or None,
            "ttft_ms": ttft_ms,
            "duration_ms": duration_ms,
            "chunk_count": chunk_count,
            "degraded": degraded,
            "degraded_reason": degraded_reason or None,
            "response_headers": safe_headers,
            "input_tokens": None,
            "cache_read_tokens": None,
            "output_tokens": None,
        }
        sse_meta_json = json.dumps(sse_meta_payload, ensure_ascii=False)
        mc_span_id = _web_span_id(source_type, session_id, request_id, SpanKind.SSE_META, 1)
        spans.append(
            SpanRecord(
                span_id=mc_span_id,
                turn_id=turn_id,
                step_index=turn_index * 10 + 1,
                kind=SpanKind.SSE_META,
                name=model or "sse_stream",
                payload_json=sse_meta_json,
                byte_size=_utf8_bytes(sse_meta_json),
                duration_ms=duration_ms,
                status="DEGRADED" if degraded else "DONE",
                created_at=started_at,
                source_file=url,
                source_offset=0,
                call_id=call_id,
                confidence=Confidence.ESTIMATED if degraded else None,
                source_line=0,
                sub_index=1,
            )
        )

        if thinking:
            spans.append(
                SpanRecord(
                    span_id=_web_span_id(source_type, session_id, request_id, SpanKind.THINKING, 2),
                    turn_id=turn_id,
                    step_index=turn_index * 10 + 2,
                    kind=SpanKind.THINKING,
                    name="thinking",
                    payload_json=json.dumps({"content": thinking}, ensure_ascii=False),
                    byte_size=_utf8_bytes(thinking),
                    status="DONE",
                    created_at=started_at,
                    source_file=url,
                    source_offset=0,
                    parent_span_id=mc_span_id,
                    call_id=call_id,
                    source_line=0,
                    sub_index=2,
                )
            )

        if assistant_output:
            spans.append(
                SpanRecord(
                    span_id=_web_span_id(source_type, session_id, request_id, SpanKind.ASSISTANT, 3),
                    turn_id=turn_id,
                    step_index=turn_index * 10 + 3,
                    kind=SpanKind.ASSISTANT,
                    name="assistant",
                    payload_json=json.dumps({"content": assistant_output, "degraded": degraded}, ensure_ascii=False),
                    byte_size=_utf8_bytes(assistant_output),
                    is_truncated=degraded,
                    duration_ms=duration_ms,
                    status="DEGRADED" if degraded else "DONE",
                    created_at=ended_at,
                    source_file=url,
                    source_offset=0,
                    parent_span_id=mc_span_id,
                    call_id=call_id,
                    confidence=Confidence.ESTIMATED if degraded else None,
                    source_line=0,
                    sub_index=3,
                )
            )

        srec = SessionRecord(
            session_id=session_id,
            source_type=source_type,
            title=title,
            workspace=url,
            model=model,
            started_at=started_at,
            updated_at=ended_at,
            capability_profile=web_capability_profile(source_type, has_thinking=bool(thinking)),
            source_file=url,
            evidence_status=EvidenceStatus.VALID,
        )
        trec = TurnRecord(
            turn_id=turn_id,
            session_id=session_id,
            turn_index=turn_index,
            user_input=user_input[:4000],
            model=model,
            ttft_ms=ttft_ms,
            duration_ms=duration_ms,
            created_at=started_at,
            model_call_count=1,
        )

        inserted_total += storage.upsert_web_trace(srec, trec, spans)
        ingested_sessions.append(session_id)

    return {
        "accepted_events": len(events),
        "inserted_spans": inserted_total,
        "sessions": sorted(set(ingested_sessions)),
    }
