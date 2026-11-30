"""Unified Trace Schema, confidence levels, and metric helpers (PRD v1.4 Section 3)."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class Confidence:
    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"
    VALID = frozenset({MEASURED, ESTIMATED, UNAVAILABLE})


class SpanKind:
    USER = "user"
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ASSISTANT = "assistant"
    SSE_META = "sse_meta"
    MODEL_CALL = "model_call"
    VALID = frozenset({
        USER,
        THINKING,
        TOOL_CALL,
        TOOL_RESULT,
        ASSISTANT,
        SSE_META,
        MODEL_CALL,
    })


class EvidenceStatus:
    VALID = "valid"
    STALE_SOURCE = "stale_source"


# Rough detector for base64 / opaque binary-like blobs where byte_size/4 is misleading
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=]{128,}")


def make_span_id(source_file: str, source_offset: int, sub_index: int, kind: str) -> str:
    """Deterministic span ID supporting multiple spans at the same source_offset (F1.6 #4)."""
    raw = f"{source_file}:{source_offset}:{sub_index}:{kind}"
    return "sp_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def make_turn_id(session_id: str, turn_index: int) -> str:
    raw = f"{session_id}:turn:{turn_index}"
    return "tn_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def compute_cache_hit_ratio(
    input_tokens: Optional[int],
    cache_read_tokens: Optional[int],
) -> Optional[float]:
    """Compute cache_read_tokens / input_tokens when both are valid and input_tokens > 0.

    Returns None when data is unavailable or denominator <= 0 (never fills 0 for missing).
    """
    if input_tokens is None or cache_read_tokens is None:
        return None
    if input_tokens <= 0 or cache_read_tokens < 0:
        return None
    ratio = cache_read_tokens / float(input_tokens)
    return min(max(ratio, 0.0), 1.0)


def infer_provider_family(model: Optional[str]) -> Optional[str]:
    """Coarse model provider family used for cross-provider comparability checks (F3.4)."""
    if not model:
        return None
    lower = model.lower()
    if "gemini" in lower:
        return "google_gemini"
    if "claude" in lower:
        return "anthropic_claude"
    if any(tok in lower for tok in ("gpt", "o1", "o3", "o4", "codex")):
        return "openai"
    if "deepseek" in lower:
        return "deepseek"
    if "qwen" in lower:
        return "qwen"
    return lower.split("-")[0] if "-" in lower else lower


def estimate_auxiliary_tokens(
    text: Optional[str],
    byte_size: int,
    is_truncated: bool = False,
) -> Tuple[Optional[int], str, Optional[str]]:
    """Auxiliary token estimator following PRD v1.4 F3.3 'byte-first / prefer omit' rule.

    Returns (estimated_tokens_or_None, confidence, note).
    Never used as primary ranking key (always rank by measured byte_size).
    """
    if byte_size <= 0 or not text:
        return None, Confidence.UNAVAILABLE, "无有效可见文本"
    if is_truncated:
        return None, Confidence.UNAVAILABLE, "内容已截断（部分内容），不提供估算 Token"

    sample = text[:4096]
    # Non-printable / binary-like check
    non_printable = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t")
    if sample and (non_printable / len(sample)) > 0.05:
        return None, Confidence.UNAVAILABLE, "疑似二进制或非文本内容，已省略 Token 估算"

    # Large base64 blobs have unpredictable tokenization
    if _BASE64_BLOB_RE.search(sample):
        b64_chars = sum(len(m.group(0)) for m in _BASE64_BLOB_RE.finditer(sample))
        if b64_chars / max(len(sample), 1) > 0.35:
            return None, Confidence.UNAVAILABLE, "包含大量编码/Base64内容，已省略 Token 估算"

    # Mixed CJK vs ASCII rough heuristic (still strictly auxiliary & marked estimated)
    cjk = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    cjk_ratio = cjk / max(len(sample), 1)
    if cjk_ratio > 0.25:
        # UTF-8 Chinese characters are ~3 bytes each (~1.5-2 bytes/token)
        est = max(1, int(round(byte_size / 2.6)))
        return est, Confidence.ESTIMATED, "含较高中文占比，按字节粗估，仅供参考"

    est = max(1, int(round(byte_size / 4.0)))
    return est, Confidence.ESTIMATED, "按 byte_size/4 粗估，仅作辅助指标"


def detect_cache_cliffs(
    points: List[Dict[str, Any]],
    drop_threshold_pp: float = 20.0,
    absolute_ceiling_pct: float = 80.0,
) -> List[Dict[str, Any]]:
    """Detect Cache Cliff signals on adjacent comparable calls/turns (PRD v1.4 F3.4).

    Rules:
    - Compare any two adjacent points (NO special first-turn exclusion).
    - Exclude pair if either side has unavailable cache_hit_ratio.
    - Exclude pair if cache normalization is unnormalized AND provider family changed.
    - Trigger when (prev_pct - curr_pct) > drop_threshold_pp AND curr_pct < absolute_ceiling_pct.
    """
    cliffs: List[Dict[str, Any]] = []
    if len(points) < 2:
        return cliffs

    for idx in range(1, len(points)):
        prev_pt = points[idx - 1]
        curr_pt = points[idx]
        prev_ratio = prev_pt.get("cache_hit_ratio")
        curr_ratio = curr_pt.get("cache_hit_ratio")
        if prev_ratio is None or curr_ratio is None:
            continue
        if prev_pt.get("cache_confidence") == Confidence.UNAVAILABLE:
            continue
        if curr_pt.get("cache_confidence") == Confidence.UNAVAILABLE:
            continue

        prev_provider = infer_provider_family(prev_pt.get("model"))
        curr_provider = infer_provider_family(curr_pt.get("model"))
        normalized = bool(prev_pt.get("cache_normalized", True) and curr_pt.get("cache_normalized", True))
        if (
            not normalized
            and prev_provider
            and curr_provider
            and prev_provider != curr_provider
        ):
            continue

        prev_pct = prev_ratio * 100.0
        curr_pct = curr_ratio * 100.0
        drop_pp = prev_pct - curr_pct
        if drop_pp > drop_threshold_pp and curr_pct < absolute_ceiling_pct:
            cliffs.append({
                "from_id": prev_pt.get("id"),
                "to_id": curr_pt.get("id"),
                "from_label": prev_pt.get("label"),
                "to_label": curr_pt.get("label"),
                "turn_index": curr_pt.get("turn_index"),
                "granularity": curr_pt.get("granularity", "model_call"),
                "prev_ratio": round(prev_ratio, 4),
                "curr_ratio": round(curr_ratio, 4),
                "drop_pp": round(drop_pp, 2),
                "prev_model": prev_pt.get("model"),
                "curr_model": curr_pt.get("model"),
                "model_changed": bool(
                    prev_pt.get("model")
                    and curr_pt.get("model")
                    and prev_pt.get("model") != curr_pt.get("model")
                ),
                "signal_note": (
                    "检测到缓存命中率骤降信号，可能原因包括：切换模型、上下文被压缩或新建会话、"
                    "缓存自然过期等，建议结合对应调用的上下文变化一并查看（非确定性故障判定）。"
                ),
            })
    return cliffs


def _unwrap_arg_str(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return s
        return s
    return val


def _extract_tool_target(tool_name: str, args: Any) -> Optional[str]:
    """Extract normalized read/execution target for Stage 2 Layer-1 'repeated_reads' analysis."""
    unwrapped = _unwrap_arg_str(args)
    if isinstance(unwrapped, dict):
        for key in ("Path", "path", "file_path", "filepath", "filename", "uri", "url"):
            if key in unwrapped and unwrapped[key]:
                v = _unwrap_arg_str(unwrapped[key])
                if isinstance(v, str) and v.strip():
                    return v.strip()
        # For shell / command tools, normalize whitespace on the command string
        for key in ("CommandLine", "command", "cmd"):
            if key in unwrapped and unwrapped[key]:
                v = _unwrap_arg_str(unwrapped[key])
                if isinstance(v, list):
                    cmd_str = " ".join(str(x) for x in v)
                else:
                    cmd_str = str(v)
                norm = " ".join(cmd_str.split())
                if norm:
                    return norm[:240]
    elif isinstance(unwrapped, str) and unwrapped.strip():
        return " ".join(unwrapped.split())[:240]
    return None


def analyze_repetitions(
    turns: List[Dict[str, Any]],
    min_material_bytes: int = 64,
) -> Dict[str, Any]:
    """Stage 2 cross-turn repetition analysis strictly limited to PRD v1.4 F3.3 Layers 1 & 2.

    Layer 1 (repeated_reads): multiple tool_call spans targeting the same path/command.
    Layer 2 (repeated_materials): identical tool_result content hash appearing >= 2 times in logs.
    NEVER claims Layer 3 ('re-sent to model') or Layer 4 ('duplicate in single context').
    """
    result_bytes_by_parent: Dict[str, int] = {}
    for turn in turns:
        for sp in turn.get("spans", []):
            if sp.get("kind") == SpanKind.TOOL_RESULT and sp.get("evidence_status") == EvidenceStatus.VALID:
                pid = sp.get("parent_span_id")
                if pid:
                    result_bytes_by_parent[pid] = result_bytes_by_parent.get(pid, 0) + int(sp.get("byte_size") or 0)

    reads_index: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    materials_index: Dict[str, List[Dict[str, Any]]] = {}

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 0)
        for sp in turn.get("spans", []):
            if sp.get("evidence_status") != EvidenceStatus.VALID:
                continue
            kind = sp.get("kind")
            payload = sp.get("payload") if isinstance(sp.get("payload"), dict) else {}

            if kind == SpanKind.TOOL_CALL:
                t_name = str(sp.get("name") or "tool")
                target = _extract_tool_target(t_name, payload.get("args"))
                if target:
                    reads_index.setdefault((t_name, target), []).append({
                        "span_id": sp["span_id"],
                        "turn_index": t_idx,
                        "step_index": int(sp.get("step_index") or 0),
                        "result_bytes": result_bytes_by_parent.get(sp["span_id"], 0),
                    })
            elif kind == SpanKind.TOOL_RESULT:
                if payload.get("purged"):
                    continue
                content = payload.get("content")
                if not isinstance(content, str):
                    continue
                norm = content.strip()
                norm_bytes = len(norm.encode("utf-8"))
                if norm_bytes < min_material_bytes:
                    continue
                digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
                preview = " ".join(norm.split())[:120]
                materials_index.setdefault(digest, []).append({
                    "span_id": sp["span_id"],
                    "turn_index": t_idx,
                    "step_index": int(sp.get("step_index") or 0),
                    "name": str(sp.get("name") or "tool_result"),
                    "byte_size": int(sp.get("byte_size") or norm_bytes),
                    "is_truncated": bool(sp.get("is_truncated")),
                    "preview": preview,
                })

    repeated_reads: List[Dict[str, Any]] = []
    for (t_name, target), items in reads_index.items():
        if len(items) < 2:
            continue
        turn_set = sorted({it["turn_index"] for it in items})
        repeated_reads.append({
            "tool_name": t_name,
            "target": target,
            "read_count": len(items),
            "distinct_turns": len(turn_set),
            "turns": turn_set,
            "is_cross_turn": len(turn_set) >= 2,
            "total_result_bytes": sum(it["result_bytes"] for it in items),
            "span_ids": [it["span_id"] for it in items],
            "steps": [f"T{it['turn_index']}.S{it['step_index']}" for it in items],
        })
    repeated_reads.sort(key=lambda x: (-x["read_count"], -x["total_result_bytes"], x["target"]))

    repeated_materials: List[Dict[str, Any]] = []
    for digest, items in materials_index.items():
        if len(items) < 2:
            continue
        turn_set = sorted({it["turn_index"] for it in items})
        repeated_materials.append({
            "content_hash": digest,
            "occurrence_count": len(items),
            "distinct_turns": len(turn_set),
            "turns": turn_set,
            "is_cross_turn": len(turn_set) >= 2,
            "sample_name": items[0]["name"],
            "single_byte_size": items[0]["byte_size"],
            "total_logged_bytes": sum(it["byte_size"] for it in items),
            "has_truncated": any(it["is_truncated"] for it in items),
            "byte_size_confidence": Confidence.MEASURED,
            "preview": items[0]["preview"],
            "span_ids": [it["span_id"] for it in items],
            "steps": [f"T{it['turn_index']}.S{it['step_index']}" for it in items],
        })
    repeated_materials.sort(key=lambda x: (-x["total_logged_bytes"], -x["occurrence_count"]))

    return {
        "repeated_reads": repeated_reads[:20],
        "repeated_materials": repeated_materials[:20],
        "disclaimer": (
            "仅统计日志层面的「重复读取（相同工具目标）」与「重复材料（相同内容 hash）」，"
            "不代表模型调用输入中必然存在多份拷贝或净增长等量（宿主可能去重、裁剪或压缩）。"
        ),
    }


@dataclass
class SessionRecord:
    session_id: str
    source_type: str
    title: str = ""
    workspace: str = ""
    model: str = ""
    started_at: str = ""
    updated_at: str = ""
    total_input_tokens: Optional[int] = None
    total_cached_tokens: Optional[int] = None
    total_output_tokens: Optional[int] = None
    capability_profile: Dict[str, Any] = field(default_factory=dict)
    source_file: str = ""
    evidence_status: str = EvidenceStatus.VALID


@dataclass
class TurnRecord:
    turn_id: str
    session_id: str
    turn_index: int
    user_input: str = ""
    model: str = ""
    input_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_hit_ratio: Optional[float] = None
    ttft_ms: Optional[float] = None
    duration_ms: Optional[float] = None
    created_at: str = ""
    model_call_count: int = 0


@dataclass
class SpanRecord:
    span_id: str
    turn_id: str
    step_index: int
    kind: str
    name: str = ""
    payload_json: str = "{}"
    byte_size: int = 0
    is_truncated: bool = False
    duration_ms: Optional[float] = None
    status: str = "DONE"
    created_at: str = ""
    source_file: str = ""
    source_offset: int = 0
    parent_span_id: Optional[str] = None
    call_id: Optional[str] = None
    confidence: Optional[str] = None  # None => inherits session capability_profile default
    source_line: int = 0
    sub_index: int = 0
    evidence_status: str = EvidenceStatus.VALID


@dataclass
class FileCursor:
    source_file: str
    adapter_type: str
    session_id: str
    inode: int = 0
    ctime_ns: int = 0
    mtime_ns: int = 0
    file_size: int = 0
    byte_offset: int = 0
    line_number: int = 0
    first_line_hash: str = ""
    last_line_hash: str = ""
    updated_at: str = ""
    parser_state_json: str = "{}"

    def parser_state(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.parser_state_json or "{}")
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}


@dataclass
class ScanError:
    source_file: str
    adapter_type: str
    byte_offset: int
    line_number: int
    error_type: str
    message: str
    created_at: str = ""
