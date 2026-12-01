"""Self-contained single-file HTML snapshot exporter (PRD v1.4 F4.1/F4.2)."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

from core.redactor import redact_session_detail
from core.sanitizer import escape_html, safe_inline_json

EXPORT_SIZE_WARN_BYTES = 20 * 1024 * 1024  # 20 MB warning threshold (PRD F4.2)


def _strip_for_summary(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Create a lightweight summary payload when full snapshot would exceed size threshold."""
    out = copy.deepcopy(detail)
    for turn in out.get("turns", []):
        if isinstance(turn.get("user_input"), str) and len(turn["user_input"]) > 500:
            turn["user_input"] = turn["user_input"][:500] + "\n...[摘要导出已截断]..."
        for sp in turn.get("spans", []):
            if sp.get("kind") == "model_call":
                continue
            p = sp.get("payload")
            if isinstance(p, dict) and isinstance(p.get("content"), str) and len(p["content"]) > 400:
                p["content"] = p["content"][:400] + "\n...[摘要导出已截断，原始大小见 byte_size]..."
                sp["payload_json"] = ""
            else:
                sp["payload_json"] = ""
    return out


def estimate_export_size(
    detail: Dict[str, Any],
    redact: bool = True,
) -> Dict[str, Any]:
    payload = redact_session_detail(detail)[0] if redact else detail
    json_bytes = len(safe_inline_json(payload).encode("utf-8"))
    # Include static HTML/CSS/JS shell overhead (~7 KB)
    estimated_bytes = json_bytes + 7500
    exceeds = estimated_bytes >= EXPORT_SIZE_WARN_BYTES
    return {
        "estimated_bytes": estimated_bytes,
        "warn_threshold_bytes": EXPORT_SIZE_WARN_BYTES,
        "exceeds_warn_threshold": exceeds,
        "recommendation": (
            "预估导出文件超过 20 MB，建议选择「仅导出摘要」以避免浏览器打开卡顿，或确认继续导出完整快照。"
            if exceeds
            else "预估体积在合理范围内，可直接导出完整离线快照。"
        ),
    }


def export_session_html(
    detail: Dict[str, Any],
    redact: bool = True,
    summary_only: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Build a single-file offline HTML snapshot using \\u003c JSON escaping and DOM textContent rendering."""
    working = _strip_for_summary(detail) if summary_only else copy.deepcopy(detail)
    redaction_stats: Dict[str, int] = {}
    if redact:
        working, redaction_stats = redact_session_detail(working)

    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    envelope = {
        "exported_at": exported_at,
        "redacted": redact,
        "redaction_stats": redaction_stats,
        "summary_only": summary_only,
        "trace": working,
    }
    safe_json = safe_inline_json(envelope)
    title = escape_html(
        (working.get("session") or {}).get("title")
        or (working.get("session") or {}).get("session_id")
        or "Trace-Probe Snapshot"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Trace-Probe Snapshot - {title}</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 20px; }}
  .banner {{ background: #1c1917; border: 1px solid var(--warn); border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 13px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
  h1, h2, h3 {{ margin: 0 0 10px 0; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }}
  .kpi {{ background: #0f172a; border: 1px solid var(--border); border-radius: 6px; padding: 10px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 18px; font-weight: 600; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 8px; text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .badge {{ display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .b-measured {{ background: rgba(34,197,94,0.18); color: #86efac; }}
  .b-estimated {{ background: rgba(245,158,11,0.18); color: #fcd34d; font-style: italic; }}
  .b-unavailable {{ background: rgba(148,163,184,0.2); color: #cbd5e1; }}
  .b-warn {{ background: rgba(239,68,68,0.2); color: #fca5a5; }}
  .turn {{ border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 12px; background: #0f172a; }}
  .span-item {{ border-left: 3px solid var(--accent); padding: 6px 10px; margin: 8px 0; background: #162033; border-radius: 0 6px 6px 0; }}
  .span-item.kind-model_call {{ border-left-color: #a78bfa; }}
  .span-item.kind-tool_result {{ border-left-color: #f59e0b; }}
  .span-item.kind-thinking {{ border-left-color: #64748b; }}
  pre {{ margin: 6px 0 0 0; white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; background: #0b1220; padding: 8px; border-radius: 6px; max-height: 360px; overflow: auto; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap" id="app"></div>
<script id="trace-probe-data" type="application/json">{safe_json}</script>
<script>
(function() {{
  "use strict";
  const rawEl = document.getElementById("trace-probe-data");
  const envelope = JSON.parse(rawEl.textContent);
  const trace = envelope.trace || {{}};
  const session = trace.session || {{}};
  const turns = trace.turns || [];
  const analysis = trace.analysis || {{}};
  const root = document.getElementById("app");

  function el(tag, cls, text) {{
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }}

  function fmtVal(val, conf, suffix) {{
    if (val === null || val === undefined) return "数据源未提供";
    const s = typeof val === "number" ? val.toLocaleString() : String(val);
    return (suffix ? s + suffix : s) + (conf === "estimated" ? " (估算)" : "");
  }}

  function fmtTime(isoStr) {{
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    const pad = function(n) {{ return String(n).padStart(2, "0"); }};
    return (
      d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()) +
      " " + pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds())
    );
  }}

  const CONTENT_CAP_FIELDS = {{
    user_input: true, assistant_output: true, tool_calls: true,
    tool_results: true, thinking: true, model_input_full: true, server_internal_chain: true
  }};
  const CAP_FIELD_LABELS = {{
    user_input: "用户输入内容 (user_input)",
    assistant_output: "助手输出内容 (assistant_output)",
    tool_calls: "工具调用入参 (tool_calls)",
    tool_results: "工具返回结果 (tool_results)",
    thinking: "思考过程 (thinking)",
    model_input_full: "完整模型输入上下文 (model_input_full)",
    input_tokens: "输入 Token 用量 (input_tokens)",
    cache_read_tokens: "缓存命中 Token (cache_read_tokens)",
    output_tokens: "输出 Token 用量 (output_tokens)",
    cache_hit_ratio: "缓存命中率 (cache_hit_ratio)",
    ttft_ms: "首字响应延迟 (ttft_ms)",
    duration_ms: "步骤耗时 (duration_ms)",
    server_internal_chain: "服务端内部调用链 (server_internal_chain)"
  }};

  function confBadge(conf, isContentField) {{
    const c = conf || "unavailable";
    const label = c === "measured"
      ? (isContentField ? "完整记录" : "原始精确值")
      : (c === "estimated" ? "推算估算值" : "数据源未提供");
    const node = el("span", "badge b-" + c, label);
    node.title = c === "measured"
      ? "直接取自数据源原始记录，未经推算估算（契约级别: measured）"
      : (c === "estimated" ? "按字节或时间戳间接推算，存在已知误差（契约级别: estimated）" : "当前数据源未记录该项（契约级别: unavailable）");
    return node;
  }}

  // Banner (F4.1)
  const banner = el("div", "banner");
  banner.appendChild(el("strong", "", "离线脱敏快照声明："));
  banner.appendChild(el("span", "",
    (envelope.redacted ? "已完成已知格式凭证、本机路径与本地化 PII 自动脱敏" : "当前快照未启用自动脱敏") +
    "，但无法自动识别工具参数或文件内容中的业务敏感数据，对外分享前请人工复核。" +
    (envelope.summary_only ? " [当前为摘要模式导出]" : "")
  ));
  root.appendChild(banner);

  // Header & KPIs
  const headCard = el("div", "card");
  headCard.appendChild(el("h1", "", session.title || session.session_id || "Untitled Session"));
  headCard.appendChild(el("div", "muted",
    "Session: " + (session.session_id || "") + " | Source: " + (session.source_type || "") +
    " | Model: " + (session.model || "数据源未提供") + " | Exported: " + fmtTime(envelope.exported_at)
  ));
  const grid = el("div", "meta-grid");
  const fields = (session.capability_profile && session.capability_profile.fields) || {{}};
  const kpis = [
    ["累计输入 Token (成本口径)", fmtVal(session.total_input_tokens, fields.input_tokens)],
    ["单次峰值上下文 Token", fmtVal(session.peak_context_tokens, fields.input_tokens)],
    ["累计缓存命中 Token", fmtVal(session.total_cached_tokens, fields.cache_read_tokens)],
    ["累计输出 Token", fmtVal(session.total_output_tokens, fields.output_tokens)],
    ["整体缓存命中率", session.cache_hit_ratio !== null && session.cache_hit_ratio !== undefined ? (session.cache_hit_ratio * 100).toFixed(1) + "%" : "数据源未提供"],
    ["原始证据状态", session.evidence_status === "stale_source" ? "原始证据可能已不可核验" : "可核验"]
  ];
  kpis.forEach(function(item) {{
    const box = el("div", "kpi");
    box.appendChild(el("div", "label", item[0]));
    box.appendChild(el("div", "val", item[1]));
    grid.appendChild(box);
  }});
  headCard.appendChild(grid);
  root.appendChild(headCard);

  // Capability Profile (F3.0)
  const capCard = el("div", "card");
  capCard.appendChild(el("h2", "", "数据源能力边界 (F3.0)"));
  const capTable = el("table");
  const capHead = el("tr");
  capHead.appendChild(el("th", "", "计量/信息字段"));
  capHead.appendChild(el("th", "", "数据来源口径"));
  capTable.appendChild(capHead);
  Object.keys(fields).forEach(function(k) {{
    const tr = el("tr");
    tr.appendChild(el("td", "", CAP_FIELD_LABELS[k] || k));
    const td = el("td");
    td.appendChild(confBadge(fields[k], Boolean(CONTENT_CAP_FIELDS[k])));
    tr.appendChild(td);
    capTable.appendChild(tr);
  }});
  capCard.appendChild(capTable);
  root.appendChild(capCard);

  // Cache Cliffs (F3.4)
  if (analysis.cache_cliffs && analysis.cache_cliffs.length > 0) {{
    const cCard = el("div", "card");
    cCard.appendChild(el("h2", "", "Cache Cliff 信号提示 (非确定性故障判定)"));
    analysis.cache_cliffs.forEach(function(cf) {{
      const p = el("div", "muted",
        cf.from_label + " (" + (cf.prev_ratio * 100).toFixed(1) + "%) -> " +
        cf.to_label + " (" + (cf.curr_ratio * 100).toFixed(1) + "%)，下降 " + cf.drop_pp + "pp。" + cf.signal_note
      );
      cCard.appendChild(p);
    }});
    root.appendChild(cCard);
  }}

  // Top Materials (F3.3)
  const topCard = el("div", "card");
  topCard.appendChild(el("h2", "", "原始材料体积 Top N（按实际可见字节数降序）"));
  topCard.appendChild(el("div", "muted", analysis.top_materials_disclaimer || ""));
  const tTable = el("table");
  const tHead = el("tr");
  ["名称", "Turn/Step", "可见字节数（精确）", "完整度", "辅助 Token 估算"].forEach(function(h) {{
    tHead.appendChild(el("th", "", h));
  }});
  tTable.appendChild(tHead);
  (analysis.top_materials || []).forEach(function(m) {{
    const tr = el("tr");
    tr.appendChild(el("td", "", m.name));
    tr.appendChild(el("td", "", "T" + m.turn_index + " / step " + m.step_index));
    tr.appendChild(el("td", "", m.byte_size.toLocaleString() + " B"));
    tr.appendChild(el("td", "", m.truncation_label));
    tr.appendChild(el("td", "", m.estimated_tokens !== null && m.estimated_tokens !== undefined ? ("~" + m.estimated_tokens.toLocaleString() + " (估算)") : (m.estimated_tokens_note || "省略")));
    tTable.appendChild(tr);
  }});
  topCard.appendChild(tTable);
  root.appendChild(topCard);

  // Waterfall (F3.2)
  const wfCard = el("div", "card");
  wfCard.appendChild(el("h2", "", "链路瀑布流 (Waterfall)"));
  turns.forEach(function(turn) {{
    const tBox = el("div", "turn");
    tBox.appendChild(el("h3", "",
      "Turn " + turn.turn_index + " | model_calls=" + turn.model_call_count +
      " | 累计输入=" + fmtVal(turn.input_tokens, fields.input_tokens) +
      " | 峰值上下文=" + fmtVal(turn.peak_context_tokens, fields.input_tokens)
    ));
    (turn.spans || []).forEach(function(sp) {{
      const sBox = el("div", "span-item kind-" + sp.kind);
      sBox.appendChild(el("strong", "", "[" + sp.kind + "] " + (sp.name || "") + " "));
      sBox.appendChild(el("span", "muted",
        "step=" + sp.step_index + " | bytes=" + sp.byte_size +
        (sp.call_id ? (" | call=" + sp.call_id) : "") +
        (sp.is_truncated ? " | [部分内容]" : "")
      ));
      const payload = sp.payload || {{}};
      let body = "";
      if (sp.kind === "model_call") {{
        body = JSON.stringify(payload, null, 2);
      }} else if (typeof payload.content === "string" && payload.content) {{
        body = payload.content;
      }} else {{
        body = JSON.stringify(payload, null, 2);
      }}
      sBox.appendChild(el("pre", "", body));
      tBox.appendChild(sBox);
    }});
    wfCard.appendChild(tBox);
  }});
  root.appendChild(wfCard);
}})();
</script>
</body>
</html>
"""
    return html_doc, {
        "exported_at": exported_at,
        "redacted": redact,
        "redaction_stats": redaction_stats,
        "summary_only": summary_only,
        "html_bytes": len(html_doc.encode("utf-8")),
    }
