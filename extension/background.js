/**
 * MV3 Service Worker: tracks real-time runtime counters and flushes valid traces
 * strictly to http://127.0.0.1:<port>/api/ingest (PRD v1.4 F2.1 / F2.3 / F5).
 */
"use strict";

const DEFAULT_CONFIG = {
  enabled: true,
  port: 8765
};

let pendingEvents = [];
let pendingDelta = {
  captured_requests: 0,
  excluded_noise_requests: 0,
  valid_sessions_parsed: 0,
  parse_errors: 0,
  degraded_cancellations: 0
};
let flushTimer = null;

async function getConfig() {
  try {
    const res = await chrome.storage.local.get(["tp_config"]);
    const cfg = res && res.tp_config ? res.tp_config : {};
    const port = Number(cfg.port) || DEFAULT_CONFIG.port;
    return {
      enabled: cfg.enabled !== false,
      port: port >= 1024 && port <= 65535 ? port : DEFAULT_CONFIG.port
    };
  } catch (_e) {
    return DEFAULT_CONFIG;
  }
}

async function persistStats(delta) {
  try {
    const res = await chrome.storage.local.get(["tp_stats"]);
    const cur = (res && res.tp_stats) || {
      captured_requests: 0,
      excluded_noise_requests: 0,
      valid_sessions_parsed: 0,
      parse_errors: 0,
      degraded_cancellations: 0,
      last_error: ""
    };
    cur.captured_requests += delta.captured_requests || 0;
    cur.excluded_noise_requests += delta.excluded_noise_requests || 0;
    cur.valid_sessions_parsed += delta.valid_sessions_parsed || 0;
    cur.parse_errors += delta.parse_errors || 0;
    cur.degraded_cancellations += delta.degraded_cancellations || 0;
    if (delta.last_error !== undefined) cur.last_error = delta.last_error;
    await chrome.storage.local.set({ tp_stats: cur });
  } catch (_e) {}
}

function scheduleFlush() {
  if (flushTimer) return;
  flushTimer = setTimeout(flushNow, 1200);
}

async function flushNow() {
  flushTimer = null;
  const cfg = await getConfig();
  if (!cfg.enabled) {
    pendingEvents = [];
    return;
  }
  const eventsToSend = pendingEvents.splice(0, 20);
  const deltaToSend = Object.assign({}, pendingDelta);
  pendingDelta = {
    captured_requests: 0,
    excluded_noise_requests: 0,
    valid_sessions_parsed: 0,
    parse_errors: 0,
    degraded_cancellations: 0
  };

  const hasActivity = eventsToSend.length > 0 || deltaToSend.captured_requests > 0;
  if (!hasActivity) return;

  await persistStats(deltaToSend);

  // Strictly loopback 127.0.0.1 only (F5)
  const endpoint = "http://127.0.0.1:" + cfg.port + "/api/ingest";
  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        events: eventsToSend,
        runtime_metrics_delta: deltaToSend
      })
    });
    if (!resp.ok) {
      await persistStats({ last_error: "Local server HTTP " + resp.status });
    } else {
      await persistStats({ last_error: "" });
    }
  } catch (_e) {
    // Local server offline: drop gracefully without blocking or retrying infinitely
    await persistStats({ last_error: "本地 Trace-Probe 服务未连接（已安全降级丢弃）" });
  }
}

chrome.runtime.onMessage.addListener(function(msg, _sender, sendResponse) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "tp_metric_noise") {
    pendingDelta.captured_requests += 1;
    pendingDelta.excluded_noise_requests += 1;
    if (msg.degraded) pendingDelta.degraded_cancellations += 1;
    scheduleFlush();
    sendResponse({ ok: true });
    return;
  }
  if (msg.type === "tp_trace_event" && msg.event) {
    pendingDelta.captured_requests += 1;
    pendingDelta.valid_sessions_parsed += 1;
    if (msg.event.degraded) pendingDelta.degraded_cancellations += 1;
    pendingEvents.push(msg.event);
    if (pendingEvents.length > 50) {
      pendingEvents.shift();
    }
    scheduleFlush();
    sendResponse({ ok: true });
    return;
  }
});
