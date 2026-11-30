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

let statsQueue = Promise.resolve();

const EXT_VERSION = chrome.runtime && chrome.runtime.getManifest ? chrome.runtime.getManifest().version : "0.1.1";

function persistStats(delta) {
  statsQueue = statsQueue.then(async function() {
    try {
      const res = await chrome.storage.local.get(["tp_stats"]);
      const cur = (res && res.tp_stats) || {
        captured_requests: 0,
        excluded_noise_requests: 0,
        valid_sessions_parsed: 0,
        parse_errors: 0,
        degraded_cancellations: 0,
        hooked_frames: 0,
        last_hook_origin: "",
        last_diag: "",
        recent_diags: [],
        ext_version: EXT_VERSION,
        last_error: ""
      };
      cur.ext_version = EXT_VERSION;
      cur.captured_requests += delta.captured_requests || 0;
      cur.excluded_noise_requests += delta.excluded_noise_requests || 0;
      cur.valid_sessions_parsed += delta.valid_sessions_parsed || 0;
      cur.parse_errors += delta.parse_errors || 0;
      cur.degraded_cancellations += delta.degraded_cancellations || 0;
      cur.hooked_frames = (cur.hooked_frames || 0) + (delta.hooked_frames || 0);
      if (delta.last_hook_origin !== undefined) cur.last_hook_origin = delta.last_hook_origin;
      if (delta.last_diag) {
        cur.last_diag = delta.last_diag;
        const list = Array.isArray(cur.recent_diags) ? cur.recent_diags : [];
        list.unshift(delta.last_diag);
        cur.recent_diags = list.slice(0, 4);
      }
      if (delta.last_error !== undefined) cur.last_error = delta.last_error;
      await chrome.storage.local.set({ tp_stats: cur });
    } catch (_e) {}
  });
  return statsQueue;
}

const TARGET_HOSTS = new Set([
  "chatgpt.com",
  "chat.openai.com",
  "claude.ai",
  "gemini.google.com",
  "yuanbao.tencent.com"
]);

function isTargetWebUrl(urlStr) {
  if (!urlStr || typeof urlStr !== "string") return false;
  try {
    const u = new URL(urlStr);
    if (u.protocol !== "https:") return false;
    const h = u.hostname.toLowerCase();
    return TARGET_HOSTS.has(h);
  } catch (_e) {
    return false;
  }
}

async function ensureFrameInjected(tabId, frameId) {
  if (typeof tabId !== "number" || tabId < 0 || !chrome.scripting) return;
  try {
    const target = typeof frameId === "number" ? { tabId: tabId, frameIds: [frameId] } : { tabId: tabId, allFrames: true };
    const checks = await chrome.scripting.executeScript({
      target: target,
      world: "MAIN",
      func: function() { return Boolean(window.__traceProbeInstalled); }
    });
    const needInject = !Array.isArray(checks) || checks.some(function(r) { return !r || !r.result; });
    if (!needInject) return;
    await chrome.scripting.executeScript({
      target: target,
      world: "ISOLATED",
      files: ["bridge.js"]
    });
    await chrome.scripting.executeScript({
      target: target,
      world: "MAIN",
      files: ["stream_core.js", "interceptor.js"]
    });
  } catch (_e) {
    // Ignore frames where browser policy forbids scripting
  }
}

if (chrome.webNavigation && chrome.webNavigation.onCommitted) {
  chrome.webNavigation.onCommitted.addListener(function(details) {
    if (isTargetWebUrl(details.url)) {
      ensureFrameInjected(details.tabId, details.frameId);
    }
  });
}

if (chrome.runtime && chrome.runtime.onInstalled) {
  chrome.runtime.onInstalled.addListener(async function() {
    try {
      if (!chrome.tabs || !chrome.webNavigation || !chrome.webNavigation.getAllFrames) return;
      const tabs = await chrome.tabs.query({});
      for (let i = 0; i < tabs.length; i++) {
        const tab = tabs[i];
        if (!tab || typeof tab.id !== "number") continue;
        const frames = await chrome.webNavigation.getAllFrames({ tabId: tab.id }).catch(function() { return []; });
        if (!Array.isArray(frames)) continue;
        for (let f = 0; f < frames.length; f++) {
          if (isTargetWebUrl(frames[f].url)) {
            ensureFrameInjected(tab.id, frames[f].frameId);
          }
        }
      }
    } catch (_e) {}
  });
}

function scheduleFlush() {
  if (flushTimer) return;
  flushTimer = setTimeout(flushNow, 400);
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
  } finally {
    if (pendingEvents.length > 0) scheduleFlush();
  }
}

function handleCollectorMessage(msg, sendResponse) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "tp_hook_ready") {
    persistStats({
      hooked_frames: 1,
      last_hook_origin: (msg.origin || "") + (msg.is_iframe ? " (iframe" : " (top") + (msg.ready_state ? "," + msg.ready_state : "") + ")"
    });
    sendResponse({ ok: true });
    return;
  }
  if (msg.type === "tp_metric_noise") {
    pendingDelta.captured_requests += 1;
    pendingDelta.excluded_noise_requests += 1;
    if (msg.degraded) pendingDelta.degraded_cancellations += 1;
    if (msg.diag) persistStats({ last_diag: msg.diag });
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
}

chrome.runtime.onMessage.addListener(function(msg, _sender, sendResponse) {
  return handleCollectorMessage(msg, sendResponse);
});

chrome.runtime.onMessageExternal.addListener(function(msg, sender, sendResponse) {
  const allowedIds = chrome.runtime.getManifest().externally_connectable.ids;
  if (!allowedIds.includes(sender.id) || !(sender.frameId > 0) || !isTargetWebUrl(sender.url)) return;
  return handleCollectorMessage(msg, sendResponse);
});
