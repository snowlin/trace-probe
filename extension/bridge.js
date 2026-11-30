/**
 * ISOLATED world bridge (PRD v1.4 F2.1):
 * Validates event.source === window, exact origin match, strict field whitelist,
 * and payload size limit before forwarding to MV3 Service Worker.
 */
(function() {
  "use strict";

  if (globalThis.__traceProbeBridgeInstalled) return;
  globalThis.__traceProbeBridgeInstalled = true;
  let hookReported = false;

  const MAX_BRIDGE_PAYLOAD_BYTES = 600 * 1024;
  const ALLOWED_EVENT_KEYS = new Set([
    "source_type", "session_id", "request_id", "turn_index", "url", "title",
    "model", "user_input", "assistant_output", "thinking", "ttft_ms",
    "duration_ms", "chunk_count", "degraded", "degraded_reason",
    "started_at", "ended_at", "response_headers"
  ]);

  function sanitizeEvent(rawEv) {
    if (!rawEv || typeof rawEv !== "object" || Array.isArray(rawEv)) return null;
    const clean = {};
    Object.keys(rawEv).forEach(function(k) {
      if (ALLOWED_EVENT_KEYS.has(k)) {
        clean[k] = rawEv[k];
      }
    });
    if (typeof clean.source_type !== "string" || typeof clean.session_id !== "string") {
      return null;
    }
    return clean;
  }

  window.addEventListener("message", function(event) {
    try {
      if (event.source !== window) return;
      if (event.origin !== window.origin) return;
      const data = event.data;
      if (!data || typeof data !== "object" || data.__trace_probe_v1__ !== true) return;

      const serialized = JSON.stringify(data);
      if (serialized.length > MAX_BRIDGE_PAYLOAD_BYTES) return;

      if (data.kind === "metric_hook_ready") {
        if (hookReported) return;
        hookReported = true;
        chrome.runtime.sendMessage({
          type: "tp_hook_ready",
          origin: typeof data.origin === "string" ? data.origin.slice(0, 128) : "",
          is_iframe: Boolean(data.is_iframe),
          ready_state: typeof data.ready_state === "string" ? data.ready_state.slice(0, 24) : ""
        }).catch(function() {});
        return;
      }

      if (data.kind === "metric_noise") {
        chrome.runtime.sendMessage({
          type: "tp_metric_noise",
          degraded: Boolean(data.degraded),
          diag: typeof data.diag === "string" ? data.diag.slice(0, 200) : ""
        }).catch(function() {});
        return;
      }

      if (data.kind === "trace_event") {
        const cleanEvent = sanitizeEvent(data.event);
        if (!cleanEvent) return;
        chrome.runtime.sendMessage({
          type: "tp_trace_event",
          event: cleanEvent
        }).catch(function() {});
      }
    } catch (_e) {
      // Silently ignore extension reload / invalidated context
    }
  });

  window.postMessage("__trace_probe_bridge_ready__", window.origin === "null" ? "*" : window.origin);
})();
