/**
 * MAIN world fetch wrapper using ReadableStream.tee() (PRD v1.4 F2.1 / F2.2).
 *
 * Known limitations (documented transparently per PRD v1.4):
 * - Wraps window.fetch only (not XMLHttpRequest or EventSource).
 * - Guarantees single-tab fetch + SSE session aggregation only.
 * - WHATWG ReadableStream.tee() internal buffering is not strictly bounded if branch 2
 *   lags; therefore backpressure caps explicitly call reader.cancel() to release branch 2,
 *   and pagehide/beforeunload/AbortSignal cancel all active readers to prevent residue.
 */
(function() {
  "use strict";
  if (window.__traceProbeInstalled) return;
  window.__traceProbeInstalled = true;

  const core = window.__TraceProbeStreamCore;
  if (!core || typeof window.fetch !== "function") return;

  const nativeFetch = window.fetch.bind(window);
  const activeCancels = new Map();
  let turnCounter = 0;

  function cancelAllActive(reason) {
    activeCancels.forEach(function(cancelFn) {
      try {
        cancelFn(reason);
      } catch (_e) {}
    });
    activeCancels.clear();
  }

  window.addEventListener("pagehide", function() { cancelAllActive("pagehide"); });
  window.addEventListener("beforeunload", function() { cancelAllActive("beforeunload"); });

  function extractUserPromptFromInit(init) {
    try {
      if (!init || !init.body || typeof init.body !== "string") return "";
      const parsed = JSON.parse(init.body);
      if (parsed && Array.isArray(parsed.messages) && parsed.messages.length > 0) {
        const last = parsed.messages[parsed.messages.length - 1];
        if (last && last.content && Array.isArray(last.content.parts)) {
          return last.content.parts.filter(function(x) { return typeof x === "string"; }).join("\n").slice(0, 8000);
        }
        if (last && typeof last.content === "string") return last.content.slice(0, 8000);
      }
      if (parsed && typeof parsed.prompt === "string") return parsed.prompt.slice(0, 8000);
    } catch (_e) {}
    return "";
  }

  function postToBridge(payload) {
    try {
      window.postMessage(
        Object.assign({ __trace_probe_v1__: true }, payload),
        window.location.origin
      );
    } catch (_e) {}
  }

  window.fetch = async function(input, init) {
    const urlStr = typeof input === "string" ? input : (input && input.url ? String(input.url) : "");
    const response = await nativeFetch(input, init);

    try {
      if (!urlStr || core.isNoiseUrl(urlStr)) {
        postToBridge({ kind: "metric_noise" });
        return response;
      }
      const contentType = response.headers ? (response.headers.get("content-type") || "") : "";
      const isCandidate = contentType.toLowerCase().includes("text/event-stream") ||
        contentType.toLowerCase().includes("application/json");
      if (!isCandidate || !response.body || typeof response.body.tee !== "function") {
        postToBridge({ kind: "metric_noise" });
        return response;
      }

      const branches = response.body.tee();
      const pageBranch = branches[0];
      const probeBranch = branches[1];

      const userPrompt = extractUserPromptFromInit(init);
      const startedAtIso = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      const safeHeaders = core.filterSafeHeaders(response.headers);
      const reqId = "req_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
      const abortSignal = init && init.signal ? init.signal : null;

      // Consume probe branch asynchronously in background microtask; NEVER block pageBranch!
      Promise.resolve().then(async function() {
        let onAbort = null;
        const result = await core.consumeTeeBranchSafely(probeBranch, {
          maxBytes: 512 * 1024,
          maxDurationMs: 180000,
          onActiveReader: function(reader, cancelFn) {
            activeCancels.set(reader, cancelFn);
            if (abortSignal) {
              onAbort = function() { cancelFn("user_aborted"); };
              if (abortSignal.aborted) {
                cancelFn("user_aborted");
              } else {
                abortSignal.addEventListener("abort", onAbort, { once: true });
              }
            }
          },
          onReaderDone: function(reader) {
            activeCancels.delete(reader);
            if (abortSignal && onAbort) {
              try { abortSignal.removeEventListener("abort", onAbort); } catch (_e) {}
            }
          }
        });

        const evCheck = core.evaluateEvidence(urlStr, contentType, result.rawText);
        if (!evCheck.valid) {
          postToBridge({
            kind: "metric_noise",
            degraded: result.degraded
          });
          return;
        }

        turnCounter += 1;
        const extracted = evCheck.kind === "sse"
          ? core.extractSseContent(result.rawText)
          : { model: "", assistant_output: result.rawText.slice(0, 65536), thinking: "" };

        const sessSlug = (window.location.pathname || "/").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 48) || "tab";
        postToBridge({
          kind: "trace_event",
          event: {
            source_type: core.detectWebSource(urlStr),
            session_id: sessSlug,
            request_id: reqId,
            turn_index: turnCounter,
            url: urlStr.slice(0, 1024),
            title: (document.title || "").slice(0, 120),
            model: extracted.model,
            user_input: userPrompt,
            assistant_output: extracted.assistant_output,
            thinking: extracted.thinking,
            ttft_ms: result.ttftMs,
            duration_ms: result.durationMs,
            chunk_count: result.chunkCount,
            degraded: result.degraded,
            degraded_reason: result.degradedReason,
            started_at: startedAtIso,
            ended_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
            response_headers: safeHeaders
          }
        });
      }).catch(function() {
        // Strict error isolation: never leak to host page
      });

      return new Response(pageBranch, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers
      });
    } catch (_e) {
      return response;
    }
  };
})();
