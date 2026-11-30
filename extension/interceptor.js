/**
 * MAIN world fetch + read-only XHR observer (PRD v1.4 F2.1 / F2.2).
 *
 * Works both on standalone tabs AND inside split-screen iframe extensions
 * (such as Ask-AI-Together) via manifest `all_frames: true`.
 *
 * - For fetch(): uses ReadableStream.tee() returning branch 1 immediately to host page,
 *   and explicitly calls reader.cancel() on branch 2 when backpressure/abort/unload fires.
 * - For XMLHttpRequest (used by Gemini Web StreamGenerate): attaches read-only progress/loadend
 *   listeners without modifying or delaying XHR execution.
 */
(function() {
  "use strict";
  if (window.__traceProbeInstalled) return;
  const core = window.__TraceProbeStreamCore;
  if (!core) return;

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

  function extractUserPromptFromBody(body, urlStr) {
    try {
      if (!body) return "";
      if (core.isGeminiStreamUrl(urlStr) || (typeof body === "string" && body.includes("f.req=")) ||
          (typeof FormData !== "undefined" && body instanceof FormData) ||
          (typeof URLSearchParams !== "undefined" && body instanceof URLSearchParams)) {
        const gPrompt = core.extractGeminiPrompt(body);
        if (gPrompt) return gPrompt;
      }
      if (typeof body !== "string") return "";
      const parsed = JSON.parse(body);
      if (parsed && Array.isArray(parsed.messages) && parsed.messages.length > 0) {
        const last = parsed.messages[parsed.messages.length - 1];
        if (last && last.content && Array.isArray(last.content.parts)) {
          return last.content.parts.filter(function(x) { return typeof x === "string"; }).join("\n").slice(0, 8000);
        }
        if (last && typeof last.content === "string") return last.content.slice(0, 8000);
      }
      if (core.yuanbaoConversationId(urlStr) && typeof parsed?.displayPrompt === "string") {
        return parsed.displayPrompt.slice(0, 8000);
      }
      if (parsed && typeof parsed.prompt === "string") return parsed.prompt.slice(0, 8000);
    } catch (_e) {}
    return "";
  }

  function postToBridge(payload) {
    try {
      const targetOrigin = window.origin === "null" ? "*" : window.origin;
      window.postMessage(
        Object.assign({ __trace_probe_v1__: true }, payload),
        targetOrigin
      );
    } catch (_e) {}
  }

  function announceHook() {
    postToBridge({
      kind: "metric_hook_ready",
      origin: window.location.origin,
      is_iframe: window.self !== window.top,
      ready_state: document.readyState || ""
    });
  }

  function buildSessionId(sourceType, extractedConvId) {
    if (extractedConvId) {
      const cleanId = String(extractedConvId).replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 48);
      if (cleanId) return cleanId;
    }
    const pathSlug = (window.location.pathname || "/")
      .replace(/^\/+|\/+$/g, "")
      .replace(/[^a-zA-Z0-9_-]/g, "_")
      .slice(0, 48);
    return pathSlug || (sourceType + "_frame");
  }

  function emitEvaluatedResponse(meta) {
    const evCheck = core.evaluateEvidence(meta.fullUrl, meta.contentType, meta.rawText);
    if (!evCheck.valid) {
      let diag = "";
      try {
        const u = new URL(meta.fullUrl);
        diag = (meta.method || "REQ") + " " + u.host + u.pathname.slice(0, 64) +
          " | ct=" + String(meta.contentType || "").split(";")[0] +
          " | " + (evCheck.reason || "invalid") +
          " | len=" + String((meta.rawText || "").length);
      } catch (_e) {}
      postToBridge({ kind: "metric_noise", degraded: Boolean(meta.degraded), diag: diag });
      return;
    }

    turnCounter += 1;
    let extracted;
    if (evCheck.kind === "yuanbao_sse") {
      extracted = evCheck.extracted;
    } else if (evCheck.kind === "gemini_batchexecute") {
      extracted = core.extractGeminiContent(meta.rawText);
    } else if (evCheck.kind === "sse") {
      extracted = core.extractSseContent(meta.rawText);
    } else {
      extracted = { model: "", assistant_output: meta.rawText.slice(0, 65536), thinking: "", conversation_id: "" };
    }

    const sourceType = core.detectWebSource(meta.fullUrl, window.location.href);
    const sessionId = buildSessionId(sourceType, extracted.conversation_id);
    const title = (meta.userPrompt || "").split("\n")[0].trim().slice(0, 120)
      || (document.title || "").slice(0, 120)
      || sessionId;

    postToBridge({
      kind: "trace_event",
      event: {
        source_type: sourceType,
        session_id: sessionId,
        request_id: meta.reqId,
        turn_index: turnCounter,
        url: meta.fullUrl.slice(0, 1024),
        title: title,
        model: extracted.model || "",
        user_input: meta.userPrompt || "",
        assistant_output: extracted.assistant_output || "",
        thinking: extracted.thinking || "",
        ttft_ms: meta.ttftMs,
        duration_ms: meta.durationMs,
        chunk_count: meta.chunkCount,
        degraded: Boolean(meta.degraded),
        degraded_reason: meta.degradedReason || "",
        started_at: meta.startedAtIso,
        ended_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
        response_headers: meta.safeHeaders || {}
      }
    });
  }

  // 1. Wrap window.fetch
  if (typeof window.fetch === "function") {
    const nativeFetch = window.fetch.bind(window);
    window.fetch = async function(input, init) {
      const rawUrl = typeof input === "string" ? input : (input && input.url ? String(input.url) : "");
      const fullUrl = core.resolveUrl(rawUrl, window.location.href);
      let reqBodyPromise = null;
      let abortSignal = init && init.signal ? init.signal : null;
      try {
        if (init && init.body !== undefined) {
          reqBodyPromise = Promise.resolve(init.body);
        } else if (typeof Request !== "undefined" && input instanceof Request) {
          if (!abortSignal && input.signal) abortSignal = input.signal;
          if (input.method && input.method.toUpperCase() !== "GET" && input.method.toUpperCase() !== "HEAD") {
            reqBodyPromise = input.clone().text().catch(function() { return ""; });
          }
        }
      } catch (_e) {}

      const response = await nativeFetch(input, init);

      try {
        if (!fullUrl || core.isNoiseUrl(fullUrl)) {
          postToBridge({ kind: "metric_noise" });
          return response;
        }
        const contentType = response.headers ? (response.headers.get("content-type") || "") : "";
        const ctLower = contentType.toLowerCase();
        const isCandidate = ctLower.includes("text/event-stream") ||
          ctLower.includes("application/json") ||
          core.isGeminiStreamUrl(fullUrl) || Boolean(core.yuanbaoConversationId(fullUrl));
        if (!isCandidate || !response.body || typeof response.body.tee !== "function") {
          let skipDiag = "";
          try {
            const u = new URL(fullUrl);
            const m = (init && init.method) ? String(init.method).toUpperCase() : ((typeof Request !== "undefined" && input instanceof Request) ? input.method : "GET");
            skipDiag = m + " " + u.host + u.pathname.slice(0, 48) + " | ct=" + (ctLower.split(";")[0] || "none") + " | skip";
          } catch (_e) {}
          postToBridge({ kind: "metric_noise", diag: skipDiag });
          return response;
        }

        const branches = response.body.tee();
        const pageBranch = branches[0];
        const probeBranch = branches[1];

        const rawReqBody = reqBodyPromise ? await reqBodyPromise.catch(function() { return ""; }) : "";
        const userPrompt = extractUserPromptFromBody(rawReqBody, fullUrl);
        const startedAtIso = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
        const safeHeaders = core.filterSafeHeaders(response.headers);
        const reqId = "req_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);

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

          emitEvaluatedResponse({
            fullUrl: fullUrl,
            method: (init && init.method) ? String(init.method).toUpperCase() : ((typeof Request !== "undefined" && input instanceof Request) ? input.method : "GET"),
            contentType: contentType,
            rawText: result.rawText,
            userPrompt: userPrompt,
            reqId: reqId,
            ttftMs: result.ttftMs,
            durationMs: result.durationMs,
            chunkCount: result.chunkCount,
            degraded: result.degraded,
            degradedReason: result.degradedReason,
            startedAtIso: startedAtIso,
            safeHeaders: safeHeaders
          });
        }).catch(function() {});

        return new Response(pageBranch, {
          status: response.status,
          statusText: response.statusText,
          headers: response.headers
        });
      } catch (_e) {
        return response;
      }
    };
  }

  // 2. Read-only XMLHttpRequest observer (for Gemini Web StreamGenerate / Closure XhrIo)
  if (typeof XMLHttpRequest !== "undefined" && XMLHttpRequest.prototype) {
    const origOpen = XMLHttpRequest.prototype.open;
    const origSend = XMLHttpRequest.prototype.send;

    XMLHttpRequest.prototype.open = function(method, url) {
      try {
        this.__tp_url = core.resolveUrl(String(url || ""), window.location.href);
        this.__tp_method = String(method || "GET").toUpperCase();
      } catch (_e) {}
      return origOpen.apply(this, arguments);
    };

    XMLHttpRequest.prototype.send = function(body) {
      try {
        const fullUrl = this.__tp_url || "";
        if (fullUrl && !core.isNoiseUrl(fullUrl) && (this.__tp_method === "POST" || core.isGeminiStreamUrl(fullUrl))) {
          const startedMs = Date.now();
          const startedAtIso = new Date(startedMs).toISOString().replace(/\.\d{3}Z$/, "Z");
          const userPrompt = extractUserPromptFromBody(body, fullUrl);
          const reqId = "xhr_" + startedMs + "_" + Math.random().toString(36).slice(2, 8);
          let ttftMs = null;
          let chunkCount = 0;

          this.addEventListener("progress", function() {
            try {
              chunkCount += 1;
              const rt = this.responseType || "";
              if (ttftMs === null && (rt === "" || rt === "text") && this.responseText && this.responseText.length > 0) {
                ttftMs = Math.max(0, Date.now() - startedMs);
              }
            } catch (_e) {}
          });

          this.addEventListener("loadend", function() {
            try {
              const ct = this.getResponseHeader ? (this.getResponseHeader("content-type") || "") : "";
              const rt = this.responseType || "";
              let rawText = "";
              if (rt === "" || rt === "text") {
                rawText = typeof this.responseText === "string" ? this.responseText : "";
              } else if (rt === "arraybuffer" && this.response instanceof ArrayBuffer) {
                rawText = new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(this.response, 0, Math.min(this.response.byteLength, 512 * 1024)));
              }
              const capped = rawText.length > 512 * 1024;
              emitEvaluatedResponse({
                fullUrl: fullUrl,
                method: this.__tp_method || "XHR",
                contentType: ct,
                rawText: capped ? rawText.slice(0, 512 * 1024) : rawText,
                userPrompt: userPrompt,
                reqId: reqId,
                ttftMs: ttftMs,
                durationMs: Math.max(0, Date.now() - startedMs),
                chunkCount: Math.max(1, chunkCount),
                degraded: capped,
                degradedReason: capped ? "xhr_max_bytes_capped" : "",
                startedAtIso: startedAtIso,
                safeHeaders: ct ? { "content-type": ct } : {}
              });
            } catch (_e) {}
          });
        }
      } catch (_e) {}
      return origSend.apply(this, arguments);
    };
  }

  window.__traceProbeInstalled = true;
  window.addEventListener("message", function(event) {
    if (event.source === window && event.origin === window.origin &&
        event.data === "__trace_probe_bridge_ready__") {
      announceHook();
    }
  });
  announceHook();
})();
