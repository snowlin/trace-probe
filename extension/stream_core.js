/**
 * Shared pure stream-consumption, evidence-driven noise filter, and SSE parser
 * used by Chrome MV3 interceptor.js AND Node.js v24 automated tests (PRD v1.4 F2.2/F2.3).
 */
(function(globalScope) {
  "use strict";

  const NOISE_PATH_RE = /(\.(js|css|png|jpg|jpeg|webp|svg|woff2?|ico|map)(\?|$)|\/(telemetry|analytics|metrics|ces\/|sentinel|heartbeat|ping|auth\/session|statsig|datadog|sentry|ab\.chatgpt|logging))/i;

  const ALLOWED_RESPONSE_HEADERS = new Set([
    "content-type",
    "content-length",
    "x-request-id",
    "cache-control"
  ]);

  function detectWebSource(urlStr) {
    try {
      const host = new URL(urlStr).hostname.toLowerCase();
      if (host === "chatgpt.com" || host.endsWith(".chatgpt.com")) return "web_chatgpt";
      if (host === "claude.ai" || host.endsWith(".claude.ai")) return "web_claude";
      if (host === "gemini.google.com") return "web_gemini";
      return "web_custom";
    } catch (_e) {
      return "web_custom";
    }
  }

  function isNoiseUrl(urlStr) {
    if (!urlStr || typeof urlStr !== "string") return true;
    return NOISE_PATH_RE.test(urlStr);
  }

  function filterSafeHeaders(headersObj) {
    const out = {};
    if (!headersObj) return out;
    if (typeof headersObj.forEach === "function") {
      headersObj.forEach(function(val, key) {
        const lk = String(key).toLowerCase();
        if (ALLOWED_RESPONSE_HEADERS.has(lk)) out[lk] = String(val);
      });
      return out;
    }
    Object.keys(headersObj).forEach(function(key) {
      const lk = String(key).toLowerCase();
      if (ALLOWED_RESPONSE_HEADERS.has(lk)) out[lk] = String(headersObj[key]);
    });
    return out;
  }

  /**
   * PRD v1.4 F2.3 evidence-driven validity classification (NO 3-second TTFT timeout).
   * Valid if:
   * 1. URL is not in static/telemetry noise patterns;
   * 2. Content-Type is text/event-stream with at least one non-[DONE], non-empty data: frame,
   *    OR JSON body containing known dialog fields (role / content / delta / message).
   */
  function evaluateEvidence(urlStr, contentType, rawText) {
    if (isNoiseUrl(urlStr)) {
      return { valid: false, reason: "noise_url" };
    }
    const ct = String(contentType || "").toLowerCase();
    const text = String(rawText || "");

    if (ct.includes("text/event-stream")) {
      const lines = text.split(/\r?\n/);
      let meaningfulDataFrames = 0;
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]" || payload === "{}" || payload === "ping") {
          continue;
        }
        meaningfulDataFrames += 1;
      }
      if (meaningfulDataFrames > 0) {
        return { valid: true, kind: "sse", frames: meaningfulDataFrames };
      }
      return { valid: false, reason: "empty_or_heartbeat_sse" };
    }

    if (ct.includes("application/json")) {
      try {
        const obj = JSON.parse(text);
        if (obj && typeof obj === "object") {
          const s = JSON.stringify(obj);
          if (/"(role|content|delta|choices|candidates)"\s*:/.test(s)) {
            return { valid: true, kind: "json_dialog", frames: 1 };
          }
        }
      } catch (_e) {
        return { valid: false, reason: "invalid_json" };
      }
    }

    return { valid: false, reason: "unsupported_content_type" };
  }

  function extractSseContent(rawText) {
    const lines = String(rawText || "").split(/\r?\n/);
    const assistantParts = [];
    const thinkingParts = [];
    let model = "";
    let lastFullText = "";

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line.startsWith("data:")) continue;
      const body = line.slice(5).trim();
      if (!body || body === "[DONE]") continue;
      try {
        const obj = JSON.parse(body);
        if (!obj || typeof obj !== "object") continue;
        if (!model && typeof obj.model === "string") model = obj.model;
        if (!model && obj.message && obj.message.metadata && obj.message.metadata.model_slug) {
          model = String(obj.message.metadata.model_slug);
        }

        // Claude SSE delta
        if (obj.delta && typeof obj.delta === "object") {
          if (typeof obj.delta.text === "string") assistantParts.push(obj.delta.text);
          if (typeof obj.delta.thinking === "string") thinkingParts.push(obj.delta.thinking);
        }
        // OpenAI choices delta
        if (Array.isArray(obj.choices) && obj.choices[0] && obj.choices[0].delta) {
          const d = obj.choices[0].delta;
          if (typeof d.content === "string") assistantParts.push(d.content);
          if (typeof d.reasoning_content === "string") thinkingParts.push(d.reasoning_content);
        }
        // ChatGPT web progressive full message.content.parts
        if (obj.message && obj.message.content && Array.isArray(obj.message.content.parts)) {
          const joined = obj.message.content.parts.filter(function(x) { return typeof x === "string"; }).join("");
          if (joined) lastFullText = joined;
        }
        // ChatGPT v1 delta patch string
        if (obj.o === "append" && typeof obj.v === "string") {
          assistantParts.push(obj.v);
        }
      } catch (_e) {
        // Non-JSON data frame ignored safely
      }
    }

    const assistantText = assistantParts.length > 0 ? assistantParts.join("") : lastFullText;
    return {
      model: model,
      assistant_output: assistantText,
      thinking: thinkingParts.join("")
    };
  }

  /**
   * Consume a ReadableStream tee() branch safely with strict backpressure cancellation (PRD v1.4 F2.2).
   * CRITICAL: Stopping analysis MUST call reader.cancel() so the WHATWG tee() branch releases buffers.
   */
  async function consumeTeeBranchSafely(branchStream, opts) {
    const options = opts || {};
    const maxBytes = typeof options.maxBytes === "number" ? options.maxBytes : (512 * 1024);
    const maxDurationMs = typeof options.maxDurationMs === "number" ? options.maxDurationMs : 180000;
    const nowFn = typeof options.now === "function" ? options.now : Date.now;
    const onActiveReader = typeof options.onActiveReader === "function" ? options.onActiveReader : null;
    const onReaderDone = typeof options.onReaderDone === "function" ? options.onReaderDone : null;
    const simulateErrorOnChunk = typeof options.simulateErrorOnChunk === "number" ? options.simulateErrorOnChunk : -1;

    const startedMs = nowFn();
    let ttftMs = null;
    let totalBytes = 0;
    let chunkCount = 0;
    let degraded = false;
    let degradedReason = "";
    let cancelCalled = false;
    const decoder = new TextDecoder("utf-8", { fatal: false });
    const textChunks = [];
    let reader = null;

    async function safeCancel(reason) {
      if (cancelCalled || !reader) return;
      cancelCalled = true;
      try {
        await reader.cancel(reason);
      } catch (_e) {}
    }

    try {
      reader = branchStream.getReader();
      if (onActiveReader) onActiveReader(reader, safeCancel);

      while (true) {
        const step = await reader.read();
        if (step.done) break;
        const val = step.value;
        const byteLen = val ? val.byteLength : 0;
        chunkCount += 1;

        if (simulateErrorOnChunk > 0 && chunkCount === simulateErrorOnChunk) {
          throw new Error("Simulated branch 2 consumer error");
        }

        if (ttftMs === null && byteLen > 0) {
          ttftMs = Math.max(0, nowFn() - startedMs);
        }

        const elapsed = nowFn() - startedMs;
        if (elapsed > maxDurationMs) {
          degraded = true;
          degradedReason = "duration_limit_exceeded";
          await safeCancel("trace_probe_duration_limit");
          break;
        }

        if (totalBytes + byteLen > maxBytes) {
          const remain = Math.max(0, maxBytes - totalBytes);
          if (remain > 0 && val) {
            textChunks.push(decoder.decode(val.subarray(0, remain), { stream: false }));
            totalBytes += remain;
          }
          degraded = true;
          degradedReason = "max_bytes_exceeded";
          await safeCancel("trace_probe_max_bytes_limit");
          break;
        }

        if (val) {
          textChunks.push(decoder.decode(val, { stream: true }));
          totalBytes += byteLen;
        }
      }
    } catch (err) {
      degraded = true;
      degradedReason = "consumer_error:" + (err && err.message ? err.message : "unknown");
      await safeCancel("trace_probe_error");
    } finally {
      if (onReaderDone && reader) onReaderDone(reader);
      try {
        if (reader) reader.releaseLock();
      } catch (_e) {}
    }

    return {
      rawText: textChunks.join(""),
      totalBytes: totalBytes,
      chunkCount: chunkCount,
      ttftMs: ttftMs,
      durationMs: Math.max(0, nowFn() - startedMs),
      degraded: degraded,
      degradedReason: degradedReason,
      cancelCalled: cancelCalled
    };
  }

  const api = {
    detectWebSource: detectWebSource,
    isNoiseUrl: isNoiseUrl,
    filterSafeHeaders: filterSafeHeaders,
    evaluateEvidence: evaluateEvidence,
    extractSseContent: extractSseContent,
    consumeTeeBranchSafely: consumeTeeBranchSafely
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    globalScope.__TraceProbeStreamCore = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
