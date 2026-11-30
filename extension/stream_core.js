/**
 * Shared pure stream-consumption, evidence-driven noise filter, and SSE / Gemini parser
 * used by Chrome MV3 interceptor.js AND Node.js v24 automated tests (PRD v1.4 F2.2/F2.3).
 */
(function(globalScope) {
  "use strict";

  const NOISE_PATH_RE = /(\.(js|css|png|jpg|jpeg|webp|svg|woff2?|ico|map)(\?|$)|\/(telemetry|analytics|metrics|ces\/|sentinel|heartbeat|ping|auth\/session|statsig|datadog|sentry|ab\.chatgpt|logging|log\?))/i;
  const GEMINI_STREAM_RE = /(StreamGenerate|assistant\.lamda\.FrontendService|BardChatUi\/data\/)/i;

  const ALLOWED_RESPONSE_HEADERS = new Set([
    "content-type",
    "content-length",
    "x-request-id",
    "cache-control"
  ]);

  function resolveUrl(urlStr, baseHref) {
    if (!urlStr || typeof urlStr !== "string") return "";
    try {
      return baseHref ? new URL(urlStr, baseHref).href : new URL(urlStr).href;
    } catch (_e) {
      return urlStr;
    }
  }

  function detectWebSource(urlStr, baseHref) {
    try {
      const full = resolveUrl(urlStr, baseHref);
      const host = new URL(full).hostname.toLowerCase();
      if (host === "chatgpt.com" || host.endsWith(".chatgpt.com") || host === "chat.openai.com") return "web_chatgpt";
      if (host === "claude.ai" || host.endsWith(".claude.ai")) return "web_claude";
      if (host === "gemini.google.com") return "web_gemini";
      if (host === "yuanbao.tencent.com") return "web_yuanbao";
      return "web_custom";
    } catch (_e) {
      return "web_custom";
    }
  }

  function isNoiseUrl(urlStr) {
    if (!urlStr || typeof urlStr !== "string") return true;
    return NOISE_PATH_RE.test(urlStr);
  }

  function yuanbaoConversationId(urlStr) {
    try {
      const url = new URL(urlStr);
      if (url.origin !== "https://yuanbao.tencent.com") return "";
      const match = /^\/api\/chat\/([a-zA-Z0-9_-]+)\/?$/.exec(url.pathname);
      return match ? match[1] : "";
    } catch (_e) {
      return "";
    }
  }

  function extractYuanbaoStream(text, conversationId) {
    const answer = [];
    const thinking = [];
    for (const line of text.split(/\r?\n/)) {
      if (!line.startsWith("data:")) continue;
      try {
        const frame = JSON.parse(line.slice(5));
        if (frame?.type === "text" && typeof frame.msg === "string") answer.push(frame.msg);
        if (frame?.type === "think" && typeof frame.content === "string") thinking.push(frame.content);
      } catch (_e) {}
    }
    return {
      model: "",
      assistant_output: answer.join(""),
      thinking: thinking.join(""),
      conversation_id: conversationId
    };
  }

  function isGeminiStreamUrl(urlStr) {
    return typeof urlStr === "string" && GEMINI_STREAM_RE.test(urlStr);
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
   * Extract user prompt from Gemini's `f.req=...` form-urlencoded request body.
   */
  function extractGeminiPrompt(bodyInput) {
    if (!bodyInput) return "";
    try {
      let freq = "";
      if (typeof FormData !== "undefined" && bodyInput instanceof FormData) {
        const val = bodyInput.get("f.req");
        freq = typeof val === "string" ? val : "";
      } else {
        const bodyStr = typeof bodyInput === "string"
          ? bodyInput
          : (typeof URLSearchParams !== "undefined" && bodyInput instanceof URLSearchParams ? bodyInput.toString() : "");
        if (!bodyStr) return "";
        const params = new URLSearchParams(bodyStr);
        freq = params.get("f.req") || "";
      }
      if (!freq) return "";
      const outer = JSON.parse(freq);
      if (Array.isArray(outer) && typeof outer[1] === "string") {
        const inner = JSON.parse(outer[1]);
        if (Array.isArray(inner) && Array.isArray(inner[0]) && typeof inner[0][0] === "string") {
          return inner[0][0].slice(0, 8000);
        }
      }
    } catch (_e) {}
    return "";
  }

  /**
   * Parse Gemini StreamGenerate `)]}'\n\n<len>\n[["wrb.fr",null,"<innerJson>"]]` response.
   */
  function extractGeminiContent(rawText) {
    const text = String(rawText || "");
    const lines = text.split(/\r?\n/);
    let bestAnswer = "";
    let bestConversationId = "";

    for (let i = 0; i < lines.length; i++) {
      let line = lines[i].trim();
      if (!line || !line.includes("wrb.fr")) continue;
      // Strip optional batchexecute byte-length prefix before '[' (e.g. "123[[...")
      const bracketIdx = line.indexOf("[");
      if (bracketIdx < 0) continue;
      if (bracketIdx > 0) line = line.slice(bracketIdx);
      try {
        const outer = JSON.parse(line);
        if (!Array.isArray(outer)) continue;
        for (let j = 0; j < outer.length; j++) {
          const item = outer[j];
          if (!Array.isArray(item) || item[0] !== "wrb.fr" || typeof item[2] !== "string") continue;
          const inner = JSON.parse(item[2]);
          if (!Array.isArray(inner)) continue;

          // Conversation ID typically at inner[1][0] (e.g. "c_xxxx")
          if (Array.isArray(inner[1]) && typeof inner[1][0] === "string" && inner[1][0].startsWith("c_")) {
            bestConversationId = inner[1][0];
          }
          // Candidates array typically at inner[4]: [[candId, [markdownText, ...], ...]]
          if (Array.isArray(inner[4])) {
            for (let c = 0; c < inner[4].length; c++) {
              const cand = inner[4][c];
              if (!Array.isArray(cand)) continue;
              if (typeof cand[1] === "string" && cand[1].length >= bestAnswer.length) {
                bestAnswer = cand[1];
              } else if (Array.isArray(cand[1])) {
                for (let sIdx = 0; sIdx < cand[1].length; sIdx++) {
                  if (typeof cand[1][sIdx] === "string" && cand[1][sIdx].length >= bestAnswer.length) {
                    bestAnswer = cand[1][sIdx];
                  }
                }
              }
            }
          }
        }
      } catch (_e) {}
    }

    return {
      model: "",
      assistant_output: bestAnswer,
      thinking: "",
      conversation_id: bestConversationId
    };
  }

  /**
   * PRD v1.4 F2.3 evidence-driven validity classification (NO 3-second TTFT timeout).
   */
  function evaluateEvidence(urlStr, contentType, rawText) {
    if (isNoiseUrl(urlStr)) {
      return { valid: false, reason: "noise_url" };
    }
    const ct = String(contentType || "").toLowerCase();
    const text = String(rawText || "");

    if (detectWebSource(urlStr) === "web_yuanbao") {
      const conversationId = yuanbaoConversationId(urlStr);
      if (!conversationId) return { valid: false, reason: "yuanbao_non_chat_endpoint" };
      const extracted = extractYuanbaoStream(text, conversationId);
      if (extracted.assistant_output || extracted.thinking) {
        return { valid: true, kind: "yuanbao_sse", extracted: extracted };
      }
      return { valid: false, reason: "yuanbao_no_chat_frames" };
    }

    // Gemini StreamGenerate batchexecute protocol (starts with )]}' and contains "wrb.fr")
    if (isGeminiStreamUrl(urlStr) && text.includes("wrb.fr")) {
      const extracted = extractGeminiContent(text);
      if (extracted.assistant_output) {
        return { valid: true, kind: "gemini_batchexecute", frames: 1 };
      }
      return { valid: false, reason: "gemini_non_generation_rpc" };
    }

    if (ct.includes("text/event-stream")) {
      const lines = text.split(/\r?\n/);
      let meaningfulDataFrames = 0;
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]" || payload === "{}" || payload === "ping" || payload === '"v1"') {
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
    let conversationId = "";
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
        if (!conversationId && typeof obj.conversation_id === "string") conversationId = obj.conversation_id;

        // ChatGPT v1 delta encoding: {"v": {"conversation_id": ..., "message": ...}}
        const msgObj = obj.message || (obj.v && typeof obj.v === "object" && obj.v.message ? obj.v.message : null);
        if (obj.v && typeof obj.v === "object" && !conversationId && typeof obj.v.conversation_id === "string") {
          conversationId = obj.v.conversation_id;
        }
        if (msgObj && msgObj.metadata && msgObj.metadata.model_slug && !model) {
          model = String(msgObj.metadata.model_slug);
        }
        if (msgObj && msgObj.content && Array.isArray(msgObj.content.parts)) {
          const role = msgObj.author && msgObj.author.role;
          if (!role || role === "assistant") {
            const joined = msgObj.content.parts.filter(function(x) { return typeof x === "string"; }).join("");
            if (joined) lastFullText = joined;
          }
        }

        // ChatGPT v1 patch array: {"o": "patch", "v": [{"p": "/message/content/parts/0", "o": "append", "v": "..."}]} or bare {"v": [...]}
        if ((obj.o === "patch" || !obj.o) && Array.isArray(obj.v)) {
          for (let pIdx = 0; pIdx < obj.v.length; pIdx++) {
            const patch = obj.v[pIdx];
            if (patch && typeof patch.v === "string" && (patch.o === "append" || patch.o === "add")) {
              if (!patch.p || String(patch.p).includes("/content/parts")) {
                assistantParts.push(patch.v);
              } else if (String(patch.p).includes("thought")) {
                thinkingParts.push(patch.v);
              }
            }
          }
        } else if (obj.o === "append" && typeof obj.v === "string") {
          if (!obj.p || String(obj.p).includes("/content/parts")) {
            assistantParts.push(obj.v);
          }
        } else if (typeof obj.v === "string" && !obj.o && !obj.type) {
          // Bare ChatGPT delta shorthand: {"v": "token"}
          assistantParts.push(obj.v);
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
      } catch (_e) {}
    }

    const assistantText = assistantParts.length > 0 ? assistantParts.join("") : lastFullText;
    return {
      model: model,
      assistant_output: assistantText,
      thinking: thinkingParts.join(""),
      conversation_id: conversationId
    };
  }

  /**
   * Consume a ReadableStream tee() branch safely with strict backpressure cancellation (PRD v1.4 F2.2).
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
    resolveUrl: resolveUrl,
    detectWebSource: detectWebSource,
    isNoiseUrl: isNoiseUrl,
    isGeminiStreamUrl: isGeminiStreamUrl,
    yuanbaoConversationId: yuanbaoConversationId,
    filterSafeHeaders: filterSafeHeaders,
    extractGeminiPrompt: extractGeminiPrompt,
    extractGeminiContent: extractGeminiContent,
    evaluateEvidence: evaluateEvidence,
    extractSseContent: extractSseContent,
    consumeTeeBranchSafely: consumeTeeBranchSafely
  };

  globalScope.__TraceProbeStreamCore = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
