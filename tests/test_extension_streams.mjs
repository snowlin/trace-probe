/**
 * Node.js v24 real Web Streams tests for Chrome MV3 extension (PRD v1.4 F2.2 / F2.3 / F7):
 * 1. ReadableStream.tee() error isolation: branch 2 throws -> branch 1 completes 100% intact.
 * 2. Backpressure cap explicitly invokes reader.cancel() (stop analyzing != stop consuming).
 * 3. REAL LONG STREAM (30 MB, 600 x 50 KB chunks) memory & zero-block verification.
 * 4. Evidence-driven noise filter (no 3s TTFT cutoff; rejects heartbeats/[DONE]/telemetry).
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const core = require("../extension/stream_core.js");

const encoder = new TextEncoder();

async function testBranch2ErrorIsolation() {
  const chunks = [
    'data: {"delta":{"text":"Hello "}}\n\n',
    'data: {"delta":{"text":"world"}}\n\n',
    'data: [DONE]\n\n'
  ];
  const src = new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(encoder.encode(c));
      controller.close();
    }
  });
  const [branch1, branch2] = src.tee();

  // Branch 2 deliberately throws on chunk 2
  const probePromise = core.consumeTeeBranchSafely(branch2, {
    simulateErrorOnChunk: 2
  });

  // Branch 1 (host page rendering) must read all bytes without throwing
  const pageReader = branch1.getReader();
  const received = [];
  while (true) {
    const { done, value } = await pageReader.read();
    if (done) break;
    received.push(new TextDecoder().decode(value));
  }
  const probeRes = await probePromise;

  assert.equal(received.join(""), chunks.join(""));
  assert.equal(probeRes.degraded, true);
  assert.equal(probeRes.cancelCalled, true, "Branch 2 error MUST call reader.cancel()");
  console.log("PASS testBranch2ErrorIsolation");
}

async function testRealLongStream30MBBackpressureCancel() {
  const CHUNK_SIZE = 50 * 1024; // 50 KB
  const TOTAL_CHUNKS = 600;     // 30 MB real stream
  const expectedBytes = CHUNK_SIZE * TOTAL_CHUNKS;
  const payloadChunk = new Uint8Array(CHUNK_SIZE).fill(65); // 'A'

  let idx = 0;
  const src = new ReadableStream({
    pull(controller) {
      if (idx >= TOTAL_CHUNKS) {
        controller.close();
        return;
      }
      idx += 1;
      controller.enqueue(payloadChunk);
    }
  });

  const [branch1, branch2] = src.tee();
  const heapBeforeMB = process.memoryUsage().heapUsed / (1024 * 1024);

  // Branch 2 caps at 256 KB and MUST call reader.cancel() immediately when hit
  const probePromise = core.consumeTeeBranchSafely(branch2, {
    maxBytes: 256 * 1024
  });

  // Branch 1 consumes full 30 MB like host page rendering
  const pageReader = branch1.getReader();
  let pageBytes = 0;
  while (true) {
    const { done, value } = await pageReader.read();
    if (done) break;
    pageBytes += value.byteLength;
  }

  const probeRes = await probePromise;
  const heapAfterMB = process.memoryUsage().heapUsed / (1024 * 1024);
  const heapDeltaMB = heapAfterMB - heapBeforeMB;

  assert.equal(pageBytes, expectedBytes, "Host page branch must receive full 30 MB");
  assert.equal(probeRes.degraded, true);
  assert.equal(probeRes.degradedReason, "max_bytes_exceeded");
  assert.equal(probeRes.cancelCalled, true, "Backpressure MUST call reader.cancel()");
  assert.equal(probeRes.totalBytes, 256 * 1024);
  assert.ok(heapDeltaMB < 40, `Expected bounded heap delta (<40MB), got ${heapDeltaMB.toFixed(2)}MB`);
  console.log(
    `PASS testRealLongStream30MBBackpressureCancel (stream=30.0MB, probe_capped=${probeRes.totalBytes}B, cancel=${probeRes.cancelCalled}, heap_delta=${heapDeltaMB.toFixed(2)}MB)`
  );
}

async function testEvidenceDrivenNoiseFilterAndSseParser() {
  // Telemetry & static assets rejected
  for (const path of ["/backend-api/accounts/optimized/check", "/backend-api/aip/connectors/demo", "/backend-api/conversations/demo", "/backend-api/messaging/rooms/demo/messages"]) {
    assert.equal(core.evaluateEvidence("https://chatgpt.com" + path, "application/json",
      '{"history":[{"role":"assistant","content":"old reply"}]}').valid, false);
  }
  assert.equal(core.evaluateEvidence("https://chatgpt.com/backend-api/f/conversation", "text/event-stream",
    'data: {"type":"metadata","conversation_id":"demo"}\n\n').valid, false);
  assert.equal(core.evaluateEvidence("https://chatgpt.com/backend-api/f/conversation", "application/json",
    '{"choices":[{"message":{"role":"assistant","content":"new reply"}}]}').extracted.assistant_output, "new reply");
  assert.equal(core.evaluateEvidence("https://chatgpt.com/assets/app.js", "application/javascript", "").valid, false);
  assert.equal(core.evaluateEvidence("https://chatgpt.com/ces/v1/t", "application/json", '{"ok":true}').valid, false);

  // Heartbeat / [DONE]-only SSE rejected
  assert.equal(
    core.evaluateEvidence("https://chatgpt.com/backend-api/conversation", "text/event-stream", "data: [DONE]\n\ndata: ping\n\n").valid,
    false
  );

  // Valid Claude SSE accepted regardless of slow TTFT (no 3s cutoff)
  const claudeSse = [
    'data: {"type":"message_start","model":"claude-sonnet-4"}',
    'data: {"type":"content_block_delta","delta":{"thinking":"Thinking..."}}',
    'data: {"type":"content_block_delta","delta":{"text":"Answer part 1 "}}',
    'data: {"type":"content_block_delta","delta":{"text":"and part 2."}}',
    'data: [DONE]'
  ].join("\n");
  const ev = core.evaluateEvidence("https://claude.ai/api/organizations/1/chat_conversations/2/completion", "text/event-stream", claudeSse);
  assert.equal(ev.valid, true);
  assert.equal(ev.kind, "sse");

  const extracted = core.extractSseContent(claudeSse);
  assert.equal(extracted.model, "claude-sonnet-4");
  assert.equal(extracted.thinking, "Thinking...");
  assert.equal(extracted.assistant_output, "Answer part 1 and part 2.");
  assert.equal(core.detectWebSource("https://claude.ai/api/x"), "web_claude");
  assert.equal(core.detectWebSource("https://chatgpt.com/backend-api/conversation"), "web_chatgpt");
  assert.equal(core.detectWebSource("https://gemini.google.com/api"), "web_gemini");

  // Header whitelist drops credentials
  const safeH = core.filterSafeHeaders({
    "Content-Type": "text/event-stream",
    "Authorization": "Bearer secret",
    "Set-Cookie": "sid=123"
  });
  assert.deepEqual(safeH, { "content-type": "text/event-stream" });

  // Relative URL resolution (e.g. fetch("/backend-api/f/conversation") inside ChatGPT iframe)
  assert.equal(
    core.detectWebSource("/backend-api/f/conversation", "https://chatgpt.com/c/abc"),
    "web_chatgpt"
  );

  // ChatGPT v1 JSON Patch SSE format
  const gptPatchSse = [
    'data: {"v":{"conversation_id":"conv_xyz","message":{"author":{"role":"assistant"},"metadata":{"model_slug":"gpt-5"},"content":{"parts":[""]}}}}',
    'data: {"o":"patch","v":[{"p":"/message/content/parts/0","o":"append","v":"Hello "}]}',
    'data: {"v":"ChatGPT"}',
    'data: [DONE]'
  ].join("\n");
  const gptEv = core.evaluateEvidence("https://chatgpt.com/backend-api/f/conversation", "text/event-stream", gptPatchSse);
  assert.equal(gptEv.valid, true);
  const gptExt = core.extractSseContent(gptPatchSse);
  assert.equal(gptExt.model, "gpt-5");
  assert.equal(gptExt.conversation_id, "conv_xyz");
  assert.equal(gptExt.assistant_output, "Hello ChatGPT");

  // Gemini Web StreamGenerate batchexecute protocol + f.req prompt extraction (including inline byte-length prefix)
  const geminiInner = JSON.stringify([
    null,
    ["c_gem12345", "r_001"],
    null,
    null,
    [["rc_1", [null, "Here are X search operators for AI roles."]]]
  ]);
  const geminiResp = ")]}'\n\n128" + JSON.stringify([["wrb.fr", null, geminiInner]]) + "\n";
  const gemUrl = "https://gemini.google.com/_/BardChatUi/data/assistant.lamda.FrontendService/StreamGenerate?bl=boq";
  const gemEv = core.evaluateEvidence(gemUrl, "application/json; charset=utf-8", geminiResp);
  assert.equal(gemEv.valid, true);
  assert.equal(gemEv.kind, "gemini_batchexecute");
  const gemExt = core.extractGeminiContent(geminiResp);
  assert.equal(gemExt.conversation_id, "c_gem12345");
  assert.equal(gemExt.assistant_output, "Here are X search operators for AI roles.");

  const gemReqBody = "f.req=" + encodeURIComponent(JSON.stringify([null, JSON.stringify([["整理 X 高级搜索指令"]])]));
  assert.equal(core.extractGeminiPrompt(gemReqBody), "整理 X 高级搜索指令");

  // Manifest must enable all_frames, match_about_blank, match_origin_as_fallback & scripting/webNavigation
  const manifest = require("../extension/manifest.json");
  assert.ok(manifest.content_scripts.every((cs) => cs.all_frames === true), "all_frames must be true");
  assert.ok(manifest.content_scripts.every((cs) => cs.match_about_blank === true), "match_about_blank must be true");
  assert.ok(manifest.content_scripts.every((cs) => cs.match_origin_as_fallback === true), "match_origin_as_fallback must be true");
  assert.ok(manifest.permissions.includes("scripting"), "scripting permission required");
  assert.ok(manifest.permissions.includes("webNavigation"), "webNavigation permission required");

  // Bare v patch array without outer o:"patch"
  const barePatchSse = [
    'data: {"v":[{"p":"/message/content/parts/0","o":"append","v":"Bare patch"}]}',
    'data: [DONE]'
  ].join("\n");
  assert.equal(core.extractSseContent(barePatchSse).assistant_output, "Bare patch");

  // Gemini URLSearchParams body
  const gemParams = new URLSearchParams({ f_dummy: "1", "f.req": JSON.stringify([null, JSON.stringify([["Gemini URLSearchParams prompt"]])]) });
  assert.equal(core.extractGeminiPrompt(gemParams), "Gemini URLSearchParams prompt");

  console.log("PASS testEvidenceDrivenNoiseFilterAndSseParser");
}

async function captureFrame({ opaque = false, lateBridge = false, yuanbao = false, gemini = false } = {}) {
  const fs = require("node:fs");
  const vm = require("node:vm");
  const path = require("node:path");

  const listeners = [];
  const sentMessages = [];
  const origin = gemini ? "https://gemini.google.com" : yuanbao ? "https://yuanbao.tencent.com" : "https://chatgpt.com";
  const requestPath = gemini ? "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate" : yuanbao ? "/api/chat/yb-123" : "/backend-api/f/conversation";
  const sseBody = yuanbao ? [
    'data: {"type":"text","msg":"Captured via Request object"}',
    'data: [DONE]'
  ].join("\n\n") : [
    'data: {"v":{"conversation_id":"conv_req_1","message":{"author":{"role":"assistant"},"metadata":{"model_slug":"gpt-5"},"content":{"parts":[""]}}}}',
    'data: {"v":[{"p":"/message/content/parts/0","o":"append","v":"Captured via Request object"}]}',
    'data: [DONE]'
  ].join("\n");

  const geminiAnswer = "最终答复";
  const geminiFrames = ["一份较长的临时回复", geminiAnswer].map((answer) => {
    const inner = [null, ["c_gem12345"], null, null, [["rc_1", [answer]]]];
    const frame = JSON.stringify([["wrb.fr", null, JSON.stringify(inner)]]);
    return encoder.encode(frame).length + "\n" + frame;
  });
  class FixtureXhr extends EventTarget {
    responseType = "";
    open() {}
    send() {
      this.responseText = ")]}'\n\n" + geminiFrames.join("\n");
      this.dispatchEvent(new Event("progress"));
      this.dispatchEvent(new Event("loadend"));
    }
    getResponseHeader() { return "text/plain"; }
  }

  const windowObj = {
    location: { href: origin + "/chat", origin, pathname: "/chat" },
    origin: opaque ? "null" : origin,
    self: null,
    top: {}, // simulate iframe (self !== top)
    document: { title: "ChatGPT" },
    addEventListener(type, fn) {
      if (type === "message") listeners.push(fn);
    },
    postMessage(data, targetOrigin) {
      if (targetOrigin !== "*" && targetOrigin !== windowObj.origin) return;
      setTimeout(() => {
        for (const fn of listeners) {
          fn({ source: windowObj, origin: windowObj.origin, data });
        }
      }, 0);
    },
    fetch: async function(_input, _init) {
      return new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(encoder.encode(sseBody));
            c.close();
          }
        }),
        { status: 200, headers: { "content-type": yuanbao ? "text/plain" : "text/event-stream; charset=utf-8" } }
      );
    }
  };
  windowObj.self = windowObj;

  const sandbox = {
    window: windowObj,
    globalThis: windowObj,
    document: windowObj.document,
    XMLHttpRequest: FixtureXhr,
    Request,
    Response,
    Headers,
    URL,
    URLSearchParams,
    TextDecoder,
    Promise,
    Set,
    Map,
    Object,
    Array,
    String,
    Number,
    Boolean,
    Math,
    Date,
    JSON,
    setTimeout,
    clearTimeout,
    chrome: {
      runtime: {
        sendMessage(msg) {
          sentMessages.push(msg);
          return Promise.resolve({ ok: true });
        }
      }
    }
  };
  vm.createContext(sandbox);

  const extDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../extension");
  const injectBridge = () => vm.runInContext(fs.readFileSync(path.join(extDir, "bridge.js"), "utf8"), sandbox);
  if (!lateBridge) injectBridge();
  vm.runInContext(fs.readFileSync(path.join(extDir, "stream_core.js"), "utf8"), sandbox);
  vm.runInContext(fs.readFileSync(path.join(extDir, "interceptor.js"), "utf8"), sandbox);

  if (lateBridge) {
    await new Promise((resolve) => setTimeout(resolve, 20));
    injectBridge();
  }
  injectBridge(); // Static injection and recovery must share one listener.

  if (gemini) {
    const xhr = new FixtureXhr();
    xhr.open("POST", requestPath);
    xhr.send(new URLSearchParams({ "f.req": JSON.stringify([null, JSON.stringify([["Prompt inside Request"]])]) }));
  } else {
    const req = new Request(origin + requestPath, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(yuanbao ? { displayPrompt: "Prompt inside Request" } : { prompt: "Prompt inside Request" })
    });
    const resp = await windowObj.fetch(req);
    assert.equal(await resp.text(), sseBody);
  }

  await new Promise((r) => setTimeout(r, 40));

  const hookMsg = sentMessages.find((m) => m.type === "tp_hook_ready");
  assert.ok(hookMsg, "Expected tp_hook_ready message");
  assert.equal(sentMessages.filter((m) => m.type === "tp_hook_ready").length, 1);
  assert.equal(hookMsg.is_iframe, true);

  const traceMsg = sentMessages.find((m) => m.type === "tp_trace_event");
  assert.ok(traceMsg, "Expected tp_trace_event message");
  assert.equal(sentMessages.filter((m) => m.type === "tp_trace_event").length, 1);
  assert.equal(traceMsg.event.source_type, gemini ? "web_gemini" : yuanbao ? "web_yuanbao" : "web_chatgpt");
  assert.equal(traceMsg.event.user_input, "Prompt inside Request");
  assert.equal(traceMsg.event.assistant_output, gemini ? geminiAnswer : "Captured via Request object");
  assert.equal(traceMsg.event.session_id, gemini ? "c_gem12345" : yuanbao ? "yb-123" : "conv_req_1");

  return traceMsg;
}

function testYuanbaoStream() {
  const url = "https://yuanbao.tencent.com/api/chat/yb-123";
  const manifest = require("../extension/manifest.json");
  assert.ok(manifest.host_permissions.includes("https://yuanbao.tencent.com/*"));
  assert.ok(manifest.content_scripts.every((entry) => entry.matches.includes("https://yuanbao.tencent.com/*")));
  assert.equal(core.detectWebSource(url), "web_yuanbao");
  const sse = [
    'data: {"type":"think","content":"思考"}',
    'data: {"type":"text","msg":"你好"}',
    'data: {"type":"text","msg":"，我是元宝"}',
    'data: {"type":"done","msg":"ignored"}'
  ].join("\n\n");
  assert.deepEqual(core.evaluateEvidence(url, "text/plain", sse).extracted, {
    model: "", assistant_output: "你好，我是元宝", thinking: "思考", conversation_id: "yb-123"
  });
  assert.equal(core.evaluateEvidence(url, "application/json", '{"type":"error","msg":"login"}').valid, false);
  assert.equal(core.evaluateEvidence("https://yuanbao.tencent.com/api/history", "text/event-stream", sse).valid, false);
}

async function verifyConcurrentUpload(messages, count) {
  const vm = require("node:vm");
  const { readFileSync } = require("node:fs");
  const timers = [];
  const batches = [];
  let listener;
  let externalListener;
  const manifest = require("../extension/manifest.json");
  const stats = {};
  vm.runInNewContext(readFileSync(new URL("../extension/background.js", import.meta.url), "utf8"), {
    URL,
    setTimeout(callback) {
      timers.push(callback);
      return timers.length;
    },
    chrome: {
      runtime: {
        getManifest: () => manifest,
        onMessage: { addListener(callback) { listener = callback; } },
        onMessageExternal: { addListener(callback) { externalListener = callback; } }
      },
      storage: { local: {
        async get() { return stats; },
        async set(values) { Object.assign(stats, values); }
      } }
    },
    async fetch(url, options) {
      assert.equal(url, "http://127.0.0.1:8765/api/ingest");
      batches.push(JSON.parse(options.body));
      return { ok: true };
    }
  });
  const expected = Array.from({ length: count }, (_, index) => ({
    ...messages[index % messages.length].event, request_id: "test_" + index
  }));
  const id = manifest.externally_connectable.ids[0];
  const firstMessage = { type: "tp_trace_event", event: expected[0] };
  for (const sender of [
    { id: "untrusted", frameId: 1, url: firstMessage.event.url },
    { id, frameId: 0, url: firstMessage.event.url },
    { id, frameId: 1, url: "https://example.com" }
  ]) {
    externalListener(firstMessage, sender, () => assert.fail("Rejected sender received an acknowledgement"));
  }
  for (const [index, event] of expected.entries()) {
    const message = { type: "tp_trace_event", event };
    if (index === 0) listener(message, {}, () => {});
    else externalListener(message, { id, frameId: index, url: event.url }, () => {});
  }
  while (timers.length) await timers.shift()();
  assert.deepEqual(batches.flatMap(batch => batch.events), JSON.parse(JSON.stringify(expected)));
  assert.ok(batches.every(batch => batch.events.length <= 20));
  assert.equal(stats.tp_stats.valid_sessions_parsed, count);
  console.log("PASS concurrent upload (" + count + " sessions)");
}

testYuanbaoStream();
await testBranch2ErrorIsolation();
await testRealLongStream30MBBackpressureCancel();
await testEvidenceDrivenNoiseFilterAndSseParser();
await captureFrame({ opaque: true, lateBridge: true });
const simultaneous = await Promise.all([
  captureFrame(), captureFrame({ gemini: true }), captureFrame({ yuanbao: true })
]);
await verifyConcurrentUpload(simultaneous, 3);
await verifyConcurrentUpload(simultaneous, 21);
console.log("ALL EXTENSION STREAM TESTS PASSED");
