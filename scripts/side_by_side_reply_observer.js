(function observeSideBySideReplies(allowedParents, traceExtensionId) {
  "use strict";

  const ancestors = location.ancestorOrigins;
  const parentOrigin = ancestors[ancestors.length - 1];
  if (!allowedParents.includes(parentOrigin)) return;

  const sourceType = {
    "chatgpt.com": "web_chatgpt",
    "chat.openai.com": "web_chatgpt",
    "claude.ai": "web_claude",
    "gemini.google.com": "web_gemini",
    "yuanbao.tencent.com": "web_yuanbao"
  }[location.hostname];
  const report = (message) => chrome.runtime.sendMessage(traceExtensionId, message).catch(() => {});
  let pending;
  let timer;

  const selectors = {
    web_chatgpt: '[data-message-author-role="assistant"]',
    web_gemini: 'model-response message-content, .model-response-text',
    web_yuanbao: '[data-role="assistant"], .agent-message',
    web_claude: '.font-claude-message'
  }[sourceType];

  function renderedReplies() {
    return Array.from(document.querySelectorAll(selectors), (node) => [node, node.innerText.trim()]);
  }

  function checkReply() {
    const now = Date.now();
    if (now >= pending.deadline) {
      pending = null;
      return;
    }
    const latest = renderedReplies().at(-1);
    const answer = latest && pending.previous.get(latest[0]) !== latest[1] ? latest[1] : "";
    if (answer !== pending.answer) {
      pending.answer = answer;
      pending.changedAt = now;
    }
    const site = currentSite() || GENERIC_SITE;
    if (!answer || siteBusySignal(site) || now - pending.changedAt < 3000) {
      timer = setTimeout(checkReply, 500);
      return;
    }
    const request = pending;
    pending = null;
    const path = location.pathname.replace(/[^a-zA-Z0-9_-]/g, "_").slice(-96);
    const iso = (timestamp) => new Date(timestamp).toISOString().replace(/\.\d{3}Z$/, "Z");
    void report({ type: "tp_trace_event", event: {
      source_type: sourceType,
      session_id: path || "side_by_side",
      request_id: request.id,
      turn_index: request.started,
      url: location.origin + location.pathname,
      title: document.title.slice(0, 120),
      user_input: request.prompt.slice(0, 8000),
      assistant_output: answer.slice(0, 65536),
      started_at: iso(request.started),
      ended_at: iso(now),
      degraded_reason: "dom_observed"
    } });
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window.parent || event.origin !== parentOrigin ||
        event.data?.type !== "CHAT_MESSAGE" || typeof event.data.message !== "string" ||
        !event.data.message.trim()) return;
    const started = Date.now();
    const id = String(event.data.payload?.requestId || crypto.randomUUID());
    if (pending?.id === id) return;
    clearTimeout(timer);
    const previous = new Map(renderedReplies());
    pending = { id, started, previous, answer: "", changedAt: started,
      deadline: started + 180000, prompt: event.data.message };
    timer = setTimeout(checkReply, 500);
  }, true);

  void report({ type: "tp_hook_ready", origin: location.origin, is_iframe: true,
    ready_state: document.readyState });
})(ALLOWED_PARENT_ORIGINS, TRACE_EXTENSION_ID);
