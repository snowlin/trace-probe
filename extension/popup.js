(function() {
  "use strict";
  const chk = document.getElementById("chk-enabled");
  const inp = document.getElementById("inp-port");

  async function refresh() {
    const res = await chrome.storage.local.get(["tp_config", "tp_stats"]);
    const cfg = (res && res.tp_config) || { enabled: true, port: 8765 };
    const st = (res && res.tp_stats) || {};
    chk.checked = cfg.enabled !== false;
    inp.value = String(cfg.port || 8765);
    document.getElementById("st-frames").textContent = String(st.hooked_frames || 0) + (st.last_hook_origin ? " (" + st.last_hook_origin.replace(/^https?:\/\//, "") + ")" : "");
    document.getElementById("st-captured").textContent = String(st.captured_requests || 0);
    document.getElementById("st-noise").textContent = String(st.excluded_noise_requests || 0);
    document.getElementById("st-valid").textContent = String(st.valid_sessions_parsed || 0);
    document.getElementById("st-degraded").textContent = String(st.degraded_cancellations || 0);
    document.getElementById("st-err").textContent = st.last_error || "本地环回连接正常";
    const diags = Array.isArray(st.recent_diags) && st.recent_diags.length > 0
      ? st.recent_diags
      : (st.last_diag ? [st.last_diag] : []);
    document.getElementById("st-diag").textContent = diags.length > 0 ? ("最近排除候选:\n" + diags.join("\n")) : "";
  }

  async function save() {
    await chrome.storage.local.set({
      tp_config: { enabled: chk.checked, port: Number(inp.value) || 8765 }
    });
  }

  chk.addEventListener("change", save);
  inp.addEventListener("change", save);
  refresh();
})();
