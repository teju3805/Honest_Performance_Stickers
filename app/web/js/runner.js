// One interface for both engines: the laptop server (real Python solvers)
// and the browser worker (JavaScript solvers). detectMode() picks one.
import { makeSticker } from "./sticker.js";

export const APP_VERSION = "1.0.0";

export async function detectMode() {
  if (location.protocol === "http:" || location.protocol === "https:") {
    try {
      const ctl = new AbortController();
      const t = setTimeout(() => ctl.abort(), 1500);
      const r = await fetch("api/health", { signal: ctl.signal, cache: "no-store" });
      clearTimeout(t);
      if (r.ok) {
        const info = await r.json();
        if (info.mode === "laptop") return info;
      }
    } catch { /* no server: browser mode */ }
  }
  return { mode: "browser", limits: { exact: 20, qaoa: 16, noisy: 9, runs: 30 }, optimizers: ["NELDER-MEAD", "SPSA", "ADAM"] };
}

// Starts a job. handlers: onStatus(text), onProgress(done,total,text), onOptimum(o),
// onResult({key, entry, records, sticker, detail}), onDone(), onError(msg).
export function startJob(info, spec, h) {
  return info.mode === "laptop" ? laptopJob(spec, h) : browserJob(spec, h);
}

function browserJob(spec, h) {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  let finished = false;
  const stop = () => { if (!finished) { finished = true; worker.terminate(); } };
  worker.onerror = (e) => { h.onError(e.message || "The browser engine stopped."); stop(); };
  worker.onmessage = async (ev) => {
    const m = ev.data;
    if (m.type === "status") h.onStatus(m.status);
    else if (m.type === "progress") h.onProgress(m.done, m.total, m.status);
    else if (m.type === "optimum") h.onOptimum(m.optimum);
    else if (m.type === "result") {
      const st = await makeSticker(m.records, {
        limitations: [
          "Made by the browser engine: the study's algorithms re-implemented in JavaScript, not the NASA PySA / HybridQ code. Use the laptop app for study-grade stickers.",
          `Settings: ${m.entry.solver === "random" || m.entry.solver === "local_search" || m.entry.solver === "gw" ? "fixed baseline settings" : "tuned in the study"}.`,
        ],
        provenance: browserProvenance(),
      });
      h.onResult({ key: keyOf(m.entry), entry: m.entry, records: m.records, sticker: st, detail: qaoaDetail(m.records) });
    } else if (m.type === "done") { h.onDone(); stop(); }
    else if (m.type === "cancelled") { h.onCancelled(); stop(); }
    else if (m.type === "error") { h.onError(m.error); stop(); }
  };
  worker.postMessage({ type: "run", spec });
  return { cancel: () => { worker.postMessage({ type: "cancel" }); setTimeout(() => { if (!finished) { h.onCancelled(); stop(); } }, 400); } };
}

function laptopJob(spec, h) {
  let id = null, seen = 0, stopped = false, optSent = false;
  const poll = async () => {
    if (stopped) return;
    try {
      const r = await fetch(`api/jobs/${id}?since=${seen}`, { cache: "no-store" });
      const v = await r.json();
      if (v.optimum && !optSent) { optSent = true; h.onOptimum(v.optimum); }
      h.onProgress(v.done, v.total, v.status);
      for (const res of v.results) { seen++; h.onResult({ ...res, detail: res.detail || qaoaDetail(res.records) ? { ...(qaoaDetail(res.records) || {}), ...(res.detail || {}) } : null }); }
      if (v.state === "done") { stopped = true; h.onDone(); return; }
      if (v.state === "error") { stopped = true; h.onError(v.error); return; }
      if (v.state === "cancelled") { stopped = true; h.onCancelled(); return; }
    } catch (e) { stopped = true; h.onError("Lost contact with the laptop app. Is it still running?"); return; }
    setTimeout(poll, 400);
  };
  fetch("api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(spec) })
    .then((r) => r.json()).then((v) => { if (v.error) throw new Error(v.error); id = v.id; poll(); })
    .catch((e) => h.onError(e.message));
  return { cancel: () => { if (id) fetch(`api/jobs/${id}/cancel`, { method: "POST" }); } };
}

function qaoaDetail(records) {
  const last = records.at(-1);
  if (!last || last.solver !== "qaoa") return null;
  return { distribution: last.distribution || null, history: last.history_all || null, chain: last.chain || null };
}

export function keyOf(e) {
  if (e.solver !== "qaoa") return e.solver;
  return `qaoa_${e.optimizer.toLowerCase()}_p${e.depth}${e.noise ? `_noise${e.noise}` : ""}${e.start === "random" ? "_random" : ""}`;
}

function browserProvenance() {
  return {
    git_commit: null, uncommitted_changes: null, engine: `browser-js (HPS Studio ${APP_VERSION})`,
    machine: (navigator.userAgentData?.platform || navigator.platform || "browser") + " · browser",
    created_utc: new Date().toISOString().replace(/\.\d{3}Z$/, "+00:00"),
  };
}

export async function validateOnServer(info, text) {
  if (info.mode !== "laptop") return null;
  try {
    const r = await fetch("api/validate", { method: "POST", body: text });
    return (await r.json()).results;
  } catch { return null; }
}

export async function predictOnServer(info, graph) {
  if (info.mode !== "laptop" || !info.predict_model) return null;
  try {
    const r = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(graph) });
    const v = await r.json();
    return v.prediction || null;
  } catch { return null; }
}
