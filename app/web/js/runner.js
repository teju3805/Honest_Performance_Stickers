// One interface for three engines: the desktop app's server and the website's
// cloud functions (both run the real Python solvers), and the browser worker
// (JavaScript solvers). detectMode() picks one.
import { makeSticker } from "./sticker.js";

export const APP_VERSION = "1.0.0";

const onThisComputer = () => ["127.0.0.1", "localhost"].includes(location.hostname);

export async function detectMode() {
  if (location.protocol === "https:" || !onThisComputer()) {
    try {
      // written by deploy/build_web.py; only the website has it
      const r = await fetch("data/cloud.json", { cache: "no-store" });
      if (r.ok) {
        const info = await r.json();
        if (info.mode === "cloud") {
          fetch("api/health?warm=1").catch(() => {});   // wake the solvers while the visitor picks a graph
          return info;
        }
      }
    } catch { /* not the website */ }
  }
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
  return info.mode === "laptop" ? laptopJob(spec, h) : info.mode === "cloud" ? cloudJob(spec, h) : browserJob(spec, h);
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

// The website keeps nothing between requests: ask for a few runs at a time,
// then hand the finished runs back to be turned into the sticker.
async function cloudCall(op, body, signal) {
  for (let attempt = 0; ; attempt++) {
    let r = null, v = null;
    try {
      r = await fetch(`api/${op}`, { method: "POST", signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      v = await r.json();
    } catch (e) {
      if (signal?.aborted) throw e;
    }
    if (r?.ok && v) return v;
    if (r && r.status === 400 && v?.error) throw new Error(v.error);
    if (r?.status === 504 || attempt >= 1) {
      throw new Error(r?.status === 504
        ? "This setting took longer than the website allows. Try a smaller graph or fewer evaluations, or use the desktop app."
        : v?.error || "Could not reach the online solvers. Check your internet connection and run again.");
    }
    await new Promise((ok) => setTimeout(ok, 1200));
  }
}

function cloudJob(spec, h) {
  const ctl = new AbortController(), total = spec.solvers.length * spec.runs;
  (async () => {
    let done = 0, optimum = null;
    h.onStatus("Waking the online solvers…");
    for (const entry of spec.solvers) {
      let seeds = Array.from({ length: spec.runs }, (_, i) => spec.seed + i), raw = [], source = "";
      while (seeds.length) {
        h.onProgress(done, total, `${entry.solver} · run ${raw.length + 1} of ${spec.runs}`);
        const v = await cloudCall("run", { graph: spec.graph, entry, seeds }, ctl.signal);
        if (!v.raw?.length) throw new Error("The online solver sent nothing back. Run it again.");
        if (!optimum) { optimum = v.optimum; h.onOptimum(optimum); }
        raw = raw.concat(v.raw); source = v.source; done += v.raw.length;
        seeds = seeds.slice(v.raw.length);
      }
      const res = await cloudCall("sticker", { graph: spec.graph, entry, raw, source }, ctl.signal);
      const extra = qaoaDetail(res.records);
      h.onResult({ ...res, detail: res.detail || extra ? { ...(extra || {}), ...(res.detail || {}) } : null });
    }
    h.onProgress(total, total, "finished");
    h.onDone();
  })().catch((e) => { if (ctl.signal.aborted) h.onCancelled(); else h.onError(e.message); });
  return { cancel: () => ctl.abort() };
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
  if (info.mode === "browser") return null;
  try {
    const r = await fetch("api/validate", { method: "POST", body: text });
    return (await r.json()).results;
  } catch { return null; }
}

export async function predictOnServer(info, graph) {
  if (info.mode === "browser" || !info.predict_model) return null;
  try {
    const r = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(graph) });
    const v = await r.json();
    return v.prediction || null;
  } catch { return null; }
}
