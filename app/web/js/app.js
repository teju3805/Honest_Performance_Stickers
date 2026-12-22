// HPS Studio — screens and state.
import * as E from "./engine.js";
import * as S from "./sticker.js";
import { detectMode, startJob, keyOf, validateOnServer, predictOnServer, APP_VERSION } from "./runner.js";
import { GraphEditor, drawMini, layout, MAX_DRAW } from "./graphview.js";
import { hbars, convergence, distribution, esc } from "./charts.js";
import { stickerSVG, svgToPng } from "./stickersvg.js";
import { makeZip } from "./zip.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const f3 = (x) => (x == null ? "—" : x.toFixed(3));
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } },
};

const SOLVERS = {
  sa: { label: "Simulated annealing", sub: "NASA PySA in the study · cools 5 → 0.1", color: "#257de0" },
  pt: { label: "Parallel tempering", sub: "8 replicas that swap temperatures", color: "#6a4ce2" },
  gw: { label: "Goemans–Williamson", sub: "SDP relaxation + random hyperplanes", color: "#00a383" },
  local_search: { label: "Local search", sub: "one-flip hill climbing, 40 starts", color: "#d99400" },
  random: { label: "Random cut", sub: "40 coin-flip splits (the floor)", color: "#8a94a6" },
};
const QCOLORS = ["#f47230", "#e0508f", "#c23b22", "#1a8a3a", "#9b59b6", "#0e7c86"];
const OPT_LABEL = { COBYLA: "COBYLA", "NELDER-MEAD": "Nelder–Mead", SPSA: "SPSA", ADAM: "Adam" };
const FAM_LABEL = { er25: "sparse random", er50: "random", er75: "dense random", reg3: "3-regular", cycle: "cycle", grid: "grid", complete: "complete", custom: "drawn by hand", uploaded: "uploaded", pm1: "±1 weighted", er: "random" };

const state = {
  info: { mode: "starting", limits: E.LIMITS, optimizers: ["NELDER-MEAD", "SPSA", "ADAM"] },
  graph: null, pos: [], optimum: null, prediction: null,
  classical: { sa: true, pt: true, gw: true, local_search: true, random: true },
  qaoa: [{ optimizer: "ADAM", depth: 2, noise: 0, start: "heuristic", budget: 100 }],
  runs: 10, seed: 100, job: null, run: null, selected: 0, dataset: null, study: null, dl: null, view: "test",
};

let editor;

// ------------------------------------------------------------- boot
function boot(saved) {
  editor = new GraphEditor($("gsvg"), {
    onChange: graphChanged,
    onWeight: (i, w) => { $("w-val").value = w; $("dlg-weight").dataset.i = i; $("dlg-weight").showModal(); },
    tooBig: (on, n) => { $("toobig").hidden = !on; if (on) $("toobig").textContent = `${n} nodes is too many to draw. You can still run SA, PT, GW and the baselines; QAOA and the exact optimum need 20 nodes or fewer.`; },
  });
  const prefs = store.get("hps-prefs-v1", {});
  Object.assign(state, pick(prefs, ["classical", "qaoa", "runs", "seed"]), pick(saved || {}, ["classical", "qaoa", "runs", "seed"]));
  $("runs").value = state.runs; $("seed").value = state.seed;
  renderSolvers();
  bindTest(); bindResults(); bindExplore(); bindCheck(); bindHistory(); renderLearn();
  window.addEventListener("hashchange", route);
  route();

  fetch("data/dataset.json").then((r) => r.json()).then((d) => {
    state.dataset = d;
    const g0 = saved?.graph || store.get("hps-graph-v1", null);
    if (g0?.graph) editor.setGraph(g0.graph, g0.pos, false);
    else loadDataset(d.find((x) => x.name === "er_n10_p50_s5026") || d[0], false);
  }).catch(() => { editor.setGraph(E.generate("er50", 10, 1), null, false); });

  detectMode().then((info) => {
    state.info = info;
    const b = $("mode");
    b.className = `mode ${info.mode}`;
    b.textContent = info.mode === "laptop" ? "Laptop app · real solvers" : "Browser version";
    if (info.mode === "laptop") {
      $("tunednote").textContent = "Real study code: NASA PySA, HybridQ-checked QAOA, CVXPY. Settings tuned with equal effort in the study.";
      if (!saved?.qaoa && !prefs.qaoa) state.qaoa = [{ optimizer: "COBYLA", depth: 2, noise: 0, start: "heuristic", budget: 100 }];
    } else {
      $("tunednote").textContent = "Browser engine: the study's algorithms in JavaScript. Settings tuned with equal effort in the study.";
      state.qaoa.forEach((q) => { if (!info.optimizers.includes(q.optimizer)) q.optimizer = "ADAM"; });
    }
    renderSolvers(); updateFacts(); updatePrediction();
  });

  if (window.claude?.use) window.claude.use("downloads").then((ns) => { state.dl = ns; }).catch(() => {});
  window.claude?.hot?.snapshot?.(() => ({ graph: state.graph ? { graph: state.graph, pos: state.pos } : null, classical: state.classical, qaoa: state.qaoa, runs: state.runs, seed: state.seed }));
}

const pick = (o, keys) => Object.fromEntries(keys.filter((k) => o[k] !== undefined).map((k) => [k, o[k]]));
const savePrefs = () => store.set("hps-prefs-v1", { classical: state.classical, qaoa: state.qaoa, runs: state.runs, seed: state.seed });

function route() {
  const v = (location.hash || "#test").slice(1);
  const view = ["test", "results", "explore", "check", "history", "learn"].includes(v) ? v : "test";
  state.view = view;
  document.querySelectorAll(".view").forEach((s) => { s.hidden = s.dataset.view !== view; });
  document.querySelectorAll(".tabs a").forEach((a) => { if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (view === "results") renderResults();
  if (view === "explore") loadStudy();
  if (view === "history") renderHistory();
  if (view === "test") requestAnimationFrame(() => editor.draw());
}

function toast(msg, ms = 2600) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms);
}

async function saveFile(name, data) {
  if (state.dl) {
    try { await state.dl.save({ filename: name, data }); toast(`Saved ${name}`); }
    catch (e) { if (e?.code !== "declined") toast(e?.code === "rate_limited" ? "One save at a time, try again in a moment." : `Couldn't save: ${e?.message || e?.code || "unavailable here"}`); }
    return;
  }
  if (window.claude?.use) { toast("Saving files isn't available in this view. Use Copy JSON instead."); return; }
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data]));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ------------------------------------------------------------- test view
function bindTest() {
  document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-tool]").forEach((x) => x.setAttribute("aria-pressed", x === b));
    editor.setTool(b.dataset.tool);
  }));
  $("b-undo").onclick = () => editor.undo();
  $("b-redo").onclick = () => editor.redo();
  $("b-layout").onclick = () => editor.tidy();
  $("b-clear").onclick = () => editor.setGraph({ name: "my_graph", n: 0, edges: [], family: "custom" });
  $("b-gdown").onclick = () => saveFile(`${state.graph.name || "graph"}.txt`, E.toGset(state.graph));
  document.addEventListener("keydown", (e) => {
    if (state.view !== "test" || /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? editor.redo() : editor.undo(); }
  });
  $("dlg-weight").addEventListener("close", () => {
    const d = $("dlg-weight");
    if (d.returnValue === "ok") { const w = Number($("w-val").value); if (Number.isFinite(w) && w !== 0) editor.setWeight(Number(d.dataset.i), w); }
  });
  $("w-val").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); $("dlg-weight").close("ok"); } });

  $("b-dataset").onclick = () => { renderDataset(); $("dlg-dataset").showModal(); $("ds-q").focus(); };
  ["ds-q", "ds-split", "ds-fam", "ds-n"].forEach((id) => $(id).addEventListener("input", renderDataset));
  $("ds-list").addEventListener("click", (e) => {
    const b = e.target.closest(".dsitem"); if (!b) return;
    e.preventDefault();
    loadDataset(state.dataset.find((g) => g.name === b.dataset.name));
    $("dlg-dataset").close();
  });
  $("b-generate").onclick = () => $("dlg-generate").showModal();
  $("gen-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const n = Math.max(3, Math.min(40, Number($("gen-n").value) || 10));
    editor.setGraph(E.generate($("gen-fam").value, n, Number($("gen-seed").value) || 0));
    $("dlg-generate").close();
  });
  document.querySelectorAll("dialog form").forEach((f) => f.addEventListener("submit", (e) => {
    if (f.id === "gen-form") return;
    e.preventDefault(); f.closest("dialog").close(e.submitter?.value || "ok");
  }));
  $("f-upload").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try { const g = E.parseGraph(await f.text(), f.name.replace(/\.[^.]+$/, "")); editor.setGraph(g); toast(`Loaded ${g.n} nodes, ${g.edges.length} edges`); }
    catch (err) { toast(`Couldn't read that file: ${err.message}`, 5000); }
    e.target.value = "";
  });
  const wrap = $("canvaswrap");
  wrap.addEventListener("dragover", (e) => { e.preventDefault(); });
  wrap.addEventListener("drop", async (e) => {
    e.preventDefault(); const f = e.dataTransfer.files[0]; if (!f) return;
    try { editor.setGraph(E.parseGraph(await f.text(), f.name.replace(/\.[^.]+$/, ""))); } catch (err) { toast(`Couldn't read that file: ${err.message}`, 5000); }
  });

  $("b-addq").onclick = () => {
    const last = state.qaoa.at(-1) || { optimizer: state.info.mode === "laptop" ? "COBYLA" : "ADAM", depth: 1, noise: 0, start: "heuristic", budget: 100 };
    state.qaoa.push({ ...last, depth: Math.min(3, last.depth + 1) });
    renderSolvers(); savePrefs();
  };
  $("runs").addEventListener("input", () => { state.runs = Math.max(1, Math.min(30, Number($("runs").value) || 10)); updateEstimate(); savePrefs(); });
  $("seed").addEventListener("input", () => { state.seed = Math.max(0, Number($("seed").value) || 0); savePrefs(); });
  $("b-run").onclick = runNow;
  $("b-cancel").onclick = () => state.job?.cancel();
  $("mode").onclick = showMode;
}

function loadDataset(d, history = true) {
  editor.setGraph({ name: d.name, n: d.n, edges: d.edges.map((e) => [...e]), family: d.family }, null, history);
}

function renderDataset() {
  const q = $("ds-q").value.trim().toLowerCase(), sp = $("ds-split").value, fam = $("ds-fam").value, n = $("ds-n").value;
  const list = (state.dataset || []).filter((g) => (!sp || g.split === sp) && (!fam || g.family === fam) && (!n || g.n === Number(n)) && (!q || g.name.toLowerCase().includes(q)));
  $("ds-list").innerHTML = list.slice(0, 300).map((g) => `<button class="dsitem" data-name="${esc(g.name)}" type="button"><b>${esc(g.name)}</b><span>${g.n} nodes · ${g.edges.length} edges · optimum ${+g.optimum} · ${esc(g.split)}</span></button>`).join("") || `<p class="mute">No graphs match.</p>`;
}

function graphChanged(g) {
  state.graph = g; state.pos = editor.pos; state.optimum = null; state.prediction = null;
  $("gname").textContent = g.name || "graph";
  store.set("hps-graph-v1", { graph: g, pos: editor.pos });
  updateFacts();
  clearTimeout(graphChanged.t);
  graphChanged.t = setTimeout(() => {
    if (g.n && g.n <= E.LIMITS.exact) {
      const o = E.exactOptimum(g); state.optimum = o;
      if (o && state.graph === g) updateFacts();
    }
    updatePrediction();
  }, 120);
}

function updateFacts() {
  const g = state.graph; if (!g) return;
  const f = E.features(g);
  $("gstats").textContent = `${FAM_LABEL[g.family] || g.family || "graph"} · ${f.weighted ? "weighted" : "unweighted"}${f.bipartite && g.edges.length ? " · bipartite" : ""}`;
  const facts = [
    [g.n, "nodes"], [g.edges.length, "edges"], [f.density.toFixed(2), "density"],
    [state.optimum ? +state.optimum.optimum.toFixed(4) : g.n > E.LIMITS.exact ? "—" : "…", g.n > E.LIMITS.exact ? "optimum (over 20 nodes)" : "exact optimum"],
    [f.degree_max, "max degree"], [f.triangles, "triangles"],
  ];
  if (state.prediction) facts.push([f3(state.prediction[1] ?? state.prediction["1"]), "predicted QAOA p = 1 quality"]);
  $("gfacts").innerHTML = facts.map(([v, k]) => `<div><b>${esc(v)}</b><span>${esc(k)}</span></div>`).join("");
  const showLeg = !!editor.part;
  $("glegend").hidden = !showLeg;
  if (showLeg) $("glegend").innerHTML = `<span><i style="background:var(--s0)"></i>side A</span><span><i style="background:var(--s1)"></i>side B</span><span>solid edges are cut</span>`;
  renderSolvers(false);
  updateEstimate();
}

async function updatePrediction() {
  const g = state.graph;
  if (!g || !g.edges.length || state.info.mode !== "laptop" || E.isWeighted(g)) return;
  const p = await predictOnServer(state.info, g);
  if (p && state.graph === g) { state.prediction = p; updateFacts(); }
}

function renderSolvers(full = true) {
  const L = state.info.limits || E.LIMITS, n = state.graph?.n || 0;
  if (full) {
    $("classical").innerHTML = Object.entries(SOLVERS).map(([k, m]) => `<div class="srow"><input type="checkbox" id="c-${k}" data-solver="${k}" ${state.classical[k] ? "checked" : ""}><label for="c-${k}"><span class="dot" style="background:${m.color}"></span>${m.label}<span class="sub">${m.sub}</span></label><span></span></div>`).join("");
    $("classical").querySelectorAll("input").forEach((i) => i.addEventListener("change", () => { state.classical[i.dataset.solver] = i.checked; updateEstimate(); savePrefs(); }));
  }
  const opts = state.info.mode === "laptop" ? ["COBYLA", "NELDER-MEAD", "SPSA", "ADAM"] : ["NELDER-MEAD", "SPSA", "ADAM"];
  $("qlist").innerHTML = state.qaoa.map((q, i) => {
    const warn = n > L.qaoa ? `QAOA needs ${L.qaoa} nodes or fewer here.` : q.noise && n > L.noisy ? `Noise needs ${L.noisy} nodes or fewer here.` : "";
    return `<div class="qcard" data-i="${i}">
<div class="qtop"><span><span class="dot" style="background:${QCOLORS[i % QCOLORS.length]}"></span>QAOA ${i + 1}</span><button type="button" class="link" data-del="${i}" aria-label="Remove QAOA ${i + 1}">Remove</button></div>
<label>Optimizer<select data-k="optimizer">${opts.map((o) => `<option value="${o}" ${q.optimizer === o ? "selected" : ""}>${OPT_LABEL[o]}</option>`).join("")}${state.info.mode !== "laptop" ? `<option disabled>COBYLA (laptop app)</option>` : ""}</select></label>
<label>Depth p<select data-k="depth">${[1, 2, 3, 4, 5].map((d) => `<option ${q.depth === d ? "selected" : ""}>${d}</option>`).join("")}</select></label>
<label>Noise per gate<select data-k="noise">${[0, 0.001, 0.005, 0.02, 0.05].map((z) => `<option value="${z}" ${q.noise === z ? "selected" : ""}>${z ? z : "none"}</option>`).join("")}</select></label>
<label>Start<select data-k="start"><option value="heuristic" ${q.start === "heuristic" ? "selected" : ""}>Tuned (fixed angle + INTERP)</option><option value="random" ${q.start === "random" ? "selected" : ""}>Random angles</option></select></label>
<label>Evaluations per depth<input data-k="budget" type="number" min="10" max="500" value="${q.budget}" inputmode="numeric"></label>
<label>Settings<input disabled value="${esc(Object.entries(E.TUNED[q.optimizer] || state.info.tuned?.[q.optimizer]?.options || {}).map(([a, b]) => `${a} ${b}`).join(", ") || "tuned")}"></label>
${warn ? `<p class="warn">${warn}</p>` : ""}</div>`;
  }).join("") || `<p class="mute small">No QAOA runs. Add one to compare.</p>`;
  $("qlist").querySelectorAll("[data-k]").forEach((inp) => inp.addEventListener("change", () => {
    const q = state.qaoa[Number(inp.closest(".qcard").dataset.i)], k = inp.dataset.k;
    q[k] = k === "optimizer" || k === "start" ? inp.value : Number(inp.value);
    if (k === "budget") q.budget = Math.max(10, Math.min(500, q.budget || 100));
    renderSolvers(false); updateEstimate(); savePrefs();
  }));
  $("qlist").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => { state.qaoa.splice(Number(b.dataset.del), 1); renderSolvers(false); updateEstimate(); savePrefs(); }));
}

function updateEstimate() {
  const g = state.graph; if (!g) return;
  const entries = buildEntries();
  const L = state.info.limits || E.LIMITS;
  let msg = `${entries.length} solver${entries.length === 1 ? "" : "s"} × ${state.runs} runs = ${entries.length * state.runs} runs.`;
  const qn = entries.filter((e) => e.solver === "qaoa");
  if (qn.length) {
    const evals = qn.reduce((s, q) => s + q.depth * q.budget, 0) * state.runs;
    const per = state.info.mode === "laptop" ? 2 ** g.n * g.n * 4e-9 : 2 ** g.n * g.n * 1.2e-8;
    const noisyEvals = qn.filter((q) => q.noise).reduce((s, q) => s + q.depth * q.budget, 0) * state.runs;
    const secs = evals * per * 1.6 + noisyEvals * (4 ** g.n) * (g.n + 3 * g.edges.length) * 6e-9;
    msg += ` About ${evals.toLocaleString("en")} QAOA evaluations${secs > 3 ? `, roughly ${secs < 90 ? Math.round(secs) + " s" : Math.round(secs / 60) + " min"}` : ""}.`;
  }
  let block = "";
  if (!g.n) block = "Add some nodes first.";
  else if (!g.edges.length) block = "Add at least one edge.";
  else if (g.n > L.exact) block = `Success needs the exact optimum, which is limited to ${L.exact} nodes${state.info.mode === "browser" ? " in the browser" : ""}.`;
  else if (!entries.length) block = "Pick at least one solver.";
  else if (qn.some((q) => g.n > L.qaoa)) block = `QAOA is limited to ${L.qaoa} nodes${state.info.mode === "browser" ? " in the browser (the laptop app goes to 20)" : ""}.`;
  else if (qn.some((q) => q.noise && g.n > L.noisy)) block = `Noisy QAOA is limited to ${L.noisy} nodes${state.info.mode === "browser" ? " in the browser" : ""}.`;
  $("estimate").textContent = block || msg;
  $("estimate").classList.toggle("err", !!block);
  $("b-run").disabled = !!block || !!state.job;
}

function buildEntries() {
  const out = Object.keys(SOLVERS).filter((k) => state.classical[k]).map((k) => ({ solver: k, label: SOLVERS[k].label }));
  state.qaoa.forEach((q) => out.push({ solver: "qaoa", optimizer: q.optimizer, depth: q.depth, noise: q.noise || 0, start: q.start, budget: q.budget, label: S.solverLabel({ name: "qaoa", config: { optimizer: q.optimizer, p: q.depth, noise: q.noise } }) + (q.start === "random" ? " · random start" : "") }));
  return out;
}

function runNow() {
  const g = state.graph, entries = buildEntries();
  const spec = { graph: { name: g.name || "graph", n: g.n, edges: g.edges, family: g.family || "custom" }, runs: state.runs, seed: state.seed, solvers: entries };
  const run = { id: Date.now().toString(36), created: new Date().toLocaleString(), mode: state.info.mode, graph: spec.graph, pos: state.pos.map((p) => [...p]), optimum: null, results: [], spec };
  state.run = run; state.selected = 0;
  $("progress").hidden = false; $("runerr").hidden = true; $("live").innerHTML = ""; $("pbar").style.width = "0%";
  $("pstatus").textContent = "Starting…"; $("b-run").disabled = true;
  const t0 = performance.now();
  state.job = startJob(state.info, spec, {
    onStatus: (s) => { $("pstatus").textContent = s; },
    onProgress: (d, t, s) => { $("pbar").style.width = `${(100 * d) / Math.max(1, t)}%`; $("pstatus").textContent = s; },
    onOptimum: (o) => { run.optimum = o; },
    onResult: (r) => {
      run.results.push(r);
      $("live").insertAdjacentHTML("beforeend", `<div>${esc(r.entry.label)}: grade <b style="color:${S.GRADE_COLOURS[r.sticker.grade]}">${r.sticker.grade}</b>, ${r.sticker.success.successes}/${r.sticker.runs} runs found the optimum</div>`);
    },
    onDone: () => {
      state.job = null; $("progress").hidden = true; updateEstimate();
      run.seconds = (performance.now() - t0) / 1000;
      saveHistory(run);
      toast(`Done in ${run.seconds < 60 ? run.seconds.toFixed(1) + " s" : (run.seconds / 60).toFixed(1) + " min"}`);
      location.hash = "#results";
    },
    onCancelled: () => { state.job = null; $("progress").hidden = true; updateEstimate(); toast("Cancelled"); if (run.results.length) { saveHistory(run); } },
    onError: (msg) => { state.job = null; $("progress").hidden = true; $("runerr").hidden = false; $("runerr").textContent = msg; updateEstimate(); },
  });
  updateEstimate();
}

function showMode() {
  const i = state.info;
  $("m-title").textContent = i.mode === "laptop" ? "Laptop app: real study code" : "Browser version";
  $("m-body").innerHTML = i.mode === "laptop" ? `<div class="modebody">
<p>This page is talking to <code>python hps.py app</code> on this computer. Runs use the study's own Python code, and the stickers match the study's format exactly.</p>
<ul><li>QAOA engine: ${esc(i.qaoa_engine || "NumPy")}, cross-checked against HybridQ ${esc(i.packages?.hybridq || "")}</li>
<li>SA and PT: NASA PySA ${esc(i.packages?.pysa || "")}</li><li>Goemans–Williamson: CVXPY ${esc(i.packages?.cvxpy || "")}</li>
<li>Limits: exact optimum ${i.limits.exact} nodes, QAOA ${i.limits.qaoa}, noise ${i.limits.noisy}</li>
<li>Python ${esc(i.python)} on ${esc(i.machine)}</li></ul></div>` : `<div class="modebody">
<p>No laptop app was found, so runs use the browser engine: the study's algorithms rewritten in JavaScript and checked against the Python code (QAOA and noise agree to about 10⁻¹³; all 2,520 study stickers validate here).</p>
<ul><li>COBYLA isn't available here (Nelder–Mead, SPSA and Adam are).</li><li>Limits: exact optimum 20 nodes, QAOA 16, noise 9.</li><li>Stickers made here say "browser-js" in their provenance.</li></ul>
<p><b>For study-grade stickers</b>, run the laptop app from the project folder:</p>
<pre><code>python hps.py app</code></pre><p class="mute small">It opens this same app at http://127.0.0.1:8765 with the real solvers behind it.</p></div>`;
  $("dlg-mode").showModal();
}

// ------------------------------------------------------------- results
function bindResults() {
  $("r-cards").addEventListener("click", (e) => { const c = e.target.closest(".card"); if (c) { state.selected = Number(c.dataset.i); renderResults(); $("detail").scrollIntoView({ behavior: "smooth", block: "start" }); } });
  document.querySelectorAll("[data-dl]").forEach((b) => b.addEventListener("click", () => downloadSticker(b.dataset.dl)));
  $("b-copy").onclick = async () => {
    const r = state.run?.results[state.selected]; if (!r) return;
    try { await navigator.clipboard.writeText(stickerText(r)); toast("Sticker JSON copied"); } catch { toast("Copy was blocked by the browser"); }
  };
  $("b-zip").onclick = downloadAll;
  $("b-rerun").onclick = () => { if (state.run) { editor.setGraph(state.run.graph, state.run.pos); location.hash = "#test"; } };
  addEventListener("claude:export", (e) => {
    const rows = (state.run?.results || []).map((r) => ({ Solver: r.entry.label, Grade: r.sticker.grade, Success: `${r.sticker.success.successes}/${r.sticker.runs}`, "Per-sample quality": f3(r.sticker.quality.per_sample_ratio), "Best of 40": f3(r.sticker.quality.best_of_40_ratio), Fingerprint: r.sticker.fingerprint }));
    e.detail?.setRows?.("#r-cards", rows);
  });
}

function colorOf(r, i) {
  if (r.entry.solver !== "qaoa") return SOLVERS[r.entry.solver].color;
  const qi = state.run.results.filter((x) => x.entry.solver === "qaoa").indexOf(r);
  return QCOLORS[qi % QCOLORS.length];
}

function renderResults() {
  const run = state.run;
  $("r-empty").hidden = !!run?.results.length; $("r-body").hidden = !run?.results.length;
  if (!run?.results.length) return;
  const res = run.results, g = run.graph, opt = run.optimum?.value ?? res[0].sticker.instance.optimum;
  $("r-kicker").textContent = `${g.name} · ${g.n} nodes · ${g.edges.length} edges · optimum ${+opt} · ${run.mode === "laptop" ? "laptop app" : "browser engine"} · ${run.created}`;
  const rank = [...res].sort((a, b) => b.sticker.success.probability - a.sticker.success.probability || (b.sticker.quality.per_sample_ratio ?? 0) - (a.sticker.quality.per_sample_ratio ?? 0));
  const best = rank[0], q = rank.find((r) => r.entry.solver === "qaoa"), c = rank.find((r) => r.entry.solver !== "qaoa");
  const say = (r) => `${r.entry.label} found the optimum in ${r.sticker.success.successes} of ${r.sticker.runs} runs`;
  $("r-title").textContent = q && c ? (best.entry.solver === "qaoa" ? `${say(q)}; the best classical solver, ${c.entry.label}, in ${c.sticker.success.successes} of ${c.sticker.runs}` : `${say(c)}; the best QAOA setting in ${q.sticker.success.successes} of ${q.sticker.runs}`) : say(best);
  $("r-cards").innerHTML = res.map((r, i) => {
    const s = r.sticker, su = s.success;
    return `<button class="card" type="button" data-i="${i}" aria-pressed="${i === state.selected}">
<span class="g" style="background:${S.GRADE_COLOURS[s.grade]}">${s.grade}</span>
<span class="t"><span class="dot" style="background:${colorOf(r, i)}"></span>${esc(r.entry.label)}</span>
<span class="s">${su.successes}/${s.runs} found the optimum</span>
<span class="s">per-sample ${f3(s.quality.per_sample_ratio)} · ${S.fmtSecs(s.cost.seconds_per_run)}/run</span>
<span class="w"><span class="ci"><span class="rng" style="left:${su.wilson95[0] * 100}%;width:${(su.wilson95[1] - su.wilson95[0]) * 100}%"></span><span class="pt" style="left:${su.probability * 100}%"></span></span></span></button>`;
  }).join("");
  hbars($("r-success"), res.map((r, i) => ({ label: r.entry.label, value: r.sticker.success.probability, lo: r.sticker.success.wilson95[0], hi: r.sticker.success.wilson95[1], color: colorOf(r, i), text: pct(r.sticker.success.probability) })));
  const qmin = Math.min(0.5, ...res.map((r) => r.sticker.quality.per_sample_ratio ?? 1)) - 0.02;
  hbars($("r-quality"), res.map((r, i) => ({ label: r.entry.label, value: r.sticker.quality.per_sample_ratio ?? 0, color: colorOf(r, i), text: f3(r.sticker.quality.per_sample_ratio) })), 1, Math.max(0, Math.floor(qmin * 10) / 10));
  renderDetail();
}

function renderDetail() {
  const run = state.run, r = run.results[state.selected] || run.results[0], s = r.sticker;
  $("d-title").textContent = r.entry.label;
  $("d-sticker").innerHTML = stickerSVG(s);
  const recs = r.records || [];
  const bestRec = recs.reduce((a, b) => ((b.m3 ?? 0) > (a?.m3 ?? -1) ? b : a), null);
  const bits = bestRec?.best_bitstring || r.best_bitstring || null;
  requestAnimationFrame(() => drawMini($("d-graph"), run.graph, run.pos, bits));
  const cut = bits ? E.cutValue(run.graph, bits) : null;
  $("d-cutnote").textContent = bits ? `Best cut ${+cut.toFixed(4)} of optimum ${+s.instance.optimum} (seed ${bestRec?.seed ?? "—"}). Solid edges cross between the two sides.` : "";
  const det = r.detail;
  $("d-qaoa").hidden = !(r.entry.solver === "qaoa" && det);
  if (r.entry.solver === "qaoa" && det) {
    requestAnimationFrame(() => {
      convergence($("d-conv"), det.history, det.chain, s.instance.optimum);
      distribution($("d-dist"), det.distribution, s.instance.optimum);
    });
  }
  $("d-lims").innerHTML = s.limitations.map((x) => `<li>${esc(x)}</li>`).join("");
}

const stickerText = (r) => r.sticker_text || S.toFileText(r.sticker);
const fileStem = (r) => `${(r.sticker.instance.name || "graph").replace(/[^\w.-]+/g, "_")}__${keyOf(r.entry)}`;

async function downloadSticker(kind) {
  const r = state.run?.results[state.selected]; if (!r) return;
  const stem = fileStem(r);
  if (kind === "json") return saveFile(`${stem}.json`, stickerText(r));
  if (kind === "html") return saveFile(`${stem}.html`, S.renderHTML(r.sticker));
  if (kind === "svg") return saveFile(`${stem}.svg`, stickerSVG(r.sticker));
  try { saveFile(`${stem}.png`, await svgToPng(stickerSVG(r.sticker))); } catch (e) { toast(e.message); }
}

async function downloadAll() {
  const run = state.run; if (!run) return;
  const files = [];
  for (const r of run.results) {
    const stem = fileStem(r);
    files.push({ name: `${stem}.json`, data: stickerText(r) }, { name: `${stem}.html`, data: S.renderHTML(r.sticker) }, { name: `${stem}.svg`, data: stickerSVG(r.sticker) });
  }
  files.push({ name: `${run.graph.name}.txt`, data: E.toGset(run.graph) });
  files.push({ name: "README.txt", data: `Honest Performance Stickers made with HPS Studio ${APP_VERSION} (${run.mode === "laptop" ? "laptop app, study code" : "browser engine"}) on ${run.created}.\nGraph: ${run.graph.name}, ${run.graph.n} nodes, ${run.graph.edges.length} edges.\nCheck any sticker with: python hps.py validate FILE.json  (or the Check tab in the app).\n` });
  saveFile(`stickers_${run.graph.name}.zip`, makeZip(files));
}

// ------------------------------------------------------------- history
function saveHistory(run) {
  const slim = { ...run, results: run.results.map((r) => ({ entry: r.entry, sticker: r.sticker, sticker_text: r.sticker_text, detail: r.detail, records: (r.records || []).map((x) => ({ seed: x.seed, m3: x.m3, best_bitstring: x.best_bitstring })) })) };
  const h = store.get("hps-history-v1", []).filter((x) => x.id !== run.id);
  h.unshift(slim);
  while (h.length > 25 || (!store.set("hps-history-v1", h) && h.length > 1)) h.pop();
}

function bindHistory() {
  $("b-hclear").onclick = () => { store.set("hps-history-v1", []); renderHistory(); };
  $("h-list").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]"); if (!b) return;
    const h = store.get("hps-history-v1", []), run = h.find((x) => x.id === b.dataset.id); if (!run) return;
    if (b.dataset.act === "open") { state.run = run; state.selected = 0; location.hash = "#results"; }
    if (b.dataset.act === "graph") { editor.setGraph(run.graph, run.pos); location.hash = "#test"; }
    if (b.dataset.act === "del") { store.set("hps-history-v1", h.filter((x) => x.id !== run.id)); renderHistory(); }
  });
}

function renderHistory() {
  const h = store.get("hps-history-v1", []);
  $("h-list").innerHTML = h.length ? h.map((r) => `<div class="panel hitem"><div><b>${esc(r.graph.name)}</b> <span class="mute">· ${r.graph.n} nodes · ${r.mode === "laptop" ? "laptop app" : "browser"} · ${esc(r.created)}</span>
<div class="gr">${r.results.map((x) => `<span style="background:${S.GRADE_COLOURS[x.sticker.grade]}" title="${esc(x.entry.label)}">${x.sticker.grade} ${esc(x.entry.label.replace("QAOA · ", "Q·").slice(0, 26))}</span>`).join("")}</div></div>
<div class="crow"><button class="btn small" type="button" data-act="open" data-id="${r.id}">Open</button><button class="btn small" type="button" data-act="graph" data-id="${r.id}">Load graph</button><button class="link" type="button" data-act="del" data-id="${r.id}">Delete</button></div></div>`).join("") : `<div class="empty"><p>No runs yet.</p></div>`;
}

// ------------------------------------------------------------- explore
const CELL = ["inst", "key", "n", "m", "fam", "opt", "runs", "k", "lo", "hi", "m2", "m3", "popt", "secs", "tts", "grade", "fp", "cfg"];
let xMetric = "m1", xFam = "", xSel = null;

function bindExplore() {
  $("x-metric").onchange = (e) => { xMetric = e.target.value; drawHeat(); };
  $("x-fam").onchange = (e) => { xFam = e.target.value; drawHeat(); };
  $("x-grid").addEventListener("click", (e) => { const t = e.target.closest("i[data-k]"); if (t) { xSel = t.dataset.k; drawHeat(); showCell(); } });
}

function loadStudy() {
  if (state.study) return;
  state.study = "loading";
  fetch("data/study.json").then((r) => r.json()).then((d) => {
    d.cells = d.cells.map((r) => Object.fromEntries(CELL.map((f, i) => [f, r[i]])));
    d.cells.forEach((c) => { c.m1 = c.k / c.runs; });
    state.study = d; renderExplore();
  }).catch(() => { state.study = null; $("x-title").textContent = "The study data couldn't be loaded."; });
}

const xLabel = (k) => (state.study.solvers[k] || {}).label || k;

function renderExplore() {
  const d = state.study, sv = d.solvers, best = d.H1.best_qaoa_cell;
  $("x-kicker").textContent = `Semester VIII study · ${d.instances} benchmark graphs · ${d.records.toLocaleString("en")} runs`;
  $("x-title").textContent = `Simulated annealing and parallel tempering found the exact optimum in ${pct(sv.sa.pooled_success)} of runs; the best QAOA setting in ${(sv[best].pooled_success * 100).toFixed(1)}%`;
  $("x-figs").innerHTML = [[`${(sv[best].pooled_success * 100).toFixed(1)}%`, `best QAOA (${sv[best].label.replace("QAOA ", "")})`], [pct(sv.sa.pooled_success), "simulated annealing"], [pct(sv.pt.pooled_success), "parallel tempering"], [f3(sv[best].mean_m2), "QAOA per-sample quality"], [f3(sv.l_sa?.mean_m2), "untuned SA per-sample quality"]].map(([v, t]) => `<div><b>${esc(v)}</b><span>${esc(t)}</span></div>`).join("");
  drawHeat();
  const L = d.H2.protocol_L, F = d.H2.protocol_F;
  const rows = [["L: QAOA − untuned SA", L.median_difference], ["F: QAOA − tuned SA", F.sa.median_difference_m2], ["F: QAOA − tuned PT", F.pt.median_difference_m2]];
  const m = Math.max(...rows.map((r) => Math.abs(r[1])), 0.01);
  hbars($("x-flip"), rows.map(([l, v]) => ({ label: l, value: Math.abs(v), color: v < 0 ? "var(--red)" : "var(--cyan)", text: (v > 0 ? "+" : "") + v.toFixed(3) })), m);
  $("x-flipnote").textContent = `Median per-graph difference in per-sample quality; red means QAOA behind. ${F.sa.flip_vs_L_m2 || F.pt.flip_vs_L_m2 ? "The sign changes: fairness changes the verdict." : "The sign does not change: QAOA trails under both protocols."}`;
  if (d.noise) {
    const lv = [...new Set(Object.keys(d.noise).map((k) => k.split("|")[2]))].sort((a, b) => a - b);
    const gv = (p, z) => d.noise[`COBYLA|p${p}|${z}`]?.mean_expected_ratio;
    const gains = lv.map((z) => gv(2, z) - gv(1, z)), gm = Math.max(...gains.filter(Number.isFinite), 0.01);
    hbars($("x-noise"), lv.map((z, i) => ({ label: `noise ${+z}`, value: Math.max(0, gains[i]), text: (gains[i] >= 0 ? "+" : "") + gains[i].toFixed(3) })), gm);
  }
  const be = Object.entries(d.break_even?.median_t_star_by_n || {});
  if (be.length) {
    const lg = be.map(([, t]) => Math.log10(t)), lo = Math.min(...lg, -6) - 1, hi = -6;
    hbars($("x-be"), [...be.map(([n, t]) => ({ label: `${n} nodes`, value: (Math.log10(t) - lo) / (hi - lo), color: "var(--yellow)", text: `${+(t * 1e9).toPrecision(2)} ns` })), { label: "reference", value: 1, color: "var(--mute)", text: "1 µs" }]);
  }
  if (d.gset_results) hbars($("x-gset"), d.gset_results.filter((r) => r.qaoa_p1_vs_best_classical != null).map((r) => ({ label: r.name, value: r.qaoa_p1_vs_best_classical, text: f3(r.qaoa_p1_vs_best_classical) })));
}

function heatColour(t) {
  const st = [[0, [232, 69, 44]], [0.5, [247, 228, 99]], [1, [79, 193, 198]]];
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < st.length; i++) if (t <= st[i][0]) { const [a, ca] = st[i - 1], [b, cb] = st[i], u = (t - a) / (b - a); return `rgb(${ca.map((v, j) => Math.round(v + (cb[j] - v) * u)).join(",")})`; }
  return "rgb(79,193,198)";
}

function drawHeat() {
  const d = state.study; if (!d || d === "loading") return;
  const range = { m1: [0, 1], m2: [0.5, 1], m3: [0.8, 1] }[xMetric];
  $("x-hi").textContent = range[1]; $("x-legname").textContent = { m1: "success probability", m2: "per-sample quality", m3: "best of 40 ÷ optimum" }[xMetric];
  const fo = { er25: 0, er50: 1, er75: 2, reg3: 3 };
  const insts = [...new Map(d.cells.map((c) => [c.inst, c])).values()].filter((c) => !xFam || c.fam === xFam).sort((a, b) => a.n - b.n || fo[a.fam] - fo[b.fam] || a.inst.localeCompare(b.inst));
  const order = Object.keys(d.solvers).filter((k) => k !== "l_sa").sort((a, b) => a.startsWith("qaoa") - b.startsWith("qaoa") || a.localeCompare(b));
  const by = new Map(d.cells.map((c) => [c.key + "#" + c.inst, c]));
  $("x-axis").innerHTML = `<div></div><div>${insts.map((c, i) => `<span>${i === 0 || insts[i - 1].n !== c.n ? c.n : ""}</span>`).join("")}</div>`;
  $("x-grid").innerHTML = order.map((k) => `<div class="hrow${k === d.H1.best_qaoa_cell ? " best" : ""}"><div class="nm" title="${esc(xLabel(k))}">${esc(xLabel(k))}</div><div class="hcells">${insts.map((c, i) => {
    const cell = by.get(k + "#" + c.inst), v = cell ? cell[xMetric] : null, id = k + "#" + c.inst;
    return `<i class="${i > 0 && insts[i - 1].n !== c.n ? "gap" : ""}${xSel === id ? " sel" : ""}" style="background:${v == null ? "transparent" : heatColour((v - range[0]) / (range[1] - range[0]))}" data-k="${esc(id)}" title="${esc(xLabel(k) + " · " + c.inst)}"></i>`;
  }).join("")}</div></div>`).join("");
}

function showCell() {
  const d = state.study, c = d.cells.find((x) => x.key + "#" + x.inst === xSel); if (!c) return;
  const rows = [["Success (best of 40 = optimum)", `${c.k}/${c.runs} · ${pct(c.m1)} (95%: ${pct(c.lo)}–${pct(c.hi)})`], ["Per-sample quality", f3(c.m2)], ["Best-of-40 quality", f3(c.m3)], ["P(optimal cut) per shot", c.popt == null ? "—" : c.popt.toFixed(4)], ["Time per run", S.fmtSecs(c.secs) + (c.key.startsWith("qaoa") ? " (simulation)" : "")], ["TTS99", S.fmtSecs(c.tts)], ["Fingerprint", c.fp]];
  $("x-detail").innerHTML = `<div style="display:flex;gap:12px;align-items:center;margin-bottom:8px"><span class="g" style="background:${S.GRADE_COLOURS[c.grade]};color:#fff;font:800 30px 'Red Hat Display',sans-serif;width:54px;height:54px;border-radius:12px;display:grid;place-items:center">${c.grade}</span><div><b>${esc(xLabel(c.key))}</b><br><span class="mute small">${esc(c.inst)} · ${c.n} nodes · ${c.m} edges · optimum ${c.opt}</span></div></div>
<div class="scroll"><table style="width:100%;border-collapse:collapse;font-size:14.5px">${rows.map(([a, b]) => `<tr><th style="text-align:left;font-weight:500;color:var(--mute);padding:6px 8px 6px 0;border-top:1px solid var(--line)">${esc(a)}</th><td style="padding:6px 0;border-top:1px solid var(--line)">${esc(b)}</td></tr>`).join("")}</table></div>
<div class="crow"><button class="btn small" type="button" id="x-try">Test this graph</button></div>`;
  $("x-try").onclick = () => { const g = state.dataset?.find((x) => x.name === c.inst); if (g) { loadDataset(g); location.hash = "#test"; } };
}

// ------------------------------------------------------------- check
function bindCheck() {
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); checkFiles([...e.dataTransfer.files]); });
  $("f-check").addEventListener("change", (e) => { checkFiles([...e.target.files]); e.target.value = ""; });
  $("b-check").onclick = () => { const t = $("c-text").value.trim(); if (t) checkTexts([{ name: "pasted text", text: t }]); };
  $("b-sample").onclick = async () => { const t = await (await fetch("data/example_sticker.json")).text(); $("c-text").value = t; checkTexts([{ name: "study sticker", text: t }]); };
  $("b-tamper").onclick = async () => {
    const t = await (await fetch("data/example_sticker.json")).text();
    const edited = t.replace(/"per_sample_ratio": ([0-9.]+)/, (m, v) => `"per_sample_ratio": ${Math.min(1, Number(v) + 0.05).toFixed(4)}`);
    $("c-text").value = edited; checkTexts([{ name: "edited study sticker (per-sample quality raised by 0.05)", text: edited }]);
  };
}

async function checkFiles(files) {
  const items = [];
  for (const f of files) items.push({ name: f.name, text: await f.text() });
  checkTexts(items);
}

async function checkTexts(items) {
  const out = $("c-out");
  out.innerHTML = `<p class="mute">Checking…</p>`;
  const all = [];
  for (const it of items) {
    const parts = it.name.endsWith(".jsonl") || (/^\s*\{/.test(it.text) && /\}\s*\n\s*\{/.test(it.text)) ? it.text.split("\n").filter((l) => l.trim()).map((l, i) => ({ name: `${it.name} line ${i + 1}`, text: l })) : [it];
    for (const p of parts) all.push({ ...p, ...(await S.validateText(p.text)) });
  }
  const server = state.info.mode === "laptop" && all.length <= 5000 ? await validateOnServer(state.info, all.map((a) => a.text.replace(/\n\s*/g, " ")).join("\n")) : null;
  const bad = all.filter((a) => a.problems.length);
  if (all.length === 1) {
    const a = all[0], ok = !a.problems.length, sp = server?.[0];
    out.innerHTML = `<div class="verdict ${ok ? "ok" : "bad"}"><b>${ok ? "Valid" : "Not valid"}</b><span>${esc(a.name)}${ok ? ": the content matches its fingerprint and every check passes." : ""}</span></div>
${a.problems.length ? `<ul class="probs">${a.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
${sp ? `<p class="small mute">Python validator (sticker_v1.py) on the laptop: ${sp.length ? "not valid — " + esc(sp.join("; ")) : "valid"}.</p>` : ""}
${a.sticker && a.sticker.schema ? `<div class="stickerbox">${(() => { try { return stickerSVG(a.sticker); } catch { return ""; } })()}</div>` : ""}`;
  } else {
    out.innerHTML = `<div class="verdict ${bad.length ? "bad" : "ok"}"><b>${all.length - bad.length} of ${all.length}</b><span>stickers valid${server ? ` (Python agrees on ${server.filter((x) => !x.length).length})` : ""}</span></div>
${bad.slice(0, 50).map((b) => `<p class="small"><b>${esc(b.name)}</b>: ${esc(b.problems.join("; "))}</p>`).join("")}`;
  }
}

// ------------------------------------------------------------- learn
function renderLearn() {
  const R = { A: "95% or more", B: "75–95%", C: "50–75%", D: "25–50%", E: "5–25%", F: "above 0", G: "never" };
  $("l-scale").innerHTML = `<div class="gscale">${"ABCDEFG".split("").map((g, i) => `<div style="background:${S.GRADE_COLOURS[g]};width:${55 + i * 7.5}%"><span>${g} · ${S.GRADE_TEXT[g]}</span><span>${R[g]}</span></div>`).join("")}</div>`;
  const info = [
    ["QAOA", "A quantum circuit with p layers; a classical optimizer tunes 2p angles. Simulated exactly here. COBYLA, Nelder–Mead, SPSA and Adam are the optimizers compared in the study."],
    ["Simulated annealing", "Flips one node at a time, accepting worse cuts with a probability that falls as the temperature cools from 5 to 0.1. 5 runs × 8 chains = 40 outputs."],
    ["Parallel tempering", "8 copies at fixed temperatures that swap with their neighbours, so a stuck copy can escape. NASA QuAIL calls it one of the strongest classical rivals."],
    ["Goemans–Williamson", "Solves a convex relaxation, then rounds it with 40 random hyperplanes. Guaranteed at least 87.8% of the optimum on average."],
    ["Local search", "From 40 random splits, keep flipping the node that improves the cut most until none does."],
    ["Random cut", "40 random splits. The floor every method should beat."],
  ];
  $("l-solvers").innerHTML = info.map(([t, d]) => `<div class="panel"><h3 style="margin-top:0">${t}</h3><p>${d}</p></div>`).join("");
}

// ------------------------------------------------------------- start
const hot = window.claude?.hot;
if (hot?.ready) hot.ready((d) => boot(d || {})); else boot(hot?.data ?? null);
