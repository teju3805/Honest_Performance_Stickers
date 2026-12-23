// HPS Studio — guided wizard: 1 Graph → 2 Solvers → 3 Run → 4 Stickers → 5 Export.
import * as E from "./engine.js";
import * as S from "./sticker.js";
import { detectMode, startJob, keyOf, validateOnServer, predictOnServer, APP_VERSION } from "./runner.js";
import { GraphEditor, drawMini, layout } from "./graphview.js";
import { hbars, convergence, distribution, esc } from "./charts.js";
import { stickerSVG, svgToPng } from "./stickersvg.js";
import { makeZip } from "./zip.js";
import { initPlay, openPlay, closePlay, confetti } from "./play.js";
import { initHome, openHome, closeHome } from "./home.js";
import { reportHTML, verdictText } from "./report.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const f3 = (x) => (x == null ? "—" : x.toFixed(3));
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } },
};

const STEPS = ["graph", "solvers", "run", "stickers", "export"];
const PAGES = ["home", "play", "history", "study", "check", "help"];
const SOLVERS = {
  sa: { label: "Simulated annealing", sub: "Flips one node at a time while cooling from hot to cold", cfg: "1,000 sweeps · 5 runs × 8 chains · T 5 → 0.1", color: "#007aff" },
  pt: { label: "Parallel tempering", sub: "8 copies at different temperatures that swap places", cfg: "1,000 sweeps · 5 × 8 replicas · T 0.1–2", color: "#5856d6" },
  gw: { label: "Goemans–Williamson", sub: "Convex relaxation, then 40 random-hyperplane roundings", cfg: "SDP + 40 roundings", color: "#248a3d" },
  local_search: { label: "Local search", sub: "Keeps flipping the best node until nothing improves", cfg: "40 random starts", color: "#c93400" },
  random: { label: "Random cut", sub: "40 coin-flip splits: the floor every method should beat", cfg: "40 samples", color: "#8e8e93" },
};
const ICON = {
  sa: '<path d="M4 6c5 0 5 22 12 22s7-6 12-6"/><circle cx="16" cy="28" r="2.500"/>', pt: '<path d="M4 9h18l-4-4M28 23H10l4 4"/><path d="M4 16h24"/>',
  gw: '<circle cx="16" cy="16" r="11"/><path d="M3 22L29 10"/>', local_search: '<path d="M3 27l8-12 5 6 7-14 6 20"/><path d="M23 7V2h5"/>', random: '<rect x="5" y="5" width="22" height="22" rx="5"/><path d="M11 11h.1M21 11h.1M16 16h.1M11 21h.1M21 21h.1"/>' };
const QCOLORS = ["#ff9500", "#af52de", "#ff2d55", "#a2845e", "#30b0c7", "#34c759"];
const OPT = { COBYLA: "COBYLA", "NELDER-MEAD": "Nelder–Mead", SPSA: "SPSA", ADAM: "Adam" };
const FAM = { er25: "Sparse random", er50: "Random", er75: "Dense random", reg3: "3-regular", cycle: "Cycle", grid: "Grid", complete: "Complete", custom: "Drawn by hand", uploaded: "From a file", pm1: "±1 weighted", er: "Random" };

// the desktop app and the website both run the real Python solvers
const realSolvers = () => ["laptop", "cloud"].includes(state.info.mode);

const state = {
  info: { mode: "starting", limits: E.LIMITS }, desktop: null, dl: null,
  dataset: null, graph: null, pos: [], optimum: null, prediction: null, src: "dataset",
  classical: { sa: true, pt: true, gw: true, local_search: true, random: true },
  qaoa: [{ optimizer: "ADAM", depth: 2, noise: 0, start: "heuristic", budget: 100 }],
  runs: 10, seed: 100, run: null, job: null, sel: 0, tab: "cut", step: "graph", page: "wizard",
  runRows: [], t0: 0, timer: null, study: null,
};
let editor;

// ================================================================ boot
function boot() {
  editor = new GraphEditor($("gsvg"), {
    onChange: graphChanged,
    onWeight: (i, w) => { $("w-val").value = w; $("dlg-weight").dataset.i = i; $("dlg-weight").showModal(); $("w-val").select(); },
    tooBig: (on, n) => { $("toobig").hidden = !on; if (on) $("toobig").textContent = `${n} nodes is too many to draw.`; },
  });
  Object.assign(state, pick(store.get("hps-prefs-v1", {}), ["classical", "qaoa", "runs", "seed"]));
  $("runs").value = state.runs; $("seed").value = state.seed;
  bindLooks(); bindWizard(); bindGraph(); bindSolvers(); bindRun(); bindStickers(); bindExport(); bindHistory(); bindStudy(); bindCheck(); renderHelp(); initPlay(() => state.graph); initHome();
  addEventListener("hashchange", route);

  fetch("data/dataset.json").then((r) => r.json()).then((d) => {
    state.dataset = d; renderDataset();
    const g0 = store.get("hps-graph-v1", null);
    if (g0?.graph?.n) editor.setGraph(g0.graph, g0.pos, false); else loadDataset(d.find((x) => x.name === "er_n10_p50_s5026") || d[0], false);
  }).catch(() => editor.setGraph(E.generate("er50", 10, 1), null, false));

  detectMode().then((info) => {
    state.info = info;
    const laptop = realSolvers();
    $("engine").className = `engine ${laptop ? "laptop" : info.mode}`;
    $("engine-text").textContent = laptop ? "Real solvers · NASA PySA, HybridQ" : "Browser engine";
    if (laptop && !store.get("hps-prefs-v1", null)?.qaoa) state.qaoa = [{ optimizer: "COBYLA", depth: 2, noise: 0, start: "heuristic", budget: 100 }];
    if (!laptop) state.qaoa.forEach((q) => { if (q.optimizer === "COBYLA") q.optimizer = "ADAM"; });
    renderSolvers(); updateFacts(); updatePrediction(); renderStepper();
  });
  const hookDesktop = () => { if (window.pywebview?.api) { state.desktop = window.pywebview.api; $("exportnote").textContent = "You'll be asked where to put the folder."; } };
  addEventListener("pywebviewready", hookDesktop); hookDesktop();
  if (window.claude?.use) window.claude.use("downloads").then((ns) => { state.dl = ns; }).catch(() => {});
  route();
}
function bindLooks() {
  const set = (k) => { document.documentElement.dataset.look = k; store.set("hps-look-v1", k); document.querySelectorAll(".looks button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.look === k)); };
  document.querySelectorAll(".looks button").forEach((b) => { b.onclick = () => set(b.dataset.look); });
  set(store.get("hps-look-v1", "sky"));
}
const pick = (o, keys) => Object.fromEntries(keys.filter((k) => o[k] !== undefined).map((k) => [k, o[k]]));
const savePrefs = () => store.set("hps-prefs-v1", { classical: state.classical, qaoa: state.qaoa, runs: state.runs, seed: state.seed });
function toast(msg, ms = 2800) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms); }

// ================================================================ routing
const graphOk = () => state.graph && state.graph.n >= 2 && state.graph.edges.length > 0 && state.graph.n <= (state.info.limits?.exact ?? 20);
const hasResults = () => !!state.run?.results.length && !state.job;
function blocker(step) {
  if (step === "graph") return "";
  if (!graphOk()) return !state.graph?.edges.length ? "Choose a graph with at least one edge first." : `Success needs the exact optimum, so the graph must have ${state.info.limits?.exact ?? 20} nodes or fewer.`;
  if (step === "solvers") return "";
  const sb = solverBlock(); if (sb) return sb;
  if (step === "run") return "";
  if (!hasResults()) return state.job ? "Wait for the run to finish." : "Run the solvers first.";
  return "";
}
function route() {
  const h = (location.hash || "#home").slice(1);
  if (PAGES.includes(h)) { showPage(h); return; }
  let step = STEPS.includes(h) ? h : "graph";
  if (blocker(step)) step = lastOpen(step);
  showPage("wizard"); showStep(step);
}
function lastOpen(target) { let ok = "graph"; for (const s of STEPS) { if (blocker(s)) break; ok = s; if (s === target) break; } return ok; }
function showPage(p) {
  state.page = p;
  document.querySelectorAll("[data-page]").forEach((s) => { s.hidden = s.dataset.page !== p; });
  document.querySelectorAll(".nav a").forEach((a) => { if (a.dataset.nav === p) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (p === "home") openHome(); else closeHome();
  if (p === "play") openPlay(); else closePlay();
  if (p === "history") renderHistory();
  if (p === "study") loadStudy();
}
function showStep(step) {
  state.step = step;
  if (location.hash.slice(1) !== step) history.replaceState(null, "", "#" + step);
  document.querySelectorAll(".step").forEach((s) => { s.hidden = s.dataset.step !== step; });
  renderStepper(); renderFooter();
  if (step === "graph") requestAnimationFrame(() => { editor.draw(); drawPreview(); });
  if (step === "solvers") renderSolvers();
  if (step === "run") renderRun();
  if (step === "stickers") renderStickers();
  if (step === "export") renderExport();
  $("v-wizard").querySelector(".wizbody").scrollTop = 0;
}
function renderStepper() {
  const i = STEPS.indexOf(state.step);
  document.querySelectorAll("#steps li").forEach((li, k) => {
    li.classList.toggle("now", k === i); li.classList.toggle("done", k < i);
    li.querySelector("button").disabled = !!blocker(li.dataset.step);
  });
}
function renderFooter() {
  const i = STEPS.indexOf(state.step), next = STEPS[i + 1];
  $("b-back").hidden = i === 0; $("b-back").disabled = !!state.job;
  const labels = { graph: "Continue", solvers: "Continue", run: "See the stickers", stickers: "Continue to export", export: "Start a new test" };
  $("b-next").textContent = labels[state.step];
  const why = state.step === "export" ? "" : state.step === "run" ? (hasResults() ? "" : state.job ? "Running…" : "Press Start run.") : blocker(next);
  $("b-next").disabled = !!why;
  $("hint").textContent = why || (state.step === "graph" && state.graph ? `${state.graph.name} · ${state.graph.n} nodes · ${state.graph.edges.length} edges` : "");
  $("hint").classList.toggle("warn", !!why && !state.job && state.step !== "run");
}
function bindWizard() {
  $("b-next").onclick = () => {
    const i = STEPS.indexOf(state.step);
    if (state.step === "export") { state.run = null; state.sel = 0; $("saved").hidden = true; location.hash = "#graph"; return; }
    location.hash = "#" + STEPS[i + 1];
  };
  $("b-back").onclick = () => { const i = STEPS.indexOf(state.step); if (i > 0) location.hash = "#" + STEPS[i - 1]; };
  document.querySelectorAll("#steps li").forEach((li) => li.querySelector("button").addEventListener("click", () => { location.hash = "#" + li.dataset.step; }));
  $("engine").onclick = showEngine; $("m-close").onclick = () => $("dlg-engine").close();
  document.addEventListener("keydown", (e) => {
    if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName)) return;
    if (state.page === "wizard" && state.step === "graph" && state.src === "draw" && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? editor.redo() : editor.undo(); }
  });
}

// ================================================================ step 1: graph
function bindGraph() {
  document.querySelectorAll("#srcseg button").forEach((b) => b.addEventListener("click", () => setSrc(b.dataset.src)));
  $("gprev").addEventListener("click", (e) => { const i = [...$("gprev").querySelectorAll("circle")].indexOf(e.target); if (i < 0) return; state.tryBits[i] ^= 1; drawPreview(); if (state.optimum && E.cutValue(state.graph, state.tryBits) >= state.optimum.optimum - 1e-9) confetti(); });
  ["ds-q", "ds-split", "ds-fam", "ds-n"].forEach((id) => $(id).addEventListener("input", renderDataset));
  $("ds-table").addEventListener("click", (e) => { const tr = e.target.closest("[data-name]"); if (tr) loadDataset(state.dataset.find((g) => g.name === tr.dataset.name)); });
  $("ds-table").addEventListener("dblclick", (e) => { if (e.target.closest("[data-name]") && !blocker("solvers")) location.hash = "#solvers"; });
  $("gen-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const n = Math.max(3, Math.min(40, Number($("gen-n").value) || 12));
    editor.setGraph(E.generate($("gen-fam").value, n, Number($("gen-seed").value) || 0));
    toast(`Generated ${state.graph.name}`);
  });
  $("f-upload").addEventListener("change", async (e) => { const f = e.target.files[0]; if (f) await openFile(f); e.target.value = ""; });
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) openFile(f); });
  document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-tool]").forEach((x) => x.setAttribute("aria-pressed", x === b)); editor.setTool(b.dataset.tool);
  }));
  $("b-undo").onclick = () => editor.undo(); $("b-redo").onclick = () => editor.redo();
  $("b-layout").onclick = () => editor.tidy();
  $("b-clear").onclick = () => editor.setGraph({ name: "my_graph", n: 0, edges: [], family: "custom" });
  $("b-gsave").onclick = () => saveOne(`${state.graph?.name || "graph"}.txt`, E.toGset(state.graph));
  $("w-form").addEventListener("submit", (e) => { e.preventDefault(); const w = Number($("w-val").value); if (Number.isFinite(w) && w !== 0) editor.setWeight(Number($("dlg-weight").dataset.i), w); $("dlg-weight").close(); });
  $("w-cancel").onclick = () => $("dlg-weight").close();
}
function setSrc(src) {
  state.src = src;
  document.querySelectorAll("#srcseg button").forEach((b) => b.setAttribute("aria-selected", b.dataset.src === src));
  document.querySelectorAll(".src").forEach((p) => { p.hidden = p.dataset.src !== src; });
  if (src === "draw") requestAnimationFrame(() => editor.draw());
}
async function openFile(f) {
  try { const g = E.parseGraph(await f.text(), f.name.replace(/\.[^.]+$/, "")); editor.setGraph(g); toast(`Opened ${f.name}: ${g.n} nodes, ${g.edges.length} edges`); }
  catch (err) { toast(`Couldn't read ${f.name}: ${err.message}`, 5000); }
}
function loadDataset(d, history = true) {
  if (!d) return;
  editor.setGraph({ name: d.name, n: d.n, edges: d.edges.map((e) => [...e]), family: d.family }, null, history);
}
function renderDataset() {
  if (!state.dataset) return;
  const q = $("ds-q").value.trim().toLowerCase(), sp = $("ds-split").value, fam = $("ds-fam").value, n = $("ds-n").value;
  const list = state.dataset.filter((g) => (!sp || g.split === sp) && (!fam || g.family === fam) && (!n || g.n === Number(n)) && (!q || g.name.toLowerCase().includes(q)));
  const box = $("ds-table"), key = list.map((g) => g.name).join();
  if (box.dataset.key !== key) { box.dataset.key = key; box.innerHTML = list.map((g) => `<button type="button" data-name="${esc(g.name)}" title="${esc(g.name)}">${thumb(g)}<b>${g.n} circles, ${g.edges.length} lines</b><span>${esc(FAM[g.family] || g.family)} · ${esc(g.name.split("_").pop())}</span></button>`).join("") || `<p class="mute">No graphs match.</p>`; }
  box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.name === state.graph?.name));
  $("ds-count").textContent = `${list.length} graph${list.length === 1 ? "" : "s"} · double-click one to continue`;
}
function graphChanged(g) {
  state.graph = g; state.pos = editor.pos; state.optimum = null; state.prediction = null;
  store.set("hps-graph-v1", { graph: g, pos: editor.pos });
  $("gname").textContent = g.name || "graph";
  renderDataset(); updateFacts(); drawPreview(); renderFooter(); renderStepper();
  clearTimeout(graphChanged.t);
  graphChanged.t = setTimeout(() => {
    if (g.n && g.n <= E.LIMITS.exact && state.graph === g) { state.optimum = E.exactOptimum(g); updateFacts(); drawPreview(); }
    updatePrediction();
  }, 120);
}
const thumbs = new Map();
function thumb(d) {
  if (!thumbs.has(d.name)) {
    const P = layout(d).map(([x, y]) => [x * 150, y * 104]);
    thumbs.set(d.name, `<svg viewBox="0 0 150 104" aria-hidden="true">${d.edges.map(([u, v]) => `<path d="M${P[u].map((z) => z.toFixed(1))}L${P[v].map((z) => z.toFixed(1))}"/>`).join("")}${P.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="var(--n0)"/>`).join("")}</svg>`);
  }
  return thumbs.get(d.name);
}
function drawPreview() {
  const g = state.graph; if (!g) return;
  if (state.tryFor !== g) { state.tryFor = g; state.tryBits = new Array(g.n).fill(0); }
  drawMini($("gprev"), g, state.pos, state.tryBits);
  const c = E.cutValue(g, state.tryBits), o = state.optimum?.optimum;
  $("trycut").innerHTML = !g.edges.length || g.n > 60 ? "" : !state.tryBits.includes(1) ? "Click the circles: try to split it yourself" : `Your split: <b>${+c.toFixed(3)}</b>${o != null ? ` of ${+o.toFixed(3)}${c >= o - 1e-9 ? " — best possible!" : ""}` : ""}`;
}
function updateFacts() {
  const g = state.graph; if (!g) return;
  const f = E.features(g);
  $("gkind").textContent = `${FAM[g.family] || g.family || "Graph"} · ${f.weighted ? "weighted" : "unweighted"}${f.bipartite && g.edges.length ? " · bipartite" : ""}`;
  const rows = [["Nodes", g.n], ["Edges", g.edges.length], ["Density", f.density.toFixed(2)],
    ["Exact optimum", state.optimum ? +state.optimum.optimum.toFixed(4) : g.n > E.LIMITS.exact ? "over 20 nodes" : "…"],
    ["Max degree", f.degree_max], ["Triangles", f.triangles]];
  if (state.prediction) rows.push(["Predicted QAOA (p = 1)", f3(state.prediction[1] ?? state.prediction["1"])]);
  $("gfacts").innerHTML = rows.map(([k, v], i) => `<dt>${esc(k)}</dt><dd${i === 6 ? ' class="pred"' : ""}>${esc(v)}</dd>`).join("");
}
async function updatePrediction() {
  const g = state.graph;
  if (!g || !g.edges.length || !realSolvers() || E.isWeighted(g)) return;
  const p = await predictOnServer(state.info, g);
  if (p && state.graph === g) { state.prediction = p; updateFacts(); }
}

// ================================================================ step 2: solvers
function bindSolvers() {
  $("c-all").onclick = () => { Object.keys(SOLVERS).forEach((k) => { state.classical[k] = true; }); savePrefs(); renderSolvers(); };
  $("c-none").onclick = () => { Object.keys(SOLVERS).forEach((k) => { state.classical[k] = false; }); savePrefs(); renderSolvers(); };
  $("b-addq").onclick = () => { const l = state.qaoa.at(-1) || { optimizer: defOpt(), depth: 1, noise: 0, start: "heuristic", budget: 100 }; state.qaoa.push({ ...l, depth: Math.min(3, l.depth + 1) }); savePrefs(); renderSolvers(); };
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    const o = defOpt(), p = b.dataset.preset;
    if (p === "depth") state.qaoa = [1, 2, 3].map((d) => ({ optimizer: o, depth: d, noise: 0, start: "heuristic", budget: 100 }));
    if (p === "opt") state.qaoa = optimizers().map((x) => ({ optimizer: x, depth: 2, noise: 0, start: "heuristic", budget: 100 }));
    if (p === "noise") state.qaoa = [0, 0.02].map((z) => ({ optimizer: o, depth: 2, noise: z, start: "heuristic", budget: z ? 20 : 100 }));
    savePrefs(); renderSolvers(); toast(p === "noise" ? "Noisy runs use 20 evaluations per depth, as in the study's noise test." : "QAOA settings replaced");
  }));
  $("runs").addEventListener("input", () => { state.runs = Math.max(1, Math.min(30, Number($("runs").value) || 10)); savePrefs(); renderSummary(); });
  $("seed").addEventListener("input", () => { state.seed = Math.max(0, Number($("seed").value) || 0); savePrefs(); });
}
const optimizers = () => (realSolvers() ? ["COBYLA", "NELDER-MEAD", "SPSA", "ADAM"] : ["NELDER-MEAD", "SPSA", "ADAM"]);
const defOpt = () => (realSolvers() ? "COBYLA" : "ADAM");
function renderSolvers() {
  $("classical").innerHTML = Object.entries(SOLVERS).map(([k, m]) => `<label class="racer" style="--c:${m.color}" title="${m.cfg}"><input type="checkbox" data-solver="${k}" ${state.classical[k] ? "checked" : ""}><svg viewBox="0 0 32 32" aria-hidden="true">${ICON[k]}</svg><b>${m.label}</b><small>${m.sub}</small></label>`).join("");
  $("classical").querySelectorAll("input").forEach((i) => i.addEventListener("change", () => { state.classical[i.dataset.solver] = i.checked; savePrefs(); renderSummary(); renderFooter(); }));
  const L = state.info.limits || E.LIMITS, n = state.graph?.n || 0;
  $("qlist").innerHTML = state.qaoa.map((q, i) => {
    const warn = n > L.qaoa ? `QAOA simulation needs ${L.qaoa} nodes or fewer here.` : q.noise && n > L.noisy ? `Noise simulation needs ${L.noisy} nodes or fewer here.` : "";
    const sel = (k, opts) => `<select data-k="${k}">${opts.map(([v, t]) => `<option value="${v}" ${String(q[k]) === String(v) ? "selected" : ""}>${t}</option>`).join("")}</select>`;
    return `<div class="qrow" data-i="${i}"><span class="dot" style="background:${QCOLORS[i % QCOLORS.length]};margin-bottom:9px"></span>
<label>Optimizer${sel("optimizer", optimizers().map((o) => [o, OPT[o]]))}</label>
<label>Depth p${sel("depth", [1, 2, 3, 4, 5].map((d) => [d, d]))}</label>
<label>Noise per gate${sel("noise", [0, 0.001, 0.005, 0.02, 0.05].map((z) => [z, z ? z : "None"]))}</label>
<label>Starting angles${sel("start", [["heuristic", "Tuned"], ["random", "Random"]])}</label>
<label>Evaluations<input data-k="budget" type="number" min="10" max="500" value="${q.budget}" inputmode="numeric"></label>
<button type="button" class="del" data-del="${i}" aria-label="Remove QAOA setting ${i + 1}" title="Remove">⊖</button>
${warn ? `<p class="warn">${warn}</p>` : ""}</div>`;
  }).join("") || `<p class="mute small">No QAOA settings. Add one, or use a quick set-up.</p>`;
  $("qlist").querySelectorAll("[data-k]").forEach((inp) => inp.addEventListener("change", () => {
    const q = state.qaoa[Number(inp.closest(".qrow").dataset.i)], k = inp.dataset.k;
    q[k] = k === "optimizer" || k === "start" ? inp.value : Number(inp.value);
    if (k === "budget") q.budget = Math.max(10, Math.min(500, q.budget || 100));
    savePrefs(); renderSolvers();
  }));
  $("qlist").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => { state.qaoa.splice(Number(b.dataset.del), 1); savePrefs(); renderSolvers(); }));
  if (!realSolvers()) $("qlist").insertAdjacentHTML("beforeend", `<p class="mute small" style="margin:8px 0 0">COBYLA runs in the desktop app (it needs SciPy).</p>`);
  renderSummary(); renderFooter(); renderStepper();
}
function entries() {
  const out = Object.keys(SOLVERS).filter((k) => state.classical[k]).map((k) => ({ solver: k, label: SOLVERS[k].label }));
  state.qaoa.forEach((q) => out.push({ solver: "qaoa", optimizer: q.optimizer, depth: q.depth, noise: q.noise || 0, start: q.start, budget: q.budget,
    label: S.solverLabel({ name: "qaoa", config: { optimizer: q.optimizer, p: q.depth, noise: q.noise } }) + (q.start === "random" ? " · random start" : "") }));
  return out;
}
function solverBlock() {
  const es = entries(), L = state.info.limits || E.LIMITS, n = state.graph?.n || 0;
  if (!es.length) return "Pick at least one solver.";
  const qs = es.filter((e) => e.solver === "qaoa");
  if (qs.length && n > L.qaoa) return `QAOA needs ${L.qaoa} nodes or fewer${state.info.mode === "browser" ? " in the browser engine" : state.info.mode === "cloud" ? " on the website" : ""}. Remove the QAOA settings or choose a smaller graph.`;
  if (qs.some((q) => q.noise) && n > L.noisy) return `Noise simulation needs ${L.noisy} nodes or fewer. Set noise to None or choose a smaller graph.`;
  return "";
}
function estimate() {
  const g = state.graph, es = entries(); if (!g) return 0;
  const laptop = realSolvers();
  let s = 0;
  for (const e of es) {
    if (e.solver === "qaoa") {
      const ev = e.depth * e.budget, per = (laptop ? 4e-9 : 1.2e-8) * 2 ** g.n * g.n * 1.6;
      s += ev * (e.noise ? (4 ** g.n) * (g.n + 3 * g.edges.length) * 6e-9 : per);
    } else s += { sa: laptop ? 0.3 : 0.05, pt: 0.05, gw: laptop ? 0.01 : 0.002, local_search: 0.001, random: 0.0005 }[e.solver] * (g.n / 10);
  }
  return s * state.runs + (state.info.mode === "cloud" ? es.length : 0);   // about a second of travel each
}
const fmtDur = (s) => (s < 2 ? "a few seconds" : s < 90 ? `about ${Math.round(s)} s` : `about ${Math.round(s / 60)} min`);
function renderSummary() {
  const es = entries(), g = state.graph, why = solverBlock();
  const q = es.filter((e) => e.solver === "qaoa");
  $("sumbox").innerHTML = `<div class="sum">
<div><span>Graph</span><b>${esc(g?.name || "—")}</b></div>
<div><span>Classical solvers</span><b>${es.length - q.length}</b></div>
<div><span>QAOA settings</span><b>${q.length}</b></div>
<div><span>Runs per solver</span><b>${state.runs}</b></div>
<div><span>Total runs</span><b>${es.length * state.runs}</b></div>
<div><span>Expected time</span><b>${fmtDur(estimate())}</b></div></div>
${why ? `<p class="sumwarn">${esc(why)}</p>` : `<p class="sumok">Ready. Continue to start the run.</p>`}`;
}

// ================================================================ step 3: run
function bindRun() {
  $("b-start").onclick = startRun;
  $("b-cancel").onclick = () => state.job?.cancel();
  $("guess").addEventListener("click", (e) => { const b = e.target.closest("[data-bet]"); if (b && !b.disabled) { state.guess = b.dataset.bet; renderGuess(); } });
}
function renderRun() {
  const same = state.runRows.length && state.runRows.map((r) => keyOf(r.entry)).join() === entries().map(keyOf).join() && state.run?.graph?.name === state.graph?.name;
  if (!state.job && !(same && state.run?.results.length)) {
    state.runRows = entries().map((e) => ({ entry: e, status: "waiting", result: null }));
    $("run-title").textContent = "Ready to run";
    $("run-lead").textContent = `${state.runRows.length} solver${state.runRows.length === 1 ? "" : "s"} × ${state.runs} runs on ${state.graph.name} (${state.graph.n} nodes). Expected time: ${fmtDur(estimate())}.`;
    $("pbar").style.width = "0%"; $("ptime").textContent = ""; $("b-start").hidden = false; $("b-start").textContent = "Start run"; $("runerr").hidden = true;
  }
  drawRunRows(); renderFooter();
}
const bestQ = () => { const q = state.runRows.filter((r) => r.result).map((r) => [r.entry.label, r.result.sticker.quality.per_sample_ratio ?? 0]); const m = Math.max(...q.map((x) => x[1])); return q.filter((x) => x[1] >= m - 1e-9).map((x) => x[0]); };
function renderGuess() {
  const box = $("guess"), all = state.runRows.length > 1 && state.runRows.every((r) => r.result), started = !!state.job || state.runRows.some((r) => r.result);
  box.hidden = state.runRows.length < 2 || (started && !state.guess);
  if (!state.runRows.some((r) => r.entry.label === state.guess)) state.guess = null;
  if (box.hidden) return;
  if (all && state.guess) { const w = bestQ(), ok = w.includes(state.guess); box.innerHTML = `<h2>${ok ? "You called it" : "Not this time"}</h2><p>You picked <b>${esc(state.guess)}</b>. ${ok ? (w.length > 1 ? "It tied for the best average answer." : "It gave the best average answer.") : `Best average answer: <b>${esc(w.join(", "))}</b>.`}</p>`; return; }
  box.innerHTML = `<h2>${started ? "Your pick is locked in" : "Place your bet: who gives the best average answer?"}</h2><div class="bets">${[...new Set(state.runRows.map((r) => r.entry.label))].map((l) => `<button type="button" class="btn" ${started ? "disabled" : ""} aria-pressed="${l === state.guess}" data-bet="${esc(l)}">${esc(l)}</button>`).join("")}</div>`;
}
function drawRunRows() {
  renderGuess();
  const box = $("runrows"), key = state.runRows.map((r) => r.entry.label).join("|");
  if (box.dataset.key !== key || state.runRows.every((r) => !r.result && r.status === "waiting")) {
    box.dataset.key = key;
    box.innerHTML = state.runRows.map((r) => `<div class="lane2"><b>${esc(r.entry.label)}</b><div class="track"><i></i><em></em></div><span class="st"></span></div>`).join("");
    void box.offsetWidth;
  }
  const lead = state.runRows.some((r) => r.result) ? bestQ() : [];
  state.runRows.forEach((r, i) => {
    const el = box.children[i], s = r.result?.sticker, q = s?.quality.per_sample_ratio ?? 0;
    el.className = `lane2 ${r.entry.solver === "qaoa" ? "q " : ""}${r.status}${s && lead.includes(r.entry.label) ? " ahead" : ""}`;
    el.querySelector("em").style.left = el.querySelector("i").style.width = `${100 * q}%`;
    el.querySelector(".st").innerHTML = s ? `<strong>${f3(q)}</strong> <span class="gb" style="background:${S.GRADE_COLOURS[s.grade]}">${s.grade}</span> ${s.success.successes}/${s.runs} found it` : r.status === "running" ? esc(r.note || "running") : r.status === "stopped" ? "stopped" : "ready";
  });
}
function startRun() {
  const g = state.graph, es = entries();
  const spec = { graph: { name: g.name || "graph", n: g.n, edges: g.edges, family: g.family || "custom" }, runs: state.runs, seed: state.seed, solvers: es };
  const run = { id: Date.now().toString(36), created: new Date().toLocaleString(), mode: state.info.mode, graph: spec.graph, pos: state.pos.map((p) => [...p]), optimum: null, results: [], spec };
  state.run = run; state.sel = 0;
  state.runRows = es.map((e) => ({ entry: e, status: "waiting", result: null }));
  $("run-title").textContent = "Running…"; $("runerr").hidden = true;
  $("b-start").hidden = true; $("b-cancel").hidden = false;
  state.t0 = performance.now();
  clearInterval(state.timer);
  state.timer = setInterval(() => { $("ptime").textContent = `${((performance.now() - state.t0) / 1000).toFixed(0)} s`; }, 500);
  const setCurrent = (done, note) => {
    const idx = Math.min(state.runRows.length - 1, Math.floor(done / state.runs));
    state.runRows.forEach((r, k) => { if (!r.result) { r.status = k === idx ? "running" : "waiting"; if (k === idx) r.note = note; } });
    drawRunRows();
  };
  state.job = startJob(state.info, spec, {
    onStatus: (s) => { $("run-lead").textContent = s; },
    onProgress: (d, t, s) => { $("pbar").style.width = `${(100 * d) / Math.max(1, t)}%`; setCurrent(d, (s || "").split(" · ").slice(-1)[0]); },
    onOptimum: (o) => { run.optimum = o; $("run-lead").textContent = `Exact optimum: ${+o.value}. Running ${es.length} solvers × ${state.runs} runs…`; },
    onResult: (r) => {
      run.results.push(r);
      const row = state.runRows.find((x) => !x.result && keyOf(x.entry) === keyOf(r.entry)) || state.runRows.find((x) => !x.result);
      if (row) { row.result = r; row.status = "done"; }
      drawRunRows();
    },
    onDone: () => finishRun(true),
    onCancelled: () => finishRun(false),
    onError: (msg) => { finishRun(false); $("runerr").hidden = false; $("runerr").textContent = msg; $("run-title").textContent = "The run stopped"; },
  });
  renderFooter(); renderStepper();
}
function finishRun(complete) {
  clearInterval(state.timer);
  const secs = (performance.now() - state.t0) / 1000;
  state.job = null;
  $("b-cancel").hidden = true; $("b-start").hidden = false; $("b-start").textContent = "Run again";
  state.runRows.forEach((r) => { if (!r.result) r.status = "stopped"; });
  drawRunRows();
  if (state.run.results.length) { state.run.seconds = secs; saveHistory(state.run); }
  if (complete) {
    $("pbar").style.width = "100%";
    $("run-title").textContent = "Finished";
    if (state.guess && bestQ().includes(state.guess)) confetti();
    $("run-lead").textContent = `${state.run.results.length} stickers in ${secs < 60 ? secs.toFixed(1) + " s" : (secs / 60).toFixed(1) + " min"}. ${verdictText(state.run)}`;
  } else if (!$("runerr").textContent || $("runerr").hidden) {
    $("run-title").textContent = "Stopped";
    $("run-lead").textContent = state.run.results.length ? `Stopped after ${state.run.results.length} solver(s); their stickers are kept.` : "Stopped before any solver finished.";
  }
  renderFooter(); renderStepper();
}

// ================================================================ step 4: stickers
function bindStickers() {
  $("rtable").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-i]"); if (tr) { state.sel = Number(tr.dataset.i); renderStickers(); } });
  $("rtable").addEventListener("keydown", (e) => {
    if (!["ArrowDown", "ArrowUp"].includes(e.key) || !state.run) return;
    e.preventDefault(); state.sel = Math.max(0, Math.min(state.run.results.length - 1, state.sel + (e.key === "ArrowDown" ? 1 : -1))); renderStickers();
    $("rtable").querySelector(`tr[data-i="${state.sel}"]`)?.focus();
  });
  document.querySelectorAll("#dtabs button").forEach((b) => b.addEventListener("click", () => { state.tab = b.dataset.tab; renderDetail(); }));
}
function colorOf(r) {
  if (r.entry.solver !== "qaoa") return SOLVERS[r.entry.solver]?.color || "#8e8e93";
  return QCOLORS[state.run.results.filter((x) => x.entry.solver === "qaoa").indexOf(r) % QCOLORS.length];
}
function renderStickers() {
  const run = state.run; if (!run?.results.length) return;
  const g = run.graph, opt = run.optimum?.value ?? run.results[0].sticker.instance.optimum;
  const best = [...run.results].sort((a, b) => b.sticker.success.probability - a.sticker.success.probability)[0];
  $("verdict").innerHTML = `<span class="gb" style="background:${S.GRADE_COLOURS[best.sticker.grade]};width:44px;height:44px;font-size:24px;border-radius:10px;flex:none">${best.sticker.grade}</span><div><div class="big">${esc(verdictText(run))}</div><div class="sub">${esc(g.name)} · ${g.n} nodes · ${g.edges.length} edges · exact optimum ${+opt} · ${run.mode !== "browser" ? "real solvers" : "browser engine"} · ${esc(run.created)}</div></div>`;
  $("rtable").tBodies[0].innerHTML = run.results.map((r, i) => {
    const s = r.sticker, su = s.success;
    return `<tr class="click" tabindex="0" data-i="${i}" aria-selected="${i === state.sel}"><td><span class="gb" style="background:${S.GRADE_COLOURS[s.grade]}">${s.grade}</span></td><td><span class="dot" style="background:${colorOf(r)}"></span>${esc(r.entry.label)}</td><td class="r">${su.successes}/${s.runs}</td>
<td><span class="ci" title="${pct(su.wilson95[0])}–${pct(su.wilson95[1])}"><span class="rng" style="left:${su.wilson95[0] * 100}%;width:${(su.wilson95[1] - su.wilson95[0]) * 100}%"></span><span class="pt" style="left:${su.probability * 100}%"></span></span></td>
<td class="r">${f3(s.quality.per_sample_ratio)}</td><td class="r">${f3(s.quality.best_of_40_ratio)}</td><td class="r">${esc(S.fmtSecs(s.cost.seconds_per_run))}</td></tr>`;
  }).join("");
  renderDetail();
  if (state.revealed !== run.id) { state.revealed = run.id; const c = document.querySelector(".stickercard"); c.classList.remove("reveal"); void c.offsetWidth; c.classList.add("reveal"); }
}
function bestBitsOf(r) {
  const rec = (r.records || []).reduce((a, b) => ((b.m3 ?? 0) > (a?.m3 ?? -1) ? b : a), null);
  return { bits: rec?.best_bitstring || null, seed: rec?.seed };
}
function renderDetail() {
  const run = state.run, r = run.results[state.sel] || run.results[0], s = r.sticker, isQ = r.entry.solver === "qaoa";
  $("d-title").textContent = r.entry.label;
  $("d-sticker").innerHTML = stickerSVG(s);
  if (!isQ && (state.tab === "conv" || state.tab === "dist")) state.tab = "cut";
  document.querySelectorAll("#dtabs button").forEach((b) => { b.setAttribute("aria-selected", b.dataset.tab === state.tab); b.hidden = !isQ && (b.dataset.tab === "conv" || b.dataset.tab === "dist"); });
  document.querySelectorAll(".dtab").forEach((d) => { d.hidden = d.dataset.tab !== state.tab; });
  const { bits, seed } = bestBitsOf(r);
  requestAnimationFrame(() => {
    if (state.tab === "cut") drawMini($("d-graph"), run.graph, run.pos, bits);
    if (state.tab === "conv") convergence($("d-conv"), r.detail?.history, r.detail?.chain, s.instance.optimum);
    if (state.tab === "dist") distribution($("d-dist"), r.detail?.distribution, s.instance.optimum);
  });
  $("d-cutnote").textContent = bits ? `Best cut ${+E.cutValue(run.graph, bits).toFixed(4)} of optimum ${+s.instance.optimum} (seed ${seed}). Blue and orange are the two sides; solid edges are cut.` : "";
  $("d-lims").innerHTML = s.limitations.map((x) => `<li>${esc(x)}</li>`).join("");
  $("d-cfg").textContent = "Settings: " + Object.entries(s.solver.config).map(([k, v]) => `${k} ${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ") + ` · fingerprint ${s.fingerprint}`;
}

// ================================================================ step 5: export
function bindExport() { $("b-export").onclick = exportRun; }
function renderExport() {
  if (!state.desktop) $("exportnote").textContent = state.dl ? "Saved as one .zip file." : window.claude?.use ? "" : "Downloaded as one .zip file.";
  $("saved").hidden = !state.lastSaved || state.lastSaved.run !== state.run?.id;
}
const stickerText = (r) => r.sticker_text || S.toFileText(r.sticker);
const stem = (r) => `${(r.sticker.instance.name || "graph").replace(/[^\w.-]+/g, "_")}__${keyOf(r.entry)}`;
const blobB64 = (b) => new Promise((res, rej) => { const fr = new FileReader(); fr.onload = () => res(String(fr.result).split(",")[1]); fr.onerror = rej; fr.readAsDataURL(b); });
async function exportRun() {
  const run = state.run; if (!run) return;
  const want = Object.fromEntries([...document.querySelectorAll("#exportopts [data-x]")].map((i) => [i.dataset.x, i.checked]));
  const files = [];
  $("b-export").disabled = true; $("b-export").textContent = "Preparing…";
  try {
    const all = run.results.map((r) => ({ r, ...bestBitsOf(r) })).sort((a, b) => (b.r.records?.reduce((m, x) => Math.max(m, x.m3 ?? 0), 0) ?? 0) - (a.r.records?.reduce((m, x) => Math.max(m, x.m3 ?? 0), 0) ?? 0));
    if (want.report) files.push({ name: "report.html", data: reportHTML(run, { bestBits: all[0]?.bits }) });
    for (const r of run.results) {
      if (want.json) files.push({ name: `${stem(r)}.json`, data: stickerText(r) });
      if (want.html) files.push({ name: `${stem(r)}.html`, data: S.renderHTML(r.sticker) });
      if (want.svg) files.push({ name: `${stem(r)}.svg`, data: stickerSVG(r.sticker) });
      if (want.png) files.push({ name: `${stem(r)}.png`, blob: await svgToPng(stickerSVG(r.sticker)) });
    }
    if (want.graph) files.push({ name: `${run.graph.name}.txt`, data: E.toGset(run.graph) });
    if (!files.length) { toast("Tick at least one thing to save."); return; }
    const d = new Date(), day = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
    const folder = `HPS run ${run.graph.name} ${day}`;
    if (state.desktop) {
      const payload = [];
      for (const f of files) payload.push(f.blob ? { name: f.name, data: await blobB64(f.blob), base64: true } : { name: f.name, data: f.data });
      const path = await state.desktop.save_folder(folder, payload);
      if (!path) return;
      state.lastSaved = { run: run.id, path };
      $("saved").hidden = false;
      $("saved").innerHTML = `<p><b>Saved ${files.length} files</b> to <code>${esc(path)}</code></p><div class="btnrow"><button class="btn" type="button" id="b-reveal">Show in ${navigator.platform.startsWith("Win") ? "Explorer" : "Finder"}</button>${want.report ? `<button class="btn primary" type="button" id="b-openrep">Open the report</button>` : ""}</div>`;
      $("b-reveal").onclick = () => state.desktop.reveal(path);
      if (want.report) $("b-openrep").onclick = () => state.desktop.open_file(path + (path.includes("\\") ? "\\" : "/") + "report.html");
    } else {
      const zipFiles = [];
      for (const f of files) zipFiles.push({ name: `${folder}/${f.name}`, data: f.blob ? new Uint8Array(await f.blob.arrayBuffer()) : f.data });
      await saveOne(`${folder}.zip`, makeZip(zipFiles));
    }
  } catch (e) { toast(`Couldn't save: ${e.message || e}`, 5000); }
  finally { $("b-export").disabled = false; $("b-export").textContent = "Save to a folder…"; }
}
async function saveOne(name, data) {
  if (state.desktop) {
    const b64 = data instanceof Blob, payload = b64 ? await blobB64(data) : data;
    const path = await state.desktop.save_file(name, payload, b64);
    if (path) toast(`Saved ${path}`);
    return;
  }
  if (state.dl) { try { await state.dl.save({ filename: name, data }); } catch (e) { if (e?.code !== "declined") toast(`Couldn't save: ${e?.message || e?.code}`); } return; }
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data]));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 3000);
}

// ================================================================ history
function saveHistory(run) {
  const slim = { ...run, results: run.results.map((r) => ({ entry: r.entry, sticker: r.sticker, sticker_text: r.sticker_text, detail: r.detail, records: (r.records || []).map((x) => ({ seed: x.seed, m3: x.m3, best_bitstring: x.best_bitstring })) })) };
  const h = store.get("hps-history-v1", []).filter((x) => x.id !== run.id);
  h.unshift(slim);
  while (h.length > 25 || (!store.set("hps-history-v1", h) && h.length > 1)) h.pop();
}
function bindHistory() {
  $("b-hclear").onclick = () => { store.set("hps-history-v1", []); renderHistory(); };
  $("htable").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]"); if (!b) return;
    const h = store.get("hps-history-v1", []), run = h.find((x) => x.id === b.dataset.id); if (!run) return;
    if (b.dataset.act === "open") { state.run = run; state.sel = 0; editor.setGraph(run.graph, run.pos, false); state.runRows = run.results.map((r) => ({ entry: r.entry, status: "done", result: r })); location.hash = "#stickers"; }
    if (b.dataset.act === "graph") { editor.setGraph(run.graph, run.pos); location.hash = "#graph"; }
    if (b.dataset.act === "del") { store.set("hps-history-v1", h.filter((x) => x.id !== run.id)); renderHistory(); }
  });
}
function renderHistory() {
  const h = store.get("hps-history-v1", []);
  $("htable").tBodies[0].innerHTML = h.length ? h.map((r) => `<tr><td>${esc(r.created)}</td><td>${esc(r.graph.name)} <span class="mute">· ${r.graph.n} nodes · ${r.mode === "laptop" || r.mode === "cloud" ? "real solvers" : "browser"}</span></td>
<td><div class="chips">${r.results.map((x) => `<span style="background:${S.GRADE_COLOURS[x.sticker.grade]}" title="${esc(x.entry.label)}">${x.sticker.grade} ${esc(x.entry.label.replace("QAOA · ", "Q ").replace("Simulated annealing", "SA").replace("Parallel tempering", "PT").replace("Goemans–Williamson", "GW").slice(0, 22))}</span>`).join("")}</div></td>
<td class="r"><button class="btn sm" type="button" data-act="open" data-id="${r.id}">Open</button> <button class="btn sm" type="button" data-act="graph" data-id="${r.id}">Use graph</button> <button class="link danger" type="button" data-act="del" data-id="${r.id}">Delete</button></td></tr>`).join("") : `<tr><td colspan="4" class="mute" style="padding:24px">No runs yet. Start one from New test.</td></tr>`;
}

// ================================================================ study
const CELL = ["inst", "key", "n", "m", "fam", "opt", "runs", "k", "lo", "hi", "m2", "m3", "popt", "secs", "tts", "grade", "fp", "cfg"];
let xMetric = "m1", xFam = "", xSel = null;
function bindStudy() {
  $("x-metric").onchange = (e) => { xMetric = e.target.value; drawHeat(); };
  $("x-fam").onchange = (e) => { xFam = e.target.value; drawHeat(); };
  $("x-grid").addEventListener("click", (e) => { const t = e.target.closest("i[data-k]"); if (t) { xSel = t.dataset.k; drawHeat(); showCell(); } });
}
function loadStudy() {
  if (state.study) return;
  state.study = "loading";
  fetch("data/study.json").then((r) => r.json()).then((d) => {
    d.cells = d.cells.map((r) => Object.fromEntries(CELL.map((f, i) => [f, r[i]]))); d.cells.forEach((c) => { c.m1 = c.k / c.runs; });
    state.study = d; renderStudy();
  }).catch(() => { state.study = null; $("x-title").textContent = "The study data couldn't be loaded."; });
}
const xl = (k) => (state.study.solvers[k] || {}).label || k;
function renderStudy() {
  const d = state.study, sv = d.solvers, best = d.H1.best_qaoa_cell;
  $("x-kicker").textContent = `Semester VIII study · ${d.instances} benchmark graphs · ${d.records.toLocaleString("en")} runs`;
  $("x-title").textContent = `Simulated annealing and parallel tempering found the exact optimum in ${pct(sv.sa.pooled_success)} of runs; the best QAOA setting in ${(sv[best].pooled_success * 100).toFixed(1)}%`;
  $("x-figs").innerHTML = [[`${(sv[best].pooled_success * 100).toFixed(1)}%`, `best QAOA (${sv[best].label.replace("QAOA ", "")})`], [pct(sv.sa.pooled_success), "simulated annealing"], [pct(sv.pt.pooled_success), "parallel tempering"], [f3(sv[best].mean_m2), "QAOA per-sample quality"], [f3(sv.l_sa?.mean_m2), "untuned SA per-sample quality"]].map(([v, t]) => `<div><b>${esc(v)}</b><span>${esc(t)}</span></div>`).join("");
  drawHeat();
  const L = d.H2.protocol_L, F = d.H2.protocol_F;
  const rows = [["Literature-style: QAOA − untuned SA", L.median_difference], ["Fair: QAOA − tuned SA", F.sa.median_difference_m2], ["Fair: QAOA − tuned PT", F.pt.median_difference_m2]];
  hbars($("x-flip"), rows.map(([l, v]) => ({ label: l, value: Math.abs(v), color: v < 0 ? "#ff3b30" : "#34c759", text: (v > 0 ? "+" : "") + v.toFixed(3) })), Math.max(...rows.map((r) => Math.abs(r[1])), 0.01));
  $("x-flipnote").textContent = `Median per-graph difference in per-sample quality; red means QAOA behind. ${F.sa.flip_vs_L_m2 || F.pt.flip_vs_L_m2 ? "The sign changes: fairness changes the verdict." : "QAOA trails under both protocols, so fairness does not change the verdict here."}`;
  if (d.noise) {
    const lv = [...new Set(Object.keys(d.noise).map((k) => k.split("|")[2]))].sort((a, b) => a - b);
    const gv = (p, z) => d.noise[`COBYLA|p${p}|${z}`]?.mean_expected_ratio;
    const gains = lv.map((z) => gv(2, z) - gv(1, z)), gm = Math.max(...gains.filter(Number.isFinite), 0.01);
    hbars($("x-noise"), lv.map((z, i) => ({ label: `noise ${+z}`, value: Math.max(0, gains[i]), color: "#007aff", text: (gains[i] >= 0 ? "+" : "") + gains[i].toFixed(3) })), gm);
  }
  const be = Object.entries(d.break_even?.median_t_star_by_n || {});
  if (be.length) {
    const lg = be.map(([, t]) => Math.log10(t)), lo = Math.min(...lg, -6) - 1, hi = -6;
    hbars($("x-be"), [...be.map(([n, t]) => ({ label: `${n} nodes`, value: (Math.log10(t) - lo) / (hi - lo), color: "#ff9500", text: `${+(t * 1e9).toPrecision(2)} ns` })), { label: "reference", value: 1, color: "#8e8e93", text: "1 µs" }]);
  }
  if (d.gset_results) hbars($("x-gset"), d.gset_results.filter((r) => r.qaoa_p1_vs_best_classical != null).map((r) => ({ label: r.name, value: r.qaoa_p1_vs_best_classical, color: "#5856d6", text: f3(r.qaoa_p1_vs_best_classical) })));
}
function heat(t) {
  const st = [[0, [232, 69, 44]], [0.5, [247, 208, 70]], [1, [47, 158, 143]]];
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < st.length; i++) if (t <= st[i][0]) { const [a, ca] = st[i - 1], [b, cb] = st[i], u = (t - a) / (b - a); return `rgb(${ca.map((v, j) => Math.round(v + (cb[j] - v) * u)).join(",")})`; }
  return "rgb(47,158,143)";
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
  $("x-grid").innerHTML = order.map((k) => `<div class="hrow${k === d.H1.best_qaoa_cell ? " best" : ""}"><div class="nm" title="${esc(xl(k))}">${esc(xl(k))}</div><div class="hcells">${insts.map((c, i) => {
    const cell = by.get(k + "#" + c.inst), v = cell ? cell[xMetric] : null, id = k + "#" + c.inst;
    return `<i class="${i > 0 && insts[i - 1].n !== c.n ? "gap" : ""}${xSel === id ? " sel" : ""}" style="background:${v == null ? "transparent" : heat((v - range[0]) / (range[1] - range[0]))}" data-k="${esc(id)}" title="${esc(xl(k) + " · " + c.inst)}"></i>`;
  }).join("")}</div></div>`).join("");
}
function showCell() {
  const d = state.study, c = d.cells.find((x) => x.key + "#" + x.inst === xSel); if (!c) return;
  const rows = [["Found optimum", `${c.k}/${c.runs} · ${pct(c.m1)} (95%: ${pct(c.lo)}–${pct(c.hi)})`], ["Per-sample quality", f3(c.m2)], ["Best of 40", f3(c.m3)], ["P(optimal) per shot", c.popt == null ? "—" : c.popt.toFixed(4)], ["Time per run", S.fmtSecs(c.secs) + (c.key.startsWith("qaoa") ? " (simulation)" : "")], ["TTS99", S.fmtSecs(c.tts)], ["Fingerprint", c.fp]];
  $("x-detail").innerHTML = `<div style="display:flex;gap:12px;align-items:center;margin-bottom:10px"><span class="gb" style="background:${S.GRADE_COLOURS[c.grade]};width:40px;height:40px;font-size:22px;border-radius:9px">${c.grade}</span><div><b>${esc(xl(c.key))}</b><br><span class="mute small">${esc(c.inst)} · ${c.n} nodes · ${c.m} edges · optimum ${c.opt}</span></div></div>
<dl class="facts">${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("")}</dl>
<div class="btnrow"><button class="btn sm" type="button" id="x-try">Test this graph yourself</button></div>`;
  $("x-try").onclick = () => { const g = state.dataset?.find((x) => x.name === c.inst); if (g) { loadDataset(g); location.hash = "#graph"; } };
}

// ================================================================ check
function bindCheck() {
  const drop = $("cdrop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", async (e) => { e.preventDefault(); checkTexts(await Promise.all([...e.dataTransfer.files].map(async (f) => ({ name: f.name, text: await f.text() })))); });
  $("f-check").addEventListener("change", async (e) => { checkTexts(await Promise.all([...e.target.files].map(async (f) => ({ name: f.name, text: await f.text() })))); e.target.value = ""; });
  $("b-check").onclick = () => { const t = $("c-text").value.trim(); if (t) checkTexts([{ name: "Pasted sticker", text: t }]); };
  $("b-sample").onclick = async () => { const t = await (await fetch("data/example_sticker.json")).text(); $("c-text").value = t; checkTexts([{ name: "Study sticker", text: t }]); };
  $("b-tamper").onclick = async () => {
    const t = await (await fetch("data/example_sticker.json")).text();
    const edited = t.replace(/"per_sample_ratio": ([0-9.]+)/, (m, v) => `"per_sample_ratio": ${Math.min(1, Number(v) + 0.05).toFixed(4)}`);
    $("c-text").value = edited; checkTexts([{ name: "Study sticker with per-sample quality raised by 0.05", text: edited }]);
  };
}
async function checkTexts(items) {
  const out = $("c-out"); out.innerHTML = `<p class="mute">Checking…</p>`;
  const all = [];
  for (const it of items) {
    const parts = it.name.endsWith(".jsonl") || (/^\s*\{/.test(it.text) && /\}\s*\n\s*\{/.test(it.text)) ? it.text.split("\n").filter((l) => l.trim()).map((l, i) => ({ name: `${it.name} line ${i + 1}`, text: l })) : [it];
    for (const p of parts) all.push({ ...p, ...(await S.validateText(p.text)) });
  }
  const server = realSolvers() && all.length <= 5000 ? await validateOnServer(state.info, all.map((a) => a.text.replace(/\n\s*/g, " ")).join("\n")) : null;
  const bad = all.filter((a) => a.problems.length);
  if (all.length === 1) {
    const a = all[0], ok = !a.problems.length, sp = server?.[0];
    out.innerHTML = `<div class="vcheck ${ok ? "ok" : "bad"}"><b>${ok ? "Valid" : "Not valid"}</b><span>${esc(a.name)}${ok ? ": its content matches its fingerprint and every check passes." : ""}</span></div>
${a.problems.length ? `<ul class="probs">${a.problems.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
${sp ? `<p class="small mute">Python checker (sticker_v1.py): ${sp.length ? "not valid — " + esc(sp.join("; ")) : "valid"}.</p>` : ""}
${a.sticker?.schema ? `<div class="stickercard">${(() => { try { return stickerSVG(a.sticker); } catch { return ""; } })()}</div>` : ""}`;
  } else {
    out.innerHTML = `<div class="vcheck ${bad.length ? "bad" : "ok"}"><b>${all.length - bad.length} of ${all.length}</b><span>stickers valid${server ? ` (Python checker agrees on ${server.filter((x) => !x.length).length})` : ""}</span></div>${bad.slice(0, 50).map((b) => `<p class="small"><b>${esc(b.name)}</b>: ${esc(b.problems.join("; "))}</p>`).join("")}`;
  }
}

// ================================================================ help + engine
function renderHelp() {
  const R = { A: "95% or more", B: "75–95%", C: "50–75%", D: "25–50%", E: "5–25%", F: "above 0", G: "never" };
  $("l-scale").innerHTML = `<div class="gscale">${"ABCDEFG".split("").map((g, i) => `<div style="background:${S.GRADE_COLOURS[g]};width:${55 + i * 7.5}%"><span>${g} · ${S.GRADE_TEXT[g]}</span><span>${R[g]}</span></div>`).join("")}</div>`;
  const info = [
    ["QAOA", "A quantum circuit with p layers; a classical optimizer tunes its 2p angles. Simulated exactly here. COBYLA, Nelder–Mead, SPSA and Adam are the optimizers the study compares."],
    ...Object.values(SOLVERS).map((m) => [m.label, `${m.sub}. ${m.cfg}.`]),
  ];
  $("l-solvers").innerHTML = info.map(([t, d]) => `<div><h3>${esc(t)}</h3><p>${esc(d)}</p></div>`).join("");
  $("about").textContent = `HPS Studio ${APP_VERSION}. In the desktop app and on the website every run uses the study's own Python code (NASA PySA for annealing and tempering, the fast QAOA engine cross-checked against NASA HybridQ, Clarabel for Goemans–Williamson).`;
}
function showEngine() {
  const i = state.info;
  $("m-title").textContent = realSolvers() ? "Real solvers" : "Browser engine";
  $("m-body").innerHTML = realSolvers() ? `<p>Runs use the study's own Python code ${i.mode === "cloud" ? "on a cloud server. Its timings vary more than on one computer; for timing work use the desktop app" : "on this computer"}.</p><ul>
<li>Simulated annealing and parallel tempering: NASA PySA ${esc(i.packages?.pysa || "")}</li><li>QAOA: ${esc(i.qaoa_engine === "c" ? "C engine" : "NumPy engine")}, cross-checked against NASA HybridQ ${esc(i.packages?.hybridq || "")}</li>
<li>Goemans–Williamson: ${i.packages?.cvxpy ? `CVXPY ${esc(i.packages.cvxpy)}` : `Clarabel ${esc(i.packages?.clarabel || "")}`}</li><li>Limits: exact optimum ${i.limits.exact} nodes, QAOA ${i.limits.qaoa}, noise ${i.limits.noisy}</li><li>Python ${esc(i.python)} · ${esc(i.machine)}</li></ul>`
    : `<p>No local solver service was found, so runs use JavaScript versions of the study's algorithms, checked against the Python code. COBYLA is not available; QAOA is limited to 16 nodes and noise to 9.</p><p>For study-grade stickers, open the HPS Studio desktop app.</p>`;
  $("dlg-engine").showModal();
}

boot();
