// Playground: three hands-on activities on one small graph. Everything shown
// is computed live from engine.js (exact optimum, real annealing moves, exact
// QAOA state); nothing is scripted. These are for learning, not for stickers.
import * as E from "./engine.js";
import { layout } from "./graphview.js";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
export const LEVELS = [["er50", 6, 3], ["reg3", 8, 5], ["er50", 9, 11], ["er50", 10, 4], ["reg3", 12, 8], ["er75", 12, 2], ["reg3", 14, 6]];
const load = () => { try { return JSON.parse(localStorage.getItem("hps-play-v1")) || {}; } catch { return {}; } };
const save = (v) => { try { localStorage.setItem("hps-play-v1", JSON.stringify(v)); } catch { /* private mode */ } };
const calm = () => matchMedia("(prefers-reduced-motion:reduce)").matches;
const mk = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); p?.appendChild(e); return e; };

const P = { g: null, pos: [], bits: [], nb: [], opt: null, table: null, q: null, qBest: null, level: 0, custom: false, tab: "beat", moves: 0, won: false, helped: false, els: null, stars: load(), getGraph: () => null };
let timer = null, gen = 0;

export function initPlay(getGraph) {
  P.getGraph = getGraph;
  document.querySelectorAll("#ptabs button").forEach((b) => { b.onclick = () => setTab(b.dataset.ptab); });
  $("p-svg").addEventListener("click", (e) => { const n = e.target.closest("[data-i]"); if (n && P.tab === "beat") flip(Number(n.dataset.i)); });
  $("p-svg").addEventListener("keydown", (e) => { const n = e.target.closest("[data-i]"); if (n && P.tab === "beat" && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); flip(Number(n.dataset.i)); } });
  $("p-levels").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.lv === "mine") mine(); else level(Number(b.dataset.lv)); });
  $("p-hint").onclick = hint; $("p-reset").onclick = () => { reset(); };
  $("p-show").onclick = () => { P.helped = true; P.bits = P.opt.bitstring.slice(); paint(); };
  $("p-next").onclick = () => level(Math.min(LEVELS.length - 1, P.level + 1));
  $("a-go").onclick = () => (timer ? stop() : anneal(false)); $("a-auto").onclick = () => { stop(); $("a-temp").value = 100; anneal(true); };
  $("a-scr").onclick = () => { scramble(); A.hist = [cut()]; A.best = cut(); paint(); annealPaint(); };
  $("a-temp").oninput = annealPaint;
  const land = $("q-land");
  const move = (e) => { const r = land.getBoundingClientRect(); steer(clamp((e.clientX - r.left) / r.width) * Math.PI, (1 - clamp((e.clientY - r.top) / r.height)) * Math.PI / 2); };
  land.addEventListener("pointerdown", (e) => { stop(); Q.path = []; land.setPointerCapture(e.pointerId); move(e); });
  land.addEventListener("pointermove", (e) => { if (e.buttons) move(e); });
  land.addEventListener("keydown", (e) => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (!d) return; e.preventDefault(); stop(); Q.path = []; steer(clamp(Q.g / Math.PI + d[0] * .02) * Math.PI, clamp(Q.b / (Math.PI / 2) + d[1] * .02) * Math.PI / 2); });
  $("q-climb").onclick = climb; $("q-shoot").onclick = shoot;
}
const clamp = (x) => Math.max(0, Math.min(1, x));

export function openPlay() { if (!P.g) level(0); else { draw(); setTab(P.tab); } }
export function closePlay() { stop(); }

function level(i) { P.level = i; P.custom = false; setGraph(E.generate(...LEVELS[i])); }
function mine() {
  const g = P.getGraph();
  if (!g?.edges.length || g.n > 14 || g.edges.some((e) => e[2] <= 0)) { $("p-msg").textContent = "The playground takes your selected graph if it has 14 nodes or fewer and positive weights."; return; }
  P.custom = true; setGraph(E.normalise(g));
}
function setGraph(g) {
  stop(); gen++;
  P.g = g; P.pos = clearLayout(g); P.nb = E.neighbours(g); P.table = E.cutTable(g); P.opt = E.exactOptimum(g, P.table);
  P.q = new E.QAOA(g, P.table);
  const r = E.optimise("NELDER-MEAD", (x) => P.q.expected([x[0]], [x[1]]), E.fixedAngleP1(g), [[0, Math.PI], [0, Math.PI / 2]], 80, { simplex_scale: .2 }, E.makeRng(1));
  P.qBest = r; P.rand = g.edges.reduce((s, e) => s + e[2], 0) / 2;
  Q.map = null; Q.path = []; Q.g = .35; Q.b = 1.2; Q.shots = null;
  reset(); draw(); setTab(P.tab); renderLevels();
}
// Best of 60 layouts: no line may run through a circle it doesn't belong to.
export function clearance(g, pos) {
  const X = pos.map(([x, y]) => [x * 640, y * 440]); let m = Infinity;
  for (let i = 0; i < g.n; i++) {
    for (let j = 0; j < i; j++) m = Math.min(m, Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]) - 21);
    for (const [u, v] of g.edges) {
      if (u === i || v === i) continue;
      const [ax, ay] = X[u], dx = X[v][0] - ax, dy = X[v][1] - ay, t = clamp(((X[i][0] - ax) * dx + (X[i][1] - ay) * dy) / (dx * dx + dy * dy || 1));
      m = Math.min(m, Math.hypot(X[i][0] - ax - t * dx, X[i][1] - ay - t * dy));
    }
  }
  return m;
}
export function clearLayout(g) {
  const ring = Array.from({ length: g.n }, (_, i) => { const a = 2 * Math.PI * i / g.n - Math.PI / 2; return [.5 + .42 * Math.cos(a), .5 + .43 * Math.sin(a)]; });
  let best = ring, c = Math.min(28, clearance(g, ring));
  for (let k = 1; k <= 60; k++) { const q = layout(g, k), d = clearance(g, q); if (d > c) { best = q; c = d; } }
  return best;
}
function reset() { P.bits = new Array(P.g.n).fill(0); P.moves = 0; P.won = false; P.helped = false; paint(); }
function scramble() { P.bits = P.bits.map(() => (Math.random() < .5 ? 0 : 1)); }
const cut = () => E.cutValue(P.g, P.bits);
const gain = (i) => P.nb[i].reduce((s, [j, w]) => s + (P.bits[i] === P.bits[j] ? w : -w), 0);
const num = (x) => String(+x.toFixed(2));

function setTab(t) {
  stop(); P.tab = t;
  document.querySelectorAll("#ptabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.ptab === t));
  document.querySelectorAll("[data-ppane]").forEach((d) => { d.hidden = d.dataset.ppane !== t; });
  $("p-svg").classList.toggle("tap", t === "beat");
  if (t === "heat") { scramble(); A.hist = [cut()]; A.best = cut(); annealPaint(); }
  if (t === "beat") reset();
  if (t === "steer") { steer(Q.g, Q.b); landscape(); }
  paint();
}
function renderLevels() {
  $("p-levels").innerHTML = LEVELS.map(([, n], i) => { const s = P.stars[i] || 0; return `<button type="button" data-lv="${i}" aria-pressed="${!P.custom && P.level === i}"><b>Level ${i + 1}</b><span aria-label="${s} of 3 stars">${"★".repeat(s)}<i>${"★".repeat(3 - s)}</i></span></button>`; }).join("") + `<button type="button" data-lv="mine" aria-pressed="${P.custom}"><b>My graph</b><span>from New test</span></button>`;
}

// ---------------------------------------------------------------- graph
function draw() {
  const svg = $("p-svg"); svg.replaceChildren();
  const W = 640, H = 440, X = P.pos.map(([x, y]) => [x * W, y * H]);
  const lines = P.g.edges.map(([u, v]) => mk("line", { x1: X[u][0], y1: X[u][1], x2: X[v][0], y2: X[v][1] }, svg));
  const nodes = X.map(([x, y], i) => { const g = mk("g", { "data-i": i, tabindex: 0, role: "button", transform: `translate(${x},${y})` }, svg); mk("circle", { r: P.g.n > 10 ? 17 : 21 }, g); mk("text", {}, g).textContent = i; return g; });
  P.els = { lines, nodes }; paint();
}
function flip(i) { P.bits[i] ^= 1; P.moves++; P.els.nodes.forEach((n) => n.classList.remove("hint")); paint(); }
function paint() {
  if (!P.els || P.els.nodes.length !== P.g.n) return;
  P.g.edges.forEach(([u, v], k) => P.els.lines[k].setAttribute("class", P.bits[u] !== P.bits[v] ? "cut" : ""));
  P.els.nodes.forEach((n, i) => { n.classList.toggle("b", !!P.bits[i]); n.setAttribute("aria-label", `Node ${i}, side ${P.bits[i] ? "orange" : "blue"}`); });
  const c = cut(), o = P.opt.optimum;
  $("p-cut").textContent = num(c); $("p-opt").textContent = P.tab === "beat" && !P.won && !P.helped ? "?" : num(o);
  if (P.tab !== "beat") return;
  const marks = [["Random split, on average", P.rand], ["QAOA p = 1, on average", P.qBest.value], ["Best possible", o]];
  $("p-ladder").innerHTML = marks.map(([t, v], i) => { const hit = c >= v - 1e-9; return `<li class="${hit ? "hit" : ""}"><span>${hit ? "★" : "☆"}</span><b>${t}</b><em>${i === 2 && !P.won && !P.helped ? "?" : num(v)}</em></li>`; }).join("");
  const s = marks.filter(([, v]) => c >= v - 1e-9).length;
  $("p-moves").textContent = `${P.moves} move${P.moves === 1 ? "" : "s"}`;
  if (!P.helped && P.moves && !P.custom && s > (P.stars[P.level] || 0)) { P.stars[P.level] = s; save(P.stars); renderLevels(); }
  if (s === 3 && !P.won && !P.helped) { P.won = true; $("p-opt").textContent = num(o); confetti(); paint(); return; }
  $("p-msg").textContent = P.helped ? "That is one best split. Reset to try it yourself." : P.won ? `Perfect. ${num(o)} is the best possible, and you proved it's reachable in ${P.moves} moves.` : s === 2 ? "You're ahead of an average QAOA answer. The best possible is still higher." : s === 1 ? "Better than flipping coins. Next target: QAOA." : "Click a circle to move it to the other side. Lines between different colours count.";
  $("p-next").hidden = !(P.won && !P.custom && P.level < LEVELS.length - 1);
}
function hint() {
  if (P.won) return;
  const gs = P.bits.map((_, i) => gain(i)), m = Math.max(...gs);
  P.els.nodes.forEach((n) => n.classList.remove("hint"));
  if (m > 0) P.els.nodes[gs.indexOf(m)].classList.add("hint");
  else $("p-msg").textContent = cut() >= P.opt.optimum - 1e-9 ? "You're already at the best." : "You're stuck: no single move helps. You have to go down before you can go up. That is why annealing uses heat.";
}

// ---------------------------------------------------------------- annealing
const A = { hist: [], best: 0 };
const temp = () => { const v = Number($("a-temp").value) / 100; return .05 * (5 / .05) ** v; };
function stop() { clearInterval(timer); timer = null; $("a-go").textContent = "Start flipping"; }
function anneal(auto) {
  $("a-go").textContent = "Pause";
  timer = setInterval(() => {
    const T = temp();
    for (let k = 0; k < 2; k++) {
      const i = Math.floor(Math.random() * P.g.n), d = gain(i);
      if (d >= 0 || Math.random() < Math.exp(d / T)) P.bits[i] ^= 1;
      const c = cut(); A.hist.push(c); A.best = Math.max(A.best, c);
    }
    if (A.hist.length > 400) A.hist.splice(0, A.hist.length - 400);
    if (auto) { const v = Number($("a-temp").value) - .6; $("a-temp").value = v; if (v <= 0) stop(); }
    paint(); annealPaint();
  }, 60);
}
function annealPaint() {
  const T = temp(), o = P.opt?.optimum || 1, c = P.g ? cut() : 0;
  $("a-t").textContent = T.toFixed(2);
  $("a-mood").textContent = T > 2 ? "Hot: accepts almost any move, good or bad." : T > .5 ? "Warm: usually improves, sometimes steps back to escape a trap." : "Cold: only takes improvements, so it can freeze in a trap.";
  $("a-best").textContent = `${num(A.best)}${A.best >= o - 1e-9 ? " (the optimum)" : ""}`;
  const svg = $("a-chart"); svg.replaceChildren();
  const y = (v) => 118 - 100 * v / o;
  mk("line", { x1: 0, x2: 400, y1: y(o), y2: y(o), class: "goal" }, svg);
  mk("polyline", { points: A.hist.map((v, i) => `${i},${y(v).toFixed(1)}`).join(" ") }, svg);
  void c;
}

// ---------------------------------------------------------------- QAOA
const Q = { g: .35, b: 1.2, map: null, path: [], shots: null };
const NX = 60, NY = 36;
function steer(g, b) {
  Q.g = g; Q.b = b; Q.shots = null;
  Q.an = P.q.analyse([g], [b], 0, Math.random);
  qPaint();
}
function landscape() {
  if (Q.map) return paintLand();
  const id = gen, m = new Float64Array(NX * NY); let row = 0;
  const step = () => {
    if (id !== gen) return;
    const t0 = performance.now();
    while (row < NY && performance.now() - t0 < 14) { for (let x = 0; x < NX; x++) m[row * NX + x] = P.q.expected([(x + .5) / NX * Math.PI], [(1 - (row + .5) / NY) * Math.PI / 2]); row++; }
    if (row < NY) requestAnimationFrame(step); else { Q.map = m; paintLand(); }
  };
  step();
}
function paintLand() {
  const cv = $("q-land"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  if (!Q.map) { ctx.fillStyle = "#e5e5ea"; ctx.fillRect(0, 0, W, H); } else {
    const lo = Math.min(...Q.map), hi = Math.max(...Q.map), st = [[24, 32, 84], [0, 100, 230], [70, 190, 190], [255, 220, 30]];
    const small = document.createElement("canvas"); small.width = NX; small.height = NY;
    const sc = small.getContext("2d"), im = sc.createImageData(NX, NY);
    Q.map.forEach((v, i) => { const t = (v - lo) / (hi - lo || 1) * 3, k = Math.min(2, Math.floor(t)), u = t - k; for (let j = 0; j < 3; j++) im.data[4 * i + j] = st[k][j] + (st[k + 1][j] - st[k][j]) * u; im.data[4 * i + 3] = 255; });
    sc.putImageData(im, 0, 0); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(small, 0, 0, W, H);
  }
  const at = ([g, b]) => [g / Math.PI * W, (1 - b / (Math.PI / 2)) * H];
  if (Q.path.length > 1) { ctx.beginPath(); Q.path.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](...at(p))); ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.stroke(); }
  const [x, y] = at([Q.g, Q.b]);
  ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 4; ctx.strokeStyle = "#ff3b30"; ctx.stroke();
}
function qPaint() {
  const o = P.opt.optimum, a = Q.an;
  $("q-exp").textContent = pc(a.expected / o); $("q-pop").textContent = pc(a.p_optimal);
  $("q-ang").textContent = `γ = ${Q.g.toFixed(2)}, β = ${Q.b.toFixed(2)}`;
  const ls = [...P.q.levels], pr = new Map(a.distribution), mx = Math.max(...a.distribution.map((d) => d[1]));
  const cnt = new Map(); (Q.shots || []).forEach((c) => cnt.set(c, (cnt.get(c) || 0) + 1));
  $("q-hist").innerHTML = ls.map((v) => `<div class="${v >= o - 1e-9 ? "top" : ""}" title="cut ${num(v)}: ${pc(pr.get(v) || 0)}"><small>${cnt.get(v) || ""}</small><i style="height:${(100 * (pr.get(v) || 0) / mx).toFixed(1)}%"></i><span>${num(v)}</span></div>`).join("");
  paintLand();
}
const pc = (x) => `${(100 * x).toFixed(1)}%`;
function climb() {
  stop(); const pts = [];
  E.optimise("NELDER-MEAD", (x) => { const v = P.q.expected([x[0]], [x[1]]); if (!pts.length || v > pts.at(-1)[2]) pts.push([x[0], x[1], v]); return v; }, [Q.g, Q.b], [[0, Math.PI], [0, Math.PI / 2]], 80, { simplex_scale: .2 }, E.makeRng(1));
  Q.path = []; let i = 0;
  timer = setInterval(() => {
    if (i >= pts.length) { stop(); const v = pts.at(-1)[2]; $("q-msg").textContent = v < P.qBest.value - .01 * P.opt.optimum ? "It got stuck on a lower hill. The starting point matters, which is why the study tunes it." : "It reached the best spot found for one layer. Deeper circuits can score higher."; return; }
    Q.path.push(pts[i].slice(0, 2)); steer(pts[i][0], pts[i][1]); i++;
  }, calm() ? 0 : 160);
}
function shoot() {
  stop(); const a = P.q.analyse([Q.g], [Q.b], 40, Math.random); let k = 0;
  const done = () => { P.bits = a.bitstring.slice(); paint(); $("q-msg").textContent = `40 measurements: best cut ${num(a.best_sampled_cut)} of ${num(P.opt.optimum)}, and ${a.shots_at_optimum} of the 40 hit the optimum. The best one is drawn on the graph.`; };
  timer = setInterval(() => { k = calm() ? 40 : k + 1; Q.shots = a.sampled.slice(0, k); qPaint(); if (k >= 40) { stop(); done(); } }, 35);
}

export function confetti() {
  if (calm()) return;
  const cv = document.createElement("canvas"); cv.className = "confetti"; cv.width = innerWidth; cv.height = innerHeight; document.body.appendChild(cv);
  const c = cv.getContext("2d"), cols = ["#1a7f37", "#9a8a00", "#ff9f0a", "#0a84ff", "#ff3b30"];
  const ps = Array.from({ length: 110 }, () => ({ x: innerWidth / 2, y: innerHeight * .45, a: (Math.random() - .5) * 15, b: -Math.random() * 14 - 3, r: Math.random() * 6, k: cols[Math.floor(Math.random() * 5)] }));
  let t = 0;
  const f = () => { c.clearRect(0, 0, cv.width, cv.height); for (const p of ps) { p.x += p.a; p.y += p.b; p.b += .42; p.a *= .99; c.save(); c.translate(p.x, p.y); c.rotate(p.r + t / 9); c.fillStyle = p.k; c.fillRect(-7, -4, 14, 8); c.restore(); } if (++t < 110) requestAnimationFrame(f); else cv.remove(); };
  f();
}
