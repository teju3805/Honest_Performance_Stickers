// Opening screen: a live Max-Cut puzzle. It plays itself (real annealing moves)
// until you click a circle, then it's yours.
import * as E from "./engine.js";
import { clearLayout, confetti } from "./play.js";
const $ = (id) => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
const mk = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); p.appendChild(e); return e; };
const H = { g: null, bits: [], mine: false, won: false, t: null, seed: 21 };
const num = (x) => String(+x.toFixed(1));
export function initHome() {
  $("h-svg").addEventListener("click", (e) => tap(e.target.closest("[data-i]")));
  $("h-svg").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tap(e.target.closest("[data-i]")); } });
  $("h-new").onclick = () => { H.seed++; fresh(); };
}
export function openHome() { if (!H.g) fresh(); else demo(); }
export function closeHome() { clearInterval(H.t); H.t = null; }
function fresh() {
  closeHome();
  const g = H.g = E.generate("reg3", 12, H.seed), t = E.cutTable(g), q = new E.QAOA(g, t);
  H.nb = E.neighbours(g); H.opt = E.exactOptimum(g, t).optimum; H.mine = H.won = false; H.moves = 0;
  H.q = E.optimise("NELDER-MEAD", (x) => q.expected([x[0]], [x[1]]), E.fixedAngleP1(g), [[0, Math.PI], [0, Math.PI / 2]], 80, { simplex_scale: .2 }, E.makeRng(1)).value;
  H.bits = g.edges.length ? Array.from({ length: g.n }, () => +(Math.random() < .5)) : [];
  const X = clearLayout(g).map(([x, y]) => [x * 640, y * 440]), s = $("h-svg"); s.replaceChildren();
  H.L = g.edges.map(([u, v]) => mk("line", { x1: X[u][0], y1: X[u][1], x2: X[v][0], y2: X[v][1] }, s));
  H.N = X.map(([x, y], i) => { const n = mk("g", { "data-i": i, tabindex: 0, role: "button", "aria-label": `Circle ${i + 1}`, transform: `translate(${x},${y})` }, s); mk("circle", { r: 24 }, n); return n; });
  paint(); demo();
}
function demo() {
  closeHome(); if (H.mine || matchMedia("(prefers-reduced-motion:reduce)").matches) return;
  H.t = setInterval(() => { const i = Math.floor(Math.random() * H.g.n), d = H.nb[i].reduce((s, [j, w]) => s + (H.bits[i] === H.bits[j] ? w : -w), 0); if (d >= 0 || Math.random() < Math.exp(d / .9)) { H.bits[i] ^= 1; paint(); } }, 420);
}
function tap(n) {
  if (!n) return;
  if (!H.mine) { closeHome(); H.mine = true; H.bits.fill(0); }
  H.bits[Number(n.dataset.i)] ^= 1; H.moves++; paint();
  if (!H.won && E.cutValue(H.g, H.bits) >= H.opt) { H.won = true; paint(); confetti(); }
}
function paint() {
  const c = E.cutValue(H.g, H.bits);
  H.g.edges.forEach(([u, v], k) => H.L[k].setAttribute("class", H.bits[u] !== H.bits[v] ? "cut" : ""));
  H.N.forEach((n, i) => n.classList.toggle("b", !!H.bits[i]));
  $("h-you").textContent = c; $("h-who").textContent = H.mine ? "you" : "annealing demo"; $("h-q").textContent = num(H.q); $("h-best").textContent = H.won ? H.opt : "?";
  $("h-meter").style.width = `${100 * c / H.g.edges.length}%`;
  $("h-say").textContent = !H.mine ? "Tap any circle to take over." : H.won ? `Best possible, in ${H.moves} moves!` : c > H.q ? "You're ahead of QAOA's average. Is there an even better split?" : "Give joined circles different colours. Every bright line scores 1.";
}
