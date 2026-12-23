// SVG graph editor and small read-only graph drawings.
import { makeRng, normalise } from "./engine.js";

const NS = "http://www.w3.org/2000/svg";
export const MAX_DRAW = 150;

// Positions are kept in [0,1] x [0,1]; drawing scales them to the box.
export function layout(g, seed = 1) {
  const n = g.n;
  if (!n) return [];
  const pos = Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n - Math.PI / 2;
    return [0.5 + 0.42 * Math.cos(a), 0.5 + 0.42 * Math.sin(a)];
  });
  if (n <= 3 || n > MAX_DRAW || isCycle(g) || !inOnePiece(g)) return pos;
  // Fruchterman–Reingold from the circle, a little jitter for symmetry breaking
  const rng = makeRng(seed);
  for (const p of pos) { p[0] += (rng() - 0.5) * 0.02; p[1] += (rng() - 0.5) * 0.02; }
  const k = Math.sqrt(1 / n) * 0.9;
  let t = 0.1;
  for (let it = 0; it < 260; it++) {
    const disp = pos.map(() => [0, 0]);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let dx = pos[i][0] - pos[j][0], dy = pos[i][1] - pos[j][1];
      const d = Math.max(1e-4, Math.hypot(dx, dy)), f = (k * k) / d;
      dx /= d; dy /= d;
      disp[i][0] += dx * f; disp[i][1] += dy * f; disp[j][0] -= dx * f; disp[j][1] -= dy * f;
    }
    for (const [u, v] of g.edges) {
      let dx = pos[u][0] - pos[v][0], dy = pos[u][1] - pos[v][1];
      const d = Math.max(1e-4, Math.hypot(dx, dy)), f = (d * d) / k;
      dx /= d; dy /= d;
      disp[u][0] -= dx * f; disp[u][1] -= dy * f; disp[v][0] += dx * f; disp[v][1] += dy * f;
    }
    for (let i = 0; i < n; i++) {
      const d = Math.max(1e-6, Math.hypot(...disp[i])), s = Math.min(d, t) / d;
      pos[i][0] += disp[i][0] * s; pos[i][1] += disp[i][1] * s;
    }
    t *= 0.985;
  }
  return fit(pos);
}

// Separate pieces repel each other off the page, so those graphs stay on the circle.
function inOnePiece(g) {
  const root = Array.from({ length: g.n }, (_, i) => i), find = (i) => { while (root[i] !== i) i = root[i]; return i; };
  let parts = g.n;
  for (const [u, v] of g.edges) { const a = find(u), b = find(v); if (a !== b) { root[a] = b; parts--; } }
  return parts === 1;
}

function isCycle(g) {
  return g.edges.length === g.n && g.edges.every(([u, v]) => v === u + 1 || (u === 0 && v === g.n - 1));
}

export function fit(pos) {
  if (!pos.length) return pos;
  const xs = pos.map((p) => p[0]), ys = pos.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = 0.86 / Math.max(x1 - x0 || 1, y1 - y0 || 1);
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  return pos.map(([x, y]) => [0.5 + (x - cx) * s, 0.5 + (y - cy) * s]);
}

const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

export class GraphEditor {
  constructor(svg, { onChange, onWeight, tooBig }) {
    this.svg = svg; this.onChange = onChange; this.onWeight = onWeight; this.tooBig = tooBig;
    this.g = { name: "graph", n: 0, edges: [], family: "custom" }; this.pos = [];
    this.tool = "move"; this.part = null; this.past = []; this.future = [];
    this.drag = null;
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(svg);
    svg.addEventListener("pointerdown", (e) => this.down(e));
    svg.addEventListener("pointermove", (e) => this.move(e));
    svg.addEventListener("pointerup", (e) => this.up(e));
    svg.addEventListener("pointercancel", () => { this.drag = null; this.draw(); });
  }

  snapshot() { return JSON.stringify({ g: this.g, pos: this.pos }); }
  remember() { this.past.push(this.snapshot()); if (this.past.length > 100) this.past.shift(); this.future = []; }
  restore(s) { const o = JSON.parse(s); this.g = o.g; this.pos = o.pos; this.part = null; this.draw(); this.onChange(this.g, "edit"); }
  undo() { if (!this.past.length) return; this.future.push(this.snapshot()); this.restore(this.past.pop()); }
  redo() { if (!this.future.length) return; this.past.push(this.snapshot()); this.restore(this.future.pop()); }

  setGraph(g, pos = null, keepHistory = true) {
    if (keepHistory && this.g.n) this.remember();
    this.g = normalise(g); this.pos = pos && pos.length === g.n ? pos : layout(this.g);
    this.part = null; this.draw(); this.onChange(this.g, "load");
  }
  tidy() { this.remember(); this.pos = layout(this.g, Math.floor(Math.random() * 1e6)); this.draw(); }
  setTool(t) { this.tool = t; this.svg.style.cursor = t === "node" ? "crosshair" : t === "erase" ? "not-allowed" : ""; }
  setPartition(bits) { this.part = bits; this.draw(); }
  setWeight(i, w) { this.remember(); this.g.edges[i][2] = w; this.g = normalise(this.g); this.draw(); this.onChange(this.g, "edit"); }

  box() { const r = this.svg.getBoundingClientRect(); return { w: Math.max(r.width, 10), h: Math.max(r.height, 10), r }; }
  xy(i) { const { w, h } = this.box(); return [this.pos[i][0] * w, this.pos[i][1] * h]; }
  pt(e) { const { r, w, h } = this.box(); return [(e.clientX - r.left) / w, (e.clientY - r.top) / h]; }
  hitNode(e) { const t = e.target.closest?.(".n"); return t ? Number(t.dataset.i) : -1; }
  hitEdge(e) { const t = e.target.closest?.(".ehit"); return t ? Number(t.dataset.i) : -1; }

  down(e) {
    if (this.g.n > MAX_DRAW) return;
    const ni = this.hitNode(e), ei = this.hitEdge(e);
    if (this.tool === "erase") {
      if (ni >= 0) { this.remember(); this.removeNode(ni); }
      else if (ei >= 0) { this.remember(); this.g.edges.splice(ei, 1); this.g = normalise(this.g); this.draw(); this.onChange(this.g, "edit"); }
      return;
    }
    if (this.tool === "node" && ni < 0) {
      if (this.g.n >= MAX_DRAW) return;
      this.remember();
      this.pos.push(this.pt(e)); this.g = { ...this.g, n: this.g.n + 1, family: "custom" };
      this.part = null; this.draw(); this.onChange(this.g, "edit");
      return;
    }
    if (this.tool === "edge" && ni >= 0) { this.drag = { kind: "edge", from: ni, at: this.pt(e) }; this.svg.setPointerCapture(e.pointerId); this.draw(); return; }
    if (ni >= 0) { this.remember(); this.drag = { kind: "move", i: ni, moved: false }; this.svg.setPointerCapture(e.pointerId); return; }
    if (this.tool === "move" && ei >= 0) this.onWeight(ei, this.g.edges[ei][2]);
  }

  move(e) {
    if (!this.drag) return;
    const p = this.pt(e).map((v) => Math.min(0.98, Math.max(0.02, v)));
    if (this.drag.kind === "move") { this.pos[this.drag.i] = p; this.drag.moved = true; this.draw(); }
    else { this.drag.at = p; this.draw(); }
  }

  up(e) {
    const d = this.drag; this.drag = null;
    if (!d) return;
    if (d.kind === "move" && !d.moved) this.past.pop();
    if (d.kind === "edge") {
      const el2 = document.elementFromPoint(e.clientX, e.clientY);
      const t = el2?.closest?.(".n"); const to = t ? Number(t.dataset.i) : -1;
      if (to >= 0 && to !== d.from && !this.g.edges.some(([u, v]) => (u === d.from && v === to) || (u === to && v === d.from))) {
        this.remember(); this.g.edges.push([d.from, to, 1]); this.g = normalise({ ...this.g, family: "custom" }); this.part = null; this.onChange(this.g, "edit");
      }
    }
    this.draw();
  }

  removeNode(i) {
    const edges = this.g.edges.filter(([u, v]) => u !== i && v !== i).map(([u, v, w]) => [u > i ? u - 1 : u, v > i ? v - 1 : v, w]);
    this.pos.splice(i, 1);
    this.g = normalise({ ...this.g, n: this.g.n - 1, edges, family: "custom" });
    this.part = null; this.draw(); this.onChange(this.g, "edit");
  }

  draw() {
    const svg = this.svg, { w, h } = this.box();
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.replaceChildren();
    if (this.g.n > MAX_DRAW) { this.tooBig(true, this.g.n); return; }
    this.tooBig(false);
    const n = this.g.n, rad = n > 60 ? 7 : n > 30 ? 10 : 15;
    const weighted = this.g.edges.some((e) => e[2] !== 1);
    const P = this.pos.map(([x, y]) => [x * w, y * h]);
    const ge = el("g", {}, svg);
    this.g.edges.forEach(([u, v, wt], i) => {
      const cls = this.part ? (this.part[u] !== this.part[v] ? "e cut" : "e uncut") : "e";
      el("line", { class: cls, x1: P[u][0], y1: P[u][1], x2: P[v][0], y2: P[v][1] }, ge);
      el("line", { class: "ehit", "data-i": i, x1: P[u][0], y1: P[u][1], x2: P[v][0], y2: P[v][1] }, ge);
      if (weighted && n <= 40) {
        const t = el("text", { class: "wl", x: (P[u][0] + P[v][0]) / 2, y: (P[u][1] + P[v][1]) / 2 - 4, "text-anchor": "middle" }, ge);
        t.textContent = +wt.toFixed(3);
      }
    });
    if (this.drag?.kind === "edge") {
      const [x, y] = P[this.drag.from];
      el("line", { class: "ghost", x1: x, y1: y, x2: this.drag.at[0] * w, y2: this.drag.at[1] * h }, svg);
    }
    const gn = el("g", {}, svg);
    for (let i = 0; i < n; i++) {
      const cls = "n" + (this.part ? ` s${this.part[i]}` : "") + (this.drag?.kind === "edge" && this.drag.from === i ? " sel" : "");
      const g = el("g", { class: cls, "data-i": i, transform: `translate(${P[i][0]},${P[i][1]})` }, gn);
      el("circle", { r: rad }, g);
      if (rad >= 10) el("text", {}, g).textContent = i;
    }
  }
}

// Read-only drawing (results: best partition found).
export function drawMini(svg, g, pos, bits) {
  const r = svg.getBoundingClientRect(), w = Math.max(r.width, 10), h = Math.max(r.height, 10);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.replaceChildren();
  if (!g || g.n > MAX_DRAW || !pos || pos.length !== g.n) {
    const t = el("text", { x: w / 2, y: h / 2, "text-anchor": "middle", fill: "currentColor", "font-size": 14 }, svg);
    t.textContent = g && g.n > MAX_DRAW ? "Too many nodes to draw" : "";
    return;
  }
  const P = pos.map(([x, y]) => [x * w, y * h]), rad = g.n > 60 ? 5 : g.n > 30 ? 7 : 10;
  for (const [u, v] of g.edges) el("line", { class: bits && bits[u] !== bits[v] ? "e cut" : "e", x1: P[u][0], y1: P[u][1], x2: P[v][0], y2: P[v][1] }, svg);
  for (let i = 0; i < g.n; i++) el("circle", { cx: P[i][0], cy: P[i][1], r: rad, class: bits ? `s${bits[i]}` : "" }, svg);
}
