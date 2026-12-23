// Small charts: horizontal bars (HTML) and two SVG charts drawn at their own width.
const NS = "http://www.w3.org/2000/svg";
export const esc = (x) => String(x).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// rows: [{label, value, lo, hi, color, text}]
export function hbars(box, rows, max = 1, min = 0) {
  const sc = (v) => Math.max(0, Math.min(100, ((v - min) / (max - min)) * 100));
  box.innerHTML = rows.map((r) => {
    const ci = r.lo != null ? `<s style="left:${sc(r.lo)}%;width:${Math.max(0.5, sc(r.hi) - sc(r.lo))}%"></s>` : "";
    return `<div class="hb"><span>${esc(r.label)}</span><div class="tr"><b style="width:${Math.max(r.value > min ? 1.5 : 0, sc(r.value))}%;background:${r.color || "var(--cyan)"}"></b>${ci}</div><span class="v">${esc(r.text)}</span></div>`;
  }).join("");
}

const mk = (tag, attrs, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent.appendChild(e);
  return e;
};

const observed = new WeakMap();
function redrawOnResize(svg, fn) {
  if (!observed.has(svg)) {
    const ro = new ResizeObserver(() => observed.get(svg)?.());
    ro.observe(svg);
  }
  observed.set(svg, fn);
  fn();
}

// Expected cut at each evaluation, with depth boundaries and the optimum line.
export function convergence(svg, history, chain, optimum) {
  redrawOnResize(svg, () => {
    const w = Math.max(svg.clientWidth, 100), h = Math.max(svg.clientHeight, 100);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.replaceChildren();
    if (!history?.length) return;
    const L = 40, R = 10, T = 12, B = 24;
    const lo = Math.min(...history) * 0.97, hi = optimum;
    const x = (i) => L + (i / Math.max(1, history.length - 1)) * (w - L - R);
    const y = (v) => T + (1 - (v - lo) / Math.max(1e-9, hi - lo)) * (h - T - B);
    mk("line", { class: "ax", x1: L, x2: w - R, y1: y(hi), y2: y(hi), "stroke-dasharray": "4 4" }, svg);
    mk("text", { x: L + 4, y: y(hi) - 4 }, svg).textContent = `optimum ${+hi.toFixed(3)}`;
    let start = 0;
    (chain || []).forEach((c, k) => {
      if (k > 0) mk("line", { class: "ax", x1: x(start), x2: x(start), y1: T, y2: h - B }, svg);
      mk("text", { x: x(start) + 4, y: h - 6 }, svg).textContent = `p = ${c.p}`;
      start += c.evaluations;
    });
    let best = -Infinity;
    const run = history.map((v) => (best = Math.max(best, v)));
    const path = (vals) => vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    mk("path", { d: path(history), fill: "none", stroke: "var(--mute)", "stroke-width": 1.2, opacity: 0.6 }, svg);
    mk("path", { d: path(run), fill: "none", stroke: "var(--good)", "stroke-width": 2.5 }, svg);
    mk("text", { x: w - R, y: Math.max(T + 10, y(run.at(-1)) + 16), "text-anchor": "end" }, svg).textContent = `best ${run.at(-1).toFixed(3)}`;
    mk("text", { x: 4, y: T + 4 }, svg).textContent = "cut";
  });
}

// Probability of each cut value in the final state.
export function distribution(svg, dist, optimum) {
  redrawOnResize(svg, () => {
    const w = Math.max(svg.clientWidth, 100), h = Math.max(svg.clientHeight, 100);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.replaceChildren();
    if (!dist?.length) return;
    const L = 10, R = 10, T = 18, B = 24;
    const pmax = Math.max(...dist.map((d) => d[1]));
    const bw = (w - L - R) / dist.length;
    const step = Math.ceil(dist.length / Math.max(1, Math.floor((w - L - R) / 34)));
    dist.forEach(([c, p], i) => {
      const bh = (p / pmax) * (h - T - B), isOpt = Math.abs(c - optimum) < 1e-9;
      mk("rect", { x: L + i * bw + 1, y: h - B - bh, width: Math.max(1, bw - 2), height: bh, rx: 2, fill: isOpt ? "var(--good)" : "var(--mute)", opacity: isOpt ? 1 : 0.45 }, svg);
      if (i % step === 0 || isOpt) mk("text", { x: L + i * bw + bw / 2, y: h - 7, "text-anchor": "middle" }, svg).textContent = +c.toFixed(2);
      if (isOpt) mk("text", { x: L + i * bw + bw / 2, y: Math.max(12, h - B - bh - 5), "text-anchor": "middle", fill: "var(--good)" }, svg).textContent = `${(p * 100).toFixed(1)}%`;
    });
  });
}
