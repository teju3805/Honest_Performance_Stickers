// The sticker as an energy-label style SVG (always light, like a printed label),
// plus PNG export through a canvas.
import { GRADE_COLOURS, GRADE_TEXT, fmtSecs, solverLabel } from "./sticker.js";

const esc = (x) => String(x).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;
const RANGES = { A: "≥ 95%", B: "75–95%", C: "50–75%", D: "25–50%", E: "5–25%", F: "> 0%", G: "0%" };
const FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif";

export function stickerSVG(s) {
  const W = 520, H = 720, L = s.grade, inst = s.instance, su = s.success, q = s.quality, c = s.cost, p = s.provenance || {};
  const title = solverLabel(s.solver);
  const bars = "ABCDEFG".split("").map((g, i) => {
    const y = 150 + i * 40, w = 170 + i * 30, on = g === L;
    return `<g opacity="${on ? 1 : 0.38}"><path d="M28 ${y}h${w}l16 17-16 17h-${w}z" fill="${GRADE_COLOURS[g]}"/>
<text x="40" y="${y + 24}" font-size="21" font-weight="800" fill="#fff">${g}</text>
<text x="${28 + w - 6}" y="${y + 22}" font-size="13" font-weight="600" fill="#fff" text-anchor="end">${RANGES[g]}</text></g>`;
  }).join("");
  const ay = 150 + "ABCDEFG".indexOf(L) * 40;
  const arrow = `<path d="M${W - 28} ${ay - 6}h-78l-20 23 20 23h78z" fill="#1c1c1e"/><text x="${W - 67}" y="${ay + 29}" font-size="34" font-weight="800" fill="#fff" text-anchor="middle">${L}</text>`;
  const figs = [
    ["Success", `${su.successes}/${s.runs}`, `${pct(su.probability)} · 95% ${pct(su.wilson95[0])}–${pct(su.wilson95[1])}`],
    ["Per-sample quality", q.per_sample_ratio == null ? "—" : q.per_sample_ratio.toFixed(3), "one output ÷ optimum"],
    ["Best of 40", q.best_of_40_ratio.toFixed(3), "best output ÷ optimum"],
    ["Time per run", fmtSecs(c.seconds_per_run), s.solver.name === "qaoa" ? "classical simulation" : "wall clock"],
    ["TTS99", fmtSecs(s.tts99.seconds), "time to 99% confidence"],
    q.p_optimal != null ? ["P(optimal) per shot", q.p_optimal.toFixed(4), "QAOA final state"] : c.sweeps_per_run != null ? ["Sweeps per run", c.sweeps_per_run.toLocaleString("en"), "all chains"] : ["Outputs per run", "40", "cuts returned"],
  ].map(([k, v, sub], i) => {
    const x = 28 + (i % 3) * 158, y = 476 + Math.floor(i / 3) * 84;
    return `<rect x="${x}" y="${y}" width="148" height="74" rx="10" fill="#f2f4f9"/>
<text x="${x + 12}" y="${y + 22}" font-size="12.5" fill="#56607a" font-weight="600">${esc(k)}</text>
<text x="${x + 12}" y="${y + 48}" font-size="23" font-weight="800" fill="#1d1d1f">${esc(v)}</text>
<text x="${x + 12}" y="${y + 65}" font-size="11" fill="#56607a">${esc(sub)}</text>`;
  }).join("");
  const engine = p.engine || (p.git_commit ? `commit ${String(p.git_commit).slice(0, 10)}` : "");
  const sub = `${inst.name} · ${inst.nodes} nodes · ${inst.edges} edges · optimum ${+inst.optimum}`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="${FONT}" role="img" aria-label="Sticker: ${esc(title)}, grade ${L}">
<rect x="2" y="2" width="${W - 4}" height="${H - 4}" rx="18" fill="#fff" stroke="#1c1c1e" stroke-width="2.5"/>
<path d="M2 20a18 18 0 0 1 18-18h${W - 40}a18 18 0 0 1 18 18v70H2z" fill="#1c1c1e"/>
<text x="28" y="44" font-size="23" font-weight="800" fill="#fff">Honest Performance Sticker</text>
<text x="28" y="72" font-size="16" font-weight="600" fill="#64d2ff">${esc(title)}</text>
<text x="28" y="122" font-size="14" fill="#1d1d1f">${esc(sub.length > 70 ? sub.slice(0, 68) + "…" : sub)}</text>
${bars}${arrow}
<text x="28" y="448" font-size="17" font-weight="700" fill="#1d1d1f">${L} — ${esc(GRADE_TEXT[L])}</text>
${figs}
<line x1="28" x2="${W - 28}" y1="652" y2="652" stroke="#dde3ee"/>
<text x="28" y="672" font-size="11.5" fill="#56607a" font-family="ui-monospace,Menlo,Consolas,monospace">${esc(s.schema)} · fingerprint ${esc(s.fingerprint || "none")}</text>
<text x="28" y="690" font-size="11.5" fill="#56607a" font-family="ui-monospace,Menlo,Consolas,monospace">${esc(engine.slice(0, 60))}</text>
<text x="28" y="706" font-size="11.5" fill="#56607a" font-family="ui-monospace,Menlo,Consolas,monospace">seeds ${esc((p.seeds || []).slice(0, 12).join(", "))}${(p.seeds || []).length > 12 ? " …" : ""}</text>
</svg>`;
}

export function svgToPng(svgText, scale = 2) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml" }));
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.width * scale; c.height = img.height * scale;
      const ctx = c.getContext("2d");
      ctx.scale(scale, scale); ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
      c.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG export failed"))), "image/png");
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("PNG export failed")); };
    img.src = url;
  });
}
