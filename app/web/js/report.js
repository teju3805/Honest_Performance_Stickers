// One-page run report (stand-alone HTML, prints on A4) and a static graph drawing.
import { GRADE_COLOURS, solverLabel, fmtSecs } from "./sticker.js";
import { stickerSVG } from "./stickersvg.js";

const esc = (x) => String(x).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;
const f3 = (x) => (x == null ? "—" : x.toFixed(3));

export function graphSVG(g, pos, bits, w = 420, h = 300) {
  if (!g || !pos || pos.length !== g.n || g.n > 150) return "";
  const P = pos.map(([x, y]) => [x * w, y * h]), r = g.n > 40 ? 5 : 8;
  const edges = g.edges.map(([u, v]) => {
    const cut = bits && bits[u] !== bits[v];
    return `<line x1="${P[u][0].toFixed(1)}" y1="${P[u][1].toFixed(1)}" x2="${P[v][0].toFixed(1)}" y2="${P[v][1].toFixed(1)}" stroke="${cut ? "#1d1d1f" : "#a1a1aa"}" stroke-width="${cut ? 2.2 : 1.4}"${cut ? "" : ' stroke-dasharray="4 4"'}/>`;
  }).join("");
  const nodes = P.map(([x, y], i) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${bits ? (bits[i] ? "#ff9f0a" : "#0a84ff") : "#fff"}" stroke="#1d1d1f" stroke-width="1.5"/>`).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">${edges}${nodes}</svg>`;
}

export function verdictText(run) {
  const res = run.results;
  const rank = [...res].sort((a, b) => b.sticker.success.probability - a.sticker.success.probability || (b.sticker.quality.per_sample_ratio ?? 0) - (a.sticker.quality.per_sample_ratio ?? 0));
  const q = rank.find((r) => r.entry.solver === "qaoa"), c = rank.find((r) => r.entry.solver !== "qaoa");
  const say = (r) => `${r.entry.label} found the optimum in ${r.sticker.success.successes} of ${r.sticker.runs} runs`;
  if (q && c) {
    const qs = q.sticker.success.probability, cs = c.sticker.success.probability;
    const qq = q.sticker.quality.per_sample_ratio, cq = c.sticker.quality.per_sample_ratio ?? 0;
    const lead = qs > cs ? `QAOA came out ahead: ${say(q)}; the best classical solver, ${c.entry.label}, in ${c.sticker.success.successes} of ${c.sticker.runs}.`
      : qs === cs ? `${say(c)}, and so did the best QAOA setting (${q.entry.label.replace("QAOA · ", "")}).`
      : `${say(c)}; the best QAOA setting (${q.entry.label.replace("QAOA · ", "")}) in ${q.sticker.success.successes} of ${q.sticker.runs}.`;
    const per = qq != null && cq != null && qs <= cs ? ` Per sample, QAOA averaged ${f3(qq)} of the optimum against ${f3(cq)}.` : "";
    return lead + per;
  }
  return rank.length ? say(rank[0]) + "." : "No results.";
}

export function reportHTML(run, { bestBits } = {}) {
  const g = run.graph, res = run.results, opt = run.optimum?.value ?? res[0]?.sticker.instance.optimum;
  const prov = res[0]?.sticker.provenance || {};
  const engine = run.mode !== "browser" ? "the study's Python code (NASA PySA, HybridQ-checked QAOA, Clarabel for Goemans–Williamson)" : "the browser engine (JavaScript versions of the study's algorithms)";
  const rows = res.map((r) => {
    const s = r.sticker;
    return `<tr><td><span class="g" style="background:${GRADE_COLOURS[s.grade]}">${s.grade}</span></td><td>${esc(r.entry.label)}</td><td class="r">${s.success.successes}/${s.runs}</td><td class="r">${pct(s.success.wilson95[0])}–${pct(s.success.wilson95[1])}</td><td class="r">${f3(s.quality.per_sample_ratio)}</td><td class="r">${f3(s.quality.best_of_40_ratio)}</td><td class="r">${esc(fmtSecs(s.cost.seconds_per_run))}</td><td class="fp">${esc(s.fingerprint)}</td></tr>`;
  }).join("");
  const stickers = res.map((r) => `<figure>${stickerSVG(r.sticker)}</figure>`).join("");
  const lims = [...new Set(res.flatMap((r) => r.sticker.limitations))].map((x) => `<li>${esc(x)}</li>`).join("");
  const settings = res.map((r) => `<li><b>${esc(r.entry.label)}</b>: ${esc(Object.entries(r.sticker.solver.config).map(([k, v]) => `${k} ${typeof v === "object" ? JSON.stringify(v) : v}`).join(", "))}</li>`).join("");
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPS run report — ${esc(g.name)}</title>
<style>
@page{size:A4;margin:16mm}
body{margin:0;font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,Arial,sans-serif;color:#1d1d1f;background:#fff}
main{max-width:860px;margin:0 auto;padding:28px 24px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:15px;margin:26px 0 8px;border-bottom:1px solid #e5e5ea;padding-bottom:4px}
.meta{color:#6e6e73}.verdict{font-size:17px;font-weight:600;margin:16px 0;padding:12px 14px;background:#f5f5f7;border-radius:8px}
.top{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}
.facts{display:grid;grid-template-columns:auto auto;gap:3px 14px;margin:0}.facts dt{color:#6e6e73}.facts dd{margin:0;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{padding:5px 6px;border-bottom:1px solid #e5e5ea;text-align:left}th{color:#6e6e73;font-weight:500}
.r{text-align:right;font-variant-numeric:tabular-nums}.fp{font:11px ui-monospace,Menlo,Consolas,monospace;color:#6e6e73}
.g{display:inline-block;width:22px;text-align:center;color:#fff;font-weight:700;border-radius:4px}
.stickers{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0;break-inside:avoid}figure svg{width:100%;height:auto}
ul{padding-left:18px;margin:4px 0}.small{font-size:11.5px;color:#6e6e73}
svg.g2{width:100%;height:auto;background:#fafafc;border-radius:8px}
@media print{main{padding:0}.stickers{grid-template-columns:1fr 1fr}}
</style></head><body><main>
<h1>Honest Performance Stickers — run report</h1>
<p class="meta">${esc(g.name)} · ${g.n} nodes · ${g.edges.length} edges · exact optimum ${+opt} · ${esc(run.created)}</p>
<p class="verdict">${esc(verdictText(run))}</p>
<div class="top">
<div><dl class="facts"><dt>Graph</dt><dd>${esc(g.name)}</dd><dt>Nodes / edges</dt><dd>${g.n} / ${g.edges.length}</dd><dt>Exact optimum</dt><dd>${+opt} (checked by brute force)</dd><dt>Runs per solver</dt><dd>${res[0]?.sticker.runs ?? "—"} (seeds ${esc((prov.seeds || []).join(", "))})</dd><dt>Engine</dt><dd>${run.mode === "laptop" ? "study code" : run.mode === "cloud" ? "study code, on the website" : "browser engine"}</dd></dl>
<p class="small">Success means the best of the 40 cuts a solver returns in one run equals the exact optimum. Grades: A ≥ 95%, B ≥ 75%, C ≥ 50%, D ≥ 25%, E ≥ 5%, F above 0, G never.</p></div>
<div>${bestBits ? graphSVG(g, run.pos, bestBits).replace("<svg ", '<svg class="g2" ') : ""}<p class="small">Best cut found by any solver: blue and orange are the two sides; solid edges are cut.</p></div>
</div>
<h2>Results</h2>
<table><thead><tr><th>Grade</th><th>Solver</th><th class="r">Found optimum</th><th class="r">95% interval</th><th class="r">Per-sample</th><th class="r">Best of 40</th><th class="r">Time/run</th><th>Fingerprint</th></tr></thead><tbody>${rows}</tbody></table>
<h2>Stickers</h2><div class="stickers">${stickers}</div>
<h2>Settings</h2><ul>${settings}</ul>
<h2>Limitations</h2><ul>${lims}</ul>
<h2>How to check these numbers</h2>
<p>Every sticker's fingerprint is a SHA-256 hash of its content. Open the sticker files in HPS Studio (Check a sticker) or run <code>python hps.py validate *.json</code>. Runs used ${esc(engine)}${prov.git_commit ? `, code version ${esc(String(prov.git_commit).slice(0, 12))}` : ""}.</p>
<p class="small">Made with HPS Studio · Honest Performance Stickers, capstone project ASAC-CP-076, Alliance University.</p>
</main></body></html>`;
}

export { solverLabel };
