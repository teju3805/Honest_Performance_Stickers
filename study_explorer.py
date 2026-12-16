"""
Build the interactive sticker explorer (docs/explorer/index.html) from
results/study/summary.json and results/study/stickers.jsonl.

The page is self-contained (data embedded), so it opens from disk, from
GitHub Pages, or as a published artifact. Run after study_analysis.py:
    python study_explorer.py
"""

import json
import os
from pathlib import Path

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
PAGE = Path(os.environ.get("HPS_EXPLORER", "docs/explorer/index.html"))


def solver_key(s):
    name, cfg = s["solver"]["name"], s["solver"]["config"]
    if name == "qaoa":
        return f"qaoa|{cfg['optimizer']}|p{cfg['p']}"
    return name


def compact(stickers):
    """Column-oriented cell table to keep the page small."""
    rows = []
    for s in stickers:
        q, c = s["quality"], s["cost"]
        rows.append([
            s["instance"]["name"], solver_key(s), s["instance"]["nodes"], s["instance"]["edges"],
            s["instance"]["family"], s["instance"]["optimum"], s["runs"], s["success"]["successes"],
            round(s["success"]["wilson95"][0], 3), round(s["success"]["wilson95"][1], 3),
            None if q["per_sample_ratio"] is None else round(q["per_sample_ratio"], 4),
            round(q["best_of_40_ratio"], 4),
            None if q.get("p_optimal") is None else round(q["p_optimal"], 5),
            round(c["seconds_per_run"], 5),
            None if s["tts99"]["seconds"] is None or s["tts99"]["seconds"] == float("inf") else round(s["tts99"]["seconds"], 5),
            s["grade"], s.get("fingerprint", ""),
            json.dumps(s["solver"]["config"], separators=(",", ":")),
        ])
    return rows


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    stickers = [json.loads(l) for l in (OUT / "stickers.jsonl").read_text().splitlines() if l.strip()]
    commit = stickers[0]["provenance"].get("git_commit") if stickers else None
    data = {
        "cells": compact(stickers),
        "solvers": {k: {"label": v["label"], "success": v["pooled_success"], "m2": v["mean_m2"],
                        "m3": v["mean_m3"], "secs": v["median_seconds"]}
                    for k, v in summary["solvers"].items()},
        "best": summary["H1"]["best_qaoa_cell"],
        "H1": summary["H1"], "H2": summary["H2"], "H3": summary["H3"], "H4": summary["H4"],
        "breakEven": summary.get("break_even", {}).get("median_t_star_by_n", {}),
        "noise": summary.get("noise"),
        "gset": summary.get("gset_results"),
        "hardware": summary.get("hardware_results"),
        "predict": {p: {k: v for k, v in d.items() if k != "test_points"}
                    for p, d in (summary.get("predict_report") or {}).get("depths", {}).items()} or None,
        "tuning": summary.get("tuning_choice"),
        "commit": commit,
    }
    blob = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(TEMPLATE.replace("__DATA__", blob))
    print("wrote", PAGE, f"({PAGE.stat().st_size / 1024:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sticker explorer</title>
<meta name="claude:search" content="Interactive explorer for a QAOA versus classical Max-Cut benchmark. A colour-coded grid shows how often each solver found the exact optimum on each of 140 graphs; click a cell to read its performance sticker. Below are the pre-registered test results, a fairness comparison, and a break-even hardware estimate. Resembles a weather map or heatmap dashboard.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@500;800&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:dark;--bg:#0b1433;--band:#111d45;--ink:#eef1fb;--mute:#a9b3d6;--line:#26346b;--s0:#3b4fd8;--s1:#4fc1c6;--s2:#f7e463;--s3:#e8452c}
:root[data-theme=light],:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}
h1,h2{font-family:"Red Hat Display",system-ui,sans-serif;font-weight:800;line-height:1.05;margin:0}
h1{font-size:clamp(30px,4.6vw,50px);max-width:24ch}
h2{font-size:clamp(22px,2.6vw,30px);margin-bottom:10px}
p{max-width:70ch}
.band{padding-block:clamp(28px,4vw,56px);padding-inline:max(5vw,16px)}
.wrap{max-width:1240px;margin:auto}
.mute{color:var(--mute)}
.scroll{overflow-x:auto}
button,select{font:inherit;font-size:16px;color:var(--ink);background:var(--band);border:1px solid var(--line);border-radius:8px;min-height:44px;padding:0 12px}
button:focus-visible,select:focus-visible,[tabindex]:focus-visible{outline:3px solid var(--s2);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal}.stack td:empty{display:none}}
</style>
<script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true})</script>
</head>
<body>

<style>
.top{display:grid;gap:18px}
.figs{display:flex;flex-wrap:wrap;gap:12px 36px;margin:6px 0 4px}
.fig b{display:block;font:800 clamp(26px,3.2vw,38px)/1 "Red Hat Display",sans-serif}
.fig span{color:var(--mute);font-size:14px}
.ctrl{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.ctrl label{display:flex;gap:8px;align-items:center;color:var(--mute);font-size:14px}
#grid{display:grid;gap:2px;margin-top:6px}
.row{display:grid;grid-template-columns:minmax(120px,190px) minmax(0,1fr);gap:8px;align-items:center}
.row .name{font-size:13px;color:var(--mute);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row.best .name{color:var(--s2);font-weight:600}
.cells{display:grid;gap:1px;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr)}
.cells i{display:block;height:18px;border-radius:2px;cursor:pointer}
.cells i.gap{margin-left:4px}
.cells i.sel{outline:2px solid #fff;outline-offset:1px}
.axis{display:grid;grid-template-columns:minmax(120px,190px) minmax(0,1fr);gap:8px;font-size:13px;color:var(--mute)}
.axis div:last-child{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr)}
.legend{display:grid;grid-template-columns:minmax(120px,190px) minmax(0,1fr);gap:8px;align-items:center;font-size:13px;color:var(--mute);margin-top:8px}
.legend .bar{height:12px;border-radius:6px;background:linear-gradient(90deg,var(--s3),var(--s2),var(--s1))}
.legend .ends{display:flex;justify-content:space-between}
#detail{background:var(--band);border:1px solid var(--line);border-radius:12px;padding:16px;display:grid;gap:8px}
#detail table{border-collapse:collapse;width:100%}
#detail th,#detail td{text-align:left;padding:5px 6px;border-top:1px solid var(--line);vertical-align:top;font-size:14px}
#detail th{color:var(--mute);font-weight:400;width:46%}
.grade{font:800 40px/1 "Red Hat Display",sans-serif}
.split{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);gap:28px;align-items:start}
@media(max-width:900px){.split{grid-template-columns:minmax(0,1fr)}}
</style>
<section class="band"><div class="wrap top">
  <p class="mute" style="margin:0" id="kicker">Honest Performance Stickers · Semester VIII benchmark</p>
  <h1 id="finding">Loading results</h1>
  <div class="figs" id="figs"></div>
  <div class="split">
    <div>
      <div class="ctrl">
        <label for="metric">Colour by
          <select id="metric">
            <option value="m1">Success probability</option>
            <option value="m2">Per-sample quality</option>
            <option value="m3">Best of 40</option>
          </select></label>
        <label for="fam">Family
          <select id="fam"><option value="">All</option><option value="er25">ER 0.25</option><option value="er50">ER 0.50</option><option value="er75">ER 0.75</option><option value="reg3">3-regular</option></select></label>
      </div>
      <div class="scroll"><div id="axis" class="axis"></div><div id="grid"></div></div>
      <div class="legend"><span id="legname">success probability</span><div><div class="bar"></div><div class="ends"><span id="lo">0</span><span id="hi">1</span></div></div></div>
      <p class="mute" style="font-size:13px">Each column is one graph, sorted by size (8 → 20 nodes) and family. Click any cell for its sticker. QAOA times are classical simulation times.</p>
    </div>
    <aside id="detail" aria-live="polite"><p class="mute">Select a cell to see its sticker.</p></aside>
  </div>
</div></section>

<style>
.tests{background:var(--band)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:24px}
.bars{display:grid;gap:8px}
.br{display:grid;grid-template-columns:minmax(110px,170px) minmax(0,1fr) 64px;gap:8px;align-items:center;font-size:14px}
.br .t{height:14px;background:var(--line);border-radius:7px;position:relative;overflow:hidden}
.br .t b{position:absolute;inset:0 auto 0 0;background:var(--s1);border-radius:7px}
.br .t b.neg{background:var(--s3)}
.br .v{text-align:right;font-variant-numeric:tabular-nums}
.note{font-size:14px;color:var(--mute)}
</style>
<section class="band tests"><div class="wrap">
  <h2 id="h2title">What the pre-registered tests say</h2>
  <div class="cards">
    <div><h3>Ladder: per-sample quality</h3><div class="bars" id="ladder"></div><p class="note">Average cut of a single output ÷ exact optimum. Local search shows its average local optimum.</p></div>
    <div><h3>Fairness: does the verdict change?</h3><div class="bars" id="flip"></div><p class="note" id="flipnote"></p></div>
    <div><h3>Depth helps without noise</h3><div class="bars" id="depth"></div><p class="note">Per-sample quality at p = 1, 2, 3 for each optimizer (tuned settings).</p></div>
  </div>
</div></section>

<style>
.be .br .t b{background:var(--s2)}
</style>
<section class="band be"><div class="wrap">
  <h2>How fast would quantum gates need to be?</h2>
  <p class="mute">Gate time per CNOT layer at which QAOA's hardware time-to-solution would equal parallel tempering's, under an optimistic model (all-to-all qubits, no noise, no readout time, 1,000 shots per evaluation). Reference: about 1 µs per layer (Bucher et al.).</p>
  <div class="bars" id="breakeven"></div>
  <p class="note" id="benote"></p>
</div></section>

<section class="band tests" id="beyond"><div class="wrap">
  <h2>Beyond the benchmark</h2>
  <div class="cards">
    <div><h3>Noise eats the depth gain</h3><div class="bars" id="noise"></div><p class="note" id="noisenote"></p></div>
    <div><h3>Large graphs, exact p = 1</h3><div class="bars" id="gset"></div><p class="note">p = 1 QAOA expected cut ÷ best SA/PT cut, from the exact formula (800–5,000 nodes).</p></div>
    <div><h3>Can graph features predict QAOA?</h3><div class="bars" id="predict"></div><p class="note">R² on the held-out benchmark split. Near zero = no better than guessing the average.</p></div>
  </div>
</div></section>

<section class="band" style="background:var(--band)"><div class="wrap">
  <h2>Method and limits</h2>
  <p>Settings were tuned with equal effort (8 candidates per solver) on a separate tuning split; the analysis plan was committed before any benchmark result existed. Every solver returns 40 cuts per run; success means the best of those 40 equals the brute-force optimum. QAOA is simulated without noise; its run times are simulation times on a classical computer, never quantum hardware times.</p>
  <p class="mute" id="prov"></p>
</div></section>

<script id="data" type="application/json">__DATA__</script>
<script>
{
const D = JSON.parse(document.getElementById('data').textContent);
const F = ['inst','key','n','m','fam','opt','runs','k','lo','hi','m2','m3','popt','secs','tts','grade','fp','cfg'];
const cells = D.cells.map(r => Object.fromEntries(F.map((f, i) => [f, r[i]])));
cells.forEach(c => c.m1 = c.k / c.runs);
const esc = s => String(s).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const lab = k => (D.solvers[k] || {}).label || k;
const pct = x => (x == null ? '—' : Math.round(x * 100) + '%');
const f3 = x => (x == null ? '—' : x.toFixed(3));
const secs = x => x == null ? 'not reached' : x < 0.1 ? (x * 1000).toPrecision(3) + ' ms' : x.toPrecision(3) + ' s';
const stops = [[0,[232,69,44]],[0.5,[247,228,99]],[1,[79,193,198]]];
const colour = t => { t = Math.max(0, Math.min(1, t)); for (let i = 1; i < stops.length; i++) if (t <= stops[i][0]) { const [a, ca] = stops[i-1], [b, cb] = stops[i], u = (t - a) / (b - a); return 'rgb(' + ca.map((v, j) => Math.round(v + (cb[j] - v) * u)).join(',') + ')'; } return 'rgb(79,193,198)'; };

const order = Object.keys(D.solvers).filter(k => k !== 'l_sa');
order.sort((a, b) => (a.startsWith('qaoa') - b.startsWith('qaoa')) || a.localeCompare(b));
const famOrder = {er25:0, er50:1, er75:2, reg3:3};
const insts = [...new Map(cells.map(c => [c.inst, c])).values()].sort((a, b) => a.n - b.n || famOrder[a.fam] - famOrder[b.fam] || a.inst.localeCompare(b.inst));
const byKey = new Map(cells.map(c => [c.key + '#' + c.inst, c]));

const best = D.best, sa = D.solvers.sa, pt = D.solvers.pt, q = D.solvers[best];
const span = (a, b) => pct(Math.min(a, b)) === pct(Math.max(a, b)) ? pct(a) : pct(Math.min(a, b)) + '–' + pct(Math.max(a, b));
document.getElementById('finding').textContent =
  `Simulated annealing and parallel tempering found the exact optimum in ${span(sa.success, pt.success)} of runs; the best QAOA setting in ${pct(q.success)}`;
document.getElementById('kicker').textContent = `Honest Performance Stickers · Semester VIII benchmark · ${insts.length} benchmark graphs, 10 runs per cell`;
document.getElementById('figs').innerHTML = [
  [pct(q.success), 'best QAOA (' + esc(lab(best).replace('QAOA ', '')) + ') success'],
  [pct(sa.success), 'simulated annealing'],
  [pct(pt.success), 'parallel tempering'],
  [f3(q.m2), 'QAOA per-sample quality'],
  [insts.length + ' × 10', 'graphs × runs per cell'],
].map(([v, t]) => `<div class="fig"><b>${v}</b><span>${t}</span></div>`).join('');

let metric = 'm1', fam = '', selected = null;
const range = {m1: [0, 1], m2: [0.5, 1], m3: [0.8, 1]};
function drawGrid() {
  const shown = insts.filter(c => !fam || c.fam === fam);
  const [lo, hi] = range[metric];
  document.getElementById('lo').textContent = lo; document.getElementById('hi').textContent = hi;
  document.getElementById('legname').textContent = {m1: 'success probability', m2: 'per-sample quality', m3: 'best of 40 ÷ optimum'}[metric];
  const sizes = [...new Set(shown.map(c => c.n))];
  document.getElementById('axis').innerHTML = '<div></div><div>' + shown.map((c, i) => `<span>${i === 0 || shown[i-1].n !== c.n ? c.n : ''}</span>`).join('') + '</div>';
  document.getElementById('grid').innerHTML = order.map(k => {
    const row = shown.map((c, i) => {
      const cell = byKey.get(k + '#' + c.inst);
      const v = cell ? cell[metric] : null;
      const bg = v == null ? 'transparent' : colour((v - lo) / (hi - lo));
      const gap = i > 0 && shown[i-1].n !== c.n ? ' gap' : '';
      const sel = selected === k + '#' + c.inst ? ' sel' : '';
      return `<i class="${gap}${sel}" style="background:${bg}" tabindex="0" role="button" data-k="${esc(k + '#' + c.inst)}" aria-label="${esc(lab(k) + ', ' + c.inst)}"></i>`;
    }).join('');
    return `<div class="row${k === best ? ' best' : ''}"><div class="name" title="${esc(lab(k))}">${esc(lab(k))}</div><div class="cells">${row}</div></div>`;
  }).join('');
}
function showDetail(id) {
  const c = byKey.get(id); if (!c) return;
  selected = id;
  const cfg = Object.entries(JSON.parse(c.cfg)).map(([a, b]) => a + ' = ' + (typeof b === 'object' ? JSON.stringify(b) : b)).join(', ');
  const rows = [
    ['Success (best of 40 = optimum)', `${c.k}/${c.runs} · ${pct(c.m1)} (95%: ${pct(c.lo)}–${pct(c.hi)})`],
    ['Per-sample quality', f3(c.m2)], ['Best-of-40 quality', f3(c.m3)],
    ['P(optimal cut) per shot', c.popt == null ? '—' : c.popt.toFixed(4)],
    ['Time per run', secs(c.secs) + (c.key.startsWith('qaoa') ? ' (simulation)' : '')],
    ['TTS99', secs(c.tts)], ['Settings', cfg], ['Fingerprint', c.fp],
  ];
  const gradeCol = {A:'#4fc1c6',B:'#7fd3c0',C:'#f7e463',D:'#f6b64e',E:'#ee7f3a',F:'#e8452c',G:'#c0392b'}[c.grade];
  document.getElementById('detail').innerHTML =
    `<div style="display:flex;gap:14px;align-items:center"><span class="grade" style="color:${gradeCol}">${esc(c.grade)}</span>
     <div><b>${esc(lab(c.key))}</b><br><span class="mute">${esc(c.inst)} · ${c.n} nodes · ${c.m} edges · optimum ${c.opt}</span></div></div>
     <table>${rows.map(([a, b]) => `<tr><th>${esc(a)}</th><td>${esc(b)}</td></tr>`).join('')}</table>`;
  drawGrid();
}
document.getElementById('grid').addEventListener('click', e => { const t = e.target.closest('i[data-k]'); if (t) showDetail(t.dataset.k); });
document.getElementById('grid').addEventListener('keydown', e => { const t = e.target.closest('i[data-k]'); if (t && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); showDetail(t.dataset.k); } });
document.getElementById('metric').addEventListener('change', e => { metric = e.target.value; drawGrid(); });
document.getElementById('fam').addEventListener('change', e => { fam = e.target.value; drawGrid(); });
drawGrid();
const first = cells.find(c => c.key === best && c.n === 20) || cells[0];
showDetail(first.key + '#' + first.inst);

const bar = (name, v, max, txt, neg) => `<div class="br"><span>${esc(name)}</span><div class="t"><b class="${neg ? 'neg' : ''}" style="width:${Math.max(1, Math.min(100, Math.abs(v) / max * 100))}%"></b></div><span class="v">${esc(txt)}</span></div>`;
const ladderKeys = [best, 'sa', 'pt', 'gw', 'local_search', 'random', 'l_sa'].filter(k => D.solvers[k] && D.solvers[k].m2 != null);
document.getElementById('ladder').innerHTML = ladderKeys.map(k => bar(lab(k), D.solvers[k].m2, 1, f3(D.solvers[k].m2))).join('');
const L = D.H2.protocol_L, Fs = D.H2.protocol_F;
const flipRows = [['L: QAOA − untuned SA', L.median_difference], ['F: QAOA − tuned SA', Fs.sa.median_difference_m2], ['F: QAOA − tuned PT', Fs.pt.median_difference_m2]];
const fmax = Math.max(...flipRows.map(r => Math.abs(r[1])), 0.01);
document.getElementById('flip').innerHTML = flipRows.map(([n, v]) => bar(n, v, fmax, (v > 0 ? '+' : '') + v.toFixed(3), v < 0)).join('');
const flipped = Fs.sa.flip_vs_L_m2 || Fs.pt.flip_vs_L_m2;
document.getElementById('flipnote').textContent = 'Median per-graph difference in per-sample quality (positive = QAOA ahead). ' +
  (flipped ? 'The sign changes between protocols: removing fairness changes the verdict.' : 'The sign does not change: QAOA trails under both protocols, by different margins.');
document.getElementById('depth').innerHTML = Object.entries(D.H4).map(([opt, h]) =>
  [1, 2, 3].map(p => bar(`${({'COBYLA':'COBYLA','NELDER-MEAD':'Nelder–Mead','SPSA':'SPSA','ADAM':'Adam'})[opt] || opt} p=${p}`, h['mean_m2_p' + p], 1, f3(h['mean_m2_p' + p]))).join('')).join('');

const be = Object.entries(D.breakEven || {});
if (be.length) {
  const logs = be.map(([n, t]) => t > 0 ? Math.log10(t) : null).filter(x => x != null);
  const lo = Math.min(...logs, -6) - 1, hi = Math.max(...logs, -6);
  document.getElementById('breakeven').innerHTML = be.map(([n, t]) => {
    const w = t > 0 ? (Math.log10(t) - lo) / (hi - lo) : 0;
    const txt = t > 0 ? (t * 1e9 < 1000 ? (t * 1e9).toPrecision(2) + ' ns' : (t * 1e6).toPrecision(2) + ' µs') : 'never';
    return bar(n + ' nodes', w, 1, txt);
  }).join('') + bar('reference', (-6 - lo) / (hi - lo), 1, '1 µs');
  const ratio = be.map(([n, t]) => t > 0 ? 1e-6 / t : Infinity);
  document.getElementById('benote').textContent = `Bar length is on a log scale. At ${be[be.length - 1][0]} nodes the gates would need to be about ${Math.round(ratio[ratio.length - 1]).toLocaleString()}× faster than 1 µs per layer.`;
}
if (D.noise) {
  const lv = [...new Set(Object.keys(D.noise).map(k => k.split('|')[2]))].sort((a, b) => +a - +b);
  const g = (p, z) => (D.noise[`COBYLA|p${p}|${z}`] || {}).mean_expected_ratio;
  const gains = lv.map(z => g(2, z) - g(1, z));
  const gmax = Math.max(...gains.filter(Number.isFinite), 0.01);
  document.getElementById('noise').innerHTML = lv.map((z, i) => bar(`noise ${+z}`, Math.max(0, gains[i]), gmax, (gains[i] >= 0 ? '+' : '') + gains[i].toFixed(3))).join('');
  document.getElementById('noisenote').textContent = 'COBYLA, gain in expected cut ÷ optimum from p = 1 to p = 2, by depolarizing probability per gate (8-node graphs).';
} else document.getElementById('beyond').querySelector('.cards > div').remove();
if (D.gset) document.getElementById('gset').innerHTML = D.gset.filter(r => r.qaoa_p1_vs_best_classical != null).map(r => bar(r.name, r.qaoa_p1_vs_best_classical, 1, f3(r.qaoa_p1_vs_best_classical))).join('');
if (D.predict) document.getElementById('predict').innerHTML = Object.entries(D.predict).map(([p, d]) => bar('p = ' + p, Math.max(0, d.test_r2), 1, d.test_r2.toFixed(2))).join('');
document.getElementById('prov').textContent = 'Data from commit ' + (D.commit || 'unknown').slice(0, 12) + '. Regenerate with: python study_analysis.py && python study_explorer.py';
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
