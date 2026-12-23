// Honest Performance Sticker v1 in JavaScript (mirror of sticker_v1.py).
//
// The fingerprint is SHA-256 of Python's json.dumps(sticker minus
// provenance and fingerprint, sort_keys=True), first 16 hex digits. To get
// byte-identical text in JavaScript, numbers are written the way Python
// writes them, and files are read with a parser that keeps each number's
// original spelling. So a sticker made by the Python tool validates here,
// and a sticker made here validates with `python hps.py validate`.

export const SCHEMA = "hps-sticker/1.0";
export const GRADES = [["A", 0.95], ["B", 0.75], ["C", 0.5], ["D", 0.25], ["E", 0.05]];
export const GRADE_TEXT = {
  A: "finds the optimum almost every run", B: "usually finds the optimum",
  C: "finds the optimum at least half the time", D: "finds the optimum sometimes",
  E: "rarely finds the optimum", F: "found the optimum at least once", G: "never found the optimum",
};
export const GRADE_COLOURS = { A: "#1a7f37", B: "#4c9a2a", C: "#9a8a00", D: "#c27c0e", E: "#c2530e", F: "#b42318", G: "#7a1212" };
const Z95 = 1.959963984540054;

export function grade(p) {
  for (const [g, t] of GRADES) if (p >= t) return g;
  return p > 0 ? "F" : "G";
}

export function wilson(k, n, z = Z95) {
  const p = k / n, den = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / den;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [Math.max(0, Math.min(p, centre - half)), Math.min(1, Math.max(p, centre + half))];
}

export function r99(p) {
  if (p <= 0) return Infinity;
  if (p >= 1) return 1;
  return Math.max(1, Math.log(0.01) / Math.log1p(-p));
}

export function tts99(k, n, secs) {
  const [lo, hi] = wilson(k, n);
  return { tts99: r99(k / n) * secs, low: r99(hi) * secs, high: r99(lo) * secs };
}

const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;

// records: run records from engine.js or the laptop server (same shape as study_runs.py)
export async function makeSticker(records, { limitations = [], provenance = {} } = {}) {
  if (!records.length) throw new Error("no runs");
  const f = records[0];
  const runs = records.length;
  const k = records.filter((r) => r.success).length;
  const [lo, hi] = wilson(k, runs);
  const seconds = mean(records.map((r) => r.seconds));
  const isQ = f.solver === "qaoa";
  const kind = isQ ? "simulation seconds on a classical computer" : "wall-clock seconds";
  const t = tts99(k, runs, seconds);
  const m2 = records.map((r) => r.m2).filter((x) => x != null);
  const lim = [];
  if (isQ) {
    lim.push(f.config.noise ? `Simulated depolarizing noise p = ${f.config.noise} after every gate (density matrix).` : "Noiseless statevector simulation; real hardware adds noise.");
    lim.push("Run time is classical simulation time, not quantum hardware time.");
    lim.push(f.config.noise ? "Per-sample quality is the exact expected cut of the final noisy state." : "Per-sample quality is the exact expected cut of the final state.");
  }
  if (runs < 10) lim.push(`Only ${runs} runs: the success interval is wide.`);
  lim.push(...limitations);
  const cost = { seconds_per_run: seconds, time_kind: kind };
  if (isQ) {
    cost.objective_evaluations = mean(records.map((r) => r.evaluations));
    cost.cumulative_evaluations = mean(records.map((r) => r.cumulative_evaluations));
  }
  if ("sweeps_total" in f) cost.sweeps_per_run = f.sweeps_total;
  const s = {
    schema: SCHEMA,
    instance: { name: f.instance, nodes: f.n, edges: f.m, family: f.family ?? null, optimum: f.optimum, optimum_kind: "exact (brute force)" },
    solver: { name: f.solver, config: f.config },
    runs,
    success: { definition: "best of 40 output cuts equals the exact optimum", successes: k, probability: k / runs, wilson95: [lo, hi] },
    quality: {
      per_sample_ratio: m2.length ? mean(m2) : null,
      best_of_40_ratio: mean(records.map((r) => r.m3)),
      p_optimal: isQ ? mean(records.map((r) => r.p_optimal)) : null,
    },
    cost,
    tts99: { seconds: t.tts99, interval95: [t.low, t.high], time_kind: kind },
    grade: grade(k / runs),
    provenance: { ...provenance, seeds: records.map((r) => r.seed).sort((a, b) => a - b) },
    limitations: lim,
  };
  s.fingerprint = await fingerprintOf(s);
  return s;
}

// ------------------------------------------------ Python-compatible JSON
// Python repr() of a float: shortest round-trip digits, exponent form
// below 1e-4 or from 1e16, at least two exponent digits, ".0" on whole floats.
export function pyFloat(x) {
  if (Number.isNaN(x)) return "NaN";
  if (x === Infinity) return "Infinity";
  if (x === -Infinity) return "-Infinity";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mant, ex] = x.toExponential().split("e");
  const e = Number(ex), neg = mant.startsWith("-");
  const digits = mant.replace("-", "").replace(".", "");
  let out;
  if (e < -4 || e >= 16) {
    out = digits[0] + (digits.length > 1 ? "." + digits.slice(1) : "") + "e" + (e < 0 ? "-" : "+") + String(Math.abs(e)).padStart(2, "0");
  } else if (e >= 0) {
    const ip = digits.slice(0, e + 1).padEnd(e + 1, "0"), fp = digits.slice(e + 1);
    out = ip + "." + (fp || "0");
  } else out = "0." + "0".repeat(-e - 1) + digits;
  return (neg ? "-" : "") + out;
}

// Numbers held in JS: whole values are written as Python ints (Python
// reads them back as ints, so both sides agree), others as Python floats.
export function pyNum(x) {
  if (Number.isInteger(x) && Math.abs(x) < 1e16) return String(x);
  return pyFloat(x);
}

const pyStr = (s) => JSON.stringify(s).replace(/[\u007f-\uffff]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));

// Raw number token from a parsed file, normalised as Python would re-dump it.
class Tok { constructor(raw) { this.raw = raw; } }
function tokText(raw) {
  if (/^-?(Infinity|NaN)$/.test(raw)) return raw;
  if (/^-?\d+$/.test(raw)) return BigInt(raw).toString();
  return pyFloat(Number(raw));
}

export function dumps(v, indent = null, level = 0) {
  const nl = indent == null ? "" : "\n" + " ".repeat(indent * (level + 1));
  const end = indent == null ? "" : "\n" + " ".repeat(indent * level);
  const sep = indent == null ? ", " : ",";
  if (v === null || v === undefined) return "null";
  if (v instanceof Tok) return tokText(v.raw);
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return pyNum(v);
  if (typeof v === "string") return pyStr(v);
  if (Array.isArray(v)) return v.length ? "[" + nl + v.map((x) => dumps(x, indent, level + 1)).join(sep + nl) + end + "]" : "[]";
  const keys = Object.keys(v).sort();
  return keys.length ? "{" + nl + keys.map((k) => pyStr(k) + ": " + dumps(v[k], indent, level + 1)).join(sep + nl) + end + "}" : "{}";
}

async function sha256hex(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function fingerprintOf(sticker) {
  const body = {};
  for (const k of Object.keys(sticker)) if (k !== "provenance" && k !== "fingerprint") body[k] = sticker[k];
  return (await sha256hex(dumps(body))).slice(0, 16);
}

export const toFileText = (s) => dumps(s, 2) + "\n";

// JSON parser that accepts Python's Infinity/NaN and can keep raw number text.
export function parse(text, keepTokens = false) {
  let i = 0;
  const ws = () => { while (i < text.length && " \t\n\r".includes(text[i])) i++; };
  const fail = (m) => { throw new Error(`${m} at character ${i}`); };
  const val = () => {
    ws();
    const c = text[i];
    if (c === "{") {
      i++; const o = {}; ws();
      if (text[i] === "}") { i++; return o; }
      for (;;) {
        ws(); if (text[i] !== '"') fail("expected a key");
        const k = str(); ws(); if (text[i++] !== ":") fail("expected ':'");
        o[k] = val(); ws();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "}") { i++; return o; }
        fail("expected ',' or '}'");
      }
    }
    if (c === "[") {
      i++; const a = []; ws();
      if (text[i] === "]") { i++; return a; }
      for (;;) {
        a.push(val()); ws();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "]") { i++; return a; }
        fail("expected ',' or ']'");
      }
    }
    if (c === '"') return str();
    for (const [w, v] of [["true", true], ["false", false], ["null", null]]) if (text.startsWith(w, i)) { i += w.length; return v; }
    const m = /^-?(?:Infinity|NaN|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/.exec(text.slice(i, i + 64));
    if (!m) fail("unexpected text");
    i += m[0].length;
    if (keepTokens) return new Tok(m[0]);
    return m[0].endsWith("Infinity") ? (m[0][0] === "-" ? -Infinity : Infinity) : m[0].endsWith("NaN") ? NaN : Number(m[0]);
  };
  const str = () => {
    const start = i; i++;
    while (i < text.length && text[i] !== '"') { if (text[i] === "\\") i++; i++; }
    i++;
    return JSON.parse(text.slice(start, i));
  };
  const out = val(); ws();
  if (i < text.length) fail("extra text after the JSON value");
  return out;
}

// Same checks as sticker_v1.validate(), plus a readable report.
export async function validateText(text) {
  let s, tagged;
  try { s = parse(text); tagged = parse(text, true); } catch (e) { return { sticker: null, problems: [`Not valid JSON: ${e.message}`] }; }
  return { sticker: s, problems: await validate(s, tagged) };
}

export async function validate(s, tagged = null) {
  const req = { schema: "string", instance: "object", solver: "object", runs: "int", success: "object", quality: "object", cost: "object", tts99: "object", grade: "string", provenance: "object", limitations: "array" };
  const problems = [];
  if (!s || typeof s !== "object" || Array.isArray(s)) return ["The file is not a sticker (expected a JSON object)."];
  for (const [k, kind] of Object.entries(req)) {
    const v = s[k];
    const ok = kind === "int" ? Number.isInteger(v) : kind === "array" ? Array.isArray(v) : kind === "object" ? v && typeof v === "object" && !Array.isArray(v) : typeof v === kind;
    if (v === undefined) problems.push(`missing field: ${k}`); else if (!ok) problems.push(`${k} should be ${kind === "int" ? "a whole number" : kind}`);
  }
  if (problems.length) return problems;
  if (s.schema !== SCHEMA) problems.push(`unknown schema ${s.schema}`);
  const su = s.success;
  if (!(su.successes >= 0 && su.successes <= s.runs)) problems.push("successes outside 0..runs");
  if (!(Math.abs(su.probability - su.successes / Math.max(s.runs, 1)) <= 1e-8 + 1e-5 * Math.abs(su.successes / Math.max(s.runs, 1)))) problems.push("success probability does not equal successes / runs");
  const [lo, hi] = su.wilson95 || [null, null];
  if (lo == null || !(0 <= lo && lo <= su.probability && su.probability <= hi && hi <= 1)) problems.push("Wilson interval inconsistent with the probability");
  if (s.grade !== grade(su.probability ?? 0)) problems.push("grade does not match the pre-registered thresholds");
  for (const k of ["per_sample_ratio", "best_of_40_ratio"]) {
    const v = s.quality[k];
    if (v != null && !(v >= 0 && v <= 1 + 1e-9)) problems.push(`${k} outside [0, 1]`);
  }
  if (!s.provenance.seeds || !s.provenance.seeds.length) problems.push("provenance has no seeds");
  if ("fingerprint" in s) {
    const src = tagged || s, body = {};
    for (const k of Object.keys(src)) if (k !== "provenance" && k !== "fingerprint") body[k] = src[k];
    const fp = (await sha256hex(dumps(body))).slice(0, 16);
    if (fp !== s.fingerprint) problems.push("fingerprint does not match the content (sticker was edited)");
  } else problems.push("no fingerprint, so edits cannot be detected");
  return problems;
}

// --------------------------------------------------- printable label
const esc = (x) => String(x).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const fmtSecs = (x) => (x == null || !Number.isFinite(x) ? "not reached" : x < 0.1 ? `${+(x * 1000).toPrecision(3)} ms` : `${+x.toPrecision(3)} s`);
const pct = (x) => `${Math.round(x * 100)}%`;

export function stickerRows(s) {
  const su = s.success, q = s.quality, c = s.cost, t = s.tts99;
  const rows = [
    ["Success (best of 40 = optimum)", `${su.successes}/${s.runs} runs · ${pct(su.probability)} (95%: ${pct(su.wilson95[0])}–${pct(su.wilson95[1])})`],
    ["Per-sample quality", q.per_sample_ratio == null ? "—" : q.per_sample_ratio.toFixed(3)],
    ["Best-of-40 quality", q.best_of_40_ratio.toFixed(3)],
    ["Probability of an optimal cut (QAOA)", q.p_optimal == null ? "—" : q.p_optimal.toFixed(4)],
    ["Time per run", `${fmtSecs(c.seconds_per_run)} (${c.time_kind})`],
    ["TTS99", `${fmtSecs(t.seconds)} (95%: ${fmtSecs(t.interval95[0])} – ${fmtSecs(t.interval95[1])})`],
  ];
  if (c.objective_evaluations != null) rows.push(["Objective evaluations", `${Math.round(c.objective_evaluations)} this depth, ${Math.round(c.cumulative_evaluations)} cumulative`]);
  if (c.sweeps_per_run != null) rows.push(["Sweeps per run", c.sweeps_per_run.toLocaleString("en")]);
  return rows;
}

export function solverLabel(solver) {
  const n = solver.name, c = solver.config || {};
  if (n === "qaoa") return `QAOA · ${({ COBYLA: "COBYLA", "NELDER-MEAD": "Nelder–Mead", SPSA: "SPSA", ADAM: "Adam" })[c.optimizer] || c.optimizer} · p = ${c.p}${c.noise ? ` · noise ${c.noise}` : ""}`;
  return { sa: "Simulated annealing", pt: "Parallel tempering", gw: "Goemans–Williamson", local_search: "Local search", random: "Random cut", l_sa: "Untuned SA" }[n] || n;
}

// Stand-alone printable HTML, the same label as sticker_v1.render_html().
export function renderHTML(s) {
  const inst = s.instance, L = s.grade, p = s.provenance || {};
  const bars = "ABCDEFG".split("").map((g, i) => `<div class="bar${g === L ? " on" : ""}" style="--c:${GRADE_COLOURS[g]};width:${40 + 8 * i}%"><span>${g}</span></div>`).join("");
  const rows = stickerRows(s).map(([a, b]) => `<tr><th>${esc(a)}</th><td>${esc(b)}</td></tr>`).join("");
  const lims = s.limitations.map((x) => `<li>${esc(x)}</li>`).join("") || "<li>None recorded.</li>";
  const cfg = Object.entries(s.solver.config).map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ");
  const engine = p.engine ? ` · engine ${esc(p.engine)}` : "";
  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sticker ${esc(inst.name)} ${esc(s.solver.name)}</title>
<style>
:root{--bg:#fff;--fg:#14171a;--mute:#5b6470;--line:#d6dbe1;--card:#f7f8fa}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e8eaed;--mute:#9aa3ad;--line:#2b3138;--card:#181c21}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;padding:16px}
.label{max-width:560px;margin:auto;border:2px solid var(--fg);border-radius:10px;padding:18px;background:var(--card)}
h1{font-size:20px;margin:0} .sub{color:var(--mute);margin:2px 0 14px}
.scale{display:grid;gap:4px;margin:10px 0 4px}
.bar{background:var(--c);color:#fff;font-weight:700;padding:2px 8px;border-radius:0 6px 6px 0;opacity:.35}
.bar.on{opacity:1;outline:3px solid var(--fg)}
.verdict{font-size:16px;margin:6px 0 14px} .verdict b{font-size:28px;vertical-align:middle;color:${GRADE_COLOURS[L]}}
table{width:100%;border-collapse:collapse} th,td{text-align:left;padding:6px 4px;border-top:1px solid var(--line);vertical-align:top}
th{font-weight:500;color:var(--mute);width:48%}
h2{font-size:14px;margin:14px 0 4px} ul{margin:0;padding-left:18px;color:var(--mute)}
.prov{font:12px/1.4 ui-monospace,Menlo,Consolas,monospace;color:var(--mute);margin-top:12px;word-break:break-all}
</style></head><body><div class="label">
<h1>Honest Performance Sticker</h1>
<div class="sub">${esc(s.solver.name.toUpperCase())} on ${esc(inst.name)} · ${inst.nodes} nodes, ${inst.edges} edges · exact optimum ${+inst.optimum}</div>
<div class="scale">${bars}</div>
<div class="verdict"><b>${L}</b> — ${esc(GRADE_TEXT[L])}</div>
<table>${rows}</table>
<h2>Settings</h2><div class="sub">${esc(cfg)}</div>
<h2>Limitations</h2><ul>${lims}</ul>
<div class="prov">${esc(s.schema)} · fingerprint ${esc(s.fingerprint || "")}<br>
commit ${esc(String(p.git_commit ?? "none").slice(0, 12))}${engine} · ${esc(p.machine || "")}<br>
seeds ${esc((p.seeds || []).join(", "))} · ${esc(p.created_utc || "")}</div>
</div></body></html>`;
}
