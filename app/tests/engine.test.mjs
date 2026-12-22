// Checks the browser engine against the Python code.
//   node app/tests/engine.test.mjs REFERENCE.json [OUT_DIR]
// REFERENCE.json comes from app/tests/make_reference.py. OUT_DIR (optional)
// receives stickers made here, for `python hps.py validate`.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as E from "../web/js/engine.js";
import * as S from "../web/js/sticker.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const ref = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const outDir = process.argv[3];
let failures = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failures++; };
const load = (name) => E.parseGraph(fs.readFileSync(path.join(root, "instances", "benchmark", name + ".txt"), "utf8"), name);

for (const r of ref.optimum) {
  const g = load(r.name);
  check(E.exactOptimum(g).optimum === r.optimum, `optimum ${r.name}: ${E.exactOptimum(g).optimum} vs Python ${r.optimum}`);
}
let worst = 0;
for (const r of ref.qaoa) {
  const g = load(r.name);
  const q = new E.QAOA(g);
  worst = Math.max(worst, Math.abs(q.expected(r.gammas, r.betas) - r.expected));
}
check(worst < 1e-9, `noiseless QAOA vs fast_qaoa.py, max difference ${worst.toExponential(2)}`);
worst = 0;
for (const r of ref.noisy) {
  const g = load(r.name);
  const q = new E.NoisyQAOA(g, r.noise);
  worst = Math.max(worst, Math.abs(q.expected(r.gammas, r.betas) - r.expected));
}
check(worst < 1e-9, `noisy QAOA vs noisy_dm.py, max difference ${worst.toExponential(2)}`);

// Python float formatting
const cases = [[0.1, "0.1"], [1e-5, "1e-05"], [1.5e-7, "1.5e-07"], [123.456, "123.456"], [1e16, "1e+16"], [2.5, "2.5"], [0.0001, "0.0001"], [1 / 3, "0.3333333333333333"], [1e22, "1e+22"], [12345678901234567, "1.2345678901234568e+16"]];
check(cases.every(([x, s]) => S.pyFloat(x) === s), "Python float repr: " + cases.map(([x, s]) => `${S.pyFloat(x)}${S.pyFloat(x) === s ? "" : " (want " + s + ")"}`).join(" "));

// Solvers find the optimum on a small graph, and stickers validate
const g = load("er_n10_p50_s5026");
const opt = E.exactOptimum(g).optimum;
const made = [];
for (const solver of ["sa", "pt", "gw", "local_search", "random"]) {
  const recs = [100, 101, 102].map((seed) => E.runClassical(g, solver, seed, opt));
  const st = await S.makeSticker(recs, { provenance: { engine: "browser-js (test)" } });
  made.push(st);
  const probs = await S.validate(S.parse(S.toFileText(st)), S.parse(S.toFileText(st), true));
  check(!probs.length, `${solver}: grade ${st.grade}, per-sample ${st.quality.per_sample_ratio.toFixed(3)}, sticker valid ${probs.join("; ")}`);
}
for (const optimizer of ["NELDER-MEAD", "SPSA", "ADAM"]) {
  const table = E.cutTable(g);
  const recs = [100, 101].map((seed) => E.runQaoaChain(g, seed, { optimizer, depth: 2, budget: 60 }, table).at(-1));
  const st = await S.makeSticker(recs, { provenance: { engine: "browser-js (test)" } });
  made.push(st);
  const probs = await S.validate(S.parse(S.toFileText(st)), S.parse(S.toFileText(st), true));
  check(!probs.length && st.quality.per_sample_ratio > 0.7, `QAOA ${optimizer} p=2: m2 ${st.quality.per_sample_ratio.toFixed(3)}, sticker valid ${probs.join("; ")}`);
}
{
  const g8 = load("er_n8_p25_s5001");
  const recs = E.runQaoaChain(g8, 100, { optimizer: "SPSA", depth: 1, budget: 10, noise: 0.01 });
  check(recs[0].m2 > 0.5 && recs[0].m2 <= 1, `noisy QAOA run m2 ${recs[0].m2.toFixed(3)}`);
}

// Tampering is caught
{
  const st = made[0], txt = S.toFileText(st).replace('"successes": 3', '"successes": 2');
  const res = await S.validateText(txt);
  check(res.problems.length > 0, `edited sticker rejected: ${res.problems.join("; ")}`);
}

// Every Python study sticker validates here
const lines = fs.readFileSync(path.join(root, "results/study/stickers.jsonl"), "utf8").split("\n").filter(Boolean);
let bad = 0;
for (const line of lines) { const r = await S.validateText(line); if (r.problems.length) { bad++; if (bad < 3) console.log("   ", r.problems); } }
check(bad === 0, `${lines.length - bad} of ${lines.length} Python study stickers valid in JavaScript`);

if (outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  made.forEach((st, i) => fs.writeFileSync(path.join(outDir, `js_sticker_${i}.json`), S.toFileText(st)));
  console.log(`wrote ${made.length} stickers to ${outDir}`);
}
console.log(failures ? `${failures} FAILED` : "all engine checks passed");
process.exit(failures ? 1 : 0);
