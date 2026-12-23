// Runs the browser engine off the main thread so the page stays responsive.
import * as E from "./engine.js";

let cancelled = false;

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "cancel") { cancelled = true; return; }
  if (msg.type === "optimum") {
    try {
      const g = msg.graph;
      if (g.n > E.LIMITS.exact) return self.postMessage({ type: "optimum", id: msg.id, optimum: null });
      const t = E.exactOptimum(g);
      self.postMessage({ type: "optimum", id: msg.id, optimum: t.optimum, bitstring: t.bitstring, count: t.count });
    } catch (e) { self.postMessage({ type: "optimum", id: msg.id, optimum: null, error: e.message }); }
    return;
  }
  if (msg.type === "run") run(msg.spec);
};

function run(spec) {
  cancelled = false;
  try {
    const g = spec.graph;
    if (g.n > E.LIMITS.exact) throw new Error(`The exact optimum, needed to judge success, is limited to ${E.LIMITS.exact} nodes in the browser.`);
    post({ type: "status", status: "Finding the exact optimum" });
    const table = E.cutTable(g);
    const opt = E.exactOptimum(g, table);
    post({ type: "optimum", optimum: { value: opt.optimum, bitstring: opt.bitstring } });
    const seeds = Array.from({ length: spec.runs }, (_, i) => spec.seed + i);
    const total = spec.solvers.length * seeds.length;
    let done = 0;
    for (const entry of spec.solvers) {
      const records = [];
      for (const [i, seed] of seeds.entries()) {
        if (cancelled) return post({ type: "cancelled" });
        post({ type: "progress", done, total, status: `${entry.label} · run ${i + 1} of ${seeds.length}` });
        let rec;
        if (entry.solver === "qaoa") {
          if (g.n > E.LIMITS.qaoa) throw new Error(`QAOA in the browser is limited to ${E.LIMITS.qaoa} nodes (use the laptop app for up to 20).`);
          if (entry.noise && g.n > E.LIMITS.noisy) throw new Error(`Noisy QAOA in the browser is limited to ${E.LIMITS.noisy} nodes.`);
          let evals = 0;
          const chain = E.runQaoaChain(g, seed, entry, table, () => {
            evals++;
            if (evals % 25 === 0) post({ type: "progress", done, total, status: `${entry.label} · run ${i + 1} of ${seeds.length} · ${evals} evaluations` });
          });
          rec = chain.at(-1);
          rec.chain = chain.map((r) => ({ p: r.config.p, m2: r.m2, evaluations: r.evaluations }));
          rec.history_all = chain.flatMap((r) => r.history);
          for (const r of chain) delete r.history;
        } else {
          rec = E.runClassical(g, entry.solver, seed, opt.optimum, entry.config || {});
          delete rec.finals;
        }
        records.push(rec);
        done++;
      }
      post({ type: "result", entry, records });
    }
    post({ type: "progress", done: total, total, status: "Finished" });
    post({ type: "done" });
  } catch (e) {
    post({ type: "error", error: e.message || String(e) });
  }
}

const post = (m) => self.postMessage(m);
