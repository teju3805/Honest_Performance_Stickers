// Honest Performance Stickers — browser engine.
//
// JavaScript versions of the study's solvers, used when the app runs from a
// link with no Python behind it. They follow the same definitions as the
// Python code (study_runs.py, baselines.py, fast_qaoa.py, noisy_dm.py):
// every solver run returns 40 cuts, success means the best of those 40
// equals the exact optimum, and QAOA uses the same circuit and conventions.
// They are not the NASA PySA / HybridQ code, and stickers made here say so.
//
// Works in a Web Worker and in Node (for tests). No dependencies.

export const OUTPUT_SAMPLES = 40;
export const TOL = 1e-9;
export const LIMITS = { exact: 20, qaoa: 16, noisy: 9 };

// ------------------------------------------------------------ random numbers
// xoshiro128** seeded through splitmix32: fast, reproducible from an integer.
export function makeRng(seed) {
  let s = (seed >>> 0) ^ 0x9e3779b9;
  const split = () => {
    s = (s + 0x9e3779b9) >>> 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  };
  let a = split(), b = split(), c = split(), d = split();
  const next32 = () => {
    const r = Math.imul(rotl(Math.imul(b, 5) >>> 0, 7), 9) >>> 0;
    const t = (b << 9) >>> 0;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = rotl(d, 11);
    return r;
  };
  const rotl = (x, k) => ((x << k) | (x >>> (32 - k))) >>> 0;
  const rng = () => next32() / 4294967296;
  rng.int = (n) => Math.floor(rng() * n);
  rng.sign = () => (next32() & 1 ? 1 : -1);
  rng.normal = () => {
    let u = 0;
    while (u === 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  };
  return rng;
}

// ------------------------------------------------------------------- graphs
// A graph is { name, n, edges: [[u, v, w], ...], family }. Nodes are 0..n-1.
export function normalise(g) {
  const seen = new Map();
  for (const [u0, v0, w0 = 1] of g.edges) {
    const u = Math.min(u0, v0), v = Math.max(u0, v0);
    if (u === v || u < 0 || v >= g.n) continue;
    const key = u * 100000 + v;
    seen.set(key, [u, v, (seen.get(key)?.[2] || 0) + Number(w0)]);
  }
  const edges = [...seen.values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { ...g, edges, m: edges.length };
}

export function neighbours(g) {
  const nb = Array.from({ length: g.n }, () => []);
  for (const [u, v, w] of g.edges) { nb[u].push([v, w]); nb[v].push([u, w]); }
  return nb;
}

export function cutValue(g, bits) {
  let c = 0;
  for (const [u, v, w] of g.edges) if (bits[u] !== bits[v]) c += w;
  return c;
}

export function isWeighted(g) {
  return g.edges.some((e) => e[2] !== 1);
}

export function features(g) {
  const nb = neighbours(g);
  const deg = nb.map((x) => x.length);
  const n = g.n, m = g.edges.length;
  const mean = deg.reduce((a, b) => a + b, 0) / Math.max(n, 1);
  const sd = Math.sqrt(deg.reduce((a, d) => a + (d - mean) ** 2, 0) / Math.max(n, 1));
  const adj = Array.from({ length: n }, () => new Set());
  for (const [u, v] of g.edges) { adj[u].add(v); adj[v].add(u); }
  let tri3 = 0;
  for (let u = 0; u < n; u++) for (const v of adj[u]) if (v > u) for (const x of adj[v]) if (x > v && adj[u].has(x)) tri3++;
  let bip = true;
  const col = new Array(n).fill(-1);
  for (let s = 0; s < n && bip; s++) {
    if (col[s] >= 0) continue;
    col[s] = 0;
    const q = [s];
    while (q.length && bip) {
      const x = q.pop();
      for (const y of adj[x]) {
        if (col[y] < 0) { col[y] = 1 - col[x]; q.push(y); }
        else if (col[y] === col[x]) { bip = false; break; }
      }
    }
  }
  return {
    nodes: n, edges: m, density: n > 1 ? (2 * m) / (n * (n - 1)) : 0,
    degree_mean: mean, degree_sd: sd, degree_max: Math.max(0, ...deg),
    triangles: tri3, bipartite: bip, weighted: isWeighted(g),
  };
}

// Generators matching prepare_dataset.py's families (not its exact seeds).
export function generate(family, n, seed) {
  const rng = makeRng(seed);
  const edges = [];
  if (family === "reg3") {
    if (n % 2) n += 1;
    for (let attempt = 0; attempt < 500; attempt++) {
      const stubs = [];
      for (let i = 0; i < n; i++) stubs.push(i, i, i);
      for (let i = stubs.length - 1; i > 0; i--) { const j = rng.int(i + 1); [stubs[i], stubs[j]] = [stubs[j], stubs[i]]; }
      const set = new Set(); let ok = true; edges.length = 0;
      for (let i = 0; i < stubs.length; i += 2) {
        const u = Math.min(stubs[i], stubs[i + 1]), v = Math.max(stubs[i], stubs[i + 1]);
        if (u === v || set.has(u * 1000 + v)) { ok = false; break; }
        set.add(u * 1000 + v); edges.push([u, v, 1]);
      }
      if (ok && connected(n, edges)) break;
    }
  } else if (family === "cycle") {
    for (let i = 0; i < n; i++) edges.push([i, (i + 1) % n, 1]);
  } else if (family === "complete") {
    for (let u = 0; u < n; u++) for (let v = u + 1; v < n; v++) edges.push([u, v, 1]);
  } else if (family === "grid") {
    const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c; if (i >= n) continue;
      if (c + 1 < cols && i + 1 < n) edges.push([i, i + 1, 1]);
      if (i + cols < n) edges.push([i, i + cols, 1]);
    }
  } else {
    const p = { er25: 0.25, er50: 0.5, er75: 0.75 }[family] ?? 0.5;
    for (let attempt = 0; attempt < 200; attempt++) {
      edges.length = 0;
      for (let u = 0; u < n; u++) for (let v = u + 1; v < n; v++) if (rng() < p) edges.push([u, v, 1]);
      if (connected(n, edges)) break;
    }
  }
  return normalise({ name: `${family}_n${n}_s${seed}`, n, edges, family });
}

function connected(n, edges) {
  const adj = Array.from({ length: n }, () => []);
  for (const [u, v] of edges) { adj[u].push(v); adj[v].push(u); }
  const seen = new Uint8Array(n); const st = [0]; seen[0] = 1; let k = 1;
  while (st.length) for (const y of adj[st.pop()]) if (!seen[y]) { seen[y] = 1; k++; st.push(y); }
  return k === n;
}

// G-set text ("n m" then "u v w", 1-based) or CSV with u,v[,w] columns.
export function parseGraph(text, name = "graph") {
  const lines = text.replace(/\r/g, "").split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#") && !l.startsWith("%"));
  if (!lines.length) throw new Error("The file is empty.");
  let edges = [], n = 0;
  if (lines[0].includes(",")) {
    const head = lines[0].toLowerCase().split(",").map((s) => s.trim());
    let iu = head.indexOf("u"), iv = head.indexOf("v"), iw = head.findIndex((h) => h === "w" || h === "weight");
    let rows = lines;
    if (iu >= 0 && iv >= 0) rows = lines.slice(1); else { iu = 0; iv = 1; iw = 2; }
    const raw = rows.map((l) => l.split(",").map((s) => s.trim()));
    const ids = raw.flatMap((r) => [Number(r[iu]), Number(r[iv])]);
    if (ids.some((x) => !Number.isInteger(x))) throw new Error("CSV node ids must be whole numbers.");
    const base = Math.min(...ids) === 0 ? 0 : 1;
    edges = raw.map((r) => [Number(r[iu]) - base, Number(r[iv]) - base, iw >= 0 && r[iw] !== undefined && r[iw] !== "" ? Number(r[iw]) : 1]);
    n = Math.max(...ids) - base + 1;
  } else {
    const head = lines[0].split(/\s+/).map(Number);
    if (head.length < 2 || head.some((x) => !Number.isFinite(x))) throw new Error("First line should be 'nodes edges' (G-set format) or a CSV header u,v,w.");
    n = head[0];
    const raw = lines.slice(1).map((l) => l.split(/\s+/).map(Number));
    const base = raw.some((r) => r[0] === 0 || r[1] === 0) ? 0 : 1;
    edges = raw.map((r) => [r[0] - base, r[1] - base, r.length > 2 ? r[2] : 1]);
  }
  if (edges.some((e) => e.some((x) => !Number.isFinite(x)))) throw new Error("Some edge lines are not numbers.");
  if (n > 5000) throw new Error("Graphs over 5,000 nodes are not supported here.");
  return normalise({ name, n, edges, family: "uploaded" });
}

export function toGset(g) {
  return `${g.n} ${g.edges.length}\n` + g.edges.map(([u, v, w]) => `${u + 1} ${v + 1} ${w}`).join("\n") + "\n";
}

// ------------------------------------------------------- exact optimum
// Cut value of every assignment, bit u of the index = side of node u.
export function cutTable(g) {
  if (g.n > LIMITS.exact + 2) throw new Error(`Exact enumeration is limited to ${LIMITS.exact + 2} nodes.`);
  const nb = neighbours(g);
  const size = 2 ** g.n;
  const t = new Float64Array(size);
  for (let x = 1; x < size; x++) {
    const b = 31 - Math.clz32(x & -x);
    const prev = x ^ (1 << b);
    let d = 0;
    for (const [j, w] of nb[b]) d += ((prev >> j) & 1) ? -w : w; // node b moves from side 0 to side 1
    t[x] = t[prev] + d;
  }
  return t;
}

export function exactOptimum(g, table = cutTable(g)) {
  let best = -Infinity, arg = 0, count = 0;
  for (let x = 0; x < table.length; x++) {
    const v = table[x];
    if (v > best + TOL) { best = v; arg = x; count = 1; } else if (Math.abs(v - best) <= TOL) count++;
  }
  return { optimum: best, bitstring: bitsOf(arg, g.n), count };
}

export function bitsOf(x, n) {
  const b = new Array(n);
  for (let i = 0; i < n; i++) b[i] = (x >> i) & 1;
  return b;
}

// --------------------------------------------------- single-flip helpers
function localField(nb, s, i) { // change in cut if node i flips
  let d = 0;
  for (const [j, w] of nb[i]) d += s[j] === s[i] ? w : -w;
  return d;
}

function randomSpins(n, rng) {
  const s = new Int8Array(n);
  for (let i = 0; i < n; i++) s[i] = rng() < 0.5 ? 0 : 1;
  return s;
}

function cutOf(g, s) {
  let c = 0;
  for (const [u, v, w] of g.edges) if (s[u] !== s[v]) c += w;
  return c;
}

export function geometric(maxT, minT, steps) {
  if (steps <= 1) return [minT];
  const r = Math.pow(minT / maxT, 1 / (steps - 1));
  return Array.from({ length: steps }, (_, k) => maxT * r ** k);
}

// ----------------------------------------------------- simulated annealing
// 'reads' independent runs of 'chains' chains each (5 x 8 = 40 outputs).
// Each chain cools geometrically from max_temp to min_temp over 'steps'
// temperatures, spending sweeps/steps sweeps at each.
export function simulatedAnnealing(g, rng, c) {
  const nb = neighbours(g);
  const temps = c.schedule === "fixed" ? [c.max_temp] : geometric(c.max_temp, c.min_temp, c.steps);
  const per = Math.max(1, Math.round(c.sweeps / temps.length));
  const finals = [], states = [];
  for (let r = 0; r < c.reads * c.chains; r++) {
    const s = randomSpins(g.n, rng);
    let best = cutOf(g, s), bestS = s.slice(), cur = best;
    for (const T of temps) for (let sw = 0; sw < per; sw++) for (let i = 0; i < g.n; i++) {
      const d = localField(nb, s, i);
      if (d >= 0 || rng() < Math.exp(d / T)) { s[i] ^= 1; cur += d; if (cur > best) { best = cur; bestS = s.slice(); } }
    }
    finals.push(cur); states.push(s.slice());
  }
  return pack(g, finals, states);
}

// ------------------------------------------------------ parallel tempering
// 'chains' replicas on a geometric temperature ladder, swaps between
// neighbours after every sweep; every replica's final state is an output.
export function parallelTempering(g, rng, c) {
  const nb = neighbours(g);
  const temps = geometric(c.min_temp, c.max_temp, c.chains);
  const finals = [], states = [];
  for (let r = 0; r < c.reads; r++) {
    const S = temps.map(() => randomSpins(g.n, rng));
    const E = S.map((s) => cutOf(g, s));
    for (let sw = 0; sw < c.sweeps; sw++) {
      for (let k = 0; k < temps.length; k++) {
        const s = S[k], T = temps[k];
        for (let i = 0; i < g.n; i++) {
          const d = localField(nb, s, i);
          if (d >= 0 || rng() < Math.exp(d / T)) { s[i] ^= 1; E[k] += d; }
        }
      }
      for (let k = (sw & 1); k + 1 < temps.length; k += 2) {
        const delta = (1 / temps[k] - 1 / temps[k + 1]) * (E[k + 1] - E[k]);
        if (delta >= 0 || rng() < Math.exp(delta)) {
          [S[k], S[k + 1]] = [S[k + 1], S[k]]; [E[k], E[k + 1]] = [E[k + 1], E[k]];
        }
      }
    }
    for (let k = 0; k < temps.length; k++) { finals.push(E[k]); states.push(S[k].slice()); }
  }
  return pack(g, finals, states);
}

function pack(g, finals, states) {
  let bi = 0;
  for (let i = 1; i < finals.length; i++) if (finals[i] > finals[bi]) bi = i;
  return { finals, best: finals[bi], bitstring: Array.from(states[bi]), mean: finals.reduce((a, b) => a + b, 0) / finals.length };
}

// --------------------------------------------------------------- baselines
export function randomCut(g, rng) {
  const finals = [], states = [];
  for (let k = 0; k < OUTPUT_SAMPLES; k++) { const s = randomSpins(g.n, rng); finals.push(cutOf(g, s)); states.push(s); }
  return pack(g, finals, states);
}

// One-flip local search from 40 random starts; outputs are the local optima.
export function localSearch(g, rng) {
  const nb = neighbours(g);
  const finals = [], states = [];
  for (let k = 0; k < OUTPUT_SAMPLES; k++) {
    const s = randomSpins(g.n, rng);
    let cur = cutOf(g, s), improved = true;
    while (improved) {
      improved = false;
      let bestI = -1, bestD = TOL;
      for (let i = 0; i < g.n; i++) { const d = localField(nb, s, i); if (d > bestD) { bestD = d; bestI = i; } }
      if (bestI >= 0) { s[bestI] ^= 1; cur += bestD; improved = true; }
    }
    finals.push(cur); states.push(s);
  }
  return pack(g, finals, states);
}

// Goemans–Williamson with the SDP solved by the low-rank "mixing method"
// (Burer–Monteiro factorisation, rank > sqrt(2n), Wang, Chang & Kolter 2017),
// then 40 random-hyperplane roundings. The Python study uses CVXPY instead.
export function goemansWilliamson(g, rng) {
  const n = g.n, k = Math.min(n, Math.ceil(Math.sqrt(2 * n)) + 1);
  const nb = neighbours(g);
  const V = Array.from({ length: n }, () => { const v = Array.from({ length: k }, () => rng.normal()); return unit(v); });
  for (let it = 0; it < 500; it++) {
    let change = 0;
    for (let i = 0; i < n; i++) {
      const gsum = new Array(k).fill(0);
      for (const [j, w] of nb[i]) for (let a = 0; a < k; a++) gsum[a] += w * V[j][a];
      const nrm = Math.hypot(...gsum);
      if (nrm < 1e-12) continue;
      const nv = gsum.map((x) => -x / nrm);
      for (let a = 0; a < k; a++) change += (nv[a] - V[i][a]) ** 2;
      V[i] = nv;
    }
    if (change < 1e-12 * n) break;
  }
  let sdp = 0;
  for (const [u, v, w] of g.edges) sdp += w * (1 - dot(V[u], V[v])) / 2;
  const finals = [], states = [];
  for (let t = 0; t < OUTPUT_SAMPLES; t++) {
    const r = unit(Array.from({ length: k }, () => rng.normal()));
    const s = new Int8Array(n);
    for (let i = 0; i < n; i++) s[i] = dot(V[i], r) >= 0 ? 1 : 0;
    finals.push(cutOf(g, s)); states.push(s);
  }
  return { ...pack(g, finals, states), sdp };
}

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const unit = (v) => { const r = Math.hypot(...v) || 1; return v.map((x) => x / r); };

// --------------------------------------------------------------- QAOA
// |psi> = prod_k exp(-i beta_k sum X) exp(-i gamma_k C) H^n |0>, the same
// state as fast_qaoa.py and the HybridQ circuit (CX, RZ(-gamma w), CX; RX(2 beta)).
export class QAOA {
  constructor(g, table = cutTable(g)) {
    if (g.n > LIMITS.qaoa) throw new Error(`Browser QAOA is limited to ${LIMITS.qaoa} nodes (the laptop app goes to 20).`);
    this.g = g; this.n = g.n; this.dim = 2 ** g.n; this.table = table;
    const levels = [...new Set(table)].sort((a, b) => a - b);
    const index = new Map(levels.map((v, i) => [v, i]));
    this.levels = Float64Array.from(levels);
    this.level = new Uint16Array(this.dim);
    for (let x = 0; x < this.dim; x++) this.level[x] = index.get(table[x]);
    this.re = new Float64Array(this.dim); this.im = new Float64Array(this.dim);
    this.cosL = new Float64Array(levels.length); this.sinL = new Float64Array(levels.length);
    const opt = exactOptimum(g, table); this.optimum = opt.optimum;
    this.evaluations = 0;
  }

  state(gammas, betas) {
    const { re, im, dim, n, level, levels, cosL, sinL } = this;
    re.fill(1 / Math.sqrt(dim)); im.fill(0);
    for (let k = 0; k < gammas.length; k++) {
      const gm = gammas[k];
      for (let l = 0; l < levels.length; l++) { cosL[l] = Math.cos(gm * levels[l]); sinL[l] = -Math.sin(gm * levels[l]); }
      for (let x = 0; x < dim; x++) {
        const c = cosL[level[x]], s = sinL[level[x]], a = re[x], b = im[x];
        re[x] = a * c - b * s; im[x] = a * s + b * c;
      }
      const cb = Math.cos(betas[k]), sb = Math.sin(betas[k]);
      for (let q = 0; q < n; q++) {
        const st = 1 << q;
        for (let base = 0; base < dim; base += st << 1) for (let x = base; x < base + st; x++) {
          const y = x + st, ar = re[x], ai = im[x], br = re[y], bi = im[y];
          re[x] = cb * ar + sb * bi; im[x] = cb * ai - sb * br;
          re[y] = cb * br + sb * ai; im[y] = cb * bi - sb * ar;
        }
      }
    }
  }

  expected(gammas, betas) {
    this.evaluations++;
    this.state(gammas, betas);
    const { re, im, table, dim } = this;
    let e = 0;
    for (let x = 0; x < dim; x++) e += (re[x] * re[x] + im[x] * im[x]) * table[x];
    return e;
  }

  // Probabilities, 'shots' samples, P(optimal) and the distribution of cut values.
  analyse(gammas, betas, shots, rng) {
    this.state(gammas, betas);
    const { re, im, table, dim } = this;
    const cdf = new Float64Array(dim);
    let acc = 0, e = 0, popt = 0;
    const byLevel = new Float64Array(this.levels.length);
    let mlX = 0, mlP = -1;
    for (let x = 0; x < dim; x++) {
      const p = re[x] * re[x] + im[x] * im[x];
      acc += p; cdf[x] = acc; e += p * table[x];
      byLevel[this.level[x]] += p;
      if (table[x] >= this.optimum - TOL) popt += p;
      if (p > mlP) { mlP = p; mlX = x; }
    }
    let bestX = 0, bestCut = -Infinity, hits = 0;
    const sampled = [];
    for (let s = 0; s < shots; s++) {
      const u = rng() * acc;
      let lo = 0, hi = dim - 1;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
      const c = table[lo]; sampled.push(c);
      if (c > bestCut) { bestCut = c; bestX = lo; }
      if (c >= this.optimum - TOL) hits++;
    }
    return {
      expected: e, p_optimal: popt, best_sampled_cut: bestCut, bitstring: bitsOf(bestX, this.n),
      most_likely: bitsOf(mlX, this.n), shots_at_optimum: hits, sampled,
      distribution: Array.from(this.levels, (v, i) => [v, byLevel[i]]).filter((d) => d[1] > 1e-9),
    };
  }
}

// Density-matrix QAOA with HybridQ's depolarizing model (noisy_dm.py):
// after every gate, rho -> (1-p) rho + p (I_Q / 2^|Q|) (x) Tr_Q rho.
export class NoisyQAOA {
  constructor(g, noise, table = cutTable(g)) {
    if (g.n > LIMITS.noisy) throw new Error(`Noisy simulation is limited to ${LIMITS.noisy} nodes in the browser.`);
    this.g = g; this.n = g.n; this.D = 2 ** g.n; this.p = noise; this.table = table;
    this.optimum = exactOptimum(g, table).optimum;
    const N = this.D * this.D;
    this.re = new Float64Array(N); this.im = new Float64Array(N);
    this.tr = new Float64Array(N); this.ti = new Float64Array(N);
    this.evaluations = 0;
  }

  _u1(q, u) { // u = [u00r,u00i,u01r,u01i,u10r,u10i,u11r,u11i]
    const { D, re, im } = this, m = 1 << q;
    const [ar, ai, br, bi, cr, ci, dr, di] = u;
    for (let r0 = 0; r0 < D; r0++) { if (r0 & m) continue; const r1 = r0 | m;
      for (let c = 0; c < D; c++) {
        const i0 = r0 * D + c, i1 = r1 * D + c;
        const xr = re[i0], xi = im[i0], yr = re[i1], yi = im[i1];
        re[i0] = ar * xr - ai * xi + br * yr - bi * yi; im[i0] = ar * xi + ai * xr + br * yi + bi * yr;
        re[i1] = cr * xr - ci * xi + dr * yr - di * yi; im[i1] = cr * xi + ci * xr + dr * yi + di * yr;
      } }
    for (let r = 0; r < D; r++) for (let c0 = 0; c0 < D; c0++) { if (c0 & m) continue; const c1 = c0 | m;
      const i0 = r * D + c0, i1 = r * D + c1;
      const xr = re[i0], xi = im[i0], yr = re[i1], yi = im[i1];
      // [x y] U^dagger: x' = x conj(u00) + y conj(u01), y' = x conj(u10) + y conj(u11)
      re[i0] = xr * ar + xi * ai + yr * br + yi * bi; im[i0] = xi * ar - xr * ai + yi * br - yr * bi;
      re[i1] = xr * cr + xi * ci + yr * dr + yi * di; im[i1] = xi * cr - xr * ci + yi * dr - yr * di;
    }
  }

  _dep1(q) {
    const p = this.p; if (p === 0) return;
    const { D, re, im } = this, m = 1 << q, k = 1 - p;
    for (let r0 = 0; r0 < D; r0++) { if (r0 & m) continue; const r1 = r0 | m;
      for (let c0 = 0; c0 < D; c0++) { if (c0 & m) continue; const c1 = c0 | m;
        const a = r0 * D + c0, b = r1 * D + c1, x = r0 * D + c1, y = r1 * D + c0;
        const avr = (re[a] + re[b]) / 2, avi = (im[a] + im[b]) / 2;
        re[a] = k * re[a] + p * avr; im[a] = k * im[a] + p * avi;
        re[b] = k * re[b] + p * avr; im[b] = k * im[b] + p * avi;
        re[x] *= k; im[x] *= k; re[y] *= k; im[y] *= k;
      } }
  }

  _dep2(u, v) {
    const p = this.p; if (p === 0) return;
    const { D, re, im } = this, mu = 1 << u, mv = 1 << v, k = 1 - p;
    const offs = [0, mu, mv, mu | mv];
    for (let r = 0; r < D; r++) { if (r & (mu | mv)) continue;
      for (let c = 0; c < D; c++) { if (c & (mu | mv)) continue;
        let sr = 0, si = 0;
        for (const o of offs) { const i = (r | o) * D + (c | o); sr += re[i]; si += im[i]; }
        for (const a of offs) for (const b of offs) {
          const i = (r | a) * D + (c | b);
          re[i] *= k; im[i] *= k;
          if (a === b) { re[i] += p * sr / 4; im[i] += p * si / 4; }
        }
      } }
  }

  _cx(u, v) { // rho'[r][c] = rho[P r][P c], P x = x ^ (bit_u(x) << v)
    const { D, re, im, tr, ti } = this, mu = 1 << u, mv = 1 << v;
    for (let r = 0; r < D; r++) { const pr = (r & mu) ? r ^ mv : r;
      for (let c = 0; c < D; c++) { const pc = (c & mu) ? c ^ mv : c;
        tr[r * D + c] = re[pr * D + pc]; ti[r * D + c] = im[pr * D + pc]; } }
    this.re = tr; this.im = ti; this.tr = re; this.ti = im;
  }

  _rz(v, theta) { // diag(e^{-i theta/2}, e^{i theta/2})
    const { D, re, im } = this, m = 1 << v, c = Math.cos(theta), s = Math.sin(theta);
    for (let r = 0; r < D; r++) for (let col = 0; col < D; col++) {
      const br = (r & m) ? 1 : 0, bc = (col & m) ? 1 : 0;
      if (br === bc) continue;
      const i = r * D + col, sg = br ? s : -s, a = re[i], b = im[i];
      re[i] = a * c - b * sg; im[i] = a * sg + b * c;
    }
  }

  expected(gammas, betas) {
    this.evaluations++;
    const { D, n, g } = this;
    this.re.fill(0); this.im.fill(0); this.re[0] = 1;
    const h = Math.SQRT1_2;
    for (let q = 0; q < n; q++) { this._u1(q, [h, 0, h, 0, h, 0, -h, 0]); this._dep1(q); }
    for (let k = 0; k < gammas.length; k++) {
      for (const [u, v, w] of g.edges) {
        this._cx(u, v); this._dep2(u, v);
        this._rz(v, -gammas[k] * w); this._dep1(v);
        this._cx(u, v); this._dep2(u, v);
      }
      const c = Math.cos(betas[k]), s = Math.sin(betas[k]);
      for (let q = 0; q < n; q++) { this._u1(q, [c, 0, 0, -s, 0, -s, c, 0]); this._dep1(q); }
    }
    let e = 0, tr = 0;
    for (let x = 0; x < D; x++) { const p = this.re[x * D + x]; tr += p; e += p * this.table[x]; }
    if (Math.abs(tr - 1) > 1e-8) throw new Error("density matrix lost its trace");
    return e;
  }

  probabilities() {
    const { D } = this; const out = new Float64Array(D);
    for (let x = 0; x < D; x++) out[x] = Math.max(0, this.re[x * D + x]);
    return out;
  }
}

// --------------------------------------------------------- optimizers
// Maximise f over a box; stop after 'budget' evaluations. Same rules as
// optimizer_runner.py: best point seen is returned, parameters clipped.
class Budget extends Error {}

export function optimise(name, f, x0, bounds, budget, options, rng) {
  const history = [];
  let bestX = x0.slice(), bestV = -Infinity;
  const clip = (x) => x.map((v, i) => Math.min(bounds[i][1], Math.max(bounds[i][0], v)));
  const ev = (x) => {
    if (history.length >= budget) throw new Budget();
    const xc = clip(x), v = f(xc);
    history.push(v);
    if (v > bestV) { bestV = v; bestX = xc.slice(); }
    return -v;
  };
  try {
    if (name === "NELDER-MEAD") nelderMead(ev, clip(x0), options.simplex_scale ?? null);
    else if (name === "SPSA") spsa(ev, clip(x0), clip, budget, options, rng);
    else if (name === "ADAM") adam(ev, clip(x0), clip, budget, options);
    else throw new Error(`${name} is not available in the browser engine`);
  } catch (e) { if (!(e instanceof Budget)) throw e; }
  return { x: bestX, value: bestV, history, evaluations: history.length };
}

// SciPy's Nelder–Mead (non-adaptive coefficients, its default initial simplex).
function nelderMead(f, x0, scale) {
  const d = x0.length, rho = 1, chi = 2, psi = 0.5, sig = 0.5;
  let sim = [x0.slice()];
  for (let k = 0; k < d; k++) {
    const y = x0.slice();
    if (scale != null) y[k] = y[k] + scale; else y[k] = y[k] !== 0 ? 1.05 * y[k] : 0.00025;
    sim.push(y);
  }
  let fs = sim.map(f);
  for (let it = 0; it < 100000; it++) {
    const ord = fs.map((v, i) => i).sort((a, b) => fs[a] - fs[b]);
    sim = ord.map((i) => sim[i]); fs = ord.map((i) => fs[i]);
    const spread = Math.max(...sim.slice(1).map((s) => Math.max(...s.map((v, i) => Math.abs(v - sim[0][i])))));
    if (spread <= 1e-3 && Math.max(...fs.slice(1).map((v) => Math.abs(v - fs[0]))) <= 1e-3) return;
    const xbar = Array.from({ length: d }, (_, i) => sim.slice(0, d).reduce((a, s) => a + s[i], 0) / d);
    const at = (t) => xbar.map((v, i) => v + t * (v - sim[d][i]));
    const xr = at(rho), fr = f(xr);
    if (fr < fs[0]) {
      const xe = at(rho * chi), fe = f(xe);
      if (fe < fr) { sim[d] = xe; fs[d] = fe; } else { sim[d] = xr; fs[d] = fr; }
    } else if (fr < fs[d - 1]) { sim[d] = xr; fs[d] = fr; }
    else {
      let shrink = false;
      if (fr < fs[d]) { const xc = at(psi * rho), fc = f(xc); if (fc <= fr) { sim[d] = xc; fs[d] = fc; } else shrink = true; }
      else { const xcc = at(-psi), fcc = f(xcc); if (fcc < fs[d]) { sim[d] = xcc; fs[d] = fcc; } else shrink = true; }
      if (shrink) for (let j = 1; j <= d; j++) { sim[j] = sim[0].map((v, i) => v + sig * (sim[j][i] - v)); fs[j] = f(sim[j]); }
    }
  }
}

function spsa(f, x0, clip, budget, o, rng) {
  let x = x0.slice();
  const a = o.spsa_a ?? 0.08, c = o.spsa_c ?? 0.12;
  for (let k = 0; k < Math.floor(budget / 2); k++) {
    const ak = a / (k + 1) ** 0.602, ck = c / (k + 1) ** 0.101;
    const delta = x.map(() => rng.sign());
    const lp = f(clip(x.map((v, i) => v + ck * delta[i])));
    const lm = f(clip(x.map((v, i) => v - ck * delta[i])));
    x = clip(x.map((v, i) => v - ak * (lp - lm) / (2 * ck * delta[i])));
  }
}

function adam(f, x0, clip, budget, o) {
  let x = x0.slice();
  const lr = o.adam_lr ?? 0.025, b1 = 0.9, b2 = 0.999, eps = 1e-8, h = 1e-3, d = x.length;
  const m = new Array(d).fill(0), v = new Array(d).fill(0);
  const iters = Math.max(1, Math.floor((budget - 1) / (2 * d + 1)));
  for (let t = 1; t <= iters; t++) {
    f(x);
    const grad = new Array(d).fill(0);
    for (let j = 0; j < d; j++) {
      const p = x.slice(), q = x.slice(); p[j] += h; q[j] -= h;
      const pc = clip(p), qc = clip(q), step = pc[j] - qc[j];
      if (step === 0) continue;
      grad[j] = (f(pc) - f(qc)) / step;
    }
    for (let j = 0; j < d; j++) {
      m[j] = b1 * m[j] + (1 - b1) * grad[j]; v[j] = b2 * v[j] + (1 - b2) * grad[j] ** 2;
    }
    x = clip(x.map((xj, j) => xj - lr * (m[j] / (1 - b1 ** t)) / (Math.sqrt(v[j] / (1 - b2 ** t)) + eps)));
  }
}

export function fixedAngleP1(g) {
  if (!g.n || !g.edges.length) return [0.5, Math.PI / 8];
  const d = Math.max(2, Math.round((2 * g.edges.length) / g.n));
  return [Math.atan(1 / Math.sqrt(d - 1)), Math.PI / 8];
}

export function interp(gammas, betas) {
  const ext = (vals) => {
    const p = vals.length, pad = [0, ...vals, 0];
    return Array.from({ length: p + 1 }, (_, k) => { const i = k + 1; return ((i - 1) / p) * pad[i - 1] + ((p - i + 1) / p) * pad[i]; });
  };
  return [...ext(gammas), ...ext(betas)];
}

// ---------------------------------------------------------- runs
// One run = one seed. Returns a record shaped like study_runs.py's.
const DEFAULT_CLASSICAL = { sweeps: 1000, min_temp: 0.1, reads: 5, chains: 8, steps: 50 };
export const TUNED = { // frozen study settings (results/study/tuning_choice.json)
  sa: { ...DEFAULT_CLASSICAL, max_temp: 5.0 },
  pt: { ...DEFAULT_CLASSICAL, max_temp: 2.0 },
  COBYLA: { rhobeg: 0.1 }, "NELDER-MEAD": { simplex_scale: 0.2 }, SPSA: { spsa_a: 0.08, spsa_c: 0.12 }, ADAM: { adam_lr: 0.05 },
};

function base(g, solver, seed, config, optimum) {
  return { instance: g.name, n: g.n, m: g.edges.length, family: g.family ?? null, solver, seed, config, optimum };
}

export function runClassical(g, solver, seed, optimum, cfg = {}) {
  const rng = makeRng(seed * 7919 + 17);
  const t0 = now();
  let res, config;
  if (solver === "sa" || solver === "pt") {
    config = { ...TUNED[solver], ...cfg };
    if (solver === "pt") delete config.steps;
    res = solver === "sa" ? simulatedAnnealing(g, rng, config) : parallelTempering(g, rng, config);
  } else if (solver === "random") { config = { budget: OUTPUT_SAMPLES }; res = randomCut(g, rng); }
  else if (solver === "local_search") { config = { budget: OUTPUT_SAMPLES }; res = localSearch(g, rng); }
  else if (solver === "gw") { config = { budget: OUTPUT_SAMPLES, sdp: "low-rank mixing method" }; res = goemansWilliamson(g, rng); }
  else throw new Error(`unknown solver ${solver}`);
  const seconds = (now() - t0) / 1000;
  const rec = base(g, solver, seed, config, optimum);
  Object.assign(rec, {
    success: res.best >= optimum - TOL, m2: res.mean / optimum, m3: res.best / optimum,
    seconds, best_bitstring: res.bitstring, finals: res.finals,
  });
  if (solver === "sa" || solver === "pt") rec.sweeps_total = config.sweeps * config.reads * config.chains;
  if (solver === "gw") rec.sdp_bound_ratio = res.sdp / optimum;
  return rec;
}

// QAOA chain p = 1..depth (INTERP between depths), like run_qaoa_chain.
export function runQaoaChain(g, seed, spec, table, onEval) {
  const { optimizer, depth = 1, start = "heuristic", budget = 100, noise = 0 } = spec;
  const options = { ...TUNED[optimizer], ...(spec.options || {}) };
  const rng = makeRng(seed * 7919 + 101);
  table = table || cutTable(g);
  const sim = new QAOA(g, table);
  const noisy = noise > 0 ? new NoisyQAOA(g, noise, table) : null;
  const optimum = sim.optimum;
  const records = [];
  let prev = null, cumulative = 0;
  for (let p = 1; p <= depth; p++) {
    let x0;
    if (prev) x0 = interp(prev.slice(0, p - 1), prev.slice(p - 1));
    else if (start === "heuristic") x0 = fixedAngleP1(g);
    else { const r = makeRng(seed * 31 + 1); x0 = [Math.PI * r(), (Math.PI / 2) * r()]; }
    const bounds = [...Array(p).fill([0, Math.PI]), ...Array(p).fill([0, Math.PI / 2])];
    const obj = (x) => {
      const v = noisy ? noisy.expected(x.slice(0, p), x.slice(p)) : sim.expected(x.slice(0, p), x.slice(p));
      onEval && onEval(p, v);
      return v;
    };
    const t0 = now();
    const res = optimise(optimizer, obj, x0, bounds, budget, options, rng);
    const seconds = (now() - t0) / 1000;
    cumulative += res.evaluations;
    prev = res.x;
    const gam = res.x.slice(0, p), bet = res.x.slice(p);
    let an;
    if (noisy) { // sample from the noisy state's diagonal
      noisy.expected(gam, bet);
      an = sampleFrom(noisy.probabilities(), table, optimum, OUTPUT_SAMPLES, rng, g.n);
      an.expected = res.value;
    } else an = sim.analyse(gam, bet, OUTPUT_SAMPLES, rng);
    const rec = base(g, "qaoa", seed, { optimizer, p, start, options, budget, ...(noise ? { noise } : {}) }, optimum);
    Object.assign(rec, {
      success: an.best_sampled_cut >= optimum - TOL,
      m2: res.value / optimum, m3: an.best_sampled_cut / optimum, p_optimal: an.p_optimal,
      evaluations: res.evaluations, cumulative_evaluations: cumulative, seconds,
      gammas: gam, betas: bet, history: res.history, best_bitstring: an.bitstring,
      distribution: an.distribution, start_used: p === 1 ? start : "interp",
    });
    records.push(rec);
  }
  return records;
}

function sampleFrom(probs, table, optimum, shots, rng, n) {
  const D = probs.length, cdf = new Float64Array(D);
  let acc = 0, popt = 0; const levels = new Map();
  for (let x = 0; x < D; x++) {
    acc += probs[x]; cdf[x] = acc;
    if (table[x] >= optimum - TOL) popt += probs[x];
    levels.set(table[x], (levels.get(table[x]) || 0) + probs[x]);
  }
  let best = -Infinity, bx = 0;
  for (let s = 0; s < shots; s++) {
    const u = rng() * acc; let lo = 0, hi = D - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
    if (table[lo] > best) { best = table[lo]; bx = lo; }
  }
  return { p_optimal: popt, best_sampled_cut: best, bitstring: bitsOf(bx, n),
    distribution: [...levels.entries()].sort((a, b) => a[0] - b[0]).filter((d) => d[1] > 1e-9) };
}

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
