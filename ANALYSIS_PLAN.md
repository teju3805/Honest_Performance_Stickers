# Pre-registered analysis plan — Semester VIII benchmark

**Status:** fixed before any tuning or benchmark result was produced. The git commit that adds this file is the timestamp. Any later change is listed under *Deviations* at the end, with the reason; nothing is changed silently.

**Only result seen before this plan:** the timing test (`study_timing.py`, `results/study/timing.json`), which records run times only, not solution quality. The November pilot results (4 graphs, `results/experiments.csv`) were already public and are not reused.

---

## 1. Question

On the 280-instance Max-Cut dataset (8–20 nodes), how do noiseless QAOA (p = 1–3, four optimizers) and PySA's simulated annealing and parallel tempering compare when both sides get **equal, recorded tuning effort and an equal number of output samples** — and how much do the conclusions change when that fairness is removed?

## 2. Data

- **Tuning split** (140 instances, seeds 1001+): used only for tuning (§4) and for training the prediction model (§8.5).
- **Benchmark split** (140 instances, seeds 5001+): every reported comparison. Never used for any choice of settings.
- Exact optimum of every instance from `prepare_dataset.py` brute force; partitions in node order (December 2026 fix).

## 3. Solvers and the equal-output rule

Every solver run returns exactly **40 candidate cuts**:

| Solver | One run | Cost recorded |
|---|---|---|
| QAOA (fast statevector engine, HybridQ cross-check) | optimise angles with ≤ 100 objective evaluations per depth, then sample **40 shots** from the final state | evaluations, simulation seconds |
| SA (PySA Metropolis, geometric cooling) | 5 reads × 8 chains | sweeps, wall seconds |
| PT (PySA parallel tempering) | 5 reads × 8 replicas | sweeps, wall seconds |
| Random cut | 40 uniform random cuts | wall seconds |
| Local search | 40 random starts, one-flip hill climbing | wall seconds |
| Goemans–Williamson | SDP + 40 hyperplane roundings | wall seconds (SDP bound also recorded) |

**Success** of a run = the best of its 40 cuts equals the exact optimum. **Repeats:** 10 independent runs per (instance, configuration), seeds 100–109 (QAOA: independent random starts *and* independent shot samples).

QAOA depths are chained per (instance, optimizer, seed): p = 1 first, then p = 2 and p = 3 start from the INTERP extension of the previous depth's best angles if the tuned starting strategy is "heuristic", otherwise from fresh random angles. Evaluations are reported per depth and cumulatively.

## 4. Equal-effort tuning (tuning split only)

- **Tuning set:** 28 instances = for each size (8–20) and family (ER 0.25 / 0.5 / 0.75, 3-regular), the first tuning instance. Seeds 900 and 901.
- **Effort:** every tunable solver gets exactly **8 candidate configurations**, each run on all 28 instances × 2 seeds.
  - SA: sweeps ∈ {10, 50, 200, 1000} × max temperature ∈ {2, 5} (min 0.1; cooling steps = min(50, sweeps)).
  - PT: sweeps ∈ {10, 50, 200, 1000} × max temperature ∈ {2, 5}.
  - QAOA, separately for each optimizer, tuned at p = 2 (budget 100): starting strategy ∈ {random, heuristic (fixed-angle p = 1 then INTERP)} × 4 optimizer settings:
    - COBYLA `rhobeg` ∈ {0.05, 0.1, 0.2, 0.5}
    - Nelder–Mead initial simplex size ∈ {default, 0.05, 0.2, 0.5}
    - SPSA (a, c) ∈ {(0.08, 0.12), (0.2, 0.1), (0.4, 0.15), (0.8, 0.2)}
    - Adam learning rate ∈ {0.01, 0.025, 0.05, 0.1}
  - Baselines are not tuned (fixed as in §3).
- **Selection rule (same for all):** highest mean success probability; ties (within 0.01) broken by higher mean per-sample approximation ratio; then by lower mean cost (evaluations for QAOA, seconds for classical). The chosen configurations are frozen in `results/study/tuning_choice.json` before the benchmark run starts.

## 5. Metrics

- **M1 — success probability** per (instance, configuration): k/10, with a 95% Wilson interval.
- **M2 — per-sample quality:** QAOA expected cut ÷ optimum; SA/PT mean of the 40 final chain cuts ÷ optimum; baselines mean sample ÷ optimum.
- **M3 — best-of-40 ratio:** best of the 40 cuts ÷ optimum, averaged over runs.
- **M4 — TTS99** = R99(p̂) × mean seconds per run, with the interval from the Wilson bounds. Reported as wall-clock time for classical solvers and as *simulation* time for QAOA, which is not quantum hardware time (see §8.2).
- **QAOA extra:** exact probability of measuring an optimal cut (`p_optimal`).

## 6. Primary analyses (benchmark split)

**H1 — Fair comparison.** For the best QAOA configuration (highest mean M1 over the benchmark, chosen among the 12 optimizer × depth cells) versus SA and versus PT: paired Wilcoxon signed-rank test on per-instance M1 and on per-instance M2, two-sided, α = 0.05 with Holm correction over the four tests. Report the median difference and win/tie/loss counts.

**H2 — Verdict flip.** Protocol **L** ("literature-style"): the same QAOA runs, against an untuned classical default (*L-SA*: one chain, 10 sweeps at a fixed temperature of 1.0, PySA Metropolis; its output is the single best state PySA reports for that chain), compared on M2. Protocol **F** (fair): §6 H1. Report the per-instance QAOA − classical difference under L and under F; a **flip** is a change in sign of the median difference. The *fairness gap* = (median difference under L) − (median difference under F). Reported whatever its sign.

**H3 — Metric sensitivity.** Under protocol F, rank all solvers (12 QAOA cells, SA, PT, three baselines) by mean M1, mean M2 and mean M3; report Kendall's τ between the rankings and which solver ranks first under each metric.

**H4 — Depth.** For each optimizer, paired Wilcoxon on per-instance M2 between p = 1 and p = 3.

## 7. Figures and tables (fixed list)

1. Baseline ladder: mean M2 and M3 per solver, by graph size.
2. Performance profile (Dolan–Moré) on TTS99 across benchmark instances.
3. Data profile (Moré–Wild) for QAOA: share of instances reaching expected ratio ≥ 0.9 within each evaluation budget (from per-evaluation histories).
4. Verdict-flip figure: per-instance QAOA − classical difference under L and F.
5. Ranking table for H3.
6. Success probability vs size per solver with Wilson intervals.

## 8. Secondary analyses

1. **Noise study.** Four optimizers × noise probability {0, 0.001, 0.005, 0.02} × p ∈ {1, 2} on the 8-node benchmark graphs, 3 seeds, 20 evaluations, using a density-matrix simulator that reproduces HybridQ's `add_depolarizing_noise` model (global depolarizing channel after every gate on that gate's qubits) and is validated against HybridQ before use. Report expected ratio vs noise per optimizer and depth.
2. **Break-even hardware speed.** Optimistic hardware model after Bucher et al.: one CNOT layer = *t* seconds; a depth-p QAOA circuit has p × 2 × (max degree + 1) CNOT layers (all-to-all connectivity, no routing, no noise, no readout or reset time); 1,000 shots per objective evaluation during training plus 40 output shots; QAOA's hardware time-to-solution = (training shots + R99 × 40 shots) × circuit time. Report, per size, the CNOT-layer time *t\** at which this equals PT's measured TTS99, against Bucher's reference of 1 µs. Because every simplification favours QAOA, *t\** is an upper bound on the gate time QAOA would need.
3. **Large graphs (G-set).** Exact p = 1 QAOA expected cut (analytic formula, validated against the statevector simulator) on unweighted G-set graphs supplied by the team, against SA, PT and best-known values. If G-set files are not available, the same analysis is run on graphs generated with G-set's recipes and labelled "G-set-style".
4. **Real hardware (optional, run by the team).** Best simulated angles for a few 8-node benchmark graphs at p = 1–2 executed on an IBM Quantum device; fit one effective depolarizing rate *λ* such that hardware expected cut ≈ (1 − λ) × ideal + λ × (total weight / 2).
5. **Prediction model.** Train on tuning-split instances, test once on the benchmark split: predict QAOA's best expected ratio at each depth from graph features (size, edges, density, degree mean and spread, triangles, clustering, largest Laplacian eigenvalue, bipartiteness). Gradient-boosted trees vs a mean-value baseline; report test MAE and R², and permutation importance.

## 9. Sticker grade (fixed thresholds)

Each benchmark sticker carries a grade from the **point estimate of M1**:
A ≥ 0.95 · B ≥ 0.75 · C ≥ 0.50 · D ≥ 0.25 · E ≥ 0.05 · F > 0 · G = 0 (never found the optimum). The sticker also shows M2, M3, TTS99 with interval, cost and provenance.

## 10. What will not be claimed

No quantum advantage claim from simulation; simulator wall time is never presented as quantum time; tuning-split numbers are never reported as results.

## Deviations

Written after the tuning was frozen and while the benchmark was running; none of them was chosen after seeing a benchmark result.

1. **§8.2 break-even, which success rate goes into R99.** The plan did not say. The code uses the exact probability that a 40-shot repetition contains an optimal cut, q40 = 1 − (1 − p_optimal)⁴⁰, from the simulated state, and counts training once (cumulative evaluations up to the chosen depth × 1,000 shots). This favours QAOA (no re-training per repetition), consistent with the "every simplification favours QAOA" rule.
2. **§8.3 G-set classical effort (withdrawn).** A first run used reduced SA/PT effort above 1,000 nodes (200 sweeps, 1 read) to save time. It turned out to be fast enough, so the reported run uses the frozen tuned SA and PT settings from `tuning_choice.json` on every graph (1,000 sweeps, 5 reads × 8 chains, tuned temperatures), exactly as in the benchmark. No deviation remains.
3. **§8.5 prediction labels.** Labels and test values use the single best tuned optimizer (chosen on the tuning split by success, then per-sample ratio) and seeds 100–102 (3 seeds, not 10), to keep the labelling run under an hour. Labels are the best expected ratio per depth, so seed count only affects noise in the labels.
4. **§8.1 noise study implementation.** Runs on `noisy_dm.py`, a density-matrix simulator of the same noise model, validated against HybridQ's `add_depolarizing_noise` to ≤ 2 × 10⁻⁶ (`tests/test_semester8.py`), because HybridQ's density-matrix path takes about 4 s per evaluation.
5. **How often HybridQ cross-checks a benchmark run.** Every QAOA run's final angles are re-evaluated by an independent simulator path, and the run fails if the two disagree. On graphs of up to 12 nodes this was HybridQ for every run (all tuning runs, and the 12-node benchmark graphs); above 12 nodes the check was always the second fast engine. On some dense 10-node graphs HybridQ's pure-Python path took about 6 s per chain, which would have added about two hours. From the 10-node graphs onward, HybridQ checks the runs with seeds 100 and 105 (20%), and the other runs are checked by the second fast engine (C vs NumPy, tolerance 10⁻⁸). Each record's `validator` field says which check it passed. This changes no result; it only changes which independent path confirmed it.
6. **§6 H2, which metric protocol F uses.** §6 says protocol F is "§6 H1", which has two metrics, and protocol L is on M2. Comparing an M2 difference with an M1 difference mixes units, so the verdict flip and fairness gap are reported on **M2 for both protocols** (same metric), and the M1 comparison under F is reported next to it. Figure 4 shows M2 for all three columns. This was decided after the first look at the benchmark summary; both versions are in `summary.json` (`flip_vs_L`, `fairness_gap` on M1; `flip_vs_L_m2`, `fairness_gap_m2` on M2), and neither shows a flip.
