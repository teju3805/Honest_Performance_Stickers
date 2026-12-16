"""
Timing test for the Semester VIII study (run before the analysis plan).

Measures, on one benchmark graph per size, the cost of one QAOA
evaluation (fast engine, p = 1..3), one SA and one PT run, the three
baselines, and one noisy HybridQ density-matrix run. Writes
results/study/timing.json. No solution quality is recorded here, so the
timing test cannot bias the pre-registered analysis.
"""

import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from loader import load_catalogue
from fast_qaoa import MaxCutQAOA, available_engine
from classical_runner import run_classical
from baselines import run_baseline

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))


def best_time(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    graphs = {}
    for g in load_catalogue(split="benchmark"):
        if g.name.startswith("er_") and "p50" in g.name:
            graphs.setdefault(g.n, g)

    rows = []
    for n in sorted(graphs):
        g = graphs[n]
        q = MaxCutQAOA(g)
        row = {"n": n, "instance": g.name, "edges": g.m}
        for p in (1, 2, 3):
            angles = np.full(p, 0.4), np.full(p, 0.3)
            q.expected_cut(*angles)
            row[f"qaoa_eval_ms_p{p}"] = 1000 * best_time(lambda: q.expected_cut(*angles), 5)
        for solver in ("sa", "pt"):
            run_classical(g, solver_type=solver, seed=1, num_sweeps=1000)
            row[f"{solver}_run_s_1000_sweeps"] = best_time(
                lambda: run_classical(g, solver_type=solver, seed=1, num_sweeps=1000), 2)
        for name in ("random", "local_search", "gw"):
            row[f"{name}_run_s"] = best_time(lambda: run_baseline(g, name, seed=1), 2)
        rows.append(row)
        print(row, flush=True)

    noisy = []
    try:
        from noise_runner import optimize_noisy_qaoa
        for n in (8, 10):
            g = graphs[n]
            start = time.perf_counter()
            optimize_noisy_qaoa(g, p=1, noise_probability=0.005, optimizer="COBYLA",
                                seed=1, max_evaluations=4)
            noisy.append({"n": n, "instance": g.name,
                          "seconds_per_evaluation_p1": (time.perf_counter() - start) / 5})
            print(noisy[-1], flush=True)
    except Exception as error:  # noise timing is informative only
        noisy.append({"error": str(error)})

    result = {
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "qaoa_engine": available_engine()},
        "rows": rows,
        "noisy_hybridq": noisy,
    }
    (OUT / "timing.json").write_text(json.dumps(result, indent=2))
    print("wrote", OUT / "timing.json")


if __name__ == "__main__":
    main()
