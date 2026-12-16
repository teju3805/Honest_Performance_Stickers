"""
Equal-effort tuning on the tuning split (ANALYSIS_PLAN.md §4).

Every tunable solver gets exactly 8 candidate configurations, each run on
the same 28 tuning instances x 2 seeds. The selection rule is the same for
all solvers. Output:
    results/study/tuning_runs.jsonl   every tuning run (resumable)
    results/study/tuning_choice.json  frozen choices used by the benchmark

Usage: python study_tuning.py [--workers 2]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from loader import load_catalogue

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
RUNS = OUT / "tuning_runs.jsonl"
CHOICE = OUT / "tuning_choice.json"
SEEDS = (900, 901)

CLASSICAL_GRID = [(s, t) for s in (10, 50, 200, 1000) for t in (2.0, 5.0)]
QAOA_SETTINGS = {
    "COBYLA": [{"rhobeg": v} for v in (0.05, 0.1, 0.2, 0.5)],
    "NELDER-MEAD": [{"simplex_scale": v} for v in (None, 0.05, 0.2, 0.5)],
    "SPSA": [{"spsa_a": a, "spsa_c": c} for a, c in ((0.08, 0.12), (0.2, 0.1), (0.4, 0.15), (0.8, 0.2))],
    "ADAM": [{"adam_lr": v} for v in (0.01, 0.025, 0.05, 0.1)],
}
STARTS = ("random", "heuristic")


def tuning_instances():
    picked = {}
    for g in load_catalogue(split="tuning"):
        from study_runs import stratum
        picked.setdefault((g.n, stratum(g)), g)
    graphs = [picked[k] for k in sorted(picked)]
    assert len(graphs) == 28, len(graphs)
    return graphs


def task_list():
    tasks = []
    for g in tuning_instances():
        for seed in SEEDS:
            for solver in ("sa", "pt"):
                for k, (sweeps, tmax) in enumerate(CLASSICAL_GRID):
                    tasks.append({"kind": "classical", "solver": solver, "cand": k,
                                  "sweeps": sweeps, "max_temp": tmax,
                                  "instance": g.name, "seed": seed})
            for opt, settings in QAOA_SETTINGS.items():
                for s_i, start in enumerate(STARTS):
                    for o_i, options in enumerate(settings):
                        tasks.append({"kind": "qaoa", "solver": f"qaoa_{opt}",
                                      "cand": s_i * 4 + o_i, "optimizer": opt,
                                      "start": start, "options": options,
                                      "instance": g.name, "seed": seed})
    return tasks


def key(task):
    return f"{task['solver']}|{task['cand']}|{task['instance']}|{task['seed']}"


_GRAPHS = None


def _init_worker():
    global _GRAPHS
    _GRAPHS = {g.name: g for g in load_catalogue(split="tuning")}
    from study_runs import run_classical_config
    g = next(iter(_GRAPHS.values()))
    for solver in ("sa", "pt"):  # compile PySA before anything is timed
        run_classical_config(g, solver, 0, 10, 2.0)


def run_task(task):
    from study_runs import run_classical_config, run_qaoa_chain
    g = _GRAPHS[task["instance"]]
    if task["kind"] == "classical":
        rec = run_classical_config(g, task["solver"], task["seed"], task["sweeps"], task["max_temp"])
    else:
        depths = (1, 2) if task["start"] == "heuristic" else (2,)
        recs = run_qaoa_chain(g, task["optimizer"], task["seed"], start=task["start"],
                              optimizer_options=task["options"], depths=depths)
        rec = recs[-1]
        rec["cumulative_evaluations"] = recs[-1]["cumulative_evaluations"]
        rec["solver"] = task["solver"]
    rec["candidate"] = task["cand"]
    rec["key"] = key(task)
    return rec


def select(records):
    """Same rule for every solver (§4)."""
    by = defaultdict(lambda: defaultdict(list))
    for r in records:
        by[r["solver"]][r["candidate"]].append(r)
    choice = {}
    for solver, cands in by.items():
        rows = []
        for cand, rs in cands.items():
            cost = np.mean([r.get("cumulative_evaluations", r["seconds"]) if solver.startswith("qaoa")
                            else r["seconds"] for r in rs])
            rows.append({
                "candidate": cand,
                "config": rs[0]["config"],
                "runs": len(rs),
                "success": float(np.mean([r["success"] for r in rs])),
                "m2": float(np.mean([r["m2"] for r in rs])),
                "cost": float(cost),
            })
        best_success = max(r["success"] for r in rows)
        tied = [r for r in rows if r["success"] >= best_success - 0.01]
        best_m2 = max(r["m2"] for r in tied)
        tied = [r for r in tied if r["m2"] >= best_m2 - 1e-12]
        winner = min(tied, key=lambda r: r["cost"])
        choice[solver] = {"chosen": winner, "candidates": sorted(rows, key=lambda r: r["candidate"])}
    return choice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    tasks = [t for t in task_list() if key(t) not in done]
    print(f"tuning tasks: {len(task_list())} total, {len(tasks)} to run", flush=True)

    # longest first, so the pool finishes evenly
    from study_runs import optimum_of  # noqa: F401
    tasks.sort(key=lambda t: -int(t["instance"].split("_n")[1].split("_")[0]))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool, \
            RUNS.open("a") as ledger:
        futures = [pool.submit(run_task, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            rec = future.result()
            ledger.write(json.dumps(rec) + "\n")
            ledger.flush()
            done[rec["key"]] = rec
            if i % 200 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    records = [r for r in done.values() if r["key"] in {key(t) for t in task_list()}]
    choice = select(records)
    CHOICE.write_text(json.dumps(choice, indent=2))
    for solver, c in sorted(choice.items()):
        w = c["chosen"]
        print(f"{solver:20s} -> candidate {w['candidate']} {w['config']} | success {w['success']:.3f} m2 {w['m2']:.3f} cost {w['cost']:.3g}")
    print("wrote", CHOICE)


if __name__ == "__main__":
    main()
