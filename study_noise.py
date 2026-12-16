"""
Noise study (ANALYSIS_PLAN.md §8.1).

All four optimizers x depolarizing probability {0, 0.001, 0.005, 0.02} x
p in {1, 2} on the 20 eight-node benchmark graphs, seeds 100-102, 20
objective evaluations per depth, tuned start and optimizer settings.
Uses noisy_dm.NoisyQAOA, which reproduces noise_runner.py's HybridQ noise
model exactly (tests/test_noisy_dm.py). Output:
results/study/noise_runs.jsonl (resumable).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from loader import load_catalogue

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
RUNS = OUT / "noise_runs.jsonl"
CHOICE = OUT / "tuning_choice.json"
NOISE = (0.0, 0.001, 0.005, 0.02)
SEEDS = (100, 101, 102)
OPTIMIZERS = ("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")
BUDGET = 20


def graphs():
    return [g for g in load_catalogue(split="benchmark") if g.n == 8]


def task_list():
    return [{"instance": g.name, "seed": s, "optimizer": o, "noise": z}
            for g in graphs() for s in SEEDS for o in OPTIMIZERS for z in NOISE]


def key(t):
    return f"{t['instance']}|{t['seed']}|{t['optimizer']}|{t['noise']}"


_G = None
_CHOICE = None


def _init():
    global _G, _CHOICE
    _G = {g.name: g for g in graphs()}
    _CHOICE = json.loads(CHOICE.read_text())


def run_task(t):
    from noisy_dm import NoisyQAOA
    from optimizer_runner import interp_angles, run_optimizer
    from study_runs import optimum_of, stratum

    g = _G[t["instance"]]
    chosen = _CHOICE[f"qaoa_{t['optimizer']}"]["chosen"]["config"]
    model = NoisyQAOA(g, t["noise"])
    optimum = optimum_of(g)
    records, previous = [], None
    for p in (1, 2):
        kwargs = dict(graph=g, p=p, optimizer=t["optimizer"], seed=t["seed"] * 10 + p,
                      max_evaluations=BUDGET, objective=model.expected_cut,
                      optimizer_options=chosen["options"], backend="fast")
        if chosen["start"] == "heuristic" and p == 1:
            kwargs["initial_strategy"] = "fixed_angle"
        elif chosen["start"] == "heuristic":
            kwargs["initial_parameters"] = interp_angles(previous["best_gammas"], previous["best_betas"])
            kwargs["initial_label"] = "interp"
        else:
            kwargs["initial_strategy"] = "random"
        r = run_optimizer(**kwargs)
        previous = r
        records.append({
            "key": key(t), "instance": g.name, "n": g.n, "family": stratum(g),
            "optimizer": t["optimizer"], "noise": t["noise"], "seed": t["seed"], "p": p,
            "optimum": optimum, "expected_ratio": r["best_expected_cut"] / optimum,
            "evaluations": r["objective_evaluations"], "seconds": r["wall_runtime_seconds"],
            "start_used": r["initial_strategy"], "gammas": r["best_gammas"], "betas": r["best_betas"],
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    done = set()
    if RUNS.exists():
        done = {json.loads(l)["key"] for l in RUNS.read_text().splitlines() if l.strip()}
    tasks = [t for t in task_list() if key(t) not in done]
    print(f"noise tasks: {len(task_list())} total, {len(tasks)} to run", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool, RUNS.open("a") as ledger:
        for i, f in enumerate(as_completed([pool.submit(run_task, t) for t in tasks]), 1):
            for rec in f.result():
                ledger.write(json.dumps(rec) + "\n")
            ledger.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
    print("done:", RUNS)


if __name__ == "__main__":
    main()
