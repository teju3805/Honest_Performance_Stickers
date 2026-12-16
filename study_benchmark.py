"""
Benchmark grid on the benchmark split (ANALYSIS_PLAN.md §3, §6).

Reads the frozen tuning choices (results/study/tuning_choice.json) and
runs, on all 140 benchmark instances with seeds 100-109:
  - QAOA, four optimizers, depths 1-3 chained, tuned start and settings
  - SA and PT with their tuned settings
  - the protocol-L classical default (l_sa)
  - random cut, local search, Goemans-Williamson
Output: results/study/benchmark_runs.jsonl (resumable; one line per record).

Usage: python study_benchmark.py [--workers 2] [--max-nodes 20]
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
RUNS = OUT / "benchmark_runs.jsonl"
CHOICE = OUT / "tuning_choice.json"
SEEDS = tuple(range(100, 110))
OPTIMIZERS = ("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")


def load_choice():
    if not CHOICE.exists():
        raise SystemExit("Run study_tuning.py first: tuning_choice.json is missing.")
    return json.loads(CHOICE.read_text())


def task_list(max_nodes=20):
    tasks = []
    for g in load_catalogue(split="benchmark"):
        if g.n > max_nodes:
            continue
        for seed in SEEDS:
            tasks.append({"kind": "classical", "instance": g.name, "n": g.n, "seed": seed})
            for opt in OPTIMIZERS:
                tasks.append({"kind": "qaoa", "instance": g.name, "n": g.n, "seed": seed, "optimizer": opt})
    return tasks


def key(task):
    return f"{task['kind']}|{task.get('optimizer', '-')}|{task['instance']}|{task['seed']}"


_GRAPHS = None
_CHOICE = None


def _init_worker():
    global _GRAPHS, _CHOICE
    _GRAPHS = {g.name: g for g in load_catalogue(split="benchmark")}
    _CHOICE = load_choice()
    from study_runs import run_classical_config, run_literature_sa
    g = next(iter(_GRAPHS.values()))
    run_classical_config(g, "sa", 0, 10, 2.0)
    run_classical_config(g, "pt", 0, 10, 2.0)
    run_literature_sa(g, 0)


def run_task(task):
    from study_runs import (run_baseline_config, run_classical_config,
                            run_literature_sa, run_qaoa_chain)
    g = _GRAPHS[task["instance"]]
    seed = task["seed"]
    if task["kind"] == "qaoa":
        chosen = _CHOICE[f"qaoa_{task['optimizer']}"]["chosen"]["config"]
        records = run_qaoa_chain(g, task["optimizer"], seed, start=chosen["start"],
                                 optimizer_options=chosen["options"])
    else:
        records = []
        for solver in ("sa", "pt"):
            cfg = _CHOICE[solver]["chosen"]["config"]
            records.append(run_classical_config(g, solver, seed, cfg["sweeps"], cfg["max_temp"],
                                                cfg.get("min_temp", 0.1)))
        records.append(run_literature_sa(g, seed))
        for name in ("random", "local_search", "gw"):
            records.append(run_baseline_config(g, name, seed))
    for r in records:
        r["task"] = key(task)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=20)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    load_choice()
    done = set()
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["task"])
    all_tasks = task_list(args.max_nodes)
    tasks = [t for t in all_tasks if key(t) not in done]
    print(f"benchmark tasks: {len(all_tasks)} total, {len(tasks)} to run", flush=True)
    tasks.sort(key=lambda t: -t["n"])

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool, \
            RUNS.open("a") as ledger:
        futures = [pool.submit(run_task, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            for rec in future.result():
                ledger.write(json.dumps(rec) + "\n")
            ledger.flush()
            if i % 250 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
    print("done:", RUNS)


if __name__ == "__main__":
    main()
