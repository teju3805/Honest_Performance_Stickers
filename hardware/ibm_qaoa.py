"""
Real-hardware check of the noise model (ANALYSIS_PLAN.md §8.4).

Runs the best simulated QAOA angles for a few 8-node benchmark graphs on an
IBM Quantum computer and fits one effective depolarizing rate lambda per
circuit from

    hardware expected cut = (1 - lambda) * ideal expected cut + lambda * (total weight / 2)

(lambda = 0: hardware matches the ideal simulation; lambda = 1: output is
uniformly random). Uses about 12 circuits x 4,000 shots, well inside the
free Open Plan allowance.

Steps
  1. python hardware/ibm_qaoa.py prepare
        picks graphs and angles from results/study/benchmark_runs.jsonl
        and writes hardware/jobs.json
  2. python hardware/ibm_qaoa.py check
        verifies the Qiskit circuits equal the project's simulator
  3. python hardware/ibm_qaoa.py run --fake
        dry run on a local noisy simulator of an IBM device (no account)
     python hardware/ibm_qaoa.py run --backend least_busy
        real run. Requires an IBM Quantum account saved ONCE on your own
        computer (never put the key in this repository):
            from qiskit_ibm_runtime import QiskitRuntimeService
            QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...")
  4. python hardware/ibm_qaoa.py analyse
        writes results/study/hardware_results.json

Bit order: Qiskit prints qubit 0 as the rightmost character; this project
writes node 0 first, so counts keys are reversed before scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import numpy as np  # noqa: E402

from fast_qaoa import MaxCutQAOA  # noqa: E402
from loader import cut_value, load_catalogue  # noqa: E402

JOBS = ROOT / "hardware" / "jobs.json"
RAW = ROOT / "hardware" / "hardware_counts.json"
OUT = ROOT / "results" / "study" / "hardware_results.json"
# A --fake run is a rehearsal on a local noisy simulator; it is kept out of
# results/study so it can never be mistaken for real hardware in the report.
FAKE_RAW = ROOT / "hardware" / "fake_counts.json"
FAKE_OUT = ROOT / "hardware" / "fake_results.json"
SHOTS = 4000


def qiskit_circuit(graph, gammas, betas, measure=True):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(graph.n)
    qc.h(range(graph.n))
    for gamma, beta in zip(gammas, betas):
        for u, v, w in graph.edges:      # same gate sequence as qaoa_depth_runner.py
            qc.cx(u, v)
            qc.rz(-gamma * w, v)
            qc.cx(u, v)
        for q in range(graph.n):
            qc.rx(2 * beta, q)
    if measure:
        qc.measure_all()
    return qc


def prepare(args):
    runs = ROOT / "results" / "study" / "benchmark_runs.jsonl"
    graphs = {g.name: g for g in load_catalogue(split="benchmark") if g.n == 8}
    chosen = {}
    if runs.exists():
        for line in runs.read_text().splitlines():
            r = json.loads(line)
            if (r["solver"] == "qaoa" and r["instance"] in graphs and r["config"]["p"] <= 2
                    and r["config"]["optimizer"] == args.optimizer):
                k = (r["instance"], r["config"]["p"])
                if k not in chosen or r["m2"] > chosen[k]["m2"]:
                    chosen[k] = r
    if not chosen:
        sys.exit("No benchmark QAOA runs found; run study_benchmark.py first.")
    names = sorted({k[0] for k in chosen})[: args.graphs]
    jobs = []
    for name in names:
        for p in (1, 2):
            r = chosen.get((name, p))
            if r:
                g = graphs[name]
                ideal = MaxCutQAOA(g).expected_cut(r["gammas"], r["betas"])
                jobs.append({"instance": name, "p": p, "gammas": r["gammas"], "betas": r["betas"],
                             "optimum": r["optimum"], "total_weight": g.total_weight,
                             "ideal_expected_cut": ideal, "edges": g.m})
    JOBS.write_text(json.dumps(jobs, indent=2))
    print(f"wrote {len(jobs)} circuits to {JOBS}")


def check(_args):
    from qiskit.quantum_info import Statevector
    graphs = {g.name: g for g in load_catalogue(split="benchmark")}
    worst = 0.0
    for job in json.loads(JOBS.read_text()):
        g = graphs[job["instance"]]
        sv = Statevector(qiskit_circuit(g, job["gammas"], job["betas"], measure=False))
        probs = sv.probabilities_dict()
        e_qiskit = sum(p * cut_value(g, key[::-1]) for key, p in probs.items())
        worst = max(worst, abs(e_qiskit - job["ideal_expected_cut"]))
    print(f"max |Qiskit expected cut - project simulator| = {worst:.2e}")
    if worst > 1e-8:
        sys.exit("Circuits do not match; do not run on hardware.")


def run(args):
    from qiskit import transpile
    graphs = {g.name: g for g in load_catalogue(split="benchmark")}
    jobs = json.loads(JOBS.read_text())
    circuits = [qiskit_circuit(graphs[j["instance"]], j["gammas"], j["betas"]) for j in jobs]
    if args.fake:
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeBrisbane
        backend = AerSimulator.from_backend(FakeBrisbane())
        name = "fake_brisbane (local noisy simulator)"
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        backend = (service.least_busy(operational=True, simulator=False)
                   if args.backend == "least_busy" else service.backend(args.backend))
        name = backend.name
    compiled = transpile(circuits, backend=backend, optimization_level=3, seed_transpiler=7)
    depths = [c.depth() for c in compiled]
    two_qubit = [sum(v for k, v in c.count_ops().items() if k in ("cx", "ecr", "cz")) for c in compiled]
    if args.fake:
        result = backend.run(compiled, shots=SHOTS, seed_simulator=11).result()
        counts = [result.get_counts(i) for i in range(len(compiled))]
        job_id = None
    else:
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
        job = sampler.run(compiled, shots=SHOTS)
        print("submitted job", job.job_id(), "on", name, "- waiting for results...")
        result = job.result()
        counts = [r.data.meas.get_counts() for r in result]
        job_id = job.job_id()
    raw_path = FAKE_RAW if args.fake else RAW
    raw_path.write_text(json.dumps({"backend": name, "job_id": job_id, "shots": SHOTS,
                               "transpiled_depth": depths, "two_qubit_gates": two_qubit,
                               "counts": counts}, indent=1))
    print("saved counts to", raw_path)


def analyse(args):
    graphs = {g.name: g for g in load_catalogue(split="benchmark")}
    jobs = json.loads(JOBS.read_text())
    raw = json.loads((FAKE_RAW if args.fake else RAW).read_text())
    rows = []
    for job, counts, depth, cx in zip(jobs, raw["counts"], raw["transpiled_depth"], raw["two_qubit_gates"]):
        g = graphs[job["instance"]]
        shots = sum(counts.values())
        cuts = {key: cut_value(g, key.replace(" ", "")[::-1]) for key in counts}
        e_hw = sum(counts[k] * cuts[k] for k in counts) / shots
        best = max(cuts.values())
        random_level = job["total_weight"] / 2
        lam = (job["ideal_expected_cut"] - e_hw) / (job["ideal_expected_cut"] - random_level)
        rows.append({**{k: job[k] for k in ("instance", "p", "optimum", "ideal_expected_cut")},
                     "hardware_expected_cut": e_hw,
                     "hardware_ratio": e_hw / job["optimum"],
                     "ideal_ratio": job["ideal_expected_cut"] / job["optimum"],
                     "random_ratio": random_level / job["optimum"],
                     "effective_lambda": lam,
                     "best_sampled_cut": best,
                     "found_optimum": best >= job["optimum"] - 1e-9,
                     "share_of_shots_optimal": sum(counts[k] for k in counts if cuts[k] >= job["optimum"] - 1e-9) / shots,
                     "transpiled_depth": depth, "two_qubit_gates": cx})
    summary = {"backend": raw["backend"], "job_id": raw["job_id"], "shots": raw["shots"],
               "real_hardware": not args.fake,
               "mean_lambda_by_p": {p: float(np.mean([r["effective_lambda"] for r in rows if r["p"] == p]))
                                    for p in sorted({r["p"] for r in rows})},
               "circuits": rows}
    out_path = FAKE_OUT if args.fake else OUT
    out_path.write_text(json.dumps(summary, indent=2))
    for r in rows:
        print(f"{r['instance']} p={r['p']}: ideal {r['ideal_ratio']:.3f}  hardware {r['hardware_ratio']:.3f}  "
              f"random {r['random_ratio']:.3f}  lambda {r['effective_lambda']:.2f}  "
              f"2q gates {r['two_qubit_gates']}  optimum found {r['found_optimum']}")
    print("wrote", out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--graphs", type=int, default=6)
    p.add_argument("--optimizer", default="COBYLA")
    p.set_defaults(func=prepare)
    sub.add_parser("check").set_defaults(func=check)
    r = sub.add_parser("run")
    r.add_argument("--fake", action="store_true")
    r.add_argument("--backend", default="least_busy")
    r.set_defaults(func=run)
    a = sub.add_parser("analyse")
    a.add_argument("--fake", action="store_true", help="analyse the rehearsal run")
    a.set_defaults(func=analyse)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
