"""
One-run functions for the Semester VIII study (ANALYSIS_PLAN.md).

Every function returns small JSON-serialisable records with the metrics
of §5: success (best of 40 equals the optimum), per-sample ratio (M2),
best-of-40 ratio (M3), cost and run time. Used by study_tuning.py and
study_benchmark.py so tuning and benchmark measure things identically.
"""

from __future__ import annotations

import time

import numpy as np

from baselines import run_baseline
from classical_runner import run_classical
from optimizer_runner import interp_angles, run_optimizer

OUTPUT_SAMPLES = 40          # cuts returned by every solver run (§3)
QAOA_BUDGET = 100            # objective evaluations per depth (§3)
HISTORY_BUDGETS = (5, 10, 20, 30, 50, 75, 100)
TOL = 1e-9


def optimum_of(graph) -> float:
    if "optimum" in graph.meta:
        return float(graph.meta["optimum"])
    from metrics import exact_maxcut
    return float(exact_maxcut(graph)["optimum"])


def stratum(graph) -> str:
    """Family label used for tables: er25 / er50 / er75 / reg3."""
    name = graph.name
    if name.startswith("reg3"):
        return "reg3"
    for tag in ("p25", "p50", "p75"):
        if f"_{tag}_" in name:
            return "er" + tag[1:]
    return graph.meta.get("family", "other")


def _base(graph, solver, seed, config):
    return {
        "instance": graph.name,
        "n": graph.n,
        "m": graph.m,
        "family": stratum(graph),
        "solver": solver,
        "seed": int(seed),
        "config": config,
    }


def running_best_at(history, budgets=HISTORY_BUDGETS):
    """Best expected cut seen within the first b evaluations, for each b."""
    best, out = -np.inf, {}
    values = list(history)
    for b in budgets:
        if values[:b]:
            best = max(values[:b])
        out[str(b)] = float(best) if np.isfinite(best) else None
    return out


# ---------------------------------------------------------------- QAOA
# HybridQ cross-checks every run on graphs of up to 12 nodes when this is
# None. Set to a set of seeds to cross-check only those runs with HybridQ and
# the rest with the second fast engine (see ANALYSIS_PLAN.md, Deviations 5).
HYBRIDQ_CHECK_SEEDS = {100, 105, 900, 901}


def run_qaoa_chain(graph, optimizer, seed, start="random", optimizer_options=None,
                   budget=QAOA_BUDGET, depths=(1, 2, 3), shots=OUTPUT_SAMPLES,
                   noise=0.0, keep_history=False):
    """
    Depths are chained (§3): p = 1 starts from the tuned starting strategy;
    with start="heuristic" (fixed-angle p = 1, then INTERP) each next depth
    starts from the INTERP extension of the previous depth's best angles,
    with start="random" every depth starts from fresh seeded random angles.

    noise > 0 (used by the app, not the benchmark) optimises the noisy
    density-matrix objective of noisy_dm.py and samples the 40 output cuts
    from the noisy state. keep_history adds the per-evaluation values.
    """
    from fast_qaoa import MaxCutQAOA
    optimum = optimum_of(graph)
    simulator = MaxCutQAOA(graph)
    noisy = None
    if noise:
        from noisy_dm import NoisyQAOA
        noisy = NoisyQAOA(graph, float(noise))
    records, cumulative, previous = [], 0, None
    for p in depths:
        kwargs = dict(graph=graph, p=p, optimizer=optimizer, seed=int(seed) * 10 + p,
                      simulator=simulator,
                      max_evaluations=budget, backend="fast", shots=shots,
                      optimizer_options=optimizer_options,
                      hybridq_check=(None if HYBRIDQ_CHECK_SEEDS is None
                                     else int(seed) in HYBRIDQ_CHECK_SEEDS))
        if noisy is not None:
            kwargs["objective"] = noisy.expected_cut
        if start == "heuristic" and p == 1:
            kwargs["initial_strategy"] = "fixed_angle"
        elif start == "heuristic" and previous is not None:
            kwargs["initial_parameters"] = interp_angles(previous["best_gammas"], previous["best_betas"])
            kwargs["initial_label"] = "interp"
        else:
            kwargs["initial_strategy"] = "random"

        result = run_optimizer(**kwargs)
        previous = result
        cumulative += result["objective_evaluations"]
        best_cut = result["best_sampled_cut"]
        best_bits = result.get("best_sampled_bitstring")
        p_optimal = result["p_optimal"]
        if noisy is not None:
            best_cut, best_bits, p_optimal = _sample_noisy(noisy, result, shots, int(seed) * 10 + p + 7919)
        config = {"optimizer": optimizer, "p": p, "start": start,
                  "options": optimizer_options or {}, "budget": budget}
        if noise:
            config["noise"] = float(noise)
        rec = _base(graph, "qaoa", seed, config)
        rec.update({
            "optimum": optimum,
            "success": bool(best_cut >= optimum - TOL),
            "m2": result["best_expected_cut"] / optimum,
            "m3": best_cut / optimum,
            "p_optimal": p_optimal,
            "best_bitstring": best_bits,
            "evaluations": result["objective_evaluations"],
            "cumulative_evaluations": cumulative,
            "seconds": result["wall_runtime_seconds"],
            "start_used": result["initial_strategy"],
            "gammas": result["best_gammas"],
            "betas": result["best_betas"],
            "best_at_budget": {k: (v / optimum if v is not None else None)
                               for k, v in running_best_at(result["history"]).items()},
            "validator": result["validator"],
        })
        if keep_history:
            rec["history"] = [float(v) for v in result["history"]]
        records.append(rec)
    return records


def _sample_noisy(model, result, shots, seed):
    """Best of `shots` cuts sampled from the noisy final state, and P(optimal)."""
    rho = model.density_matrix(np.atleast_1d(result["best_gammas"]), np.atleast_1d(result["best_betas"]))
    probs = np.clip(np.real(np.diag(rho)), 0, None)
    probs = probs / probs.sum()
    cuts = model.cuts
    idx = np.random.default_rng(seed).choice(len(probs), size=shots, p=probs)
    best = int(idx[np.argmax(cuts[idx])])
    bits = "".join(str((best >> (model.n - 1 - u)) & 1) for u in range(model.n))
    p_opt = float(probs[cuts >= model.optimum - TOL].sum())
    return float(cuts[best]), bits, p_opt


# ---------------------------------------------------------- classical
def run_classical_config(graph, solver, seed, sweeps, max_temp, min_temp=0.1,
                         reads=5, chains=8):
    optimum = optimum_of(graph)
    config = {"sweeps": sweeps, "max_temp": max_temp, "min_temp": min_temp,
              "reads": reads, "chains": chains}
    kwargs = dict(solver_type=solver, seed=int(seed), num_sweeps=int(sweeps),
                  num_reads=reads, num_replicas=chains,
                  min_temp=min_temp, max_temp=max_temp)
    if solver == "sa":
        kwargs.update(sa_schedule="geometric", num_temperature_steps=min(50, int(sweeps)))
        config["steps"] = min(50, int(sweeps))
    start = time.perf_counter()
    result = run_classical(graph, **kwargs)
    seconds = time.perf_counter() - start
    finals = [r["cut"] for r in result["replica_results"]]
    if len(finals) != reads * chains:
        raise RuntimeError(f"expected {reads * chains} chain outputs, got {len(finals)}")
    rec = _base(graph, solver, seed, config)
    rec.update({
        "optimum": optimum,
        "success": bool(result["best_cut"] >= optimum - TOL),
        "m2": float(np.mean(finals)) / optimum,
        "m3": float(result["best_cut"]) / optimum,
        "seconds": seconds,
        "sweeps_total": int(sweeps) * reads * chains,
        "best_bitstring": result["best_result"].get("state"),
    })
    return rec


def run_literature_sa(graph, seed):
    """Protocol L classical default (§6 H2): one chain, 10 sweeps, T = 1.0."""
    optimum = optimum_of(graph)
    start = time.perf_counter()
    result = run_classical(graph, solver_type="sa", sa_schedule="fixed", seed=int(seed),
                           num_sweeps=10, num_reads=1, num_replicas=1,
                           min_temp=1.0, max_temp=1.0)
    seconds = time.perf_counter() - start
    rec = _base(graph, "l_sa", seed, {"sweeps": 10, "chains": 1, "temperature": 1.0})
    rec.update({
        "optimum": optimum,
        "success": bool(result["best_cut"] >= optimum - TOL),
        "m2": float(result["best_cut"]) / optimum,
        "m3": float(result["best_cut"]) / optimum,
        "seconds": seconds,
    })
    return rec


def run_baseline_config(graph, name, seed):
    optimum = optimum_of(graph)
    result = run_baseline(graph, name, seed=int(seed), budget=OUTPUT_SAMPLES)
    mean = result.get("mean_cut", result.get("mean_rounded_cut"))
    rec = _base(graph, name, seed, {"budget": OUTPUT_SAMPLES})
    rec.update({
        "optimum": optimum,
        "success": bool(result["best_cut"] >= optimum - TOL),
        "m2": (mean / optimum) if mean is not None else None,
        "m3": result["best_cut"] / optimum,
        "seconds": result["wall_runtime_seconds"],
        "best_bitstring": result.get("best_bitstring"),
    })
    if name == "gw":
        rec["sdp_bound_ratio"] = result["sdp_bound"] / optimum
    return rec
