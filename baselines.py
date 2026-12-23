"""
Baseline ladder for Max-Cut.

Places QAOA and the PySA solvers on a scale of simple, well-understood
methods:

    random cut  <  greedy local search  <  Goemans-Williamson  <  SA / PT  <  exact

random_cut          best of `samples` uniformly random cuts (a random cut
                    cuts half the total weight on average)
local_search        random start, then flip single nodes while that raises
                    the cut (one-flip local optimum); best of `restarts`
goemans_williamson  semidefinite relaxation + random-hyperplane rounding
                    (Goemans and Williamson, J. ACM 42(6), 1995). The SDP
                    value is also an upper bound on the optimum.

Every result is re-scored with loader.cut_value, like the other runners.
"""

from __future__ import annotations

import time

import numpy as np

from loader import Graph, cut_value

BASELINES = ("random", "local_search", "gw")


def _adjacency(graph: Graph) -> np.ndarray:
    weights = np.zeros((graph.n, graph.n))
    for u, v, w in graph.edges:
        weights[u, v] += w
        weights[v, u] += w
    return weights


def _cut_of_spins(weights: np.ndarray, spins: np.ndarray) -> float:
    """Cut value for +/-1 spins: sum_{i<j} w_ij (1 - s_i s_j) / 2."""
    return float(0.25 * (weights.sum() - spins @ weights @ spins))


def _bitstring(spins: np.ndarray) -> str:
    return "".join("1" if s < 0 else "0" for s in spins)


def _finish(graph, name, spins, start, extra=None):
    bitstring = _bitstring(spins)
    cut = cut_value(graph, bitstring)
    result = {
        "solver": name,
        "best_cut": float(cut),
        "best_bitstring": bitstring,
        "wall_runtime_seconds": time.perf_counter() - start,
        "validation_passed": True,
    }
    if extra:
        result.update(extra)
    return result


def random_cut(graph: Graph, samples: int = 40, seed: int = 0) -> dict:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    weights = _adjacency(graph)
    spins = rng.choice([-1.0, 1.0], size=(samples, graph.n))
    cuts = 0.25 * (weights.sum() - np.einsum("ki,ij,kj->k", spins, weights, spins))
    best = spins[int(np.argmax(cuts))]
    return _finish(graph, "random", best, start, {
        "samples": samples,
        "mean_cut": float(cuts.mean()),
    })


def local_search(graph: Graph, restarts: int = 40, seed: int = 0) -> dict:
    """One-flip hill climbing from random starts (steepest ascent)."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    weights = _adjacency(graph)
    best_spins, best_cut = None, -np.inf
    flips_total = 0
    local_optima = []
    for _ in range(restarts):
        spins = rng.choice([-1.0, 1.0], size=graph.n)
        while True:
            # gain of flipping node i: s_i * sum_j w_ij s_j
            gains = spins * (weights @ spins)
            i = int(np.argmax(gains))
            if gains[i] <= 1e-12:
                break
            spins[i] = -spins[i]
            flips_total += 1
        cut = _cut_of_spins(weights, spins)
        local_optima.append(cut)
        if cut > best_cut:
            best_cut, best_spins = cut, spins.copy()
    return _finish(graph, "local_search", best_spins, start, {
        "restarts": restarts,
        "flips": flips_total,
        "mean_cut": float(np.mean(local_optima)),
    })


def _sdp_clarabel(weights):
    """The same Max-Cut SDP given straight to Clarabel, the solver CVXPY uses here."""
    import clarabel
    from scipy import sparse

    n = len(weights)
    cols, rows = np.tril_indices(n)          # upper triangle, column by column
    m = len(rows)
    diagonal = rows == cols
    cost = np.where(diagonal, 0.25, 0.5 / np.sqrt(2)) * weights[rows, cols]
    pick = sparse.csc_matrix((np.ones(n), (np.arange(n), np.flatnonzero(diagonal))), shape=(n, m))
    A = sparse.vstack([pick, -sparse.identity(m)], format="csc")
    b = np.concatenate([np.ones(n), np.zeros(m)])
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(sparse.csc_matrix((m, m)), cost, A, b,
                                      [clarabel.ZeroConeT(n), clarabel.PSDTriangleConeT(n)], settings).solve()
    status = str(solution.status)
    if "Solved" not in status:
        raise RuntimeError(f"SDP failed: {status}")
    x = np.asarray(solution.x)
    gram = np.zeros((n, n))
    gram[rows, cols] = np.where(diagonal, x, x / np.sqrt(2))
    gram = gram + gram.T - np.diag(np.diag(gram))
    return gram, float(0.25 * weights.sum() - cost @ x), status


def goemans_williamson(graph: Graph, rounds: int = 40, seed: int = 0,
                       solver: str | None = None) -> dict:
    """SDP relaxation + random hyperplane rounding. Returns the SDP bound too."""
    start = time.perf_counter()
    weights = _adjacency(graph)
    n = graph.n
    try:
        import cvxpy as cp
    except ImportError:  # the web deployment leaves CVXPY out to stay small
        gram, bound, status = _sdp_clarabel(weights)
    else:
        X = cp.Variable((n, n), PSD=True)
        objective = cp.Maximize(0.25 * cp.sum(cp.multiply(weights, 1 - X)))
        problem = cp.Problem(objective, [cp.diag(X) == 1])
        problem.solve(solver=solver or ("CLARABEL" if n <= 300 else "SCS"))
        if X.value is None:
            raise RuntimeError(f"SDP failed: {problem.status}")
        gram, bound, status = X.value, float(problem.value), problem.status
    sdp_seconds = time.perf_counter() - start

    eigenvalues, eigenvectors = np.linalg.eigh((gram + gram.T) / 2)
    vectors = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))
    rng = np.random.default_rng(seed)
    planes = rng.standard_normal((rounds, n))
    spins_all = np.sign(planes @ vectors.T)
    spins_all[spins_all == 0] = 1.0
    cuts = 0.25 * (weights.sum() - np.einsum("ki,ij,kj->k", spins_all, weights, spins_all))
    best = spins_all[int(np.argmax(cuts))]
    return _finish(graph, "gw", best, start, {
        "rounds": rounds,
        "sdp_bound": bound,
        "sdp_status": status,
        "sdp_seconds": sdp_seconds,
        "mean_rounded_cut": float(cuts.mean()),
    })


def run_baseline(graph: Graph, name: str, seed: int = 0, budget: int = 40) -> dict:
    if name == "random":
        return random_cut(graph, samples=budget, seed=seed)
    if name == "local_search":
        return local_search(graph, restarts=budget, seed=seed)
    if name == "gw":
        return goemans_williamson(graph, rounds=budget, seed=seed)
    raise ValueError(f"Unknown baseline {name}; choose from {BASELINES}")
