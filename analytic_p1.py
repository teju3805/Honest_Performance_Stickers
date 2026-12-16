"""
Exact p = 1 QAOA expected cut for unweighted Max-Cut on graphs of any size.

For QAOA depth 1 the expectation of each edge term depends only on the two
endpoint degrees and the number of triangles through the edge (Wang,
Hadfield, Jiang and Rieffel, "Quantum approximate optimization algorithm
for MaxCut: A fermionic view", Phys. Rev. A 97, 022304, 2018):

    <C_uv> = 1/2 + 1/4 sin(4b) sin(g) (cos^d g + cos^e g)
                 - 1/4 sin^2(2b) cos^(d+e-2f) g (1 - cos^f 2g)

with d = deg(u) - 1, e = deg(v) - 1 and f = triangles containing (u, v).
Same angle convention as qaoa_depth_runner.py and fast_qaoa.py
(exp(-i g C), then exp(-i b sum X)); tests/test_analytic_p1.py checks the
formula against the statevector simulator.

No statevector is needed, so p = 1 QAOA can be scored on the 800+ node
G-set graphs that are far beyond any simulator. Unweighted graphs only.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import minimize

from loader import Graph


def edge_statistics(graph: Graph):
    """(d, e, f) counts for every edge, grouped: returns Counter of triples."""
    if graph.weighted:
        raise ValueError("The p = 1 formula here is for unweighted graphs only.")
    neighbours = [set() for _ in range(graph.n)]
    for u, v, _ in graph.edges:
        neighbours[u].add(v)
        neighbours[v].add(u)
    triples = Counter()
    for u, v, _ in graph.edges:
        d, e = len(neighbours[u]) - 1, len(neighbours[v]) - 1
        if d > e:
            d, e = e, d
        f = len(neighbours[u] & neighbours[v])
        triples[(d, e, f)] += 1
    return triples


class AnalyticP1:
    """Exact p = 1 expected cut, evaluated from edge statistics."""

    def __init__(self, graph: Graph):
        self.graph = graph
        triples = edge_statistics(graph)
        keys = np.array(list(triples.keys()), dtype=float).reshape(-1, 3)
        self.d, self.e, self.f = keys.T
        self.count = np.array(list(triples.values()), dtype=float)
        self.distinct_edge_types = len(self.count)

    def expected_cut(self, gamma: float, beta: float) -> float:
        cg, c2g = np.cos(gamma), np.cos(2 * gamma)
        term1 = 0.25 * np.sin(4 * beta) * np.sin(gamma) * (cg ** self.d + cg ** self.e)
        term2 = 0.25 * np.sin(2 * beta) ** 2 * cg ** (self.d + self.e - 2 * self.f) * (1 - c2g ** self.f)
        return float(self.count @ (0.5 + term1 - term2))

    def optimise(self, grid: int = 64) -> dict:
        """Grid search then Nelder-Mead refinement over gamma in [0, pi], beta in [0, pi/2]."""
        gammas = np.linspace(0, np.pi, grid + 1)
        betas = np.linspace(0, np.pi / 2, grid // 2 + 1)
        values = np.array([[self.expected_cut(g, b) for b in betas] for g in gammas])
        i, j = np.unravel_index(values.argmax(), values.shape)

        result = minimize(
            lambda x: -self.expected_cut(x[0], x[1]),
            x0=[gammas[i], betas[j]],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000},
        )
        gamma, beta = result.x
        best = self.expected_cut(gamma, beta)
        if best < values.max():
            gamma, beta, best = gammas[i], betas[j], float(values.max())
        return {
            "gamma": float(gamma),
            "beta": float(beta),
            "expected_cut": float(best),
            "edges": self.graph.m,
            "expected_fraction_of_edges": float(best) / self.graph.m if self.graph.m else None,
            "distinct_edge_types": self.distinct_edge_types,
        }
