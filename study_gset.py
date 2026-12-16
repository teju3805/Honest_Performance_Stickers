"""
Large-graph analysis (ANALYSIS_PLAN.md §8.3): exact p = 1 QAOA on graphs far
beyond any simulator, against PySA SA / PT on the same graphs.

Sources, in order:
  1. Real G-set files placed in gset/ (G1, G14, ... as downloaded from
     https://web.stanford.edu/~yyye/yyye/Gset/). Best-known values are read
     from gset/best_known.csv if the team fills it in from the literature.
  2. Otherwise, "G-set-style" graphs generated here with the published
     G-set sizes and edge counts (labelled as such everywhere).

For every unweighted graph: optimal p = 1 angles and expected cut from
analytic_p1.AnalyticP1 (exact), then SA and PT (best of 5 reads x 8
chains) for comparison. Output: results/study/gset_results.json.
"""

import os

os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import argparse
import csv
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np

from analytic_p1 import AnalyticP1
from classical_runner import run_classical
from loader import from_networkx, load_gset

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
GSET_DIR = Path("gset")

# (label, nodes, edges, recipe) — sizes and edge counts of the original G-set graphs
STYLE = [
    ("G1-style",  800, 19176, "random"),
    ("G14-style", 800,  4694, "planar-union"),
    ("G22-style", 2000, 19990, "random"),
    ("G43-style", 1000,  9990, "random"),
    ("G48-style", 3000,  6000, "torus"),
    ("G55-style", 5000, 12498, "random"),
]


def make_style(label, n, m, recipe, seed=2026):
    rng = np.random.default_rng(seed)
    if recipe == "random":
        g = nx.gnm_random_graph(n, m, seed=seed)
    elif recipe == "torus":
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(50, 60, periodic=True))
    elif recipe == "planar-union":
        from scipy.spatial import Delaunay
        g = nx.Graph()
        g.add_nodes_from(range(n))
        while g.number_of_edges() < m:
            tri = Delaunay(rng.random((n, 2)))
            perm = rng.permutation(n)
            for simplex in tri.simplices:
                for a, b in ((0, 1), (1, 2), (0, 2)):
                    if g.number_of_edges() >= m:
                        break
                    g.add_edge(int(perm[simplex[a]]), int(perm[simplex[b]]))
    else:
        raise ValueError(recipe)
    graph = from_networkx(g, name=label)
    graph.meta["source"] = "generated (G-set-style)"
    return graph


def load_sources():
    best_known = {}
    if (GSET_DIR / "best_known.csv").exists():
        with open(GSET_DIR / "best_known.csv") as f:
            for row in csv.DictReader(f):
                if row.get("best_known"):
                    best_known[row["name"].strip()] = float(row["best_known"])
    real = sorted(p for p in GSET_DIR.glob("G*") if p.is_file() and p.suffix in ("", ".txt"))
    if real:
        graphs = []
        for path in real:
            g = load_gset(str(path))
            g.name = path.stem
            g.meta["source"] = "G-set"
            graphs.append(g)
        return graphs, best_known
    return [make_style(*row) for row in STYLE], {}


def tuned(solver):
    """The frozen tuned configuration (results/study/tuning_choice.json)."""
    path = Path(__file__).resolve().parent / "results" / "study" / "tuning_choice.json"
    if path.exists():
        return json.loads(path.read_text())[solver]["chosen"]["config"]
    return {"sweeps": 1000, "max_temp": 5.0, "min_temp": 0.1, "reads": 5, "chains": 8, "steps": 50}


def classical(graph, solver, sweeps=None, seed=1):
    """Same tuned settings and effort as the benchmark on every graph."""
    c = tuned(solver)
    sweeps = sweeps or c["sweeps"]
    start = time.perf_counter()
    r = run_classical(graph, solver_type=solver, seed=seed, num_sweeps=sweeps,
                      num_reads=c["reads"], num_replicas=c["chains"],
                      min_temp=c["min_temp"], max_temp=c["max_temp"],
                      num_temperature_steps=min(c.get("steps", 50), sweeps))
    return {"best_cut": float(r["best_cut"]), "seconds": time.perf_counter() - start,
            "sweeps": sweeps, "reads": c["reads"], "chains": c["chains"],
            "max_temp": c["max_temp"], "min_temp": c["min_temp"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweeps", type=int, default=None, help="default: tuned value")
    parser.add_argument("--skip-classical", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    graphs, best_known = load_sources()
    rows = []
    for g in graphs:
        row = {"name": g.name, "source": g.meta.get("source"), "n": g.n, "m": g.m,
               "weighted": g.weighted}
        if g.weighted:
            row["note"] = "weighted graph: the p = 1 formula used here covers unweighted graphs only"
            rows.append(row)
            print(row, flush=True)
            continue
        t = time.perf_counter()
        qaoa = AnalyticP1(g).optimise()
        qaoa["seconds"] = time.perf_counter() - t
        row["qaoa_p1"] = qaoa
        if not args.skip_classical:
            row["sa"] = classical(g, "sa", args.sweeps)
            row["pt"] = classical(g, "pt", args.sweeps)
            best_classical = max(row["sa"]["best_cut"], row["pt"]["best_cut"])
            row["qaoa_p1_vs_best_classical"] = qaoa["expected_cut"] / best_classical
        if g.name in best_known:
            row["best_known"] = best_known[g.name]
            row["qaoa_p1_vs_best_known"] = qaoa["expected_cut"] / best_known[g.name]
        rows.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "gset_results.json").write_text(json.dumps(rows, indent=2))
    print("wrote", OUT / "gset_results.json")


if __name__ == "__main__":
    main()
