"""
Prediction model (ANALYSIS_PLAN.md §8.5): predict QAOA's quality from
simple graph features, so a sticker estimate is available before running
anything.

Target: per-sample quality (expected cut / optimum, mean over seeds) at
depth p for the QAOA optimizer that did best in tuning (chosen from
tuning data only). Training labels come from running that frozen
configuration on the 140 tuning-split instances (3 seeds); the test set is
the benchmark split, scored once from results/study/benchmark_runs.jsonl.

    python study_predict.py labels   # tuning-split QAOA runs (resumable)
    python study_predict.py fit      # train, test once, save model + report
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import argparse
import json
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np

from loader import load_catalogue

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
LABELS = OUT / "predict_training_runs.jsonl"
MODEL = OUT / "predict_model.pkl"
REPORT = OUT / "predict_report.json"
CHOICE = OUT / "tuning_choice.json"
SEEDS = (100, 101, 102)
FEATURES = ["nodes", "edges", "density", "degree_mean", "degree_std", "degree_max",
            "triangles_per_edge", "clustering", "laplacian_max_over_n", "bipartite"]


def features(graph) -> dict:
    g = nx.Graph()
    g.add_nodes_from(range(graph.n))
    g.add_edges_from((u, v) for u, v, _ in graph.edges)
    degrees = np.array([d for _, d in g.degree()], float)
    triangles = sum(nx.triangles(g).values()) / 3
    lap = nx.laplacian_matrix(g).toarray().astype(float)
    return {
        "nodes": graph.n,
        "edges": graph.m,
        "density": graph.density,
        "degree_mean": degrees.mean(),
        "degree_std": degrees.std(),
        "degree_max": degrees.max(),
        "triangles_per_edge": triangles / max(graph.m, 1),
        "clustering": nx.average_clustering(g),
        "laplacian_max_over_n": float(np.linalg.eigvalsh(lap).max()) / graph.n,
        "bipartite": float(nx.is_bipartite(g)),
    }


def chosen_optimizer():
    choice = json.loads(CHOICE.read_text())
    rows = [(c["chosen"]["success"], c["chosen"]["m2"], k[5:]) for k, c in choice.items()
            if k.startswith("qaoa_")]
    best = max(rows)
    return best[2], choice[f"qaoa_{best[2]}"]["chosen"]["config"]


_G = None


def _init():
    global _G
    _G = {g.name: g for g in load_catalogue(split="tuning")}


def _label_task(task):
    from study_runs import run_qaoa_chain
    g = _G[task["instance"]]
    recs = run_qaoa_chain(g, task["optimizer"], task["seed"], start=task["start"],
                          optimizer_options=task["options"])
    return [{"instance": r["instance"], "p": r["config"]["p"], "seed": r["seed"],
             "optimizer": task["optimizer"], "m2": r["m2"], "key": task["key"]} for r in recs]


def make_labels(workers):
    optimizer, config = chosen_optimizer()
    done = set()
    if LABELS.exists():
        done = {json.loads(l)["key"] for l in LABELS.read_text().splitlines() if l.strip()}
    tasks = []
    for g in load_catalogue(split="tuning"):
        for s in SEEDS:
            k = f"{g.name}|{s}|{optimizer}"
            if k not in done:
                tasks.append({"instance": g.name, "seed": s, "optimizer": optimizer,
                              "start": config["start"], "options": config["options"], "key": k,
                              "n": g.n})
    tasks.sort(key=lambda t: -t["n"])
    print(f"label tasks to run: {len(tasks)} (optimizer {optimizer})", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init) as pool, LABELS.open("a") as f:
        for fut in as_completed([pool.submit(_label_task, t) for t in tasks]):
            for r in fut.result():
                f.write(json.dumps(r) + "\n")
            f.flush()


def _targets(records, optimizer):
    out = defaultdict(list)
    for r in records:
        if r["optimizer"] == optimizer:
            out[(r["instance"], r["p"])].append(r["m2"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def fit():
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import mean_absolute_error, r2_score

    optimizer, _ = chosen_optimizer()
    train_y = _targets([json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()], optimizer)
    bench = []
    for line in (OUT / "benchmark_runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["solver"] == "qaoa" and r["config"]["optimizer"] == optimizer and r["seed"] in SEEDS:
            bench.append({"instance": r["instance"], "p": r["config"]["p"], "optimizer": optimizer, "m2": r["m2"]})
    test_y = _targets(bench, optimizer)

    feats = {g.name: features(g) for g in load_catalogue()}
    report, models = {"optimizer": optimizer, "features": FEATURES, "depths": {}}, {}
    for p in (1, 2, 3):
        tr = sorted(k for k in train_y if k[1] == p)
        te = sorted(k for k in test_y if k[1] == p)
        Xtr = np.array([[feats[i][f] for f in FEATURES] for i, _ in tr])
        Xte = np.array([[feats[i][f] for f in FEATURES] for i, _ in te])
        ytr = np.array([train_y[k] for k in tr])
        yte = np.array([test_y[k] for k in te])
        model = GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3,
                                          learning_rate=0.05, subsample=0.8).fit(Xtr, ytr)
        pred = model.predict(Xte)
        baseline = np.full_like(yte, ytr.mean())
        imp = permutation_importance(model, Xte, yte, n_repeats=30, random_state=0)
        report["depths"][p] = {
            "train_instances": len(tr), "test_instances": len(te),
            "test_mae": float(mean_absolute_error(yte, pred)),
            "test_r2": float(r2_score(yte, pred)),
            "baseline_mae": float(mean_absolute_error(yte, baseline)),
            "importance": dict(sorted(((f, float(m)) for f, m in zip(FEATURES, imp.importances_mean)),
                                      key=lambda x: -x[1])),
            "test_points": [{"instance": i, "actual": float(a), "predicted": float(b)}
                            for (i, _), a, b in zip(te, yte, pred)],
        }
        models[p] = model
        print(f"p={p}: test MAE {report['depths'][p]['test_mae']:.4f} vs mean-baseline "
              f"{report['depths'][p]['baseline_mae']:.4f}, R2 {report['depths'][p]['test_r2']:.3f}")
    MODEL.write_bytes(pickle.dumps({"optimizer": optimizer, "features": FEATURES, "models": models}))
    REPORT.write_text(json.dumps(report, indent=2))
    print("wrote", MODEL, REPORT)


TREES = Path(__file__).resolve().parent / "results" / "study" / "predict_trees.json"


def export_trees():
    """Write the fitted trees as plain numbers, so predicting needs no scikit-learn."""
    models = pickle.loads(MODEL.read_bytes())["models"]
    out = {}
    for p, m in models.items():
        out[str(p)] = {"base": float(np.ravel(m.init_.constant_)[0]), "rate": m.learning_rate, "trees": [
            [t.tree_.feature.tolist(), t.tree_.threshold.tolist(), t.tree_.children_left.tolist(),
             t.tree_.children_right.tolist(), t.tree_.value.ravel().tolist()] for t in m.estimators_.ravel()]}
    TREES.write_text(json.dumps(out, separators=(",", ":")))


def predict_trees(graph) -> dict:
    values = features(graph)
    x = [float(np.float32(values[f])) for f in FEATURES]   # scikit-learn compares in float32
    result = {}
    for p, m in json.loads(TREES.read_text()).items():
        total = m["base"]
        for feature, threshold, left, right, value in m["trees"]:
            node = 0
            while left[node] != -1:
                node = left[node] if x[feature[node]] <= threshold[node] else right[node]
            total += m["rate"] * value[node]
        result[int(p)] = float(total)
    return result


_BUNDLE = None


def _retrain_bundle():
    """Refit the deployed models from the committed training labels (same
    settings and seed as fit()). Used when the saved pickle was written by
    other NumPy/scikit-learn versions and cannot be loaded here."""
    from sklearn.ensemble import GradientBoostingRegressor
    optimizer, _ = chosen_optimizer()
    train_y = _targets([json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()], optimizer)
    feats = {g.name: features(g) for g in load_catalogue()}
    models = {}
    for p in (1, 2, 3):
        tr = sorted(k for k in train_y if k[1] == p)
        Xtr = np.array([[feats[i][f] for f in FEATURES] for i, _ in tr])
        ytr = np.array([train_y[k] for k in tr])
        models[p] = GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3,
                                              learning_rate=0.05, subsample=0.8).fit(Xtr, ytr)
    return {"optimizer": optimizer, "features": FEATURES, "models": models}


def predict_graph(graph) -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL.exists() and not LABELS.exists():
            raise SystemExit("No model yet: run study_predict.py labels and fit.")
        try:
            _BUNDLE = pickle.loads(MODEL.read_bytes())
        except Exception:  # pickle from other library versions
            _BUNDLE = _retrain_bundle()
    x = np.array([[features(graph)[f] for f in _BUNDLE["features"]]])
    return {p: float(m.predict(x)[0]) for p, m in _BUNDLE["models"].items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["labels", "fit"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    make_labels(args.workers) if args.step == "labels" else fit()


if __name__ == "__main__":
    main()
