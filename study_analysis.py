"""
Pre-registered analysis (ANALYSIS_PLAN.md §5-§9) of the Semester VIII runs.

Inputs  results/study/benchmark_runs.jsonl  (study_benchmark.py)
        results/study/tuning_choice.json    (study_tuning.py)
        results/study/noise_runs.jsonl      (study_noise.py, optional)
        results/study/gset_results.json     (study_gset.py, optional)
        results/study/hardware_results.json (hardware/ibm_qaoa.py, optional)
        results/study/predict_report.json   (study_predict.py, optional)
Outputs results/study/summary.json, results/study/stickers.jsonl,
        results/study/stickers/*.html (examples), results/study/figures/*.png
"""

import json
import os
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from stats_tools import (data_profile, paired_wilcoxon, performance_profile, r99,
                         tts99, wilson_interval)

OUT = Path(os.environ.get("HPS_STUDY_DIR", "results/study"))
FIG = OUT / "figures"
STICKERS = OUT / "stickers"

# reference categorical palette, light mode, fixed order (dataviz skill)
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE_LABELS = {"sa": "SA", "pt": "PT", "gw": "Goemans–Williamson", "local_search": "Local search",
                   "random": "Random cut", "l_sa": "Untuned SA (protocol L)"}


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def solver_key(r):
    if r["solver"] == "qaoa":
        return f"qaoa|{r['config']['optimizer']}|p{r['config']['p']}"
    return r["solver"]


def label(key):
    if key.startswith("qaoa|"):
        _, opt, p = key.split("|")
        names = {"COBYLA": "COBYLA", "NELDER-MEAD": "Nelder–Mead", "SPSA": "SPSA", "ADAM": "Adam"}
        return f"QAOA {names.get(opt, opt)} {p}"
    return BASELINE_LABELS.get(key, key)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [None] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------ cells
def build_cells(records):
    """cells[key][instance] = aggregate over the 10 seeds."""
    groups = defaultdict(list)
    for r in records:
        groups[(solver_key(r), r["instance"])].append(r)
    cells = defaultdict(dict)
    for (key, inst), rs in groups.items():
        k = sum(bool(r["success"]) for r in rs)
        secs = float(np.mean([r["seconds"] for r in rs]))
        m2 = [r["m2"] for r in rs if r.get("m2") is not None]
        cells[key][inst] = {
            "runs": len(rs), "successes": k, "m1": k / len(rs),
            "m2": float(np.mean(m2)) if m2 else None,
            "m3": float(np.mean([r["m3"] for r in rs])),
            "seconds": secs, "tts99": r99(k / len(rs)) * secs,
            "n": rs[0]["n"], "m": rs[0]["m"], "family": rs[0]["family"],
            "records": rs,
        }
    return cells


def paired(cells, a, b, metric):
    common = sorted(set(cells[a]) & set(cells[b]))
    x = [cells[a][i][metric] for i in common]
    y = [cells[b][i][metric] for i in common]
    return paired_wilcoxon(x, y)


# -------------------------------------------------------------- analyses
def analyse(records, choice):
    cells = build_cells(records)
    qaoa_keys = sorted(k for k in cells if k.startswith("qaoa|"))
    classical_keys = [k for k in ("sa", "pt", "gw", "local_search", "random", "l_sa") if k in cells]
    mean = lambda key, metric: float(np.mean([c[metric] for c in cells[key].values() if c[metric] is not None]))

    summary = {"instances": len({r["instance"] for r in records}), "records": len(records),
               "solvers": {}, "tuning_choice": {k: v["chosen"] for k, v in choice.items()}}
    for key in qaoa_keys + classical_keys:
        cs = list(cells[key].values())
        k, n = sum(c["successes"] for c in cs), sum(c["runs"] for c in cs)
        summary["solvers"][key] = {
            "label": label(key), "instances": len(cs), "runs": n,
            "pooled_success": k / n, "pooled_success_wilson95": wilson_interval(k, n),
            "mean_m1": mean(key, "m1"), "mean_m2": mean(key, "m2") if any(c["m2"] is not None for c in cs) else None,
            "mean_m3": mean(key, "m3"), "median_seconds": float(np.median([c["seconds"] for c in cs])),
            "grade_counts": {g: sum(1 for c in cs if _grade(c["m1"]) == g) for g in "ABCDEFG"},
        }

    # H1 — best QAOA cell by mean M1 (ties -> higher mean M2)
    best = max(qaoa_keys, key=lambda k: (mean(k, "m1"), mean(k, "m2")))
    tests = []
    for rival in ("sa", "pt"):
        for metric in ("m1", "m2"):
            t = paired(cells, best, rival, metric)
            tests.append({"qaoa": best, "rival": rival, "metric": metric, **t})
    pvals = [t["p_value"] if t["p_value"] is not None else 1.0 for t in tests]
    for t, adj in zip(tests, holm(pvals)):
        t["p_holm"] = adj
    summary["H1"] = {"best_qaoa_cell": best, "tests": tests}

    # H2 — verdict flip
    insts = sorted(set(cells[best]) & set(cells["l_sa"]) & set(cells["sa"]) & set(cells["pt"]))
    diff_L = [cells[best][i]["m2"] - cells["l_sa"][i]["m2"] for i in insts]
    diff_F = {r: [cells[best][i]["m1"] - cells[r][i]["m1"] for i in insts] for r in ("sa", "pt")}
    diff_F_m2 = {r: [cells[best][i]["m2"] - cells[r][i]["m2"] for i in insts] for r in ("sa", "pt")}
    med_L = float(np.median(diff_L))
    summary["H2"] = {
        "protocol_L": {"metric": "M2 (per-sample quality)", "rival": "l_sa",
                       "median_difference": med_L, "qaoa_better": int(np.sum(np.array(diff_L) > 1e-12)),
                       "rival_better": int(np.sum(np.array(diff_L) < -1e-12)), "instances": len(insts),
                       "wilcoxon": paired_wilcoxon([cells[best][i]["m2"] for i in insts],
                                                   [cells["l_sa"][i]["m2"] for i in insts])},
        "protocol_F": {r: {"metric": "M1 (success probability)", "median_difference": float(np.median(diff_F[r])),
                           "qaoa_better": int(np.sum(np.array(diff_F[r]) > 1e-12)),
                           "rival_better": int(np.sum(np.array(diff_F[r]) < -1e-12)),
                           "median_difference_m2": float(np.median(diff_F_m2[r]))}
                       for r in ("sa", "pt")},
    }
    for r in ("sa", "pt"):
        med_F = summary["H2"]["protocol_F"][r]["median_difference"]
        summary["H2"]["protocol_F"][r]["flip_vs_L"] = bool(np.sign(med_L) != np.sign(med_F) and med_L != 0 and med_F != 0)
        summary["H2"]["protocol_F"][r]["fairness_gap"] = med_L - med_F
        # Same metric on both sides (M2), see ANALYSIS_PLAN.md Deviations 6.
        med_F2 = float(np.median(diff_F_m2[r]))
        summary["H2"]["protocol_F"][r]["qaoa_better_m2"] = int(np.sum(np.array(diff_F_m2[r]) > 1e-12))
        summary["H2"]["protocol_F"][r]["rival_better_m2"] = int(np.sum(np.array(diff_F_m2[r]) < -1e-12))
        summary["H2"]["protocol_F"][r]["flip_vs_L_m2"] = bool(np.sign(med_L) != np.sign(med_F2) and med_L != 0 and med_F2 != 0)
        summary["H2"]["protocol_F"][r]["fairness_gap_m2"] = med_L - med_F2
    summary["H2"]["_diffs"] = {"L": diff_L, "F_sa": diff_F_m2["sa"], "F_pt": diff_F_m2["pt"]}

    # H3 — metric sensitivity (all solvers except protocol-L default)
    ranked = qaoa_keys + [k for k in classical_keys if k != "l_sa"]
    with_m2 = [k for k in ranked if summary["solvers"][k]["mean_m2"] is not None]
    ranks = {}
    for metric in ("mean_m1", "mean_m2", "mean_m3"):
        pool = with_m2 if metric == "mean_m2" else ranked
        order = sorted(pool, key=lambda k: -summary["solvers"][k][metric])
        ranks[metric] = order
    common = with_m2
    taus = {}
    for a, b in (("mean_m1", "mean_m2"), ("mean_m1", "mean_m3"), ("mean_m2", "mean_m3")):
        ra = [ranks[a].index(k) for k in common if k in ranks[a]]
        rb = [ranks[b].index(k) for k in common if k in ranks[b]]
        tau = stats.kendalltau(ra, rb)
        taus[f"{a}~{b}"] = {"tau": float(tau.statistic), "p_value": float(tau.pvalue)}
    summary["H3"] = {"rankings": ranks, "first": {m: v[0] for m, v in ranks.items()}, "kendall": taus}

    # H4 — depth
    summary["H4"] = {}
    for opt in ("COBYLA", "NELDER-MEAD", "SPSA", "ADAM"):
        a, b = f"qaoa|{opt}|p1", f"qaoa|{opt}|p3"
        if a in cells and b in cells:
            t = paired(cells, b, a, "m2")
            summary["H4"][opt] = {"mean_m2_p1": mean(a, "m2"), "mean_m2_p2": mean(f"qaoa|{opt}|p2", "m2"),
                                  "mean_m2_p3": mean(b, "m2"), **t}
    return summary, cells


def _grade(p):
    for letter, th in (("A", .95), ("B", .75), ("C", .5), ("D", .25), ("E", .05)):
        if p >= th:
            return letter
    return "F" if p > 0 else "G"


# --------------------------------------------------------------- break-even
def break_even(cells, best):
    """ANALYSIS_PLAN.md §8.2. Returns per-size medians of t* (seconds per CNOT layer)."""
    from loader import load_catalogue
    graphs = {g.name: g for g in load_catalogue(split="benchmark")}
    p = int(best.split("|p")[1])
    rows = []
    for inst, c in cells[best].items():
        if inst not in cells["pt"]:
            continue
        g = graphs[inst]
        degree = np.zeros(g.n, int)
        for u, v, _ in g.edges:
            degree[u] += 1
            degree[v] += 1
        layers = p * 2 * (int(degree.max()) + 1)
        p_opt = float(np.mean([r["p_optimal"] for r in c["records"]]))
        q40 = 1 - (1 - p_opt) ** 40
        training = float(np.mean([r["cumulative_evaluations"] for r in c["records"]])) * 1000
        shots = training + r99(q40) * 40 if q40 > 0 else math.inf
        pt_tts = cells["pt"][inst]["tts99"]
        t_star = pt_tts / (shots * layers) if math.isfinite(shots) else 0.0
        rows.append({"instance": inst, "n": c["n"], "cnot_layers": layers, "p_optimal": p_opt,
                     "training_shots": training, "total_shots": shots, "pt_tts99_seconds": pt_tts,
                     "t_star_seconds": t_star})
    by_n = defaultdict(list)
    for r in rows:
        by_n[r["n"]].append(r["t_star_seconds"])
    return {"assumptions": "all-to-all connectivity, no noise, no readout/reset, 1000 shots per evaluation, "
                           "q40 = 1-(1-p_optimal)^40 per 40-shot repetition after training once",
            "qaoa_cell": best, "reference_cnot_layer_seconds": 1e-6,
            "median_t_star_by_n": {int(n): float(np.median(v)) for n, v in sorted(by_n.items())},
            "rows": rows}


# ---------------------------------------------------------------- figures
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED)


def figures(summary, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    best = summary["H1"]["best_qaoa_cell"]
    ladder = [best, "sa", "pt", "gw", "local_search", "random"]
    colour = {k: COLOURS[i] for i, k in enumerate(ladder)}
    colour["l_sa"] = COLOURS[6]
    sizes = sorted({c["n"] for c in cells[best].values()})

    def by_size(key, metric):
        out = []
        for n in sizes:
            v = [c[metric] for c in cells[key].values() if c["n"] == n and c[metric] is not None]
            out.append(np.mean(v) if v else np.nan)
        return out

    # 1 ladder
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    for ax, metric, title in ((axes[0], "m2", "Per-sample quality (M2)"), (axes[1], "m3", "Best of 40 (M3)")):
        for key in ladder:
            ys = by_size(key, metric)
            if np.all(np.isnan(ys)):
                continue
            ax.plot(sizes, ys, color=colour[key], linewidth=2, marker="o", markersize=5, label=label(key))
        _style(ax, title, "nodes", "cut ÷ exact optimum")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Baseline ladder on the benchmark split", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_ladder.png")
    plt.close(fig)

    # 2 performance profile on TTS99
    keys = [k for k in ladder if k in cells]
    insts = sorted(set.intersection(*[set(cells[k]) for k in keys]))
    costs = {k: np.array([cells[k][i]["tts99"] for i in insts]) for k in keys}
    taus = np.logspace(0, 5, 200)
    prof = performance_profile(costs, taus)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for k in keys:
        ax.step(taus, prof[k], where="post", color=colour[k], linewidth=2, label=label(k))
    ax.set_xscale("log")
    _style(ax, "Performance profile: TTS99 within a factor τ of the fastest",
           "τ (log scale)", "share of instances")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.99, 0.02, "QAOA time is classical simulation time", transform=ax.transAxes,
            ha="right", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_performance_profile.png")
    plt.close(fig)

    # 3 data profile (QAOA, expected ratio >= 0.9)
    budgets = [5, 10, 20, 30, 50, 75, 100]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150, sharey=True)
    for ax, p in zip(axes, (1, 2, 3)):
        for i, opt in enumerate(("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")):
            key = f"qaoa|{opt}|p{p}"
            if key not in cells:
                continue
            need = []
            for c in cells[key].values():
                med = [np.median([r["best_at_budget"][str(b)] or 0 for r in c["records"]]) for b in budgets]
                hit = [b for b, v in zip(budgets, med) if v >= 0.9]
                need.append(hit[0] if hit else math.inf)
            dp = data_profile({key: np.array(need)}, budgets)[key]
            ax.plot(budgets, dp, color=COLOURS[i], linewidth=2, marker="o", markersize=5, label=label(key)[5:-3])
        _style(ax, f"p = {p}", "objective evaluations", "share of instances" if p == 1 else "")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Data profile: QAOA reaching expected ratio ≥ 0.9 within a budget", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_data_profile.png")
    plt.close(fig)

    # 4 verdict flip
    d = summary["H2"]["_diffs"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    groups = [("Protocol L\nquality vs untuned SA", d["L"], COLOURS[6]),
              ("Protocol F\nquality vs tuned SA", d["F_sa"], COLOURS[1]),
              ("Protocol F\nquality vs tuned PT", d["F_pt"], COLOURS[2])]
    rng = np.random.default_rng(0)
    for i, (name, vals, col) in enumerate(groups):
        x = i + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(x, vals, s=14, color=col, alpha=0.6, linewidths=0)
        med = np.median(vals)
        ax.hlines(med, i - 0.3, i + 0.3, color=TEXT, linewidth=2)
        ax.text(i + 0.33, med, f"median {med:+.3f}", va="center", fontsize=8, color=TEXT)
    ax.axhline(0, color="#9e9e9e", linewidth=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    _style(ax, "Same QAOA runs, different protocol: QAOA minus classical, per instance", "",
           "difference (positive = QAOA ahead)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_verdict_flip.png")
    plt.close(fig)

    # 6 success vs size with Wilson intervals
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for key in ladder:
        ys, lo, hi = [], [], []
        for n in sizes:
            cs = [c for c in cells[key].values() if c["n"] == n]
            k, tot = sum(c["successes"] for c in cs), sum(c["runs"] for c in cs)
            l, h = wilson_interval(k, tot)
            ys.append(k / tot)
            lo.append(max(0.0, k / tot - l))
            hi.append(max(0.0, h - k / tot))
        ax.errorbar(sizes, ys, yerr=[lo, hi], color=colour[key], linewidth=2, marker="o", markersize=5,
                    capsize=3, label=label(key))
    _style(ax, "Success probability (best of 40 = optimum) by size, 95% Wilson intervals", "nodes",
           "success probability")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_success_by_size.png")
    plt.close(fig)


def noise_figure(noise_records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    levels = sorted({r["noise"] for r in noise_records})
    table = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharey=True)
    for ax, p in zip(axes, (1, 2)):
        for i, opt in enumerate(("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")):
            ys = []
            for z in levels:
                v = [r["expected_ratio"] for r in noise_records if r["optimizer"] == opt and r["p"] == p
                     and r["noise"] == z]
                ys.append(float(np.mean(v)) if v else np.nan)
                table[f"{opt}|p{p}|{z}"] = {"mean_expected_ratio": ys[-1], "runs": len(v)}
            ax.plot(range(len(levels)), ys, color=COLOURS[i], linewidth=2, marker="o", markersize=5,
                    label={"COBYLA": "COBYLA", "NELDER-MEAD": "Nelder–Mead", "SPSA": "SPSA", "ADAM": "Adam"}[opt])
        ax.set_xticks(range(len(levels)), [str(z) for z in levels])
        _style(ax, f"p = {p}", "depolarizing probability per gate", "expected cut ÷ optimum" if p == 1 else "")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Noise study, 8-node benchmark graphs (20 evaluations per depth)", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_noise.png")
    plt.close(fig)
    return table


# ---------------------------------------------------------------- stickers
def write_stickers(cells, best):
    from sticker_v1 import make_sticker, render_html, validate
    STICKERS.mkdir(parents=True, exist_ok=True)
    count, examples = 0, {}
    with (OUT / "stickers.jsonl").open("w") as f:
        for key in sorted(cells):
            for inst in sorted(cells[key]):
                s = make_sticker(cells[key][inst]["records"])
                problems = validate(s)
                if problems:
                    raise RuntimeError(f"invalid sticker {key} {inst}: {problems}")
                f.write(json.dumps(s) + "\n")
                count += 1
                if key in (best, "sa", "pt", "gw", "l_sa") and inst.endswith(("s5121", "s5001", "s5136")):
                    name = f"{inst}__{key.replace('|', '_')}"
                    (STICKERS / f"{name}.html").write_text(render_html(s))
                    (STICKERS / f"{name}.json").write_text(json.dumps(s, indent=2))
                    examples[name] = s["grade"]
    return count, examples


def main():
    records = load_jsonl(OUT / "benchmark_runs.jsonl")
    choice = json.loads((OUT / "tuning_choice.json").read_text())
    summary, cells = analyse(records, choice)
    best = summary["H1"]["best_qaoa_cell"]
    summary["break_even"] = break_even(cells, best)
    figures(summary, cells)
    if (OUT / "noise_runs.jsonl").exists():
        summary["noise"] = noise_figure(load_jsonl(OUT / "noise_runs.jsonl"))
    for name in ("gset_results", "hardware_results", "predict_report"):
        path = OUT / f"{name}.json"
        if path.exists():
            summary[name] = json.loads(path.read_text())
    n, examples = write_stickers(cells, best)
    summary["stickers"] = {"count": n, "examples": examples}
    del summary["H2"]["_diffs"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("H1", "H2", "H3", "H4")}, indent=1, default=float)[:6000])
    print("best QAOA cell:", best, "| stickers:", n)


if __name__ == "__main__":
    main()
