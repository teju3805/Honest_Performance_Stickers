"""
Build the app's data files from the repository (run after study_analysis.py):

    python app/build_data.py

    app/web/data/dataset.json   the 280 study graphs + 36 check graphs, with exact optima
    app/web/data/study.json     study summary and every benchmark sticker, compacted
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "app" / "web" / "data"

FAMILY = {"erdos_renyi": None, "random_3_regular": "reg3"}


def read_gset(path: Path):
    lines = [l.split() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    n = int(lines[0][0])
    edges = []
    for l in lines[1:]:
        w = float(l[2]) if len(l) > 2 else 1.0
        edges.append([int(l[0]) - 1, int(l[1]) - 1, int(w) if w.is_integer() else w])
    return n, edges


def family_of(row):
    if row["family"] == "random_3_regular" or row["name"].startswith("reg3"):
        return "reg3"
    return "er" + str(int(round(float(row["er_p"]) * 100)))


def dataset():
    graphs = []
    with (ROOT / "instances" / "manifest.csv").open() as f:
        for row in csv.DictReader(f):
            n, edges = read_gset(ROOT / "instances" / row["split"] / f"{row['name']}.txt")
            graphs.append({"name": row["name"], "split": row["split"], "family": family_of(row),
                           "n": n, "edges": edges, "optimum": float(row["optimum"]),
                           "partition": row["optimal_partition"]})
    check = ROOT / "maxcut_instances"
    if check.exists():
        from metrics import exact_maxcut
        from loader import load_gset
        for p in sorted(check.glob("**/*.txt")):
            try:
                n, edges = read_gset(p)
            except (ValueError, IndexError):
                continue
            if n > 20:
                continue
            g = load_gset(str(p))
            fam = p.stem.split("_")[0]
            graphs.append({"name": p.stem, "split": "check", "family": fam, "n": n, "edges": edges,
                           "optimum": float(exact_maxcut(g)["optimum"]), "partition": None})
    return graphs


def study():
    from study_explorer import compact
    summary = json.loads((ROOT / "results/study/summary.json").read_text())
    stickers = [json.loads(l) for l in (ROOT / "results/study/stickers.jsonl").read_text().splitlines() if l.strip()]
    keep = ("instances", "records", "solvers", "H1", "H2", "H3", "H4", "break_even", "noise",
            "gset_results", "tuning_choice")
    out = {k: summary[k] for k in keep if k in summary}
    pr = summary.get("predict_report") or {}
    out["predict"] = {p: {k: v for k, v in d.items() if k != "test_points"} for p, d in pr.get("depths", {}).items()}
    out["predict_optimizer"] = pr.get("optimizer")
    out["cells"] = compact(stickers)
    out["commit"] = stickers[0]["provenance"].get("git_commit") if stickers else None
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = dataset()
    (OUT / "dataset.json").write_text(json.dumps(d, separators=(",", ":")))
    s = study()
    (OUT / "study.json").write_text(json.dumps(s, separators=(",", ":"), default=float).replace("Infinity", "null"))
    print(f"dataset.json: {len(d)} graphs ({(OUT / 'dataset.json').stat().st_size // 1024} KB)")
    print(f"study.json: {len(s['cells'])} stickers ({(OUT / 'study.json').stat().st_size // 1024} KB)")
    examples = sorted((ROOT / "results/study/stickers").glob("*qaoa_COBYLA_p3.json")) or sorted((ROOT / "results/study/stickers").glob("*.json"))
    if examples:
        (OUT / "example_sticker.json").write_text(examples[0].read_text())
        print("example_sticker.json:", examples[0].name)


if __name__ == "__main__":
    main()
