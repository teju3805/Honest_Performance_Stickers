"""
hps — Honest Performance Stickers command-line tool.

    python hps.py run GRAPH [--solvers qaoa,sa,pt,gw,local_search,random]
                            [--depth 1] [--optimizer COBYLA] [--runs 10] [--out stickers/]
        Run each solver 10 times on a graph (G-set text format or an edge
        list CSV with u,v[,w]) and write one sticker per solver
        (JSON + printable HTML). Uses the frozen tuned settings in
        results/study/tuning_choice.json when present.

    python hps.py validate STICKER.json [...]
        Check stickers against the v1 format: required fields, consistent
        numbers, grade thresholds, and the content fingerprint.

    python hps.py predict GRAPH
        Predicted QAOA quality from graph features (needs the model made
        by study_predict.py).

    python hps.py build-kernel
        Compile the optional C QAOA kernel (NumPy is used otherwise).

    python hps.py info
        Versions, QAOA engine, and whether tuned settings are present.

    python hps.py install-app
        Add HPS Studio, the desktop app, to Applications (Mac) or the Start
        menu and Desktop (Windows). Then open it like any other app.

    python hps.py desktop
        Open HPS Studio in its own window from the terminal.

    python hps.py app [--port 8765]
        Open HPS Studio in your web browser instead. Same solvers and
        stickers as `run`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

ROOT = Path(__file__).resolve().parent
CHOICE = ROOT / "results" / "study" / "tuning_choice.json"
MAX_QAOA_NODES = 22
DEFAULTS = {  # used only when no tuning has been run
    "sa": {"sweeps": 1000, "max_temp": 5.0},
    "pt": {"sweeps": 1000, "max_temp": 5.0},
    "qaoa": {"start": "heuristic", "options": {}},
}


def load_graph(path: str):
    from loader import load_edgelist_csv, load_gset
    from metrics import exact_maxcut
    p = Path(path)
    if p.suffix.lower() == ".csv":
        import csv
        with p.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ids = [int(r[c]) for r in rows for c in r if c and c.strip().lower() in ("u", "v")]
        zero_based = min(ids) == 0
        graph = load_edgelist_csv(str(p), n=max(ids) + (1 if zero_based else 0),
                                  zero_based=zero_based)
    else:
        graph = load_gset(str(p))
    graph.name = p.stem
    if graph.n <= MAX_QAOA_NODES:
        graph.meta["optimum"] = float(exact_maxcut(graph)["optimum"])
    return graph


def tuned(solver, optimizer=None):
    if CHOICE.exists():
        choice = json.loads(CHOICE.read_text())
        key = f"qaoa_{optimizer}" if solver == "qaoa" else solver
        if key in choice:
            return choice[key]["chosen"]["config"], "tuned (results/study/tuning_choice.json)"
    return DEFAULTS[solver], "defaults (no tuning file found)"


def cmd_run(args):
    from sticker_v1 import make_sticker, render_html, validate
    from study_runs import (run_baseline_config, run_classical_config, run_qaoa_chain)

    graph = load_graph(args.graph)
    if "optimum" not in graph.meta:
        sys.exit(f"{graph.n} nodes: exact optimum unavailable above {MAX_QAOA_NODES} nodes, "
                 "so success cannot be judged. Use study_gset.py for large graphs.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(100, 100 + args.runs)
    for solver in [s.strip() for s in args.solvers.split(",") if s.strip()]:
        notes = []
        if solver == "qaoa":
            config, source = tuned("qaoa", args.optimizer)
            records = []
            for seed in seeds:
                chain = run_qaoa_chain(graph, args.optimizer, seed, start=config["start"],
                                       optimizer_options=config["options"],
                                       depths=tuple(range(1, args.depth + 1)))
                records.append(chain[-1])
            label = f"qaoa_{args.optimizer.lower()}_p{args.depth}"
        elif solver in ("sa", "pt"):
            config, source = tuned(solver)
            records = [run_classical_config(graph, solver, s, config["sweeps"], config["max_temp"],
                                            config.get("min_temp", 0.1)) for s in seeds]
            label = solver
        elif solver in ("random", "local_search", "gw"):
            source = "fixed baseline settings"
            records = [run_baseline_config(graph, solver, s) for s in seeds]
            label = solver
        else:
            sys.exit(f"unknown solver {solver}")
        notes.append(f"Settings: {source}.")
        sticker = make_sticker(records, extra_limitations=notes)
        problems = validate(sticker)
        if problems:
            sys.exit(f"internal error, invalid sticker: {problems}")
        stem = out / f"{graph.name}__{label}"
        stem.with_suffix(".json").write_text(json.dumps(sticker, indent=2))
        stem.with_suffix(".html").write_text(render_html(sticker))
        s = sticker["success"]
        print(f"{label:22s} grade {sticker['grade']}  success {s['successes']}/{sticker['runs']}  "
              f"per-sample {sticker['quality']['per_sample_ratio'] or float('nan'):.3f}  -> {stem}.html")


def cmd_validate(args):
    from sticker_v1 import validate
    bad = 0
    total = 0
    for path in args.stickers:
        text = Path(path).read_text()
        if path.endswith(".jsonl"):
            items = [(f"{path}:{i}", json.loads(line))
                     for i, line in enumerate(text.splitlines(), 1) if line.strip()]
        else:
            items = [(path, json.loads(text))]
        for name, sticker in items:
            total += 1
            problems = validate(sticker)
            if problems or len(items) == 1:
                print(f"{name}: {'valid' if not problems else 'INVALID'}")
            for p in problems:
                print("   -", p)
            bad += bool(problems)
    print(f"{total - bad} of {total} stickers valid")
    sys.exit(1 if bad else 0)


def cmd_predict(args):
    from study_predict import predict_graph
    graph = load_graph(args.graph)
    for p, value in predict_graph(graph).items():
        print(f"p = {p}: predicted best expected ratio {value:.3f}")


def cmd_app(args):
    sys.path.insert(0, str(ROOT / "app"))
    from server import main as serve
    serve(["--port", str(args.port)] + (["--no-browser"] if args.no_browser else []))


def cmd_info(_args):
    from fast_qaoa import available_engine
    from sticker_v1 import SCHEMA_VERSION, _package_versions
    print("sticker format:", SCHEMA_VERSION)
    print("QAOA engine:", available_engine())
    print("tuned settings:", "present" if CHOICE.exists() else "missing")
    for k, v in _package_versions().items():
        print(f"{k}: {v}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hps", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run solvers on a graph and write stickers")
    r.add_argument("graph")
    r.add_argument("--solvers", default="qaoa,sa,pt,gw,local_search,random")
    r.add_argument("--optimizer", default="COBYLA", choices=["COBYLA", "NELDER-MEAD", "SPSA", "ADAM"])
    r.add_argument("--depth", type=int, default=1, choices=[1, 2, 3])
    r.add_argument("--runs", type=int, default=10)
    r.add_argument("--out", default="stickers_out")
    r.set_defaults(func=cmd_run)
    v = sub.add_parser("validate", help="check sticker JSON files")
    v.add_argument("stickers", nargs="+")
    v.set_defaults(func=cmd_validate)
    pr = sub.add_parser("predict", help="predicted QAOA quality from graph features")
    pr.add_argument("graph")
    pr.set_defaults(func=cmd_predict)
    b = sub.add_parser("build-kernel", help="compile the optional C kernel")
    b.set_defaults(func=lambda _a: __import__("fast_qaoa").main(["--build"]))
    i = sub.add_parser("info", help="environment summary")
    i.set_defaults(func=cmd_info)
    a = sub.add_parser("app", help="open HPS Studio (the app) in your browser, with the real solvers")
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--no-browser", action="store_true")
    a.set_defaults(func=cmd_app)
    d = sub.add_parser("desktop", help="open HPS Studio in its own window (needs pywebview)")
    d.set_defaults(func=lambda _a: __import__("runpy").run_path(str(ROOT / "desktop" / "hps_desktop.py"), run_name="__main__"))
    ia = sub.add_parser("install-app", help="add HPS Studio to Applications (Mac) or the Start menu (Windows)")
    ia.set_defaults(func=lambda _a: __import__("runpy").run_path(str(ROOT / "desktop" / "install.py"), run_name="__main__"))
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
