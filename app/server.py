"""
Honest Performance Stickers — laptop app server.

    python hps.py app            (or: python app/server.py)

Serves the app in your browser at http://127.0.0.1:8765 and runs the
study's real solvers behind it: NASA PySA simulated annealing and parallel
tempering, the fast QAOA engine cross-checked against NASA HybridQ, the
density-matrix noise model validated against HybridQ, and the Python
sticker format. Standard library only; nothing is sent anywhere — the
server listens on this computer only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")
ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(ROOT))

LIMITS = {"exact": 22, "qaoa": 20, "noisy": 10, "nodes": 5000, "runs": 30}
SOLVERS = ("sa", "pt", "gw", "local_search", "random", "qaoa")
OPTIMIZERS = ("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=1)   # one job at a time keeps timings honest


# --------------------------------------------------------------- helpers
def tuned(solver, optimizer=None):
    path = ROOT / "results" / "study" / "tuning_choice.json"
    defaults = {"sa": {"sweeps": 1000, "max_temp": 5.0, "min_temp": 0.1},
                "pt": {"sweeps": 1000, "max_temp": 2.0, "min_temp": 0.1},
                "qaoa": {"start": "heuristic", "options": {}}}
    if path.exists():
        choice = json.loads(path.read_text())
        key = f"qaoa_{optimizer}" if solver == "qaoa" else solver
        if key in choice:
            return choice[key]["chosen"]["config"], "tuned in the study"
    return defaults[solver], "defaults (no tuning file)"


def make_graph(spec):
    from loader import Graph
    n = int(spec["n"])
    if not 1 <= n <= LIMITS["nodes"]:
        raise ValueError(f"graphs must have 1 to {LIMITS['nodes']} nodes")
    edges = []
    for e in spec["edges"]:
        u, v = int(e[0]), int(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        if not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError(f"bad edge {e}")
        edges.append((min(u, v), max(u, v), w))
    g = Graph(n=n, edges=edges, name=str(spec.get("name") or "graph")[:80], source="app")
    g.meta["family"] = spec.get("family") or "custom"
    return g


def bits_list(b):
    if b is None:
        return None
    return [int(c) for c in b] if isinstance(b, str) else [int(x) for x in b]


def info():
    from importlib import metadata
    pk = {}
    for name in ("numpy", "scipy", "networkx", "hybridq", "pysa", "cvxpy", "clarabel", "scikit-learn"):
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    try:
        from fast_qaoa import available_engine
        engine = available_engine()
    except Exception:
        engine = None
    tuned_cfg = {s: tuned(s)[0] for s in ("sa", "pt")}
    tuned_cfg.update({o: tuned("qaoa", o)[0] for o in OPTIMIZERS})
    return {"mode": "laptop", "limits": LIMITS, "packages": pk, "qaoa_engine": engine,
            "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}",
            "tuned": tuned_cfg, "optimizers": list(OPTIMIZERS),
            "predict_model": (ROOT / "results/study/predict_model.pkl").exists()}


# ------------------------------------------------------------------ jobs
# The desktop app runs a whole job in one go. The web version (deploy/api/solver.py)
# calls the same three steps - prepare, run_one, finish_entry - one request at a time.
def prepare(graph_spec):
    """Build the graph and find its exact optimum, which every run is judged against."""
    import numpy as np
    from fast_qaoa import cut_table, index_to_bitstring
    g = make_graph(graph_spec)
    if g.n > LIMITS["exact"]:
        raise ValueError(f"{g.n} nodes: the exact optimum (needed to judge success) is limited to {LIMITS['exact']} nodes.")
    cuts = cut_table(g)
    best = int(np.argmax(cuts))
    g.meta["optimum"] = float(cuts[best])
    return g, {"value": float(cuts[best]), "bitstring": bits_list(index_to_bitstring(best, g.n))}


def check_entry(g, entry):
    solver = entry["solver"]
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver}")
    if solver == "qaoa":
        opt = entry.get("optimizer", "COBYLA")
        if opt not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer {opt}")
        if g.n > LIMITS["qaoa"]:
            raise ValueError(f"QAOA simulation is limited to {LIMITS['qaoa']} nodes.")
        if float(entry.get("noise", 0) or 0) and g.n > LIMITS["noisy"]:
            raise ValueError(f"Noisy QAOA is limited to {LIMITS['noisy']} nodes.")


_WARM = set()


def warm_up(solver):
    """PySA compiles itself on first use. Do that on a toy graph so it is never timed."""
    if solver not in ("sa", "pt") or solver in _WARM:
        return
    from study_runs import run_classical_config
    toy = make_graph({"n": 3, "edges": [[0, 1], [1, 2]], "name": "warm-up"})
    toy.meta["optimum"] = 2.0
    run_classical_config(toy, solver, 0, 60, 2.0)
    _WARM.add(solver)


def run_one(g, entry, seed):
    """One run of one solver. Returns (record, where its settings came from)."""
    from study_runs import run_baseline_config, run_classical_config, run_qaoa_chain
    solver = entry["solver"]
    if solver == "qaoa":
        opt = entry.get("optimizer", "COBYLA")
        cfg, source = tuned("qaoa", opt)
        options = {**cfg.get("options", {}), **(entry.get("options") or {})}
        chain = run_qaoa_chain(g, opt, seed, start=entry.get("start", cfg.get("start", "heuristic")),
                               optimizer_options=options, budget=int(entry.get("budget", 100)),
                               depths=tuple(range(1, int(entry.get("depth", 1)) + 1)),
                               noise=float(entry.get("noise", 0) or 0), keep_history=True)
        rec = chain[-1]
        rec["chain"] = [{"p": r["config"]["p"], "m2": r["m2"], "evaluations": r["evaluations"]} for r in chain]
        rec["history_all"] = [v for r in chain for v in r.get("history", [])]
    elif solver in ("sa", "pt"):
        cfg, source = tuned(solver)
        cfg = {**cfg, **(entry.get("config") or {})}
        warm_up(solver)
        rec = run_classical_config(g, solver, seed, int(cfg["sweeps"]), float(cfg["max_temp"]),
                                   float(cfg.get("min_temp", 0.1)))
    else:
        source = "fixed baseline settings"
        rec = run_baseline_config(g, solver, seed)
    rec["best_bitstring"] = bits_list(rec.get("best_bitstring"))
    return rec, source


def finish_entry(g, entry, records, limitations):
    """Turn one solver's runs into its sticker."""
    from sticker_v1 import make_sticker, validate
    sticker = make_sticker(records, extra_limitations=limitations)
    problems = validate(sticker)
    if problems:
        raise RuntimeError(f"internal error, invalid sticker: {problems}")
    label = entry["solver"]
    if label == "qaoa":
        noise = float(entry.get("noise", 0) or 0)
        label = f"qaoa_{entry.get('optimizer', 'COBYLA').lower()}_p{int(entry.get('depth', 1))}" + (f"_noise{noise:g}" if noise else "")
    detail = qaoa_detail(g, records[-1]) if entry["solver"] == "qaoa" else None
    slim = [{k: v for k, v in r.items() if k not in ("history", "best_at_budget")} for r in records]
    # sticker_text is the exact Python JSON: browsers read 1.0 as 1, so re-saving
    # the parsed object would change the text and break the fingerprint check.
    return {"key": label, "entry": entry, "records": slim, "sticker": sticker,
            "sticker_text": json.dumps(sticker, indent=2) + "\n", "detail": detail}


def run_job(job):
    spec = job["spec"]
    job["status"] = "finding the exact optimum"
    g, job["optimum"] = prepare(spec["graph"])
    runs = max(1, min(int(spec.get("runs", 10)), LIMITS["runs"]))
    seeds = list(range(int(spec.get("seed", 100)), int(spec.get("seed", 100)) + runs))
    entries = spec["solvers"]
    job["total"] = len(entries) * runs
    for entry in entries:
        check_entry(g, entry)
        records, source = [], ""
        for i, seed in enumerate(seeds):
            if job["cancel"]:
                job["state"] = "cancelled"
                return
            job["status"] = f"{entry.get('label', entry['solver'])} · run {i + 1} of {runs}"
            rec, source = run_one(g, entry, seed)
            records.append(rec)
            job["done"] += 1
        job["results"].append(finish_entry(g, entry, records, [f"Settings: {source}."]))
    job["state"] = "done"
    job["status"] = "finished"


def qaoa_detail(g, rec):
    """Distribution of cut values in the final state of the last run (for the chart)."""
    import numpy as np
    from fast_qaoa import MaxCutQAOA
    noise = rec["config"].get("noise")
    if noise:
        from noisy_dm import NoisyQAOA
        model = NoisyQAOA(g, noise)
        probs = np.clip(np.real(np.diag(model.density_matrix(np.array(rec["gammas"]), np.array(rec["betas"])))), 0, None)
        cuts = model.cuts
    else:
        sim = MaxCutQAOA(g)
        psi = sim.statevector(rec["gammas"], rec["betas"])
        probs = np.abs(psi) ** 2
        cuts = sim.cuts
    levels = {}
    for c, p in zip(np.asarray(cuts).tolist(), probs.tolist()):
        levels[c] = levels.get(c, 0.0) + p
    return {"distribution": sorted([k, v] for k, v in levels.items() if v > 1e-9)}


def start_job(spec):
    jid = uuid.uuid4().hex[:12]
    job = {"id": jid, "spec": spec, "state": "running", "status": "queued", "done": 0, "total": 1,
           "results": [], "error": None, "cancel": False, "started": time.time()}
    with LOCK:
        JOBS[jid] = job
        for old in sorted(JOBS.values(), key=lambda j: j["started"])[:-20]:
            JOBS.pop(old["id"], None)

    def work():
        try:
            run_job(job)
        except Exception as e:  # reported to the page
            job["state"] = "error"
            job["error"] = str(e)
            traceback.print_exc()
    POOL.submit(work)
    return jid


def job_view(job, since=0):
    return {k: job[k] for k in ("id", "state", "status", "done", "total", "error")} | {
        "optimum": job.get("optimum"), "results": job["results"][since:], "elapsed": time.time() - job["started"]}


# ---------------------------------------------------------------- server
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, fmt, *args):
        # quiet: skip job polling and missing-file noise, keep real errors visible
        first = str(args[0]) if args else ""
        if "/api/jobs/" in first or (args and str(args[0]).startswith("404")) or "code 404" in (fmt % args):
            return
        sys.stderr.write("  %s\n" % (fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, obj, status=200):
        body = json.dumps(obj, default=float).replace("Infinity", "null").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20_000_000:
            raise ValueError("request too large")
        return self.rfile.read(n).decode("utf-8")

    def _local_only(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self._json({"error": "this server only answers on this computer"}, 403)
            return False
        return True

    def do_GET(self):
        if self.path.startswith("/api/"):
            if not self._local_only():
                return
            if self.path == "/api/health":
                return self._json(info())
            if self.path.startswith("/api/jobs/"):
                part = self.path.split("/api/jobs/")[1]
                jid, _, q = part.partition("?")
                job = JOBS.get(jid)
                if not job:
                    return self._json({"error": "no such job"}, 404)
                since = int(q.split("since=")[1]) if "since=" in q else 0
                return self._json(job_view(job, since))
            return self._json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        if not self._local_only():
            return
        try:
            if self.path == "/api/jobs":
                spec = json.loads(self._body())
                return self._json({"id": start_job(spec)})
            if self.path.startswith("/api/jobs/") and self.path.endswith("/cancel"):
                job = JOBS.get(self.path.split("/")[3])
                if job:
                    job["cancel"] = True
                return self._json({"ok": bool(job)})
            if self.path == "/api/validate":
                from sticker_v1 import validate
                text = self._body()
                out = []
                items = [l for l in text.splitlines() if l.strip()] if text.lstrip().startswith("{") and "\n{" in text else [text]
                for item in items[:5000]:
                    try:
                        out.append(validate(json.loads(item)))
                    except json.JSONDecodeError as e:
                        out.append([f"Not valid JSON: {e}"])
                return self._json({"results": out})
            if self.path == "/api/predict":
                g = make_graph(json.loads(self._body()))
                from study_predict import predict_graph
                try:
                    return self._json({"prediction": predict_graph(g)})
                except Exception as e:  # optional feature: never fail loudly
                    return self._json({"prediction": None, "note": f"prediction unavailable: {e}"})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            traceback.print_exc()
            return self._json({"error": str(e)}, 400)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Honest Performance Stickers app (laptop mode)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    if not (WEB / "data" / "study.json").exists():
        print("Building app data files...")
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_data", Path(__file__).with_name("build_data.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Honest Performance Stickers app running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
