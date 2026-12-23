"""
The web version's solver service (one Vercel Python function).

It runs the same code as the desktop app: app/server.py's prepare, run_one and
finish_entry. Nothing is kept between requests, so the page asks for a few runs
at a time and hands the finished runs back when it wants the sticker:

    GET  /api/health             versions and limits (?warm=1 also compiles PySA)
    POST /api/run                {graph, entry, seeds} -> as many runs as fit in SLICE seconds
    POST /api/sticker            {graph, entry, raw, source} -> the sticker for those runs
    POST /api/validate, /api/predict   as in the desktop app
"""
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")
ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "app", ROOT / "vendor"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import server  # noqa: E402  (app/server.py)

server.LIMITS.update(exact=20, qaoa=16, noisy=8, nodes=60, runs=30)
MAX_EVALUATIONS, MAX_DEPTH = 500, 5
SLICE = 8.0          # seconds of solving per request; the page asks again for the rest
CLOUD_NOTE = "Timed on a shared cloud server, so its seconds vary more than on one computer."


def health(query, _body):
    if query.get("warm"):
        for solver in ("sa", "pt"):
            server.warm_up(solver)
    return {**server.info(), "mode": "cloud", "predict_model": True}


def check(g, entry):
    server.check_entry(g, entry)
    if not 1 <= int(entry.get("depth", 1)) <= MAX_DEPTH:
        raise ValueError(f"Depth must be 1 to {MAX_DEPTH} in the web version.")
    if not 1 <= int(entry.get("budget", 100)) <= MAX_EVALUATIONS:
        raise ValueError(f"Evaluations must be 1 to {MAX_EVALUATIONS} in the web version.")
    if entry.get("config") or entry.get("options"):
        raise ValueError("The web version uses the study's tuned settings only.")


def run(_query, body):
    q = json.loads(body)
    seeds = [int(s) for s in q["seeds"]][:server.LIMITS["runs"]]
    g, optimum = server.prepare(q["graph"])
    entry = q["entry"]
    check(g, entry)
    server.warm_up(entry["solver"])
    raw, source, start = [], "", time.perf_counter()
    for seed in seeds:
        rec, source = server.run_one(g, entry, seed)
        # sent as text: a browser would turn 1.0 into 1 on the way back
        raw.append(json.dumps(rec, default=float))
        if time.perf_counter() - start > SLICE:
            break
    return {"optimum": optimum, "raw": raw, "source": source}


def sticker(_query, body):
    q = json.loads(body)
    g, _ = server.prepare(q["graph"])
    check(g, q["entry"])
    records = [json.loads(r) for r in q["raw"]][:server.LIMITS["runs"]]
    source = str(q.get("source") or "tuned in the study")[:80]
    return server.finish_entry(g, q["entry"], records, [f"Settings: {source}.", CLOUD_NOTE])


def validate(_query, body):
    from sticker_v1 import validate as check_sticker
    out = []
    items = [l for l in body.splitlines() if l.strip()] if "\n{" in body else [body]
    for item in items[:5000]:
        try:
            out.append(check_sticker(json.loads(item)))
        except json.JSONDecodeError as e:
            out.append([f"Not valid JSON: {e}"])
    return {"results": out}


def predict(_query, body):
    from study_predict import predict_trees
    return {"prediction": predict_trees(server.make_graph(json.loads(body)))}


GET = {"health": health}
POST = {"run": run, "sticker": sticker, "validate": validate, "predict": predict}


class handler(BaseHTTPRequestHandler):
    def _answer(self, table):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        op = query.get("op") or url.path.rstrip("/").split("/")[-1]
        status = 200
        try:
            if op not in table:
                status, out = 404, {"error": "not found"}
            else:
                size = int(self.headers.get("Content-Length") or 0)
                if size > 4_500_000:
                    raise ValueError("That request is too large for the web version.")
                out = table[op](query, self.rfile.read(size).decode("utf-8") if size else "")
        except (ValueError, KeyError, TypeError) as e:
            status, out = 400, {"error": str(e)}
        except Exception as e:
            traceback.print_exc()
            status, out = 500, {"error": f"The solver stopped: {e}"}
        data = json.dumps(out, default=float).replace("Infinity", "null").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._answer(GET)

    def do_POST(self):
        self._answer(POST)

    def log_message(self, *args):
        pass
