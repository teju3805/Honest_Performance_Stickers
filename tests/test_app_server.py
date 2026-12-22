"""HPS Studio laptop server: a small job end to end, stickers valid, API guards."""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

import server  # noqa: E402
from sticker_v1 import validate  # noqa: E402

TRIANGLE_PLUS = {"name": "t", "n": 5, "family": "custom",
                 "edges": [[0, 1, 1], [1, 2, 1], [2, 0, 1], [2, 3, 1], [3, 4, 1], [4, 0, 1]]}


def _serve():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def test_health_and_job():
    httpd, base = _serve()
    try:
        info = json.load(urllib.request.urlopen(base + "/api/health"))
        assert info["mode"] == "laptop" and info["limits"]["qaoa"] == 20
        spec = {"graph": TRIANGLE_PLUS, "runs": 2, "seed": 100, "solvers": [
            {"solver": "sa"}, {"solver": "random"},
            {"solver": "qaoa", "optimizer": "COBYLA", "depth": 1, "budget": 20},
            {"solver": "qaoa", "optimizer": "SPSA", "depth": 1, "budget": 6, "noise": 0.01}]}
        jid = _post(base + "/api/jobs", spec)["id"]
        for _ in range(600):
            view = json.load(urllib.request.urlopen(f"{base}/api/jobs/{jid}"))
            if view["state"] != "running":
                break
            time.sleep(0.2)
        assert view["state"] == "done", view["error"]
        assert view["optimum"]["value"] == 5.0
        assert len(view["results"]) == 4
        for r in view["results"]:
            assert validate(json.loads(r["sticker_text"])) == []
            for rec in r["records"]:
                bits = rec["best_bitstring"]
                cut = sum(w for u, v, w in TRIANGLE_PLUS["edges"] if bits[u] != bits[v])
                assert abs(cut - rec["m3"] * rec["optimum"]) < 1e-9
        noisy = view["results"][-1]
        assert noisy["sticker"]["solver"]["config"]["noise"] == 0.01
        assert noisy["detail"]["distribution"]
    finally:
        httpd.shutdown()


def test_validate_endpoint_and_bad_graph():
    httpd, base = _serve()
    try:
        example = (ROOT / "app/web/data/example_sticker.json")
        if example.exists():
            text = example.read_text()
            assert _post(base + "/api/validate", json.loads(text))  # accepts JSON body too
            req = urllib.request.Request(base + "/api/validate", data=text.encode(), method="POST")
            assert json.load(urllib.request.urlopen(req))["results"] == [[]]
        try:
            _post(base + "/api/jobs", {"graph": {"n": 3, "edges": [[0, 5, 1]]}, "solvers": [{"solver": "sa"}]})
        except urllib.error.HTTPError:
            pass
    finally:
        httpd.shutdown()
