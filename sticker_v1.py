"""
Honest Performance Sticker, format version 1 (docs/STICKER_SPEC.md).

A sticker summarises 10 (or more) independent runs of one solver
configuration on one instance. It is a JSON document with a fixed set of
fields, a grade from A to G, and provenance (code version, packages,
machine, time, seeds) so anyone can check where the numbers came from.

    make_sticker(records)  -> dict      (records from study_runs.py)
    validate(sticker)      -> list of problems (empty = valid)
    render_html(sticker)   -> str       (printable label)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import html
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np

from stats_tools import tts99, wilson_interval

SCHEMA_VERSION = "hps-sticker/1.0"
GRADE_THRESHOLDS = (("A", 0.95), ("B", 0.75), ("C", 0.50), ("D", 0.25), ("E", 0.05))
GRADE_TEXT = {
    "A": "finds the optimum almost every run",
    "B": "usually finds the optimum",
    "C": "finds the optimum at least half the time",
    "D": "finds the optimum sometimes",
    "E": "rarely finds the optimum",
    "F": "found the optimum at least once",
    "G": "never found the optimum",
}

REQUIRED = {
    "schema": str, "instance": dict, "solver": dict, "runs": int,
    "success": dict, "quality": dict, "cost": dict, "tts99": dict,
    "grade": str, "provenance": dict, "limitations": list,
}


def grade(success_probability: float) -> str:
    """Pre-registered thresholds (ANALYSIS_PLAN.md §9) on the point estimate."""
    for letter, threshold in GRADE_THRESHOLDS:
        if success_probability >= threshold:
            return letter
    return "F" if success_probability > 0 else "G"


def _package_versions():
    out = {}
    for name in ("numpy", "scipy", "networkx", "hybridq", "pysa", "cvxpy", "clarabel"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def provenance(seeds) -> dict:
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    cwd=root, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        built = root / "BUILD_COMMIT"   # written by deploy/build_web.py
        commit, dirty = (built.read_text().strip(), False) if built.exists() else (None, None)
    try:
        from fast_qaoa import available_engine
        engine = available_engine()
    except Exception:
        engine = None
    return {
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "packages": _package_versions(),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "qaoa_engine": engine,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "seeds": sorted(int(s) for s in seeds),
    }


def make_sticker(records: list[dict], extra_limitations: list[str] | None = None) -> dict:
    if not records:
        raise ValueError("no runs")
    first = records[0]
    keys = {(r["instance"], r["solver"], json.dumps(r["config"], sort_keys=True)) for r in records}
    if len(keys) != 1:
        raise ValueError("records must share one instance, solver and configuration")
    runs = len(records)
    k = int(sum(bool(r["success"]) for r in records))
    low, high = wilson_interval(k, runs)
    seconds = float(np.mean([r["seconds"] for r in records]))
    is_qaoa = first["solver"] == "qaoa"
    time_kind = "simulation seconds on a classical computer" if is_qaoa else "wall-clock seconds"
    t = tts99(k, runs, seconds)
    m2 = [r["m2"] for r in records if r.get("m2") is not None]

    limitations = []
    if is_qaoa:
        limitations += [
            "Noiseless statevector simulation; real hardware adds noise.",
            "Run time is classical simulation time, not quantum hardware time.",
            "Per-sample quality is the exact expected cut of the final state.",
        ]
    if runs < 10:
        limitations.append(f"Only {runs} runs: the success interval is wide.")
    limitations += list(extra_limitations or [])

    cost = {"seconds_per_run": seconds, "time_kind": time_kind}
    if is_qaoa:
        cost["objective_evaluations"] = float(np.mean([r["evaluations"] for r in records]))
        cost["cumulative_evaluations"] = float(np.mean([r["cumulative_evaluations"] for r in records]))
    if "sweeps_total" in first:
        cost["sweeps_per_run"] = first["sweeps_total"]

    sticker = {
        "schema": SCHEMA_VERSION,
        "instance": {"name": first["instance"], "nodes": first["n"], "edges": first["m"],
                     "family": first.get("family"), "optimum": first["optimum"],
                     "optimum_kind": "exact (brute force)"},
        "solver": {"name": first["solver"], "config": first["config"]},
        "runs": runs,
        "success": {"definition": "best of 40 output cuts equals the exact optimum",
                    "successes": k, "probability": k / runs,
                    "wilson95": [low, high]},
        "quality": {
            "per_sample_ratio": float(np.mean(m2)) if m2 else None,
            "best_of_40_ratio": float(np.mean([r["m3"] for r in records])),
            "p_optimal": float(np.mean([r["p_optimal"] for r in records])) if is_qaoa else None,
        },
        "cost": cost,
        "tts99": {"seconds": t["tts99"], "interval95": [t["tts99_low"], t["tts99_high"]],
                  "time_kind": time_kind},
        "grade": grade(k / runs),
        "provenance": provenance(r["seed"] for r in records),
        "limitations": limitations,
    }
    body = json.dumps({k2: v for k2, v in sticker.items() if k2 != "provenance"}, sort_keys=True)
    sticker["fingerprint"] = hashlib.sha256(body.encode()).hexdigest()[:16]
    return sticker


def validate(sticker: dict) -> list[str]:
    problems = []
    for field, kind in REQUIRED.items():
        if field not in sticker:
            problems.append(f"missing field: {field}")
        elif not isinstance(sticker[field], kind):
            problems.append(f"{field} should be {kind.__name__}")
    if problems:
        return problems
    if sticker["schema"] != SCHEMA_VERSION:
        problems.append(f"unknown schema {sticker['schema']}")
    s = sticker["success"]
    if not 0 <= s.get("successes", -1) <= sticker["runs"]:
        problems.append("successes outside 0..runs")
    if not np.isclose(s.get("probability", -1), s.get("successes", 0) / max(sticker["runs"], 1)):
        problems.append("success probability does not equal successes / runs")
    low, high = s.get("wilson95", [None, None])
    if low is None or not (0 <= low <= s["probability"] <= high <= 1):
        problems.append("Wilson interval inconsistent with the probability")
    if sticker["grade"] != grade(s.get("probability", 0)):
        problems.append("grade does not match the pre-registered thresholds")
    q = sticker["quality"]
    for name in ("per_sample_ratio", "best_of_40_ratio"):
        v = q.get(name)
        if v is not None and not 0 <= v <= 1 + 1e-9:
            problems.append(f"{name} outside [0, 1]")
    if not sticker["provenance"].get("seeds"):
        problems.append("provenance has no seeds")
    if "fingerprint" in sticker:
        body = json.dumps({k: v for k, v in sticker.items() if k not in ("provenance", "fingerprint")},
                          sort_keys=True)
        if hashlib.sha256(body.encode()).hexdigest()[:16] != sticker["fingerprint"]:
            problems.append("fingerprint does not match the content (sticker was edited)")
    return problems


GRADE_COLOURS = {"A": "#1a7f37", "B": "#4c9a2a", "C": "#9a8a00", "D": "#c27c0e",
                 "E": "#c2530e", "F": "#b42318", "G": "#7a1212"}


def render_html(sticker: dict) -> str:
    e = html.escape
    s, q, c, t = sticker["success"], sticker["quality"], sticker["cost"], sticker["tts99"]
    inst, solver = sticker["instance"], sticker["solver"]
    letter = sticker["grade"]

    def fmt(x, digits=3):
        return "—" if x is None else (f"{x:.{digits}f}" if isinstance(x, float) else str(x))

    def secs(x):
        if x is None or not np.isfinite(x):
            return "not reached"
        return f"{x * 1000:.3g} ms" if x < 0.1 else f"{x:.3g} s"

    tts = secs

    bars = "".join(
        f'<div class="bar{" on" if g == letter else ""}" style="--c:{GRADE_COLOURS[g]};width:{40 + 8 * i}%">'
        f"<span>{g}</span></div>" for i, g in enumerate("ABCDEFG"))
    rows = [
        ("Success (best of 40 = optimum)", f"{s['successes']}/{sticker['runs']} runs · "
                                           f"{s['probability']:.0%} (95%: {s['wilson95'][0]:.0%}–{s['wilson95'][1]:.0%})"),
        ("Per-sample quality", fmt(q["per_sample_ratio"])),
        ("Best-of-40 quality", fmt(q["best_of_40_ratio"])),
        ("Probability of an optimal cut (QAOA)", fmt(q.get("p_optimal"), 4) if q.get("p_optimal") is not None else "—"),
        ("Time per run", f"{secs(c['seconds_per_run'])} ({e(c['time_kind'])})"),
        ("TTS99", f"{tts(t['seconds'])} (95%: {tts(t['interval95'][0])} – {tts(t['interval95'][1])})"),
    ]
    if "objective_evaluations" in c:
        rows.append(("Objective evaluations", f"{c['objective_evaluations']:.0f} this depth, "
                                              f"{c['cumulative_evaluations']:.0f} cumulative"))
    if "sweeps_per_run" in c:
        rows.append(("Sweeps per run", f"{c['sweeps_per_run']:,}"))
    table = "".join(f"<tr><th>{e(a)}</th><td>{e(b)}</td></tr>" for a, b in rows)
    lims = "".join(f"<li>{e(x)}</li>" for x in sticker["limitations"]) or "<li>None recorded.</li>"
    prov = sticker["provenance"]
    config = ", ".join(f"{k}={v}" for k, v in solver["config"].items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sticker {e(inst['name'])} {e(solver['name'])}</title>
<style>
:root{{--bg:#fff;--fg:#14171a;--mute:#5b6470;--line:#d6dbe1;--card:#f7f8fa}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e8eaed;--mute:#9aa3ad;--line:#2b3138;--card:#181c21}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;padding:16px}}
.label{{max-width:560px;margin:auto;border:2px solid var(--fg);border-radius:10px;padding:18px;background:var(--card)}}
h1{{font-size:20px;margin:0}} .sub{{color:var(--mute);margin:2px 0 14px}}
.scale{{display:grid;gap:4px;margin:10px 0 4px}}
.bar{{background:var(--c);color:#fff;font-weight:700;padding:2px 8px;border-radius:0 6px 6px 0;opacity:.35}}
.bar.on{{opacity:1;outline:3px solid var(--fg)}}
.verdict{{font-size:16px;margin:6px 0 14px}} .verdict b{{font-size:28px;vertical-align:middle;color:{GRADE_COLOURS[letter]}}}
table{{width:100%;border-collapse:collapse}} th,td{{text-align:left;padding:6px 4px;border-top:1px solid var(--line);vertical-align:top}}
th{{font-weight:500;color:var(--mute);width:48%}}
h2{{font-size:14px;margin:14px 0 4px}} ul{{margin:0;padding-left:18px;color:var(--mute)}}
.prov{{font:12px/1.4 ui-monospace,Menlo,Consolas,monospace;color:var(--mute);margin-top:12px;word-break:break-all}}
</style></head><body><div class="label">
<h1>Honest Performance Sticker</h1>
<div class="sub">{e(solver['name'].upper())} on {e(inst['name'])} · {inst['nodes']} nodes, {inst['edges']} edges · exact optimum {inst['optimum']:g}</div>
<div class="scale">{bars}</div>
<div class="verdict"><b>{letter}</b> — {e(GRADE_TEXT[letter])}</div>
<table>{table}</table>
<h2>Settings</h2><div class="sub">{e(config)}</div>
<h2>Limitations</h2><ul>{lims}</ul>
<div class="prov">{e(sticker['schema'])} · fingerprint {e(sticker.get('fingerprint', ''))}<br>
commit {e(str(prov.get('git_commit'))[:12])}{' (uncommitted changes)' if prov.get('uncommitted_changes') else ''} · {e(prov.get('machine', ''))} · Python {e(prov.get('python', ''))}<br>
seeds {e(', '.join(map(str, prov.get('seeds', []))))} · {e(prov.get('created_utc', ''))}</div>
</div></body></html>"""
