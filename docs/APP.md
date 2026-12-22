# HPS Studio — the Honest Performance Stickers app

HPS Studio is the graphical front end of the project. Pick or draw a Max-Cut graph, run QAOA and the classical solvers on it, and get one Honest Performance Sticker per solver, with the A–G grade, the 95% interval, the best cut drawn on the graph, and QAOA's optimizer progress and final-state distribution. It also lets you browse the study's 2,520 stickers and check sticker files for tampering.

It runs in two ways, with the same screens:

| | Laptop app | Browser version (link) |
|---|---|---|
| Start | `python hps.py app` | open the shared link |
| Solvers | the study's Python code: NASA PySA (SA, PT), fast QAOA engine cross-checked against NASA HybridQ, CVXPY (Goemans–Williamson), `noisy_dm.py` | the same algorithms rewritten in JavaScript (`app/web/js/engine.js`) |
| QAOA optimizers | COBYLA, Nelder–Mead, SPSA, Adam | Nelder–Mead, SPSA, Adam (COBYLA has no JavaScript version) |
| Limits | exact optimum 22 nodes, QAOA 20, noise 10 | exact optimum 20, QAOA 16, noise 9 |
| Stickers | identical to `python hps.py run` | same format; provenance says `browser-js` |

The page detects which mode it is in (it asks for `/api/health`) and shows it in the top-right badge.

## Starting the laptop app

From the project folder, with the same Python 3.10 environment as the rest of the project (see `START_HERE.md`):

```
python hps.py app
```

Your browser opens http://127.0.0.1:8765. The server uses the standard library only and listens on this computer only; nothing is sent anywhere. Stop it with Ctrl+C. Use `--port 9000` for another port, `--no-browser` to not open a tab.

If the C kernel is built (`python hps.py build-kernel`, Linux/WSL/macOS), QAOA is about 10× faster at 20 nodes; without it the NumPy engine is used.

## What each screen does

- **Test** — the graph editor. Get a graph from the dataset (the 280 study graphs plus the 36 check graphs, with exact optima), generate one (the study's families, plus cycle, grid, complete), upload a G-set text file or a CSV with `u,v[,w]` columns, or draw one: *Add node* (click), *Add edge* (drag from node to node), *Erase*, *Move* (drag nodes; click an edge to set its weight). Undo/redo (Ctrl+Z / Ctrl+Shift+Z), Tidy (re-layout), Save graph (G-set text). Pick solvers and any number of QAOA configurations (optimizer, depth 1–5, noise 0–0.05, tuned or random start, evaluation budget), runs per solver and first seed, then *Run and make stickers*. The laptop app also shows the prediction model's estimate of p = 1 QAOA quality for the graph.
- **Stickers** — the result of the last run: a headline, one card per solver, success-probability bars with Wilson intervals, per-sample-quality bars, and the selected sticker as an energy label with the best cut drawn on the graph. For QAOA: expected cut at every objective evaluation (all depths) and the probability of each cut value in the final state. Download each sticker as PNG, SVG, printable HTML or JSON, copy the JSON, or *Download all* as a zip (JSON + HTML + SVG for every solver, the graph, and a README).
- **Explore study** — the Semester VIII results: heatmap of every solver on every benchmark graph (success, per-sample quality or best-of-40), click a cell for its sticker and *Test this graph*; the verdict-flip test, the noise study, break-even gate speed and the large-graph p = 1 results.
- **Check** — drop or paste sticker files (.json, or .jsonl with many). Each is checked against the v1 format and its fingerprint (SHA-256 of the content). In the laptop app the Python validator checks it too. *Try an edited one* shows a tampered study sticker being caught.
- **History** — your last 25 runs, kept in this browser only. Open one again or load its graph.
- **Learn** — how to read a sticker, what each number means, the solvers, and the two modes.

## How the browser engine was checked

`app/tests/engine.test.mjs` (run in CI) compares it with the Python code:

- exact optima equal the dataset's;
- noiseless QAOA expected cut equals `fast_qaoa.py` to about 2 × 10⁻¹³, and noisy QAOA equals `noisy_dm.py` to about 3 × 10⁻¹⁴ (both on random angles, several graphs);
- every solver produces stickers that pass `python hps.py validate`, and all 2,520 Python study stickers pass the JavaScript validator — so the fingerprint is computed identically in both languages;
- an edited sticker is rejected.

`tests/test_app_server.py` runs a small job through the laptop server (SA, random, noiseless and noisy QAOA) and checks every sticker and every reported best cut.

## Files

```
app/server.py          laptop server (standard library), started by `python hps.py app`
app/build_data.py      builds app/web/data/*.json from the repository
app/web/index.html     the app
app/web/css/app.css
app/web/js/app.js      screens and state
app/web/js/engine.js   browser solvers (also used by the tests in Node)
app/web/js/sticker.js  sticker format v1 in JavaScript, Python-compatible fingerprint
app/web/js/runner.js   picks the laptop server or the browser worker
app/web/js/worker.js   runs the browser engine off the main thread
app/web/js/graphview.js, charts.js, stickersvg.js, zip.js
app/tests/             engine cross-checks against the Python code
```

After re-running the study, refresh the app's data with `python app/build_data.py`.
