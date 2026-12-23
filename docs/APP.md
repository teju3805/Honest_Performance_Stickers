# HPS Studio — the Honest Performance Stickers app

HPS Studio is the project's desktop app. A five-step guided wizard takes you from a Max-Cut graph to finished, checkable stickers:

1. **Graph** — pick one of the study's 280 graphs (or the 36 check graphs), generate one, open a G-set or CSV file, or draw your own (add nodes and edges, set weights, undo/redo). The inspector shows the exact optimum and, in the desktop app, the prediction model's estimate of p = 1 QAOA quality.
2. **Solvers** — tick the classical solvers (simulated annealing, parallel tempering, Goemans–Williamson, local search, random cut) and add QAOA settings (optimizer, depth 1–5, noise per gate, tuned or random start, evaluation budget). Quick set-ups: depth 1-2-3, all optimizers, with and without noise. All settings are the study's frozen tuned ones.
3. **Run** — one row per solver with live status, a progress bar and Stop.
4. **Stickers** — the verdict in one sentence, a results table (grade, runs that found the optimum, 95% interval, per-sample quality, best of 40, time per run) and, for the selected row, its energy-label sticker plus the best cut drawn on the graph; for QAOA also the optimizer's progress and the final state's cut distribution.
5. **Export** — choose what to save (a one-page run report for reviews, PNG/SVG sticker images, the checkable JSON files, printable labels, the graph file) and save it all into one new folder.

The sidebar also has a **Playground** (split a graph by hand against random, QAOA and the optimum; drive annealing with a temperature slider; drag through QAOA's p = 1 angle landscape and measure it; computed live in JavaScript for learning, never used for stickers), **Past runs** (last 25, kept on this computer), **Study results** (the Semester VIII heatmap and findings), **Check a sticker** (tamper check, Python checker too) and **Help**.

## Install it as an app (Mac and Windows)

Once, from the project folder, in the project's Python environment (see `START_HERE.md`):

```
pip install pywebview
python hps.py install-app
```

- **Mac:** adds **HPS Studio** to Applications (Launchpad, Spotlight). Open it like any app; right-click its Dock icon → Options → Keep in Dock.
- **Windows:** adds **HPS Studio** to the Start menu and the Desktop.

It opens in its own window (the operating system's web view: WebKit on Mac, Edge WebView2 on Windows), with no browser or address bar. Behind it the study's own Python code runs on this computer only: NASA PySA (SA, PT), the fast QAOA engine cross-checked against NASA HybridQ, CVXPY (Goemans–Williamson), `noisy_dm.py` for noise. Saving uses the system's Save and folder dialogs. Run `install-app` again if you move the project folder. Startup problems on a Mac are written to `~/Library/Logs/HPS Studio.log`.

Other ways to start it: `python hps.py desktop` (same window, from a terminal) or `python hps.py app` (in your web browser at http://127.0.0.1:8765).

Limits with the real solvers: exact optimum 22 nodes, QAOA 20, noise 10. If no Python service is behind the page, it falls back to the browser engine: JavaScript versions of the algorithms, no COBYLA, QAOA 16 nodes, noise 9, and its stickers say `browser-js` in their provenance.

## The website version

**https://hps-studio.vercel.app** is the same app with the same real solvers, running on Vercel, so nobody has to install anything. All four optimizers (COBYLA included), noise, the HybridQ check and Python-made stickers work there.

| | Desktop app | Website |
|---|---|---|
| Exact optimum | 22 nodes | 20 nodes |
| QAOA | 20 nodes | 16 nodes |
| Noisy QAOA | 10 nodes | 8 nodes |
| Settings | tuned | tuned only |
| Timings | one computer | a shared cloud server, so they vary more (each sticker says so) |

After a quiet spell the first run waits around ten seconds while the server wakes. Use the desktop app for anything where run time matters. `https://hps-studio.vercel.app/api/selftest` runs every solver once and reports whether all the stickers are valid.

How it is built: `deploy/api/solver.py` calls the same steps as the desktop server (`prepare`, `run_one`, `finish_entry` in `app/server.py`). The page asks for a few runs at a time, because the server keeps nothing between requests. Goemans-Williamson goes straight to Clarabel, the solver CVXPY uses, which keeps the package under Vercel's size limit. `python deploy/build_web.py OUT_DIR` generates the folder that lives on the `vercel` branch. Do not edit that branch by hand, and note that pushing to it does not redeploy: the Vercel project `hps-studio` is not linked to GitHub, so choose the branch when creating a new deployment.

## How the browser engine was checked

`app/tests/engine.test.mjs` (run in CI) compares it with the Python code:

- exact optima equal the dataset's;
- noiseless QAOA expected cut equals `fast_qaoa.py` to about 2 × 10⁻¹³, and noisy QAOA equals `noisy_dm.py` to about 3 × 10⁻¹⁴ (both on random angles, several graphs);
- every solver produces stickers that pass `python hps.py validate`, and all 2,520 Python study stickers pass the JavaScript validator — so the fingerprint is computed identically in both languages;
- an edited sticker is rejected.

`tests/test_desktop.py` checks the save dialogs and the Mac/Linux installers. `tests/test_app_server.py` runs a small job through the laptop server (SA, random, noiseless and noisy QAOA) and checks every sticker and every reported best cut.

## Files

```
desktop/hps_desktop.py desktop window (pywebview) + native save dialogs, `python hps.py desktop`
desktop/install.py     `python hps.py install-app`: Mac .app bundle, Windows shortcuts, Linux launcher
desktop/icon.*         app icon (png, icns, ico)
app/server.py          local solver service (standard library); also `python hps.py app`
app/build_data.py      builds app/web/data/*.json from the repository
app/web/index.html     the app
app/web/css/app.css
app/web/js/app.js      the wizard and other screens
app/web/js/report.js   one-page run report
app/web/js/engine.js   browser solvers (also used by the tests in Node)
app/web/js/sticker.js  sticker format v1 in JavaScript, Python-compatible fingerprint
app/web/js/runner.js   picks the laptop server or the browser worker
app/web/js/worker.js   runs the browser engine off the main thread
app/web/js/graphview.js, charts.js, stickersvg.js, zip.js
app/tests/             engine cross-checks against the Python code
```

After re-running the study, refresh the app's data with `python app/build_data.py`.
