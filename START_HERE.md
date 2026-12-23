# Start here — Semester VIII study (for the team)

This folder is the whole project as of branch `semester8/full-study` on
https://github.com/teju3805/Honest_Performance_Stickers (the November pilot plus the full Semester VIII study).
Nothing on `main` has been changed; this branch is waiting for the team's review.

## 1. Just look at the results (no installation)

| Open this | What you see |
|---|---|
| `docs/explorer/index.html` (double-click, opens in a browser) | Interactive explorer: every solver on every graph; click a cell to read its sticker |
| `docs/RESULTS.md` | Full write-up with every table and number |
| `results/study/figures/` | The six figures (PNG) |
| `results/study/stickers/*.html` | Example stickers |
| `ANALYSIS_PLAN.md` | The plan, committed before any result, and the list of deviations at the end |

Headline: tuned SA and PT found the exact optimum in 100% of runs; the best QAOA setting (COBYLA, p = 3) in 87.9%.
Details and every other finding are in `docs/RESULTS.md`.

## 2. The app: HPS Studio

After the setup below, run `pip install pywebview` and `python hps.py install-app` once: HPS Studio then opens
from Applications (Mac) or the Start menu (Windows) like any other app. It walks you through five steps (graph,
solvers, run, stickers, export) using the real study code. Full guide: `docs/APP.md`.

## 3. Run it yourself (about 15 minutes to set up)

Python **3.10** is required (HybridQ does not install on newer versions).

**Windows (PowerShell):**
```
py -3.10 -m venv .venv-hq
.\.venv-hq\Scripts\Activate.ps1
$env:HYBRIDQ_DISABLE_CPP_CORE = "1"
pip install -r requirements.txt
pip install git+https://github.com/nasa/pysa
pip install --no-deps git+https://github.com/nasa/hybridq
```

**Linux / macOS / WSL:** the same commands with `python3.10 -m venv .venv-hq`, `source .venv-hq/bin/activate`
and `export HYBRIDQ_DISABLE_CPP_CORE=1` (before the `pip install` lines, or HybridQ fails to install).

**Nothing to install:** the app also runs at https://hps-studio.vercel.app.

**Or Docker (any OS):** `docker build -t hps .` then `docker run --rm -it hps`.

Then, in this folder:
```
python hps.py info                                            # checks the setup
python -m pytest -q tests/                                    # 24 tests, a few seconds
python hps.py validate results/study/stickers.jsonl           # checks all 2,520 stickers
python hps.py run instances/benchmark/er_n10_p25_s5021.txt --runs 3 --out my_stickers
python verify/recompute_summary.py results/study              # re-derives the headline numbers from raw data
python hps.py app                                             # opens HPS Studio in your browser
```
`hps.py run` works on any graph file (G-set format, or a CSV of `u,v[,w]`) and writes one sticker per solver.

## 4. Re-run the whole study

See `docs/SEMESTER8_GUIDE.md`, section 3. It takes about 4–5 hours on a 2-core machine and is easiest on
Linux, WSL or Docker, where `python fast_qaoa.py --build` compiles the fast C engine (on plain Windows the NumPy
engine is used: correct, but much slower at 20 nodes). Every step resumes where it stopped if interrupted.

## 5. Left for the team

1. Review and merge `fix/independent-repeats-sa-cooling`, then `semester8/full-study`.
2. Put the real G-set files (G1, G2, G3, G14, G15, G22, G43, G48, G49, G55 from https://web.stanford.edu/~yyye/yyye/Gset/)
   in `gset/`, fill in `gset/best_known.csv`, and run `python study_gset.py`, then `study_analysis.py`, `study_report.py`, `study_explorer.py`.
3. Real IBM hardware run with your own IBM Quantum account — keep your API key on your own laptop, never in the repo:
   `python hardware/ibm_qaoa.py run` then `python hardware/ibm_qaoa.py analyse` (instructions at the top of that file).
4. Choose a licence; then Zenodo DOI (`.zenodo.json`, `CITATION.cff`) and GitHub Pages for `docs/explorer/`.
