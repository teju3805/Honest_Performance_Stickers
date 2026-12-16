# Semester VIII guide — what was added and how to run it

Everything here builds on the November pilot (stages 1–9), which is unchanged. The order below is the order things must happen in; the git history shows each step was committed before the next one produced results.

## 1. What each new file does

| File | Purpose |
|---|---|
| `ANALYSIS_PLAN.md` | Pre-registered plan: metrics, tuning protocol, tests, figures, sticker grades. Committed before any tuning or benchmark result. |
| `fast_qaoa.py`, `native/qaoa_kernel.c` | Fast QAOA statevector engine with the same conventions as the HybridQ circuit. Checked against HybridQ in `tests/test_semester8.py`. |
| `analytic_p1.py` | Exact p = 1 QAOA expected cut for unweighted graphs of any size (no simulation). |
| `noisy_dm.py` | Density-matrix QAOA with exactly HybridQ's depolarizing noise model, about 50× faster at 8 nodes. |
| `baselines.py` | Random cut, one-flip local search, Goemans–Williamson. |
| `stats_tools.py` | Wilson intervals, TTS99 with intervals, bootstrap, paired Wilcoxon, performance and data profiles. |
| `study_runs.py` | One-run functions shared by tuning and benchmark (so both measure the same way). |
| `study_timing.py` | Timing test (run times only). |
| `study_tuning.py` | Equal-effort tuning on the tuning split → `results/study/tuning_choice.json`. |
| `study_benchmark.py` | Full benchmark grid → `results/study/benchmark_runs.jsonl`. |
| `study_noise.py` | Noise study, all four optimizers. |
| `study_gset.py` | p = 1 QAOA on large G-set graphs vs SA / PT. |
| `study_predict.py` | Model predicting QAOA quality from graph features. |
| `study_analysis.py` | All pre-registered tests and figures, writes `summary.json` and every sticker. |
| `study_explorer.py` | Builds the interactive explorer `docs/explorer/index.html`. |
| `sticker_v1.py`, `docs/STICKER_SPEC.md` | Sticker format v1: fields, A–G grade, provenance, tamper fingerprint. |
| `hps.py` | Command-line tool: `run`, `validate`, `predict`, `build-kernel`, `info`. |
| `hardware/ibm_qaoa.py` | Real IBM hardware check of the noise model (run by the team). |
| `.github/workflows/tests.yml`, `Dockerfile`, `requirements.txt` | Automatic tests on GitHub and a reproducible environment. |
| `CITATION.cff`, `.zenodo.json` | Citation metadata for a Zenodo DOI. |

## 2. Setting up

**Easiest (any OS): Docker**
```
docker build -t hps .
docker run --rm -it hps                       # runs the tests
docker run --rm -it -v %cd%/results:/hps/results hps python hps.py info
```

**Windows, as before** (Python 3.10, PowerShell):
```
py -3.10 -m venv .venv-hq
.\.venv-hq\Scripts\Activate.ps1
pip install -r requirements.txt
pip install git+https://github.com/nasa/pysa
pip install --no-deps git+https://github.com/nasa/hybridq
$env:HYBRIDQ_DISABLE_CPP_CORE = "1"
python hps.py info
```
Without a C compiler the QAOA engine is the NumPy one: correct, but about 10× slower at 20 nodes. That is fine for `hps run` and the tests. To re-run the full benchmark on Windows, use WSL 2 (Ubuntu) or Docker, where `python fast_qaoa.py --build` compiles the C kernel.

## 3. Reproducing the study (Linux, WSL or Docker)

```
python fast_qaoa.py --build
python -m pytest -q tests/
python study_timing.py
python study_tuning.py --workers 2        # about 1 hour on 2 cores
python study_benchmark.py --workers 2     # about 1.5 hours on 2 cores
python study_noise.py --workers 2
python study_gset.py                      # uses gset/ files if present
python study_predict.py labels && python study_predict.py fit
python study_analysis.py
python study_explorer.py
```
Every long step writes a resumable ledger: if it stops, run the same command again and it continues.

## 4. Things only the team can do

1. **Review and merge** the branches `fix/independent-repeats-sa-cooling` and `semester8/full-study` into `main`.
2. **Real G-set files.** Download G1, G2, G3, G14, G15, G22, G43, G48, G49, G55 from https://web.stanford.edu/~yyye/yyye/Gset/ into `gset/`, fill best-known values with their source in `gset/best_known.csv`, then run `python study_gset.py`.
3. **IBM hardware.** Make a free IBM Quantum account, save your key on your own laptop only (see the top of `hardware/ibm_qaoa.py`), then `prepare`, `check`, `run --fake`, `run`, `analyse`.
4. **Licence.** Choose a licence (for example MIT or Apache-2.0) and add a `LICENSE` file; Zenodo needs one.
5. **Zenodo DOI.** Log in to zenodo.org with GitHub, enable the repository, create a GitHub release; Zenodo reads `.zenodo.json` and issues a DOI.
6. **GitHub Pages (optional).** Settings → Pages → deploy from branch, folder `/docs`; the explorer is then at `.../explorer/`.
