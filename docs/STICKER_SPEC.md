# Honest Performance Sticker — format v1 (`hps-sticker/1.0`)

A sticker is the result of **one solver configuration on one Max-Cut instance**, summarised over independent runs (10 in the study). It is a JSON document, produced by `sticker_v1.make_sticker`, checked by `python hps.py validate`, and printed as a label by `sticker_v1.render_html`.

## Why a fixed format

Published quantum-optimisation results often leave out the conditions that decide them: how much tuning each side got, how many samples were drawn, what counts as success, and how time was measured. The sticker makes those fields mandatory, so a result cannot be quoted without them, and adds a fingerprint so an edited sticker is detected.

## Fields

| Field | Meaning |
|---|---|
| `schema` | `hps-sticker/1.0` |
| `instance` | name, nodes, edges, family, exact optimum and how it was obtained |
| `solver` | solver name and the exact configuration used (tuned settings, depth, budget) |
| `runs` | number of independent runs (different seeds) |
| `success` | definition, successes, probability = successes / runs, 95% Wilson interval |
| `quality.per_sample_ratio` | average quality of a single output ÷ optimum (QAOA: exact expected cut of the final state) |
| `quality.best_of_40_ratio` | best of the 40 output cuts ÷ optimum, averaged over runs |
| `quality.p_optimal` | QAOA only: exact probability that one measurement gives an optimal cut |
| `cost` | seconds per run and **what kind of seconds** (wall-clock, or classical simulation of a quantum circuit), objective evaluations or sweeps |
| `tts99` | time to reach the optimum with 99% confidence = R99(p) × seconds per run, with an interval from the Wilson bounds |
| `grade` | A–G from the success probability (below) |
| `provenance` | git commit (and whether there were uncommitted changes), package versions, Python, machine, UTC time, seeds |
| `limitations` | plain-language caveats that must travel with the numbers |
| `fingerprint` | first 16 hex digits of SHA-256 over every field except provenance and the fingerprint itself |

## Grade (pre-registered in `ANALYSIS_PLAN.md` §9)

| Grade | Success probability | Plain meaning |
|---|---|---|
| A | ≥ 0.95 | finds the optimum almost every run |
| B | ≥ 0.75 | usually finds the optimum |
| C | ≥ 0.50 | at least half the time |
| D | ≥ 0.25 | sometimes |
| E | ≥ 0.05 | rarely |
| F | > 0 | found it at least once |
| G | 0 | never found it |

The grade only describes reliability at the standard output budget (40 cuts). Read it together with per-sample quality and cost: a solver can earn an A by sampling cheaply many times.

## Validation rules (`sticker_v1.validate`)

1. All required fields present with the right types; schema version known.
2. `0 ≤ successes ≤ runs` and `probability = successes / runs`.
3. Wilson interval contains the probability and lies in [0, 1].
4. Grade matches the thresholds.
5. Quality ratios lie in [0, 1].
6. Provenance lists the seeds.
7. Fingerprint matches the content.
