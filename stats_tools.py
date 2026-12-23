"""
Statistics for the Semester VIII benchmark.

wilson_interval      95% interval for a success probability (k successes in n runs)
tts99                time-to-solution at 99% confidence, with an interval
                     obtained by pushing the Wilson bounds through R99
bootstrap_ci         percentile bootstrap interval for any statistic
paired_wilcoxon      paired signed-rank test across instances
performance_profile  Dolan and More (Math. Program. 91, 2002): fraction of
                     instances on which a solver is within a factor tau of
                     the best solver's cost
data_profile         More and Wild (SIAM J. Optim. 20, 2009): fraction of
                     instances solved to a quality target within a budget
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

Z95 = 1.959963984540054


def wilson_interval(successes: int, runs: int, z: float = Z95) -> tuple[float, float]:
    if runs <= 0:
        raise ValueError("runs must be positive")
    if not 0 <= successes <= runs:
        raise ValueError("successes must lie between 0 and runs")
    p = successes / runs
    denom = 1 + z * z / runs
    centre = (p + z * z / (2 * runs)) / denom
    half = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / denom
    # clamp so floating-point rounding never puts p outside its own interval
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def r99(p: float) -> float:
    """Repetitions for 99% chance of at least one success (fractional, >= 1)."""
    if p <= 0:
        return math.inf
    if p >= 1:
        return 1.0
    return max(1.0, math.log(0.01) / math.log1p(-p))


def tts99(successes: int, runs: int, seconds_per_run: float) -> dict:
    """
    TTS99 = R99(p) * seconds per run, with p = successes / runs.
    The interval uses the Wilson bounds on p (low p gives high TTS).
    """
    p = successes / runs
    low_p, high_p = wilson_interval(successes, runs)
    return {
        "success_probability": p,
        "p_low": low_p,
        "p_high": high_p,
        "tts99": r99(p) * seconds_per_run,
        "tts99_low": r99(high_p) * seconds_per_run,
        "tts99_high": r99(low_p) * seconds_per_run,
    }


def bootstrap_ci(values, statistic=np.mean, resamples: int = 2000,
                 confidence: float = 0.95, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(resamples, values.size))
    estimates = np.array([statistic(values[row]) for row in draws])
    alpha = (1 - confidence) / 2
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))


def paired_wilcoxon(a, b) -> dict:
    """Two-sided signed-rank test of paired per-instance values a vs b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    nonzero = int(np.count_nonzero(np.abs(diff) > 1e-12))
    out = {
        "instances": int(a.size),
        "nonzero_differences": nonzero,
        "median_difference": float(np.median(diff)) if diff.size else float("nan"),
        "a_better": int((diff > 1e-12).sum()),
        "b_better": int((diff < -1e-12).sum()),
    }
    if nonzero < 6:
        out.update(statistic=None, p_value=None, note="too few non-zero differences for a test")
        return out
    result = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    out.update(statistic=float(result.statistic), p_value=float(result.pvalue))
    return out


def performance_profile(costs: dict[str, np.ndarray], taus) -> dict[str, np.ndarray]:
    """
    costs[solver][i] = cost on instance i (lower is better; inf = failed).
    Returns rho[solver](tau) = share of instances with cost <= tau * best cost.
    """
    names = list(costs)
    matrix = np.vstack([np.asarray(costs[s], float) for s in names])
    best = np.min(matrix, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = matrix / best
    ratios[~np.isfinite(ratios)] = np.inf
    taus = np.asarray(taus, float)
    return {s: np.array([(ratios[k] <= t).mean() for t in taus]) for k, s in enumerate(names)}


def data_profile(budget_to_target: dict[str, np.ndarray], budgets) -> dict[str, np.ndarray]:
    """
    budget_to_target[solver][i] = evaluations needed on instance i to reach
    the quality target (inf if never reached). Returns the share of instances
    solved within each budget.
    """
    budgets = np.asarray(budgets, float)
    return {
        s: np.array([(np.asarray(v, float) <= b).mean() for b in budgets])
        for s, v in budget_to_target.items()
    }
