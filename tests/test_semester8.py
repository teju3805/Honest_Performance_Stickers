"""
Tests for the Semester VIII modules: fast QAOA engine, exact p = 1
formula, noisy density-matrix simulator, baselines, statistics, and the
sticker format. HybridQ-based checks are skipped if HybridQ is missing.
"""

import glob
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("HYBRIDQ_DISABLE_CPP_CORE", "1")

from loader import load_catalogue, load_gset  # noqa: E402
from fast_qaoa import MaxCutQAOA, available_engine, cut_table  # noqa: E402
from analytic_p1 import AnalyticP1  # noqa: E402
from baselines import run_baseline  # noqa: E402
from stats_tools import wilson_interval, tts99, r99, performance_profile  # noqa: E402

try:
    import hybridq  # noqa: F401
    HAVE_HYBRIDQ = True
except Exception:  # pragma: no cover
    HAVE_HYBRIDQ = False

BENCH = load_catalogue(split="benchmark")
SMALL = [g for g in BENCH if g.n == 8][:3]
WEIGHTED = [load_gset(f) for f in sorted(glob.glob("maxcut_instances/instances/pm1_n6*"))[:1]]


def angles(p, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)


def test_cut_table_matches_loader():
    from loader import cut_value
    g = SMALL[0]
    table = cut_table(g)
    for index in (0, 5, 77, 255):
        assert table[index] == cut_value(g, format(index, f"0{g.n}b"))


@pytest.mark.parametrize("p", [1, 2, 3])
def test_state_is_normalised_and_engines_agree(p):
    g = SMALL[1]
    ga, be = angles(p, p)
    numpy_state = MaxCutQAOA(g, "numpy").statevector(ga, be)
    assert np.isclose(np.vdot(numpy_state, numpy_state).real, 1.0)
    if available_engine() == "c":
        c_state = MaxCutQAOA(g, "c").statevector(ga, be)
        assert np.max(np.abs(c_state - numpy_state)) < 1e-12


@pytest.mark.skipif(not HAVE_HYBRIDQ, reason="HybridQ not installed")
@pytest.mark.parametrize("graph", SMALL[:2] + WEIGHTED, ids=lambda g: g.name)
def test_fast_engine_matches_hybridq(graph):
    from qaoa_depth_runner import run_qaoa, calculate_expected_cut
    for p in (1, 2):
        ga, be = angles(p, 10 + p)
        reference = run_qaoa(graph, ga, be)
        fast = MaxCutQAOA(graph).statevector(ga, be)
        assert 1 - abs(np.vdot(fast, reference)) < 1e-5          # HybridQ is complex64
        assert abs(MaxCutQAOA(graph).expected_cut(ga, be)
                   - calculate_expected_cut(graph, reference)) < 1e-4


def test_analytic_p1_matches_statevector():
    rng = np.random.default_rng(0)
    for g in BENCH[::35]:
        exact, sim = AnalyticP1(g), MaxCutQAOA(g)
        for _ in range(3):
            gamma, beta = rng.uniform(0, np.pi), rng.uniform(0, np.pi / 2)
            assert abs(exact.expected_cut(gamma, beta) - sim.expected_cut([gamma], [beta])) < 1e-9


def test_analytic_p1_rejects_weighted():
    with pytest.raises(ValueError):
        AnalyticP1(WEIGHTED[0])


@pytest.mark.skipif(not HAVE_HYBRIDQ, reason="HybridQ not installed")
def test_noisy_dm_matches_hybridq():
    from noise_runner import run_noisy_qaoa
    from noisy_dm import NoisyQAOA
    g = load_gset("maxcut_instances/instances/er_n4_s0.txt")
    for noise in (0.0, 0.02):
        ga, be = angles(2, 3)
        rho_h, _ = run_noisy_qaoa(g, ga, be, noise)
        rho_f = NoisyQAOA(g, noise).density_matrix(ga, be)
        assert np.max(np.abs(rho_h - rho_f)) < 1e-5


def test_noisy_dm_zero_noise_equals_statevector():
    from noisy_dm import NoisyQAOA
    g = SMALL[0]
    ga, be = angles(2, 4)
    assert abs(NoisyQAOA(g, 0.0).expected_cut(ga, be) - MaxCutQAOA(g).expected_cut(ga, be)) < 1e-10


def test_noise_lowers_expected_cut():
    from noisy_dm import NoisyQAOA
    g = SMALL[0]
    ga, be = [0.6], [0.39]
    values = [NoisyQAOA(g, z).expected_cut(ga, be) for z in (0.0, 0.01, 0.05)]
    assert values[0] > values[1] > values[2] > g.total_weight / 2 - 1e-9


@pytest.mark.parametrize("name", ["random", "local_search", "gw"])
def test_baselines_are_valid_cuts(name):
    from loader import cut_value
    g = SMALL[2]
    r = run_baseline(g, name, seed=3)
    assert r["best_cut"] == cut_value(g, r["best_bitstring"])
    assert r["best_cut"] <= g.meta["optimum"] + 1e-9
    if name == "gw":
        assert r["sdp_bound"] >= g.meta["optimum"] - 1e-4


def test_statistics():
    assert wilson_interval(0, 10)[0] == 0.0
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high
    assert r99(1.0) == 1.0 and math.isinf(r99(0.0))
    t = tts99(3, 10, 2.0)
    assert t["tts99_low"] <= t["tts99"] <= t["tts99_high"]
    prof = performance_profile({"a": np.array([1.0, 2.0]), "b": np.array([2.0, 1.0])}, [1, 2])
    assert list(prof["a"]) == [0.5, 1.0]


def test_optimizer_fast_backend_records_sampling():
    from optimizer_runner import run_optimizer
    r = run_optimizer(SMALL[0], p=1, optimizer="COBYLA", seed=1, max_evaluations=20,
                      initial_strategy="fixed_angle", backend="fast", shots=40)
    assert r["validator"] in ("hybridq", "fast-numpy", "fast-c")
    assert 0 <= r["p_optimal"] <= 1
    assert r["best_sampled_cut"] <= r["optimum"]
    assert r["initial_strategy"] == "fixed_angle"


def test_interp_angles_shape_and_endpoints():
    from optimizer_runner import interp_angles
    out = interp_angles([0.2, 0.4], [0.3, 0.1])
    assert out.shape == (6,)
    assert np.isclose(out[0], 0.2) and np.isclose(out[2], 0.4)
