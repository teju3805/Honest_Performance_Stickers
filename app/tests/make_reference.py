"""Reference numbers from the Python code for app/tests/engine.test.mjs."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loader import load_gset
from fast_qaoa import MaxCutQAOA
from noisy_dm import NoisyQAOA
from metrics import exact_maxcut

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rng = np.random.default_rng(7)
out = {"qaoa": [], "noisy": [], "optimum": []}
names = ["er_n8_p25_s5001", "er_n10_p50_s5026", "reg3_n12_s5056", "er_n14_p75_s5071", "reg3_n8_s5016"]
for name in names:
    path = os.path.join(root, "instances", "benchmark", name + ".txt")
    if not os.path.exists(path):
        continue
    g = load_gset(path)
    out["optimum"].append({"name": name, "optimum": float(exact_maxcut(g)["optimum"])})
    sim = MaxCutQAOA(g)
    for p in (1, 2, 3):
        gam, bet = rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)
        out["qaoa"].append({"name": name, "gammas": gam.tolist(), "betas": bet.tolist(),
                            "expected": float(sim.expected_cut(gam, bet))})
    if g.n <= 8:
        for noise in (0.0, 0.01, 0.05):
            gam, bet = rng.uniform(0, np.pi, 2), rng.uniform(0, np.pi / 2, 2)
            out["noisy"].append({"name": name, "noise": noise, "gammas": gam.tolist(), "betas": bet.tolist(),
                                 "expected": NoisyQAOA(g, noise).expected_cut(gam, bet)})
json.dump(out, open(sys.argv[1], "w"))
print("reference:", {k: len(v) for k, v in out.items()})
