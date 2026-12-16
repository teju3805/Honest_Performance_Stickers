# Independent statevector + brute force check of stored QAOA results (no project code).
import json, random, numpy as np, csv, sys, itertools
R = [json.loads(l) for l in open("results/study/benchmark_runs.jsonl")]
Q = [r for r in R if r["solver"] == "qaoa" and r["n"] <= 12]
random.seed(3); pick = random.sample(Q, 12)
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loader import load_catalogue  # only to read edge lists
G = {g.name: g for g in load_catalogue(split="benchmark")}
worst_e = worst_opt = 0
for r in pick:
    g = G[r["instance"]]; n = g.n
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n)) & 1          # bit u = node u (convention-free for cut values)
    cut = sum(w * (bits[:, u] != bits[:, v]) for u, v, w in g.edges).astype(float)
    opt = cut.max()
    worst_opt = max(worst_opt, abs(opt - r["optimum"]))
    psi = np.full(2 ** n, 2 ** (-n / 2), complex)
    for gm, bt in zip(r["gammas"], r["betas"]):
        psi = psi * np.exp(-1j * gm * cut)
        for q in range(n):
            psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            a, b = psi[:, 0, :].copy(), psi[:, 1, :].copy()
            psi[:, 0, :] = np.cos(bt) * a - 1j * np.sin(bt) * b
            psi[:, 1, :] = np.cos(bt) * b - 1j * np.sin(bt) * a
            psi = psi.reshape(-1)
    e = float(np.sum(np.abs(psi) ** 2 * cut))
    worst_e = max(worst_e, abs(e / opt - r["m2"]))
    print(r["instance"], r["config"]["optimizer"], "p", r["config"]["p"], "stored m2 %.6f recomputed %.6f" % (r["m2"], e / opt),
          "p_opt stored %.5f recomputed %.5f" % (r["p_optimal"], float(np.sum(np.abs(psi[cut == opt]) ** 2))))
print("max |m2 diff|", worst_e, "max |optimum diff|", worst_opt)
