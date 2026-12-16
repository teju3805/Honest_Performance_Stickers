# Independent recomputation from raw records; imports nothing from the project.
import json, collections, statistics as st, sys
from scipy.stats import wilcoxon
R = [json.loads(l) for l in open(sys.argv[1] + "/benchmark_runs.jsonl")]
def key(r):
    if r["solver"] == "qaoa":
        return f"qaoa|{r['config']['optimizer']}|p{r['config']['p']}"
    return r["solver"]
cells = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    cells[key(r)][r["instance"]].append(r)
out = {}
for k, insts in cells.items():
    runs = [r for v in insts.values() for r in v]
    out[k] = dict(succ=sum(r["success"] for r in runs) / len(runs),
                  m2=st.mean(st.mean(r["m2"] for r in v) for v in insts.values()),
                  m3=st.mean(st.mean(r["m3"] for r in v) for v in insts.values()),
                  runs=len(runs), insts=len(insts))
for k in sorted(out):
    print(f"{k:22s} succ {out[k]['succ']:.4f}  m2 {out[k]['m2']:.4f}  m3 {out[k]['m3']:.4f}  runs {out[k]['runs']} insts {out[k]['insts']}")
best = max((k for k in out if k.startswith("qaoa")), key=lambda k: (round(out[k]["succ"], 12), out[k]["m2"]))
print("best qaoa (by pooled success, then m2):", best)
I = sorted(cells[best])
for rival in ("sa", "pt"):
    for m in ("success", "m2"):
        a = [st.mean(float(r[m]) for r in cells[best][i]) for i in I]
        b = [st.mean(float(r[m]) for r in cells[rival][i]) for i in I]
        d = [x - y for x, y in zip(a, b)]
        nz = [x for x in d if abs(x) > 1e-12]
        p = wilcoxon(nz).pvalue if len(nz) >= 6 else None
        print(rival, m, "qaoa better", sum(x > 1e-12 for x in d), "rival better", sum(x < -1e-12 for x in d), "median", round(st.median(d), 4), "p", p)
L = [st.mean(r["m2"] for r in cells[best][i]) - st.mean(r["m2"] for r in cells["l_sa"][i]) for i in I]
print("protocol L median", round(st.median(L), 4), "qaoa ahead", sum(x > 0 for x in L))
N = [json.loads(l) for l in open(sys.argv[1] + "/noise_runs.jsonl")]
print("noise keys sample", sorted(N[0].keys())[:20])
