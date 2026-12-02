import json, numpy as np, sys
from scipy import stats
def load(fn): return {json.loads(l)["rep"]: json.loads(l)["res"] for l in open(fn)}
for name in sys.argv[1:]:
    base = load(f"res_{name}.jsonl"); rid = load(f"ridge_{name}.jsonl")
    reps = sorted(set(base) & set(rid)); R = len(reps); print(f"== {name} R={R}")
    A = {k: np.array([rid[r]["ASLMI (ridge refit)"][k] for r in reps]) for k in ["bias","rmse","cover","f1","time"]}
    def fmt(v): return "—" if np.all(np.isnan(v)) else f"{v.mean():.3f} ({v.std(ddof=1)/np.sqrt(len(v)):.3f})"
    print(f"  {'ASLMI (ridge)':18s}", *[fmt(A[k]) for k in ["bias","rmse","cover","f1","time"]])
    for m in base[reps[0]]:
        if m.startswith("ASLMI"): 
            v=np.array([base[r][m]["rmse"] for r in reps]); print(f"  {m:18s} rmse {fmt(v)}"); continue
        B = {k: np.array([base[r][m][k] for r in reps]) for k in ["bias","rmse","cover","f1","time"]}
        p = stats.wilcoxon(A["rmse"], B["rmse"]).pvalue if R > 4 else float("nan")
        print(f"  {m:18s}", *[fmt(B[k]) for k in ["bias","rmse","cover","f1","time"]],
              f"| ASLMI rel {100*(1-A['rmse'].mean()/B['rmse'].mean()):+.1f}% wins {int((A['rmse']<B['rmse']).sum())}/{R} p={p:.2g}")
