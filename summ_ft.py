import json, sys, numpy as np
from scipy import stats
for f in sys.argv[1:]:
    A = {json.loads(l)["rep"]: json.loads(l)["res"]["ASLMI (ridge refit)"] for l in open(f"func_{f}_aslmi.jsonl")}
    B = {json.loads(l)["rep"]: json.loads(l)["res"] for l in open(f"func_{f}_base.jsonl")}
    reps = sorted(set(A) & set(B)); R = len(reps)
    a = np.array([A[r]["rmse"] for r in reps]); se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    print(f"== {f} R={R}  ASLMI rmse {a.mean():.3f} ({se(a):.3f}) cover {np.mean([A[r]['cover'] for r in reps]):.3f} f1 {np.mean([A[r]['f1'] for r in reps]):.3f}")
    for m in B[reps[0]]:
        b = np.array([B[r][m]["rmse"] for r in reps]); cov = np.mean([B[r][m]["cover"] for r in reps])
        f1 = np.nanmean([B[r][m]["f1"] for r in reps]) if not np.all(np.isnan([B[r][m]["f1"] for r in reps])) else float("nan")
        print(f"  {m:16s} {b.mean():.3f} ({se(b):.3f}) [{int((a<b).sum())}/{R}] p={stats.wilcoxon(a,b).pvalue:.2g} rel {100*(1-a.mean()/b.mean()):+.1f}% cover {cov:.3f} f1 {f1:.3f}")
