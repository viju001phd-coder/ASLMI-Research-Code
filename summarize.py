import json, sys, numpy as np, glob
from scipy import stats
for fn in sorted(glob.glob("res_*.jsonl")):
    rows = [json.loads(l) for l in open(fn)]
    R = len(rows); print(f"\n== {fn}  (R={R})")
    methods = list(rows[0]["res"].keys())
    for m in methods:
        out = []
        for k in ["bias", "rmse", "cover", "f1", "time"]:
            v = np.array([r["res"][m][k] for r in rows])
            if np.all(np.isnan(v)): out.append(f"{k}=   —   "); continue
            se = v.std(ddof=1) / np.sqrt(R) if R > 1 else 0
            out.append(f"{k}={v.mean():.3f}({se:.3f})")
        print(f"{m:26s} " + "  ".join(out))
    if "ASLMI" in methods:
        a = np.array([r["res"]["ASLMI"]["rmse"] for r in rows])
        for m in methods:
            if m.startswith("ASLMI") or m == "Mean": continue
            b = np.array([r["res"][m]["rmse"] for r in rows])
            p = stats.wilcoxon(a, b).pvalue if R > 5 else np.nan
            print(f"  ASLMI vs {m:18s} RMSE diff {np.mean(a-b):+.3f}  rel {100*(1-a.mean()/b.mean()):+.1f}%  wins {np.sum(a<b)}/{R}  p={p:.3g}")
