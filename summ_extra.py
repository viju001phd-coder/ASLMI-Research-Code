import json, sys, numpy as np
from scipy import stats
for name in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"extra_{name}.jsonl")]; R = len(rows)
    a = np.array([r["res"]["ASLMI (ridge refit)"]["rmse"] for r in rows]); se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    print(f"== {name} R={R}")
    for m in rows[0]["res"]:
        v = np.array([r["res"][m]["rmse"] for r in rows]); c = np.mean([r["res"][m]["cover"] for r in rows]); b = np.mean([r["res"][m]["bias"] for r in rows])
        w = "" if m.startswith("ASLMI") else f"[{int((a < v).sum())}/{R}] p={stats.wilcoxon(a, v).pvalue:.2g}" if R > 4 else f"[{int((a < v).sum())}/{R}]"
        print(f"  {m:20s} bias {b:.3f} rmse {v.mean():.3f} ({se(v):.3f}) cover {c:.3f} {w}")
