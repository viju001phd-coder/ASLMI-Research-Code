import json, numpy as np
def load(fn, key=None):
    out = {}
    for l in open(fn):
        r = json.loads(l); out.setdefault(r["rep"], r["res"])
    return out
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
def row(label, rows, method, reps):
    assert set(reps) <= set(rows), (label, sorted(set(reps) - set(rows)))
    g = lambda k: np.array([rows[r][method][k] for r in reps])
    f = g("f1"); f1 = "—" if np.all(np.isnan(f)) else f"{np.nanmean(f):.3f} ({se(f):.3f})"
    print(f"  {label:34s} R={len(reps):2d} reps {min(reps)}-{max(reps)}  RMSE {g('rmse').mean():.3f} ({se(g('rmse')):.3f})  "
          f"cover {g('cover').mean():.3f} ({se(g('cover')):.3f})  F1 {f1}")
D20, R20 = load("res_default.jsonl"), load("ridge_default.jsonl")
S1, S2 = load("extra_sens.jsonl"), load("extra3_sens2.jsonl")
print("TABLE 6 (first 10 datasets)"); ten = range(10)
row("default (ridge refit)", R20, "ASLMI (ridge refit)", ten)
for m in ["ASLMI c=0.8", "ASLMI c=1.2", "ASLMI K=4", "ASLMI K=8"]: row(m, S1, m, ten)
for m in ["ASLMI a0=0.01", "ASLMI a0=0.1", "ASLMI ridge=0.001", "ASLMI ridge=0.1"]: row(m, S2, m, ten)
row("DURR reference", D20, "DURR", ten)
print("TABLE 5 (all 20 datasets)"); tw = range(20)
row("final", R20, "ASLMI (ridge refit)", tw)
for m in ["ASLMI", "ASLMI (no bootstrap)", "ASLMI (union-bound c=1.1)"]: row(m, D20, m, tw)
print("TABLE 2 DURR (20)"); row("DURR", D20, "DURR", tw)
print("TABLE 4")
P5 = {**load("res_p500.jsonl")}; A5 = load("ridge_p500.jsonl")
for k, v in load("extra_p500more.jsonl").items():
    P5[k] = {m: x for m, x in v.items() if m != "ASLMI (ridge refit)"}; A5[k] = v
for k in A5: P5[k]["ASLMI (ridge refit)"] = A5[k]["ASLMI (ridge refit)"]
for m in ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"]: row("p500 " + m, P5, m, range(20))
P1 = load("extra_p1000n100.jsonl"); P2 = load("extra4_p2000n150.jsonl")
for m in ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"]: row("p1000 " + m, P1, m, range(10))
for m in ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"]: row("p2000 " + m, P2, m, range(5))
