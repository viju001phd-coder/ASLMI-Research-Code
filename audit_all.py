"""Recompute every simulation and real-data table of the ASLMI paper from the raw result files."""
import json, numpy as np, pandas as pd
from scipy import stats
A = "ASLMI (ridge refit)"
def load(fn):
    d = {}
    for l in open(fn):
        r = json.loads(l); d.setdefault(r["rep"], r["res"])
    return d
def merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items(): out.setdefault(k, {}).update(v)
    return out
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
def fmt(v): return f"{v.mean():.3f} ({se(v):.3f})"
def table(title, d, methods, reps=None, metrics=("bias", "rmse", "cover", "f1"), test=True):
    reps = sorted(d) if reps is None else list(reps); print(f"\n## {title}  (R = {len(reps)})")
    a = np.array([d[r][A]["rmse"] for r in reps]) if test and A in d[reps[0]] else None
    for m in methods:
        if m not in d[reps[0]]: continue
        cells = []
        for k in metrics:
            v = np.array([d[r][m][k] for r in reps])
            cells.append(f"{k} " + ("—" if np.all(np.isnan(v)) else fmt(v)))
        if a is not None and m != A:
            b = np.array([d[r][m]["rmse"] for r in reps]); diff = a - b
            p = stats.wilcoxon(diff, method="exact").pvalue if len(reps) <= 50 else stats.wilcoxon(diff).pvalue
            cells.append(f"ASLMI lower {int((diff < 0).sum())}/{len(reps)}, exact p = {p:.4g}, zeros {int((diff == 0).sum())}")
        print(f"  {m:18s} " + " | ".join(cells))
base6 = ["Mean", "MICE", "Lasso-MI (IURR)", "DURR", "Elastic Net-MI", "MissForest", "GAIN", A]
D = merge(load("res_default.jsonl"), load("ridge_default.jsonl"))
table("Table 2: default", D, base6)
G = merge({k: v for k, v in load("gain_default.jsonl").items()}, {k: {A: D[k][A]} for k in range(5)})
table("Table 2: GAIN on first 5 datasets", G, ["GAIN", A])
five = ["Lasso-MI (IURR)", "DURR", "MissForest", "MICE", A]
for t, fb, fa in [("Table 3: linear", "res_linear.jsonl", "ridge_linear.jsonl"), ("Table 3: sinusoidal", "res_sin.jsonl", "ridge_sin.jsonl"),
                  ("Table 3: polynomial", "func_poly_base.jsonl", "func_poly_aslmi.jsonl"), ("Table 3: step", "func_step_base.jsonl", "func_step_aslmi.jsonl")]:
    table(t, merge(load(fb), load(fa)), five, metrics=("rmse", "cover", "f1"))
table("Table 3: interactions", load("extra3_inter.jsonl"), five, metrics=("rmse", "cover", "f1"))
for t, fn in [("Table 7: 10% MAR", "extra_rate10.jsonl"), ("Table 7: 40% MAR", "extra_rate40.jsonl"), ("Table 7: 20% MCAR", "extra_mcar20.jsonl"), ("Table 7: 20% MNAR", "extra_mnar20.jsonl")]:
    table(t, load(fn), five, metrics=("bias", "rmse", "cover"))
P5 = load("res_p500.jsonl"); A5 = load("ridge_p500.jsonl")
for k, v in load("extra_p500more.jsonl").items(): P5[k] = {**P5.get(k, {}), **v}
for k, v in A5.items(): P5[k] = {**P5[k], **v}
four = ["MICE", "DURR", "MissForest", A]
table("Table 4: p = 500, n = 200", P5, four)
table("Table 4: p = 1000, n = 100", load("extra_p1000n100.jsonl"), four)
table("Table 4: p = 2000, n = 150", load("extra4_p2000n150.jsonl"), four)
table("Table 11: semi-synthetic", load("extra_semi_air.jsonl"), five)
print("\n## Tables 9 and 10: real data, mean (SE over maskings)")
for name in ["WDBC", "SPECTF", "AIR", "GENE", "GENEFULL"]:
    d = pd.DataFrame([json.loads(l) for l in open(f"real_{name}.jsonl")]).drop_duplicates(["masking", "rate", "method"])
    for k in ["rmse", "mae"] + (["accuracy"] if "accuracy" in d and d.accuracy.notna().any() else []):
        g = d.groupby(["rate", "method"])[k]; t = (g.mean().map("{:.3f}".format) + " (" + g.sem().map("{:.3f}".format) + ")").unstack("method")
        print(f"\n{name} {k.upper()} (maskings per cell: {sorted(set(g.size()))})"); print(t.to_string())
