"""Compare RF-MICE with ASLMI, MissForest and DURR on identical datasets (paired), using the saved result files.
Run after run_rfmice.py, from the same folder.  Output: printed summary + rfmice_comparison.txt"""
import json, os, sys, numpy as np, pandas as pd
TAG = sys.argv[1] if len(sys.argv) > 1 else "rfmice"   # e.g. python compare_rfmice.py rfmice100
from scipy import stats
A, R = "ASLMI (ridge refit)", "RF-MICE"
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
lines = []
def out(s=""): print(s); lines.append(s)
def load(fn):
    d = {}
    if not os.path.exists(fn): return d
    for l in open(fn):
        r = json.loads(l); d.setdefault(r["rep"], {}).update(r["res"])
    return d
def merge(*fns):
    d = {}
    for fn in fns:
        for k, v in load(fn).items(): d.setdefault(k, {}).update(v)
    return d
EXISTING = {"default": ["res_default.jsonl", "ridge_default.jsonl"], "rate10": ["extra_rate10.jsonl"], "rate40": ["extra_rate40.jsonl"],
            "mcar20": ["extra_mcar20.jsonl"], "mnar20": ["extra_mnar20.jsonl"], "linear": ["res_linear.jsonl", "ridge_linear.jsonl"],
            "poly": ["func_poly_base.jsonl", "func_poly_aslmi.jsonl"], "sin": ["res_sin.jsonl", "ridge_sin.jsonl"],
            "step": ["func_step_base.jsonl", "func_step_aslmi.jsonl"], "inter": ["extra3_inter.jsonl"],
            "p500": ["res_p500.jsonl", "extra_p500more.jsonl", "ridge_p500.jsonl"], "p1000n100": ["extra_p1000n100.jsonl"],
            "p2000n150": ["extra4_p2000n150.jsonl"], "semi_air": ["extra_semi_air.jsonl"]}
out("SIMULATIONS: mean (Monte Carlo SE); paired exact Wilcoxon test of RMSE, ASLMI vs RF-MICE")
for name, files in EXISTING.items():
    d = merge(*files); rf = load(f"{TAG}_sim_{name}.jsonl")
    reps = sorted(set(d) & set(rf))
    if not reps: continue
    for r in reps: d[r].update(rf[r])
    out(f"\n== {name}  (R = {len(reps)})")
    for m in [A, R, "MissForest", "DURR"]:
        if m not in d[reps[0]]: continue
        g = lambda k: np.array([d[r][m].get(k, np.nan) for r in reps])
        wid = g("width"); w = "" if np.all(np.isnan(wid)) else f"  width {np.nanmean(wid):.3f}"
        out(f"   {m.split(' (')[0]:10s} RMSE {g('rmse').mean():.3f} ({se(g('rmse')):.3f})  bias {g('bias').mean():.3f}  coverage {g('cover').mean():.3f} ({se(g('cover')):.3f}){w}")
    a = np.array([d[r][A]["rmse"] for r in reps]); b = np.array([d[r][R]["rmse"] for r in reps])
    p = stats.wilcoxon(a - b, method="exact").pvalue if len(reps) >= 5 and np.any(a != b) else float("nan")
    out(f"   ASLMI lower RMSE than RF-MICE in {int((a < b).sum())}/{len(reps)}; relative {100 * (1 - a.mean() / b.mean()):+.1f}%; p = {p:.3g}")
out("\nCOVERAGE STUDIES (50 samples of n = 200): coverage (SE), width, RMSE")
EX = {"power_MCAR": "coverage_power.jsonl", "power_MAR": "coverage_power_mar.jsonl", "california_MCAR": "coverage_california_MCAR.jsonl", "california_MAR": "coverage_california_MAR.jsonl"}
for key, fn in EX.items():
    rf = {json.loads(l)["rep"]: json.loads(l) for l in open(f"{TAG}_cov_{key}.jsonl")} if os.path.exists(f"{TAG}_cov_{key}.jsonl") else {}
    ex = {json.loads(l)["rep"]: json.loads(l) for l in open(fn)} if os.path.exists(fn) else {}
    reps = sorted(set(rf) & set(ex))
    if not reps: continue
    out(f"\n== {key}  (R = {len(reps)})")
    for m, src in [(A, ex), (R, rf), ("MissForest", ex), ("DURR", ex), ("MICE", ex)]:
        g = lambda k: np.array([src[r][m][k] for r in reps])
        out(f"   {m.split(' (')[0]:10s} coverage {g('cover').mean():.3f} ({se(g('cover')):.3f})  width {g('width').mean():.3f}  RMSE {g('rmse').mean():.3f}")
    diff = np.array([ex[r][A]["cover"] - rf[r][R]["cover"] for r in reps])
    p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    out(f"   coverage ASLMI minus RF-MICE: {diff.mean():+.3f} (Wilcoxon, normal approximation because of ties: p = {p:.3g})")
out("\nREAL DATA: RMSE on masked entries, mean over maskings")
for name in ["WDBC", "SPECTF", "AIR", "GENE", "GENEFULL", "AIRFOIL", "CONCRETE", "ENB", "AUTOMPG", "CALIFORNIA"]:
    fn = f"real_{name}.jsonl"
    if not os.path.exists(fn): continue
    d = pd.DataFrame([json.loads(l) for l in open(fn)]).drop_duplicates(["masking", "rate", "method"])
    if R not in set(d.method): continue
    t = d[d.method.isin([A, R, "MissForest", "DURR", "MICE"])].groupby(["rate", "method"]).rmse.mean().unstack().round(3)
    out(f"\n== {name}"); out(t.rename(columns=lambda c: c.split(" (")[0]).to_string())
open(f"{TAG}_comparison.txt", "w").write("\n".join(lines) + "\n")
