"""Summarize reg_study.py results. Writes reg_summary.txt and reg_summary.csv.
Coverage Monte Carlo SE = sqrt(c(1-c)/R); standardized bias = 100 x bias / empirical SE (Morris et al. 2019)."""
import json, os, glob, numpy as np, pandas as pd
from scipy import stats
A = "ASLMI (ridge refit)"; lines, rows = [], []
def out(s=""): print(s); lines.append(s)
short = lambda m: {"ASLMI (ridge refit)": "ASLMI"}.get(m, m)

def coef_stats(recs):
    est = np.array([r["est"] for r in recs]); tru = np.array([r["truth"] for r in recs]); R = len(recs)
    c = np.mean([r["cover"] for r in recs]); cb = np.mean([r["cover_br"] for r in recs])
    bias = np.mean(est - tru); emp = np.std(est - tru, ddof=1)
    return dict(R=R, bias=bias, bias_mcse=emp / np.sqrt(R), std_bias=100 * bias / emp if emp > 0 else np.nan, emp_se=emp,
                model_se=np.mean([r["se"] for r in recs]), rmse=np.sqrt(np.mean((est - tru) ** 2)),
                cover=c, cover_mcse=np.sqrt(c * (1 - c) / R), cover_br=cb, width=np.mean([r["width"] for r in recs]))

def table(title, groups, names):
    """groups: {label: list (replications) of lists (coefficients) of records}; names: coefficient names."""
    out(f"\n{title}")
    out(f"   {'method':12s} {'coef':14s} {'R':>4s} {'bias':>8s} {'std.bias%':>9s} {'emp.SE':>7s} {'mod.SE':>7s} {'RMSE':>7s} {'cover':>6s} {'(MCSE)':>7s} {'cov.BR':>6s} {'width':>7s}")
    for lab, reps in groups.items():
        for i, nm in enumerate(names):
            s = coef_stats([rp[i] for rp in reps])
            out(f"   {short(lab):12s} {nm:14s} {s['R']:4d} {s['bias']:8.4f} {s['std_bias']:9.1f} {s['emp_se']:7.4f} {s['model_se']:7.4f} {s['rmse']:7.4f} {s['cover']:6.3f} ({s['cover_mcse']:.3f}) {s['cover_br']:6.3f} {s['width']:7.4f}")
            rows.append({"study": title, "method": short(lab), "coef": nm, **s})

def paired(title, data, metric_fn, label):
    for m in sorted({m for d in data for m in d["res"]}):
        if m == A: continue
        both = [d for d in data if A in d["res"] and m in d["res"]]
        if len(both) < 2: continue
        a = np.array([metric_fn(d["res"][A]) for d in both]); b = np.array([metric_fn(d["res"][m]) for d in both]); diff = a - b
        p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        out(f"   {label}: ASLMI {a.mean():.4f} vs {short(m)} {b.mean():.4f}  (ASLMI lower in {int((diff < 0).sum())}/{len(a)}; paired Wilcoxon p = {p:.3g})")

def load(fn):
    data = [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
    fails = {}
    for d in data:
        for m in list(d["res"]):
            if "error" in d["res"][m]: fails[m] = fails.get(m, 0) + 1; del d["res"][m]
    if fails: out(f"NOTE {fn}: failed replications skipped -> {fails}")
    return data
def ok(data, m): return [d for d in data if m in d["res"]]

for fn in sorted(glob.glob("reg_sim_*.jsonl")):
    data = load(fn); name = fn[8:-6]
    if not data: continue
    methods = [m for m in ["ASLMI (ridge refit)", "DURR", "MICE", "RF-MICE", "MissForest"] if ok(data, m)]
    groups = {m: [d["res"][m]["reg"] for d in ok(data, m)] for m in methods}; groups["Complete data"] = [d["complete"] for d in data]; groups["Complete case"] = [d["cc"] for d in data]
    out(f"\n==================== SIMULATION: {name}  (R = {len(data)}) ====================")
    out("Imputation accuracy and coverage of the five target means:")
    for m in methods:
        rm = np.array([d["res"][m]["imp"]["rmse"] for d in ok(data, m)]); cv = np.array([d["res"][m]["imp"]["cover"] for d in ok(data, m)])
        out(f"   {short(m):12s} RMSE {rm.mean():.3f} ({rm.std(ddof=1)/np.sqrt(len(rm)):.3f})   mean coverage {cv.mean():.3f} ({np.sqrt(cv.mean()*(1-cv.mean())/(5*len(cv))):.3f})")
    paired(name, data, lambda r: r["imp"]["rmse"], "imputation RMSE")
    table(f"Regression of Y1 on X_a and Y2 ({name})", groups, ["intercept", "beta_Xa", "beta_Y2"])

for mech in ["MCAR", "MAR"]:
    data = load(f"reg_diabetes_{mech}.jsonl")
    if not data: continue
    methods = [m for m in ["ASLMI (ridge refit)", "DURR", "MICE", "RF-MICE", "MissForest"] if ok(data, m)]
    out(f"\n==================== DIABETES population, {mech}  (R = {len(data)}, missing {np.mean([d['miss_rate'] for d in data]):.3f}) ====================")
    for m in methods:
        rm = np.array([d["res"][m]["rmse"] for d in ok(data, m)]); out(f"   {short(m):12s} imputation RMSE {rm.mean():.3f} ({rm.std(ddof=1)/np.sqrt(len(rm)):.3f})")
    paired(mech, data, lambda r: r["rmse"], "imputation RMSE")
    g = {m: [d["res"][m]["mean"] for d in ok(data, m)] for m in methods}; g["Complete data"] = [d["complete"]["mean"] for d in data]; g["Complete case"] = [d["cc"]["mean"] for d in data]
    table(f"Diabetes {mech}: population means", g, ["mean BMI", "mean HbA1c", "mean glucose"])
    g = {m: [d["res"][m]["reg"] for d in ok(data, m)] for m in methods}; g["Complete data"] = [d["complete"]["reg"] for d in data]; g["Complete case"] = [d["cc"]["reg"] for d in data]
    table(f"Diabetes {mech}: OLS of HbA1c on age, BMI, diabetes", g, ["intercept", "age", "BMI", "diabetes"])

for mech in ["MCAR", "MAR"]:
    data = load(f"reg_telemonitoring_{mech}.jsonl")
    if not data: continue
    methods = [m for m in ["ASLMI (ridge refit)", "DURR", "MICE", "RF-MICE", "MissForest"] if ok(data, m)]
    out(f"\n==================== PARKINSON'S TELEMONITORING population, {mech}  (R = {len(data)}, voice measures missing {np.mean([d['miss_rate'] for d in data]):.3f}) ====================")
    for m in methods:
        rm = np.array([d["res"][m]["rmse"] for d in ok(data, m)]); out(f"   {short(m):12s} imputation RMSE {rm.mean():.3f} ({rm.std(ddof=1)/np.sqrt(len(rm)):.3f})")
    paired(mech, data, lambda r: r["rmse"], "imputation RMSE")
    g = {m: [d["res"][m]["mean"] for d in ok(data, m)] for m in methods}; g["Complete data"] = [d["complete"]["mean"] for d in data]; g["Complete case"] = [d["cc"]["mean"] for d in data]
    table(f"Telemonitoring {mech}: population means", g, ["mean HNR", "mean PPE", "mean DFA"])
    g = {m: [d["res"][m]["reg"] for d in ok(data, m)] for m in methods}; g["Complete data"] = [d["complete"]["reg"] for d in data]; g["Complete case"] = [d["cc"]["reg"] for d in data]
    table(f"Telemonitoring {mech}: OLS of total UPDRS on age, sex, HNR, PPE, DFA", g, ["intercept", "age", "sex", "HNR", "PPE", "DFA"])

data = load("reg_parkinsons.jsonl")
if data:
    methods = [m for m in ["ASLMI (ridge refit)", "DURR", "MICE", "RF-MICE", "MissForest"] if ok(data, m)]
    out(f"\n==================== PARKINSON'S (repeated masking, R = {len(data)}) ====================")
    out("   Reference = complete-data estimate (not a population value): 'cover' = share of intervals containing it.")
    for m in methods:
        rm = np.array([d["res"][m]["rmse"] for d in ok(data, m)]); out(f"   {short(m):12s} imputation RMSE {rm.mean():.3f} ({rm.std(ddof=1)/np.sqrt(len(rm)):.3f})")
    paired("parkinsons", data, lambda r: r["rmse"], "imputation RMSE")
    g = {m: [d["res"][m]["reg"] for d in ok(data, m)] for m in methods}; g["Complete case"] = [d["cc"] for d in data if d.get("cc")]
    table("Parkinson's: logistic regression of status (difference from complete-data estimate)", g, ["intercept", "coef 1", "coef 2", "coef 3"])

open("reg_summary.txt", "w").write("\n".join(lines) + "\n"); pd.DataFrame(rows).to_csv("reg_summary.csv", index=False)
print("\nwritten reg_summary.txt and reg_summary.csv")
