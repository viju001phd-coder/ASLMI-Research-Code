"""Rebuild the manuscript tables that include RF-MICE, directly from the raw result files. Output: tables2.json {label: LaTeX}."""
import json, numpy as np, pandas as pd
from scipy import stats
A, R = "ASLMI (ridge refit)", "RF-MICE"
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
def f(v, b=False):
    s = f"{v.mean():.3f} ({se(v):.3f})"; return f"\\textbf{{{s}}}" if b else s
def load(fn):
    d = {}
    for l in open(fn):
        r = json.loads(l); d.setdefault(r["rep"], {}).update(r["res"])
    return d
def merge(*fns):
    d = {}
    for fn in fns:
        for k, v in load(fn).items(): d.setdefault(k, {}).update(v)
    return d
def col(d, m, k): return np.array([d[r][m][k] for r in sorted(d)])
def wins(d, m): a, b = col(d, A, "rmse"), col(d, m, "rmse"); return f"[{int((a < b).sum())}/{len(a)}]"
lab = {"Mean": "Mean imputation", "MICE": "MICE", "Lasso-MI (IURR)": "IURR", "DURR": "DURR", "Elastic Net-MI": "ENMI", R: "RF-MICE", "MissForest": "MissForest", "GAIN": "GAIN", A: "ASLMI"}
SIMF = {"default": ["res_default.jsonl", "ridge_default.jsonl"], "rate10": ["extra_rate10.jsonl"], "rate40": ["extra_rate40.jsonl"], "mcar20": ["extra_mcar20.jsonl"],
        "mnar20": ["extra_mnar20.jsonl"], "linear": ["res_linear.jsonl", "ridge_linear.jsonl"], "poly": ["func_poly_base.jsonl", "func_poly_aslmi.jsonl"],
        "sin": ["res_sin.jsonl", "ridge_sin.jsonl"], "step": ["func_step_base.jsonl", "func_step_aslmi.jsonl"], "inter": ["extra3_inter.jsonl"],
        "p500": ["res_p500.jsonl", "extra_p500more.jsonl", "ridge_p500.jsonl"], "p1000n100": ["extra_p1000n100.jsonl"], "p2000n150": ["extra4_p2000n150.jsonl"], "semi_air": ["extra_semi_air.jsonl"]}
def sim(name):
    d = merge(*SIMF[name], f"rfmice_sim_{name}.jsonl"); assert all(R in v and A in v for v in d.values()), name; return d
T = {}
# ---- Table: default
D = sim("default"); G = load("gain_default.jsonl"); rows = []
for m in ["Mean", "MICE", "Lasso-MI (IURR)", "DURR", "Elastic Net-MI", R, "MissForest", "GAIN", A]:
    dd = G if m == "GAIN" else D; b = m == A; fv = col(dd, m, "f1"); f1 = "--" if np.all(np.isnan(fv)) else f(fv, b)
    rows.append(f"{lab[m]}{'$^\\dagger$' if m == 'GAIN' else ''} & {f(col(dd,m,'bias'),b)} & {f(col(dd,m,'rmse'),b)} & {f(col(dd,m,'cover'),b)} & {f1} \\\\")
T["tab:default"] = r"""\begin{table}[t]
\caption{Default setting ($p=200$, $n=200$, 20\% MAR, mixed functions, $R=20$). Mean (Monte Carlo SE).}\label{tab:default}
\footnotesize
\begin{tabular}{@{}lllll@{}}
\toprule
Method & Std.\ abs.\ bias & RMSE & Coverage & F1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\footnotetext{$^\dagger$GAIN was run on the first 5 datasets because of its training time. ENMI, elastic net MI; RF-MICE, random forest within MICE (10 trees).}
\end{table}"""
# ---- Table: functions
spec = [("Linear", "linear"), ("Polynomial", "poly"), ("Sinusoidal", "sin"), ("Step", "step"), ("Mixed", "default"), ("Interactions", "inter")]
ms = [A, "Lasso-MI (IURR)", "DURR", R, "MissForest", "MICE"]; rows = []
for nm, key in spec:
    d = sim(key); means = {m: col(d, m, "rmse").mean() for m in ms}; best = min(means, key=means.get)
    rows.append(f"{nm} & {len(d)} & " + " & ".join(f(col(d, m, 'rmse'), m == best) + ("" if m == A else " " + wins(d, m)) for m in ms) + " \\\\")
T["tab:functions"] = r"""\begin{sidewaystable}
\caption{Imputation RMSE by shape of the relationships ($p=200$, $n=200$, 20\% MAR). Mean (Monte Carlo SE); in brackets, the number of replications in which ASLMI had lower RMSE than the method in that column. Lowest value in bold.}\label{tab:functions}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}llcccccc@{}}
\toprule
Functions & $R$ & ASLMI & IURR & DURR & RF-MICE & MissForest & MICE \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{sidewaystable}"""
# ---- Table: dimension
rows = []
for setting, key in [("$p=500$, $n=200$", "p500"), ("$p=1000$, $n=100$", "p1000n100"), ("$p=2000$, $n=150$", "p2000n150")]:
    d = sim(key); ms = ["MICE", "DURR", R, "MissForest", A]; means = {m: col(d, m, "rmse").mean() for m in ms}; best = min(means, key=means.get)
    for i, m in enumerate(ms):
        fv = col(d, m, "f1"); f1 = "--" if np.all(np.isnan(fv)) else f(fv)
        first = f"\\multirow{{5}}{{*}}{{\\shortstack[l]{{{setting}\\\\($R={len(d)}$)}}}}" if i == 0 else ""
        rows.append(f"{first} & {lab[m]} & {f(col(d,m,'bias'))} & {f(col(d,m,'rmse'), m == best)} & {f(col(d,m,'cover'))} & {f1} & {'--' if m == A else wins(d, m)[1:-1]} \\\\")
    rows.append("\\midrule")
T["tab:dimension"] = r"""\begin{sidewaystable}
\caption{High-dimensional settings (20\% MAR, mixed functions). Mean (Monte Carlo SE); last column: replications in which ASLMI had lower RMSE than the method in that row.}\label{tab:dimension}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}llccccc@{}}
\toprule
Setting & Method & Std.\ abs.\ bias & RMSE & Coverage & F1 & ASLMI wins \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular*}
\end{sidewaystable}"""
# ---- Table: missing rate and mechanism
spec = [("10\\% MAR", "rate10"), ("20\\% MAR", "default"), ("40\\% MAR", "rate40"), ("20\\% MCAR", "mcar20"), ("20\\% MNAR", "mnar20")]
ms = [A, "Lasso-MI (IURR)", "DURR", R, "MissForest", "MICE"]; rows, cov = [], []
for nm, key in spec:
    d = sim(key); means = {m: col(d, m, "rmse").mean() for m in ms}; best = min(means, key=means.get)
    rows.append(f"{nm} & {len(d)} & " + " & ".join(f(col(d, m, 'rmse'), m == best) + ("" if m == A else " " + wins(d, m)) for m in ms) + " \\\\")
    cov.append(f"{nm} & & " + " & ".join(f"{col(d, m, 'cover').mean():.3f}" for m in ms) + " \\\\")
T["tab:missing"] = r"""\begin{sidewaystable}
\caption{Imputation RMSE by missing rate and mechanism ($p=200$, $n=200$, mixed functions). Mean (Monte Carlo SE); in brackets, the number of replications in which ASLMI had lower RMSE than the method in that column. Lower panel: coverage of 95\% intervals for the target means.}\label{tab:missing}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}llcccccc@{}}
\toprule
Setting & $R$ & ASLMI & IURR & DURR & RF-MICE & MissForest & MICE \\
\midrule
""" + "\n".join(rows) + "\n\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Coverage}} \\\\\n" + "\n".join(cov) + r"""
\bottomrule
\end{tabular*}
\end{sidewaystable}"""
# ---- Real data
def real(n): return pd.DataFrame([json.loads(l) for l in open(f"real_{n}.jsonl")]).drop_duplicates(["masking", "rate", "method"])
order = ["Mean", "MICE", "Lasso-MI (IURR)", "DURR", "Elastic Net-MI", R, "MissForest", "GAIN", A]
hdr = "Dataset & Masked & Mean imp. & MICE & IURR & DURR & ENMI & RF-MICE & MissForest & GAIN & ASLMI \\\\"
rows = []
for n, l in [("WDBC", "WDBC"), ("SPECTF", "SPECTF"), ("GENE", "Gene expr.")]:
    d = real(n); g = d.groupby(["rate", "method"]).rmse; mu, sd = g.mean().unstack(), g.sem().unstack()
    for rate in [0.1, 0.2, 0.3]:
        av = [m for m in order if m in mu.columns and not np.isnan(mu.loc[rate, m])]; best = min([m for m in av if m != "Mean"], key=lambda m: mu.loc[rate, m])
        cells = ["--" if m not in av else (f"\\textbf{{{mu.loc[rate,m]:.3f} ({sd.loc[rate,m]:.3f})}}" if m == best else f"{mu.loc[rate,m]:.3f} ({sd.loc[rate,m]:.3f})") for m in order]
        rows.append(f"{l} & {int(rate*100)}\\% & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
T["tab:realbio"] = r"""\begin{sidewaystable}
\caption{Imputation RMSE on masked entries of the clinical, cardiac and gene-expression data. Mean (SE over three maskings); lowest value (excluding mean imputation) in bold. GAIN was not run on the gene-expression data.}\label{tab:realbio}
\scriptsize\setlength{\tabcolsep}{1.5pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}llccccccccc@{}}
\toprule
""" + hdr + "\n\\midrule\n" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular*}
\end{sidewaystable}"""
rows = []
for n in ["WDBC", "SPECTF"]:
    d = real(n); g = d.groupby(["rate", "method"]).accuracy; mu, sd = g.mean().unstack(), g.sem().unstack()
    for rate in [0.1, 0.2, 0.3]: rows.append(f"{n} & {int(rate*100)}\\% & " + " & ".join(f"{mu.loc[rate,m]:.3f} ({sd.loc[rate,m]:.3f})" for m in order) + " \\\\")
T["tab:downstream"] = r"""\begin{sidewaystable}
\caption{Downstream diagnostic accuracy (logistic regression, stratified five-fold cross-validation). Mean (SE over three maskings). The imputation was not nested within folds (see Methods).}\label{tab:downstream}
\scriptsize\setlength{\tabcolsep}{1.5pt}
\begin{tabular*}{\textheight}{@{\extracolsep\fill}llccccccccc@{}}
\toprule
""" + hdr + "\n\\midrule\n" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{sidewaystable}"""
lin = ["MICE", "Lasso-MI (IURR)", "DURR", "Elastic Net-MI"]; rows = []; tally = {}
for n, l in [("AIR", "Air quality$^a$"), ("AIRFOIL", "Airfoil"), ("CONCRETE", "Concrete"), ("ENB", "ENB2012"), ("AUTOMPG", "Auto MPG"), ("CALIFORNIA", "California")]:
    d = real(n); g = d.groupby(["rate", "method"]).rmse; mu, sd = g.mean().unstack(), g.sem().unstack(); w = 0
    for rate in [0.1, 0.2, 0.3]:
        bl = min(lin, key=lambda m: mu.loc[rate, m]); cand = [bl, R, "MissForest", A]; best = min(cand, key=lambda m: mu.loc[rate, m])
        fm = lambda m: (f"\\textbf{{{mu.loc[rate,m]:.3f} ({sd.loc[rate,m]:.3f})}}" if m == best else f"{mu.loc[rate,m]:.3f} ({sd.loc[rate,m]:.3f})")
        rows.append(f"{l if rate == 0.1 else ''} & {int(rate*100)}\\% & {mu.loc[rate,'Mean']:.3f} & {fm(bl)} {lab[bl]} & {fm(R)} & {fm('MissForest')} & {fm(A)} \\\\")
        p = d[d.rate == rate].pivot(index="masking", columns="method", values="rmse"); w += int((p[A] < p[R]).sum())
    tally[n] = w; rows.append("\\midrule")
T["tab:realother"] = r"""\begin{sidewaystable}
\caption{Imputation RMSE on benchmark datasets from other fields. Mean (SE over three maskings); the best of MICE, IURR, DURR and ENMI is shown with its name; lowest value in bold.}\label{tab:realother}
\footnotesize
\begin{tabular*}{\textheight}{@{\extracolsep\fill}lllllll@{}}
\toprule
Dataset & Masked & Mean imp. & Best linear MI & RF-MICE & MissForest & ASLMI \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular*}
\footnotetext{$^a$Nearly linear; the other five datasets have non-linear relationships (see Methods).}
\end{sidewaystable}"""
# ---- Semi-synthetic
d = sim("semi_air"); rows = []
for m in ["MICE", "Lasso-MI (IURR)", "DURR", R, "MissForest", A]:
    fv = col(d, m, "f1"); f1 = "--" if np.all(np.isnan(fv)) else f"{np.nanmean(fv):.3f}"
    if m == A: w = "--"
    else:
        diff = col(d, A, "rmse") - col(d, m, "rmse"); w = f"{int((diff<0).sum())}/10 ($p={stats.wilcoxon(diff, method='exact').pvalue:.3f}$)"
    rows.append(f"{lab[m]} & {col(d,m,'bias').mean():.3f} & {f(col(d,m,'rmse'))} & {col(d,m,'cover').mean():.3f} & {f1} & {w} \\\\")
T["tab:semi"] = r"""\begin{table}[t]
\caption{Semi-synthetic experiment: real air-quality covariates with non-linear targets ($n=321$, $p=77$, 20\% MAR, $R=10$). Last column: replications in which ASLMI had lower RMSE, with exact two-sided Wilcoxon $p$-value.}\label{tab:semi}
\footnotesize
\begin{tabular}{@{}llllll@{}}
\toprule
Method & Std.\ abs.\ bias & RMSE (SE) & Coverage & F1 & ASLMI lower \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
# ---- Coverage studies
def covblock(exfn, rffn, label, complete):
    ex = {json.loads(l)["rep"]: json.loads(l) for l in open(exfn)}; rf = {json.loads(l)["rep"]: json.loads(l) for l in open(rffn)}; reps = sorted(set(ex) & set(rf))
    out = [f"\\multirow{{6}}{{*}}{{{label}}} & Complete data & {complete} & -- & -- \\\\"]
    for m, src in [(A, ex), ("DURR", ex), ("MICE", ex), (R, rf), ("MissForest", ex)]:
        g = lambda k: np.array([src[r][m][k] for r in reps])
        out.append(f" & {lab[m]} & {g('cover').mean():.3f} ({se(g('cover')):.3f}) & {g('width').mean():.3f} ({se(g('width')):.3f}) & {g('rmse').mean():.3f} ({se(g('rmse')):.3f}) \\\\")
    return "\n".join(out)
body = "\n\\midrule\n".join([covblock("coverage_power.jsonl", "rfmice_cov_power_MCAR.jsonl", "\\shortstack[l]{Power Plant\\\\MCAR, 20\\%}", "0.940 (0.019)"),
                             covblock("coverage_power_mar.jsonl", "rfmice_cov_power_MAR.jsonl", "\\shortstack[l]{Power Plant\\\\MAR, 36.7\\%}", "0.935 (0.019)"),
                             covblock("coverage_california_MCAR.jsonl", "rfmice_cov_california_MCAR.jsonl", "\\shortstack[l]{California\\\\MCAR, 20\\%}", "0.873 (0.016)"),
                             covblock("coverage_california_MAR.jsonl", "rfmice_cov_california_MAR.jsonl", "\\shortstack[l]{California\\\\MAR, 32.8\\%}", "0.854 (0.018)")])
T["tab:coverage"] = r"""\begin{table}[t]
\caption{Real-data coverage studies: 50 samples of $n=200$ from each population, $M=5$. Mean (Monte Carlo SE). Width is in population standard deviations; the complete-data row is the standard 95\% $t$-interval in the same samples with no values missing.}\label{tab:coverage}
\footnotesize
\begin{tabular}{@{}lllll@{}}
\toprule
Population & Method & Coverage & Interval width & RMSE \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}"""
json.dump(T, open("tables2.json", "w")); print("tables:", list(T)); print("ASLMI < RF-MICE maskings on non-linear real data:", tally)
