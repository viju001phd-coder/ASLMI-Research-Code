"""LaTeX tables for the regression-estimand study, generated from reg_*.jsonl. Output: reg_tables.json"""
import json, numpy as np
A = "ASLMI (ridge refit)"; M = [A, "DURR", "MICE", "RF-MICE", "MissForest"]
lab = {A: "ASLMI", "complete": "Complete data", "cc": "Complete case"}
def L(f): return [json.loads(l) for l in open(f)]
def cs(recs):
    est = np.array([r["est"] - r["truth"] for r in recs]); c = np.mean([r["cover"] for r in recs]); emp = est.std(ddof=1)
    return c, 100 * est.mean() / emp
def cell(recs, best=False):
    c, b = cs(recs); s = f"{c:.3f} ({b:+.0f})".replace("+-", "-").replace("-", "$-$"); return f"\\textbf{{{s}}}" if best else s
T = {}
rows = []
for name, lab_s in [("default", "20\\% MAR"), ("rate40", "40\\% MAR"), ("mnar20", "20\\% MNAR")]:
    d = L(f"reg_sim_{name}.jsonl")
    for i, m in enumerate(M + ["complete", "cc"]):
        get = (lambda x, k: x["res"][m]["reg"][k]) if m in M else (lambda x, k: x[m][k])
        rm = f"{np.mean([x['res'][m]['imp']['rmse'] for x in d]):.3f}" if m in M else "--"
        first = f"\\multirow{{7}}{{*}}{{{lab_s}}}" if i == 0 else ""
        rows.append(f"{first} & {lab.get(m, m)} & {rm} & {cell([get(x, 1) for x in d])} & {cell([get(x, 2) for x in d])} \\\\")
    rows.append("\\midrule")
T["regsim"] = "\n".join(rows[:-1])
def health(study, coefs, means):
    rows = []
    for mech in ["MCAR", "MAR"]:
        d = L(f"reg_{study}_{mech}.jsonl"); mr = np.mean([x["miss_rate"] for x in d])
        for i, m in enumerate(M + ["complete", "cc"]):
            gr = (lambda x: x["res"][m]["reg"]) if m in M else (lambda x: x[m]["reg"])
            gm = (lambda x: x["res"][m]["mean"]) if m in M else (lambda x: x[m]["mean"])
            rm = f"{np.mean([x['res'][m]['rmse'] for x in d]):.3f}" if m in M else "--"
            cells = [cell([gr(x)[k] for x in d]) for k in coefs] + [cell([gm(x)[k] for x in d]) for k in means]
            first = f"\\multirow{{7}}{{*}}{{\\shortstack[l]{{{mech}\\\\{100*mr:.0f}\\% missing}}}}" if i == 0 else ""
            rows.append(f"{first} & {lab.get(m, m)} & {rm} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])
T["diabetes"] = health("diabetes", [1, 2, 3], [0])
T["tele"] = health("telemonitoring", [3, 4, 5], [0])
json.dump(T, open("reg_tables.json", "w")); print({k: v.count("\\\\") for k, v in T.items()})
