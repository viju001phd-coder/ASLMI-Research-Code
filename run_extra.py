"""Extra experiments for the ASLMI paper (resumable; results in extra_<name>.jsonl).
  sens_*   : ASLMI sensitivity to c and K, default setting, R = 10 (same seeds as Table 2)
  semi_air : semi-synthetic - REAL covariates of the Beijing air data (complete days),
             5 non-linear targets generated from them, 20% MAR, R = 10
  rate10 / rate40 / mcar20 : robustness of the default setting, R = 10
"""
import json, os, sys
import numpy as np, pandas as pd
import aslmi_sim
from aslmi_sim import run_one, METHODS, aslmi

for c in (0.8, 1.2):
    METHODS[f"ASLMI c={c}"] = (lambda c: lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, ridge=0.01, c=c))(c)
for K in (4, 8):
    METHODS[f"ASLMI K={K}"] = (lambda K: lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, ridge=0.01, K=K))(K)

BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
MAIN = ["MICE", "Lasso-MI (IURR)", "DURR", "MissForest", "ASLMI (ridge refit)"]

air = pd.read_csv("air.csv").dropna()
Xair = ((air - air.mean()) / air.std()).to_numpy(float)

PLANS = [
    ("sens", BASE, ["ASLMI c=0.8", "ASLMI c=1.2", "ASLMI K=4", "ASLMI K=8"], 10),
    ("semi_air", {**BASE, "X": Xair}, MAIN, 10),
    ("rate10", {**BASE, "rate": 0.1}, MAIN, 10),
    ("rate40", {**BASE, "rate": 0.4}, MAIN, 10),
    ("mcar20", {**BASE, "mech": "MCAR"}, MAIN, 10),
]

if __name__ == "__main__":
    only = sys.argv[1:]
    for name, cfg, methods, R in PLANS:
        if only and name not in only:
            continue
        fn = f"extra_{name}.jsonl"
        done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
        for r in range(R):
            if r in done:
                continue
            res = run_one(cfg, 1000 + r, methods=methods, T=4)
            with open(fn, "a") as f:
                f.write(json.dumps({"rep": r, "res": {m: {k: float(v) for k, v in d.items()} for m, d in res.items()}}) + "\n")
            print(name, r, {m: round(d["rmse"], 3) for m, d in res.items()}, flush=True)
    print("DONE", flush=True)
