"""Real-data coverage with a large dataset as a finite population (same design as coverage_power*.py).
usage: python coverage_pop.py CSV NAME MECH   (MECH = MCAR: 20% of all entries; MAR: column 0 observed,
       other columns missing with logit P = log(0.3/0.7) + 1.5 * standardized column 0)"""
import json, os, sys, numpy as np, pandas as pd
from scipy import stats
from aslmi_sim import METHODS
csv, name, mech = sys.argv[1], sys.argv[2], sys.argv[3]
P = pd.read_csv(csv).to_numpy(float); Z = (P - P.mean(0)) / P.std(0)      # population means are 0
methods = ["ASLMI (ridge refit)", "MissForest", "DURR", "MICE"]
fn = f"coverage_{name}_{mech}.jsonl"; done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
for r in range(50):
    if r in done: continue
    rng = np.random.default_rng(5000 + r); D = Z[rng.choice(len(Z), 200, replace=False)]
    if mech == "MCAR":
        mask = rng.random(D.shape) < 0.2; cols = range(D.shape[1])
    else:
        pm = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + 1.5 * D[:, 0]))); mask = np.zeros(D.shape, bool)
        mask[:, 1:] = rng.random((len(D), D.shape[1] - 1)) < pm[:, None]; cols = range(1, D.shape[1])
    rec = {"rep": r, "miss_rate": float(mask[:, list(cols)].mean())}
    for m in methods:
        outs, _ = METHODS[m](np.where(mask, 0.0, D), mask, Mimp=5, T=4, rng=np.random.default_rng(6000 + r))
        n, M = D.shape[0], len(outs); cov, wid = [], []
        for j in cols:
            ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
            B = ests.var(ddof=1); T = W + (1 + 1 / M) * B
            nu = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2 if B > 0 else 1e6
            tq = stats.t.ppf(0.975, nu); cov.append(abs(ests.mean()) <= tq * np.sqrt(T)); wid.append(2 * tq * np.sqrt(T))
        avg = np.mean(outs, axis=0)
        rec[m] = {"cover": float(np.mean(cov)), "width": float(np.mean(wid)), "rmse": float(np.sqrt(np.mean((avg[mask] - D[mask]) ** 2)))}
    open(fn, "a").write(json.dumps(rec) + "\n"); print(name, mech, r, flush=True)
print("DONE", flush=True)
