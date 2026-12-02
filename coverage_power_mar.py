"""Real-data coverage: the full Power Plant data (9,568 rows) is the population, so the population means are known.
R = 50 samples of n = 200 rows; 20% of all entries masked completely at random; M = 5, T = 4.
For each method and variable: Rubin 95% interval for the mean; coverage of the population mean, interval width, RMSE."""
import json, os, numpy as np, pandas as pd
from scipy import stats
from aslmi_sim import METHODS
P = pd.read_csv("/mnt/user-data/uploads/1793381527469_Power_Plant_Data.csv").to_numpy(float)
Z = (P - P.mean(0)) / P.std(0)                 # standardized population: every population mean is 0
methods = ["ASLMI (ridge refit)", "MissForest", "DURR", "MICE"]
fn = "coverage_power_mar.jsonl"; done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
for r in range(50):
    if r in done: continue
    rng = np.random.default_rng(5000 + r)
    D = Z[rng.choice(len(Z), 200, replace=False)]
    z = D[:, 0]; pm = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + 1.5 * z))); mask = np.zeros(D.shape, bool); mask[:, 1:] = rng.random((len(D), D.shape[1] - 1)) < pm[:, None]
    rec = {"rep": r}
    for m in methods:
        outs, _ = METHODS[m](np.where(mask, 0.0, D), mask, Mimp=5, T=4, rng=np.random.default_rng(6000 + r))
        n, M = D.shape[0], len(outs); cov, wid = [], []
        for j in range(1, D.shape[1]):
            ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
            B = ests.var(ddof=1); T = W + (1 + 1 / M) * B
            nu = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2 if B > 0 else 1e6
            tq = stats.t.ppf(0.975, nu); cov.append(abs(ests.mean()) <= tq * np.sqrt(T)); wid.append(2 * tq * np.sqrt(T))
        avg = np.mean(outs, axis=0)
        rec[m] = {"cover": float(np.mean(cov)), "width": float(np.mean(wid)), "rmse": float(np.sqrt(np.mean((avg[mask] - D[mask]) ** 2)))}
    open(fn, "a").write(json.dumps(rec) + "\n"); print(r, {m.split(' ')[0]: round(v["cover"], 2) for m, v in rec.items() if m != "rep"}, flush=True)
print("DONE")
