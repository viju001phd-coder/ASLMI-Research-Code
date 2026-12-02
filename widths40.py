import json, numpy as np
from scipy import stats
from aslmi_sim import generate, METHODS
cfg = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.4, mech="MAR", snr=2, ftype="mixed")
out = []
for r in range(10):
    D, Mask, truth, active = generate(rng=np.random.default_rng(1000 + r), **cfg)
    rec = {"rep": r}
    for m in ["ASLMI (ridge refit)", "Lasso-MI (IURR)", "DURR"]:
        outs, _ = METHODS[m](D, Mask, Mimp=5, T=4, rng=np.random.default_rng(1000 + r + 7))
        n, M = D.shape[0], len(outs); W_, C_ = [], []
        for j in range(5):
            ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
            B = ests.var(ddof=1); T = W + (1 + 1 / M) * B; rr = (1 + 1 / M) * B / W; nu = (M - 1) * (1 + 1 / rr) ** 2
            tq = stats.t.ppf(0.975, nu); sd = D[:, j].std()
            W_.append(2 * tq * np.sqrt(T) / sd); C_.append(abs(ests.mean() - truth[j]) <= tq * np.sqrt(T))
        rec[m] = {"width": float(np.mean(W_)), "cover": float(np.mean(C_))}
    out.append(rec); json.dump(out, open("widths40.json", "w")); print(r, flush=True)
