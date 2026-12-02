import json, numpy as np
from scipy import stats
import run_extra                                   # loads the air-quality covariates exactly as in the experiment
from aslmi_sim import generate, METHODS
cfg = {**run_extra.BASE, "X": run_extra.Xair}
out = []
for r in range(10):
    D, Mask, truth, active = generate(rng=np.random.default_rng(1000 + r), **cfg)
    rec = {"rep": r}
    for m in ["ASLMI (ridge refit)", "MissForest", "DURR"]:
        outs, _ = METHODS[m](D, Mask, Mimp=5, T=4, rng=np.random.default_rng(1000 + r + 7))
        n, M = D.shape[0], len(outs); W_, C_ = [], []
        for j in range(5):
            ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
            B = ests.var(ddof=1); T = W + (1 + 1 / M) * B
            if B > 0:
                rr = (1 + 1 / M) * B / W; nu = (M - 1) * (1 + 1 / rr) ** 2
            else:
                nu = 1e6
            tq = stats.t.ppf(0.975, nu); sd = D[:, j].std()
            W_.append(2 * tq * np.sqrt(T) / sd); C_.append(abs(ests.mean() - truth[j]) <= tq * np.sqrt(T))
        rec[m] = {"width": float(np.mean(W_)), "cover": float(np.mean(C_))}
    out.append(rec); json.dump(out, open("widths_semi.json", "w")); print(r, flush=True)
