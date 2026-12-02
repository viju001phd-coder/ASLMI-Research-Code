import json, os, sys, numpy as np
from scipy import stats
from aslmi_sim import generate, evaluate
from aslmi_v2 import aslmi2
cfg = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=float(sys.argv[2]) if len(sys.argv) > 2 else 0.2, mech="MAR", snr=2, ftype="mixed")
name = sys.argv[1]
V = {"original": {}, "edf": {"edf": True}, "bayes": {"bayes": True}, "edf+bayes": {"edf": True, "bayes": True}}
fn = f"v2_{name}.jsonl"; done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
for r in range(20):
    if r in done: continue
    D, Mask, truth, active = generate(rng=np.random.default_rng(1000 + r), **cfg); rec = {"rep": r}
    for v, kw in V.items():
        outs, sels = aslmi2(D, Mask, 5, 4, rng=np.random.default_rng(1000 + r + 7), **kw)
        e = evaluate(outs, sels, D, Mask, truth, active, 5); n, M = D.shape[0], len(outs); wid = []
        for j in range(5):
            ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs]); B = ests.var(ddof=1)
            T = W + (1 + 1 / M) * B; nu = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2 if B > 0 else 1e6
            wid.append(2 * stats.t.ppf(0.975, nu) * np.sqrt(T) / D[:, j].std())
        rec[v] = {**{k: float(x) for k, x in e.items()}, "width": float(np.mean(wid))}
    open(fn, "a").write(json.dumps(rec) + "\n"); print(name, r, {v: round(x["rmse"], 3) for v, x in rec.items() if v != "rep"}, flush=True)
print("DONE", flush=True)
