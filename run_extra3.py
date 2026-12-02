"""Reviewer-requested experiments (resumable): extra3_<name>.jsonl
  sens2 : ASLMI with alpha0 in {0.01, 0.10} and ridge in {0.001, 0.1}; default setting; R = 10
  inter : targets with pairwise interactions (2 additive + 3 interaction terms); R = 10
  delta : MNAR sensitivity analysis - shift ASLMI imputations by delta x (observed SD); R = 10
"""
import json, os, sys
import numpy as np
from aslmi_sim import run_one, METHODS, aslmi, generate, evaluate
for a in (0.01, 0.10):
    METHODS[f"ASLMI a0={a}"] = (lambda a: lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, ridge=0.01, alpha0=a))(a)
for r in (0.001, 0.1):
    METHODS[f"ASLMI ridge={r}"] = (lambda r: lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, ridge=r))(r)
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
MAIN = ["MICE", "Lasso-MI (IURR)", "DURR", "MissForest", "ASLMI (ridge refit)"]
def jl(d): return {m: {k: float(v) for k, v in x.items()} for m, x in d.items()}
def run_delta(r):
    seed = 1000 + r
    D, Mask, truth, active = generate(rng=np.random.default_rng(seed), **{**BASE, "mech": "MNAR"})
    outs, sels = aslmi(D, Mask, 5, 4, rng=np.random.default_rng(seed + 7), ridge=0.01)
    res = {}
    for delta in (0.0, 0.25, 0.5, 0.75, 1.0):
        sh = []
        for o in outs:
            o2 = o.copy()
            for j in range(5):
                m = Mask[:, j]; o2[m, j] += delta * D[~m, j].std()
            sh.append(o2)
        res[f"delta={delta}"] = evaluate(sh, sels, D, Mask, truth, active, 5)
    return res
PLANS = [("sens2", lambda r: run_one(BASE, 1000 + r, methods=["ASLMI a0=0.01", "ASLMI a0=0.1", "ASLMI ridge=0.001", "ASLMI ridge=0.1"], T=4)),
         ("inter", lambda r: run_one({**BASE, "ftype": "inter"}, 1000 + r, methods=MAIN, T=4)),
         ("delta", run_delta)]
for name, fn_run in PLANS:
    if sys.argv[1:] and name not in sys.argv[1:]: continue
    fn = f"extra3_{name}.jsonl"
    done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
    for r in range(10):
        if r in done: continue
        res = fn_run(r)
        open(fn, "a").write(json.dumps({"rep": r, "res": jl(res)}) + "\n")
        print(name, r, {m: round(float(d["rmse"]), 3) for m, d in res.items()}, flush=True)
print("DONE", flush=True)
