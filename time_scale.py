"""Time ONE conditional-model fit (one incomplete variable, M = 1, T = 1) as p grows; n = 200."""
import json, time, numpy as np
from aslmi_sim import generate, aslmi, regmi
for p in (1000, 2000, 5000, 10000):
    D, Mask, truth, active = generate(n=200, p=p, q=1, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed", rng=np.random.default_rng(1))
    out = {"p": p}
    t = time.time(); aslmi(D, Mask, 1, 1, rng=np.random.default_rng(2), ridge=0.01); out["aslmi_s"] = round(time.time() - t, 1)
    t = time.time(); regmi(D, Mask, 1, 1, "durr_lasso", rng=np.random.default_rng(2)); out["durr_s"] = round(time.time() - t, 1)
    open("timing.jsonl", "a").write(json.dumps(out) + "\n"); print(out, flush=True)
