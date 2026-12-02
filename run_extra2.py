"""More experiments (resumable; results in extra_<name>.jsonl).
  p500more : reps 5-19 of the p = 500 setting (reps 0-4 are in res_p500 / ridge_p500)
  mnar20   : default setting with 20% MNAR missingness, R = 10
  p1000n100: p = 1000, n = 100 (p = 10n), R = 10
"""
import json, os, sys
from aslmi_sim import run_one
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
M4 = ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"]
M5 = ["MICE", "Lasso-MI (IURR)", "DURR", "MissForest", "ASLMI (ridge refit)"]
PLANS = [("p500more", {**BASE, "p": 500}, M4, range(5, 20)),
         ("mnar20", {**BASE, "mech": "MNAR"}, M5, range(10)),
         ("p1000n100", {**BASE, "p": 1000, "n": 100}, M4, range(10))]
for name, cfg, methods, reps in PLANS:
    if sys.argv[1:] and name not in sys.argv[1:]: continue
    fn = f"extra_{name}.jsonl"
    done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
    for r in reps:
        if r in done: continue
        res = run_one(cfg, 1000 + r, methods=methods, T=4)
        with open(fn, "a") as f:
            f.write(json.dumps({"rep": r, "res": {m: {k: float(v) for k, v in d.items()} for m, d in res.items()}}) + "\n")
        print(name, r, {m: round(d["rmse"], 3) for m, d in res.items()}, flush=True)
print("DONE", flush=True)
