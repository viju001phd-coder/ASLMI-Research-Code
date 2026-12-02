import json, sys
from aslmi_sim import *
base = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech='MAR', snr=2, ftype='mixed')
plans = [
  ("default", base, None, 20),
  ("linear", {**base, "ftype": "linear"}, ["MICE","Lasso-MI (IURR)","DURR","MissForest","ASLMI"], 8),
  ("sin", {**base, "ftype": "sin"}, ["MICE","Lasso-MI (IURR)","DURR","MissForest","ASLMI"], 8),
  ("p500", {**base, "p": 500}, ["MICE","DURR","MissForest"], 5),
]
for name, cfg, methods, R in plans:
    import os
    done = set()
    if os.path.exists(f"res_{name}.jsonl"):
        done = {json.loads(l)["rep"] for l in open(f"res_{name}.jsonl")}
    for r in range(R):
        if r in done: continue
        res = run_one(cfg, 1000 + r, methods=methods, T=4)
        with open(f"res_{name}.jsonl", "a") as f:
            f.write(json.dumps({"rep": r, "res": {k: {a: float(b) for a, b in v.items()} for k, v in res.items()}}) + "\n")
        print(name, r, flush=True)
print("DONE", flush=True)
