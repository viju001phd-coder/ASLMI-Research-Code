import json, os
from aslmi_sim import *
base = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech='MAR', snr=2, ftype='mixed')
for name, cfg, R in [("linear", {**base, "ftype": "linear"}, 8), ("sin", {**base, "ftype": "sin"}, 8), ("p500", {**base, "p": 500}, 5)]:
    fn = f"ridge_{name}.jsonl"
    done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
    for r in range(R):
        if r in done: continue
        res = run_one(cfg, 1000 + r, methods=["ASLMI (ridge refit)"], T=4)
        with open(fn, "a") as f:
            f.write(json.dumps({"rep": r, "res": {k: {a: float(b) for a, b in v.items()} for k, v in res.items()}}) + "\n")
        print(name, r, flush=True)
