"""Higher-dimensional simulations (resumable): extra4_<name>.jsonl
  p2000n150 : p = 2000, n = 150, R = 5      p5000n100 : p = 5000, n = 100, R = 5   (20% MAR, mixed, no screening)"""
import json, os, sys
from aslmi_sim import run_one
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
M4 = ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"]
PLANS = [("p2000n150", {**BASE, "p": 2000, "n": 150}, M4, range(5)), ("p5000n100", {**BASE, "p": 5000, "n": 100}, M4, range(5))]
for name, cfg, methods, reps in PLANS:
    if sys.argv[1:] and name not in sys.argv[1:]: continue
    fn = f"extra4_{name}.jsonl"
    done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
    for r in reps:
        if r in done: continue
        res = run_one(cfg, 1000 + r, methods=methods, T=4)
        open(fn, "a").write(json.dumps({"rep": r, "res": {m: {k: float(v) for k, v in d.items()} for m, d in res.items()}}) + "\n")
        print(name, r, {m: (round(float(d["rmse"]), 3), round(float(d["time"]))) for m, d in res.items()}, flush=True)
print("DONE", flush=True)
