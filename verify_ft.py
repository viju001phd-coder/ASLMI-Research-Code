import json, os, sys
from aslmi_sim import run_one
base = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
methods = sys.argv[2:]
ftype = sys.argv[1]
fn = f"func_{ftype}_{"base" if len(methods)>1 else "aslmi"}.jsonl"
done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
for r in range(10):
    if r in done: continue
    res = run_one({**base, "ftype": ftype}, 1000 + r, methods=methods, T=4)
    with open(fn, "a") as f: f.write(json.dumps({"rep": r, "res": res}) + "\n")
    print(ftype, r, {m: round(v["rmse"], 3) for m, v in res.items()}, flush=True)
