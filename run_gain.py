"""Run GAIN on the same simulated datasets as the ASLMI pilot (same seeds 1000 + r).

Usage:
    python run_gain.py default            # 20 replications, default setting
    python run_gain.py default 5          # first 5 replications only
    python run_gain.py compare default    # paired comparison with ASLMI (ridge refit)

Results are appended to gain_<setting>.jsonl; reruns resume where they stopped.
"""
import json, os, sys, time
import numpy as np
from scipy import stats
from aslmi_sim import generate, evaluate, METHODS
from gain import gain_mi

METHODS["GAIN"] = gain_mi
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
SETTINGS = {
    "default": (BASE, 20),
    "linear": ({**BASE, "ftype": "linear"}, 8),
    "sin": ({**BASE, "ftype": "sin"}, 8),
    "p500": ({**BASE, "p": 500}, 5),
}
M_IMP = 5


def run(setting, R=None):
    cfg, Rdef = SETTINGS[setting]
    R = R or Rdef
    fn = f"gain_{setting}.jsonl"
    done = {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()
    for r in range(R):
        if r in done:
            continue
        seed = 1000 + r
        D, Mask, truth, active = generate(rng=np.random.default_rng(seed), **cfg)
        t0 = time.time()
        outs, sels = gain_mi(D, Mask, Mimp=M_IMP, rng=np.random.default_rng(seed + 7))
        res = evaluate(outs, sels, D, Mask, truth, active, cfg["q"])
        res["time"] = time.time() - t0
        with open(fn, "a") as f:
            f.write(json.dumps({"rep": r, "res": {"GAIN": {k: float(v) for k, v in res.items()}}}) + "\n")
        print(setting, r, {k: round(float(v), 3) for k, v in res.items()}, flush=True)


def compare(setting):
    load = lambda fn: {json.loads(l)["rep"]: json.loads(l)["res"] for l in open(fn)}
    g, a = load(f"gain_{setting}.jsonl"), load(f"ridge_{setting}.jsonl")
    reps = sorted(set(g) & set(a)); R = len(reps)
    G = {k: np.array([g[r]["GAIN"][k] for r in reps]) for k in ["bias", "rmse", "cover", "time"]}
    A = np.array([a[r]["ASLMI (ridge refit)"]["rmse"] for r in reps])
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    print(f"GAIN, {setting}, R={R}")
    for k, v in G.items():
        print(f"  {k:6s} {v.mean():.3f} ({se(v):.3f})")
    p = stats.wilcoxon(A, G["rmse"]).pvalue if R > 4 else float("nan")
    print(f"  ASLMI RMSE {A.mean():.3f}; ASLMI lower in {int((A < G['rmse']).sum())}/{R}; "
          f"relative reduction {100 * (1 - A.mean() / G['rmse'].mean()):.1f}%; Wilcoxon p = {p:.2g}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
