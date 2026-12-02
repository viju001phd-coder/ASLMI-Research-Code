"""Run the RF-MICE comparator on every experiment of the ASLMI paper, with the same datasets and seeds.

Usage (run from the folder that contains aslmi_sim.py and the other project files):
  python run_rfmice.py --part sim      --workers 16
  python run_rfmice.py --part coverage --workers 16 --power Power_Plant_Data.csv --california california_housing.csv
  python run_rfmice.py --part real     --workers 8
  python run_rfmice.py --part all      --workers 16 --power ... --california ...
Results are appended to rfmice_*.jsonl (simulations, coverage) and real_<NAME>.jsonl (real data);
every part resumes where it stopped. Then run:  python compare_rfmice.py
CPU only: random forests in scikit-learn do not use GPUs. Use --workers = number of CPU cores (or a little less).
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
os.environ.setdefault("OMP_NUM_THREADS", "1")
import aslmi_sim
from aslmi_sim import generate, evaluate
import rf_mice                                    # registers "RF-MICE" in aslmi_sim.METHODS

BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
SIM = {  # name: (config changes, replications) -- identical to the settings of the paper
    "default": ({}, 20), "rate10": ({"rate": 0.1}, 10), "rate40": ({"rate": 0.4}, 10), "mcar20": ({"mech": "MCAR"}, 10),
    "mnar20": ({"mech": "MNAR"}, 10), "linear": ({"ftype": "linear"}, 8), "poly": ({"ftype": "poly"}, 10),
    "sin": ({"ftype": "sin"}, 8), "step": ({"ftype": "step"}, 10), "inter": ({"ftype": "inter"}, 10),
    "p500": ({"p": 500}, 20), "p1000n100": ({"p": 1000, "n": 100}, 10), "p2000n150": ({"p": 2000, "n": 150}, 5),
    "semi_air": ("semi", 10)}

def rubin_width_cover(outs, D, truth, cols, scale):
    n, M = D.shape[0], len(outs); wid, cov = [], []
    for j in cols:
        ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
        B = ests.var(ddof=1); T = W + (1 + 1 / M) * B
        nu = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2 if B > 0 else 1e6
        tq = stats.t.ppf(0.975, nu); wid.append(2 * tq * np.sqrt(T) / scale[j]); cov.append(abs(ests.mean() - truth[j]) <= tq * np.sqrt(T))
    return float(np.mean(wid)), float(np.mean(cov))

def sim_task(args):
    name, r = args
    change, _ = SIM[name]
    if change == "semi":
        import run_extra                         # loads the 321 complete air-quality days exactly as in the paper
        cfg = {**BASE, "X": run_extra.Xair}
    else:
        cfg = {**BASE, **change}
    D, Mask, truth, active = generate(rng=np.random.default_rng(1000 + r), **cfg)
    t0 = time.time()
    outs, sels = rf_mice.rf_mice(D, Mask, 5, 4, rng=np.random.default_rng(1000 + r + 7))
    e = evaluate(outs, sels, D, Mask, truth, active, cfg["q"])
    width, _ = rubin_width_cover(outs, D, truth, range(cfg["q"]), D.std(0))
    return name, {"rep": r, "res": {"RF-MICE": {**{k: float(v) for k, v in e.items()}, "width": width, "time": time.time() - t0}}}

POP = {}
def cov_task(args):
    pop, mech, r = args
    Z = POP[pop]
    rng = np.random.default_rng(5000 + r); D = Z[rng.choice(len(Z), 200, replace=False)]   # same samples as coverage_pop.py
    if mech == "MCAR":
        mask = rng.random(D.shape) < 0.2; cols = range(D.shape[1])
    else:
        pm = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + 1.5 * D[:, 0]))); mask = np.zeros(D.shape, bool)
        mask[:, 1:] = rng.random((len(D), D.shape[1] - 1)) < pm[:, None]; cols = range(1, D.shape[1])
    outs, _ = rf_mice.rf_mice(np.where(mask, 0.0, D), mask, Mimp=5, T=4, rng=np.random.default_rng(6000 + r))
    width, cover = rubin_width_cover(outs, D, np.zeros(D.shape[1]), cols, np.ones(D.shape[1]))
    avg = np.mean(outs, axis=0)
    return f"{pop}_{mech}", {"rep": r, "RF-MICE": {"cover": cover, "width": width, "rmse": float(np.sqrt(np.mean((avg[mask] - D[mask]) ** 2)))}}

def init_pop(power, california):
    for name, f in [("power", power), ("california", california)]:
        if f:
            P = pd.read_csv(f).select_dtypes("number").to_numpy(float); POP[name] = (P - P.mean(0)) / P.std(0)

REAL = [  # (csv, name, label column, max_pred, targets, rates) -- as in the paper
    ("wdbc.csv", "WDBC", "diagnosis", None, None, [0.1, 0.2, 0.3]), ("spectf.csv", "SPECTF", "diagnosis", None, None, [0.1, 0.2, 0.3]),
    ("air.csv", "AIR", None, None, None, [0.1, 0.2, 0.3]), ("genes.csv", "GENE", None, 100, 30, [0.1, 0.2, 0.3]),
    ("genes.csv", "GENEFULL", None, None, 15, [0.2]), ("airfoil.csv", "AIRFOIL", None, None, None, [0.1, 0.2, 0.3]),
    ("concrete.csv", "CONCRETE", None, None, None, [0.1, 0.2, 0.3]), ("enb.csv", "ENB", None, None, None, [0.1, 0.2, 0.3]),
    ("autompg.csv", "AUTOMPG", None, None, None, [0.1, 0.2, 0.3]), ("california.csv", "CALIFORNIA", None, None, None, [0.1, 0.2, 0.3])]
def real_task(spec):
    import run_realdata
    csv, name, label, mp, tg, rates = spec
    if not os.path.exists(csv): return name, f"skipped: {csv} not found"
    run_realdata.run(argparse.Namespace(csv=csv, name=name, label_col=label, rates=rates, maskings=3, methods=["RF-MICE"],
                                        M=5, T=4, max_pred=mp, targets=tg, seed=2026))
    return name, "done"

def done_reps(fn):
    return {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sim", "coverage", "real", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--power", default=None, help="full Combined Cycle Power Plant CSV (9,568 rows)")
    ap.add_argument("--california", default=None, help="full California Housing CSV (20,640 rows)")
    ap.add_argument("--trees", type=int, default=10, help="trees per forest (10 = Shah et al.; try 100 as a check)")
    ap.add_argument("--settings", nargs="*", default=None, help="subset of simulation settings, e.g. default rate40")
    a = ap.parse_args()
    os.environ["RFMICE_TREES"] = str(a.trees)
    TAG = "rfmice" if a.trees == 10 else f"rfmice{a.trees}"
    if a.part in ("sim", "all"):
        names = a.settings or list(SIM)
        tasks = [(nm, r) for nm in names for r in range(SIM[nm][1]) if r not in done_reps(f"{TAG}_sim_{nm}.jsonl")]
        print(f"simulation tasks to run: {len(tasks)}", flush=True)
        with Pool(a.workers) as pool:
            for nm, rec in pool.imap_unordered(sim_task, tasks):
                open(f"{TAG}_sim_{nm}.jsonl", "a").write(json.dumps(rec) + "\n")
                print(nm, rec["rep"], round(rec["res"]["RF-MICE"]["rmse"], 3), round(rec["res"]["RF-MICE"]["cover"], 2), flush=True)
    if a.part in ("coverage", "all"):
        init_pop(a.power, a.california)
        tasks = [(pop, mech, r) for pop in POP for mech in ["MCAR", "MAR"] for r in range(50) if r not in done_reps(f"{TAG}_cov_{pop}_{mech}.jsonl")]
        print(f"coverage tasks to run: {len(tasks)} (populations loaded: {list(POP)})", flush=True)
        with Pool(a.workers, initializer=init_pop, initargs=(a.power, a.california)) as pool:
            for key, rec in pool.imap_unordered(cov_task, tasks):
                open(f"{TAG}_cov_{key}.jsonl", "a").write(json.dumps(rec) + "\n"); print(key, rec["rep"], rec["RF-MICE"]["cover"], flush=True)
    if a.part in ("real", "all") and a.trees == 10:
        with Pool(min(a.workers, len(REAL))) as pool:
            for name, msg in pool.imap_unordered(real_task, REAL): print("real", name, msg, flush=True)
    print("DONE", flush=True)
