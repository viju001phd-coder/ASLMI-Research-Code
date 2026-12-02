"""Regression-coefficient estimands and more replications for the ASLMI paper (reviewer requests; ADEMP 'E' and 'P').

Part "sim"        : simulations (default 20% MAR, 40% MAR, 20% MNAR), R replications each (default 200).
                    Each dataset (n = 200) is drawn together with a 100,000-row population from the same model,
                    so the TRUE regression coefficients are known. Analysis model: OLS of Y1 on (X_a, Y2), where X_a is an
                    active covariate of Y1 and Y2 is another incomplete variable (an incomplete covariate, as in Hong & Lynn 2020).
Part "diabetes"   : the diabetes_prediction data (~100,000 patients) is the POPULATION; R samples of n = 1000 are drawn,
                    BMI, HbA1c and blood glucose are made missing (MCAR 20%, or MAR 30% increasing with age), imputed and analysed.
                    Estimands: population means of the three variables and the OLS coefficients of HbA1c on age, BMI and diabetes.
Part "telemonitoring": the Parkinson's Telemonitoring data (5,875 recordings) is the POPULATION; samples of n = 300; the 16 voice
                    measures are made missing (MCAR 20%, or MAR 30% rising with age). Estimands: population means of HNR, PPE and DFA and
                    the OLS coefficients of total UPDRS on age, sex, HNR, PPE and DFA.
Part "parkinsons" : parkinsons.data has only 195 patients, too few to act as a population. Instead, R maskings of 20% of the
                    22 voice measures (MCAR) are imputed; the logistic regression of status on HNR, PPE and spread1 is compared
                    with the complete-data estimate (bias and RMSE relative to the complete-data estimate).
Methods: ASLMI, DURR, MICE, RF-MICE, MissForest (plus complete-data and complete-case analyses as benchmarks).
Intervals: Rubin's rules with Rubin's (1987) and Barnard-Rubin (1999) degrees of freedom.

Usage:  python reg_study.py --part sim --reps 200 --workers 16
        python reg_study.py --part diabetes --diabetes diabetes_prediction_dataset.csv --reps 200 --workers 16
        python reg_study.py --part parkinsons --parkinsons parkinsons.data --reps 100 --workers 16
Results: reg_sim_<setting>.jsonl, reg_diabetes_<MCAR|MAR>.jsonl, reg_parkinsons.jsonl (resumable). Then: python summarize_reg.py
"""
import argparse, json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
import aslmi_sim
from aslmi_sim import generate, evaluate, METHODS
import rf_mice                                                 # registers "RF-MICE"

A = "ASLMI (ridge refit)"
DEFAULT_METHODS = [A, "DURR", "MICE", "RF-MICE", "MissForest"]

# ------------------------------------------------------------------ analysis models and Rubin's rules
def ols(X, y):
    XtX = X.T @ X; b = np.linalg.solve(XtX, X.T @ y); r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1]); return b, s2 * np.linalg.inv(XtX)

def logit(X, y, iters=200, ridge=1e-6):
    """Logistic regression by damped Newton-Raphson (step halving); a tiny ridge term and a pseudo-inverse keep it
    stable under near-separation, which can occur in small samples such as the 195-patient Parkinson's data."""
    def loglik(b):
        eta = np.clip(X @ b, -30, 30); return np.sum(y * eta - np.log1p(np.exp(eta))) - 0.5 * ridge * b @ b
    b = np.zeros(X.shape[1]); ll = loglik(b)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.pinv(H) @ (X.T @ (y - p) - ridge * b); t = 1.0
        while t > 1e-6:
            nb = b + t * step; nll = loglik(nb)
            if nll >= ll - 1e-12: break
            t /= 2
        b, ll_old, ll = nb, ll, nll
        if np.max(np.abs(t * step)) < 1e-8 or abs(ll - ll_old) < 1e-10: break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    return b, np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b)))

def pooled(fits, n_com, truth):
    """fits: list of (estimate vector, covariance matrix) from the M completed datasets."""
    E = np.array([f[0] for f in fits]); V = np.array([np.diag(f[1]) for f in fits]); M = len(fits)
    qbar, W = E.mean(0), V.mean(0); B = E.var(0, ddof=1) if M > 1 else np.zeros_like(qbar); T = W + (1 + 1 / M) * B
    out = []
    for i in range(len(qbar)):
        if B[i] > 0:
            r = (1 + 1 / M) * B[i] / W[i]; nu = (M - 1) * (1 + 1 / r) ** 2
            lam = (1 + 1 / M) * B[i] / T[i]; nu_obs = (n_com + 1) / (n_com + 3) * n_com * (1 - lam); nu_br = 1 / (1 / nu + 1 / nu_obs)
        else:
            nu = nu_br = n_com
        out.append(rec(qbar[i], np.sqrt(T[i]), nu, nu_br, truth[i]))
    return out

def rec(est, se, nu, nu_br, truth):
    t1, t2 = stats.t.ppf(0.975, nu), stats.t.ppf(0.975, nu_br)
    return {"est": float(est), "se": float(se), "truth": float(truth), "cover": bool(abs(est - truth) <= t1 * se), "width": float(2 * t1 * se),
            "cover_br": bool(abs(est - truth) <= t2 * se), "width_br": float(2 * t2 * se)}

def single(fit, n_com, truth):
    b, V = fit; return [rec(b[i], np.sqrt(V[i, i]), n_com, n_com, truth[i]) for i in range(len(b))]

def impute(method, D, Mask, seed):
    """Standardize with observed statistics, impute, back-transform. Masked cells are hidden (set to 0) before imputation."""
    Do = np.where(Mask, np.nan, D); mu, sd = np.nanmean(Do, 0), np.nanstd(Do, 0); sd[sd == 0] = 1
    Z = np.where(Mask, 0.0, (D - mu) / sd)
    outs, sels = METHODS[method](Z, Mask, Mimp=5, T=4, rng=np.random.default_rng(seed))
    return [o * sd + mu for o in outs], sels

# ------------------------------------------------------------------ part 1: simulations
BASE = dict(n=200, p=200, q=5, s=5, rho=0.5, rate=0.2, mech="MAR", snr=2, ftype="mixed")
SIM = {"default": {}, "rate40": {"rate": 0.4}, "mnar20": {"mech": "MNAR"}}
NPOP = 100_000

def sim_task(args):
    name, r, methods = args
    cfg = {**BASE, **SIM[name]}; n, q = cfg["n"], cfg["q"]
    Dbig, Mbig, truth_mean, active = generate(rng=np.random.default_rng(700_000 + r), **{**cfg, "n": n + NPOP})
    D, Mask, P = Dbig[:n], Mbig[:n], Dbig[n:]               # sample, its mask, and the population
    xa = min(active[0])                                       # an active covariate of Y1 (column index in D)
    design = lambda Y: np.column_stack([np.ones(len(Y)), Y[:, xa], Y[:, 1]])
    truth = ols(design(P), P[:, 0])[0]; n_com = n - 3
    out = {"rep": r, "truth": truth.tolist(), "res": {}}
    out["complete"] = single(ols(design(D), D[:, 0]), n_com, truth)
    cc = ~Mask[:, 0] & ~Mask[:, 1]; out["cc"] = single(ols(design(D[cc]), D[cc, 0]), cc.sum() - 3, truth)
    for m in methods:
        t0 = time.time()
        try:
            outs, sels = METHODS[m](D, Mask, Mimp=5, T=4, rng=np.random.default_rng(700_000 + r + 7))
            e = {k: float(v) for k, v in evaluate(outs, sels, D, Mask, truth_mean, active, q).items()}
            out["res"][m] = {"imp": e, "reg": pooled([ols(design(o), o[:, 0]) for o in outs], n_com, truth), "time": time.time() - t0}
        except Exception as ex:
            out["res"][m] = {"error": f"{type(ex).__name__}: {ex}"}; print(f"WARNING sim {name} rep {r} {m}: {ex}", flush=True)
    return f"sim_{name}", out

# ------------------------------------------------------------------ part 2: diabetes population
DIAB = {}
def load_diabetes(path):
    d = pd.read_csv(path)
    need = ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
    miss = [c for c in need if c not in d.columns]
    if miss: raise SystemExit(f"diabetes file lacks columns {miss}; found {list(d.columns)}")
    d = d[d.gender.isin(["Male", "Female"])].copy(); d["male"] = (d.gender == "Male").astype(float)
    for lvl in ["current", "former", "ever", "not current", "never"]: d["smk_" + lvl.replace(" ", "_")] = (d.smoking_history == lvl).astype(float)
    cols = ["bmi", "HbA1c_level", "blood_glucose_level", "age", "hypertension", "heart_disease", "diabetes", "male"] + [c for c in d.columns if c.startswith("smk_")]
    X = d[cols].to_numpy(float)
    za = (X[:, 3] - X[:, 3].mean()) / X[:, 3].std(); lo, hi = -10, 10
    for _ in range(60):                                      # intercept giving 30% missingness under MAR in the population
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if np.mean(1 / (1 + np.exp(-(mid + za)))) > 0.3 else (mid, hi)
    DIAB.update(X=X, cols=cols, za=za, a=mid, age_mu=X[:, 3].mean(), age_sd=X[:, 3].std())
    design = lambda Y: np.column_stack([np.ones(len(Y)), Y[:, 3], Y[:, 0], Y[:, 6]])   # HbA1c ~ age + BMI + diabetes
    DIAB["design"] = design
    DIAB["truth_mean"] = X[:, :3].mean(0); DIAB["truth_reg"] = ols(design(X), X[:, 1])[0]

def diab_task(args):
    mech, r, methods, path, n = args
    if not DIAB: load_diabetes(path)
    X, des = DIAB["X"], DIAB["design"]; rng = np.random.default_rng(800_000 + r)
    idx = rng.choice(len(X), n, replace=False); D = X[idx]; Mask = np.zeros_like(D, bool)
    if mech == "MCAR": Mask[:, :3] = rng.random((n, 3)) < 0.2
    else:
        pm = 1 / (1 + np.exp(-(DIAB["a"] + (D[:, 3] - DIAB["age_mu"]) / DIAB["age_sd"]))); Mask[:, :3] = rng.random((n, 3)) < pm[:, None]
    tm, tr = DIAB["truth_mean"], DIAB["truth_reg"]; k = 4
    out = {"rep": r, "miss_rate": float(Mask[:, :3].mean()), "res": {}}
    out["complete"] = {"mean": [rec(D[:, j].mean(), D[:, j].std(ddof=1) / np.sqrt(n), n - 1, n - 1, tm[j]) for j in range(3)], "reg": single(ols(des(D), D[:, 1]), n - k, tr)}
    cc = ~Mask[:, :3].any(1)
    out["cc"] = {"mean": [rec(D[~Mask[:, j], j].mean(), D[~Mask[:, j], j].std(ddof=1) / np.sqrt((~Mask[:, j]).sum()), (~Mask[:, j]).sum() - 1, (~Mask[:, j]).sum() - 1, tm[j]) for j in range(3)],
                 "reg": single(ols(des(D[cc]), D[cc, 1]), cc.sum() - k, tr)}
    for m in methods:
      try:
        t0 = time.time(); outs, _ = impute(m, D, Mask, 800_000 + r + 7)
        means = pooled([(np.array([o[:, j].mean() for j in range(3)]), np.diag([o[:, j].var(ddof=1) / n for j in range(3)])) for o in outs], n - 1, tm)
        sd = X[:, :3].std(0); avg = np.mean(outs, 0)
        rmse = float(np.mean([np.sqrt(np.mean(((avg[:, j] - D[:, j]) / sd[j])[Mask[:, j]] ** 2)) for j in range(3)]))
        out["res"][m] = {"rmse": rmse, "mean": means, "reg": pooled([ols(des(o), o[:, 1]) for o in outs], n - k, tr), "time": time.time() - t0}
      except Exception as ex:
        out["res"][m] = {"error": f"{type(ex).__name__}: {ex}"}; print(f"WARNING diabetes {mech} rep {r} {m}: {ex}", flush=True)
    return f"diabetes_{mech}", out

# ------------------------------------------------------------------ part 3: Parkinson's (repeated masking)
PARK = {}
def load_parkinsons(path):
    d = pd.read_csv(path)
    if "status" not in d.columns: raise SystemExit(f"parkinsons file has no 'status' column; found {list(d.columns)}")
    feats = [c for c in d.columns if c not in ("name", "status") and pd.api.types.is_numeric_dtype(d[c])]
    X = d[feats + ["status"]].to_numpy(float)
    pick = [f for f in ["HNR", "PPE", "spread1"] if f in feats] or feats[:3]
    ix = [feats.index(f) for f in pick]; mu, sd = X[:, ix].mean(0), X[:, ix].std(0)
    design = lambda Y: np.column_stack([np.ones(len(Y)), (Y[:, ix] - mu) / sd])
    PARK.update(X=X, feats=feats, pick=pick, design=design, ref=logit(design(X), X[:, -1])[0], sd=X[:, :-1].std(0))

def park_task(args):
    r, methods, path = args
    if not PARK: load_parkinsons(path)
    X, des = PARK["X"], PARK["design"]; n, p = X.shape; rng = np.random.default_rng(900_000 + r)
    Mask = np.zeros_like(X, bool); Mask[:, :-1] = rng.random((n, p - 1)) < 0.2       # status (last column) stays observed
    out = {"rep": r, "res": {}}
    cc = ~Mask[:, [PARK["feats"].index(f) for f in PARK["pick"]]].any(1)
    try: out["cc"] = single(logit(des(X[cc]), X[cc, -1]), cc.sum() - 4, PARK["ref"])
    except Exception as ex: out["cc"] = None; print(f"WARNING parkinsons rep {r} complete-case: {ex}", flush=True)
    for m in methods:
      try:
        t0 = time.time(); outs, _ = impute(m, X, Mask, 900_000 + r + 7); avg = np.mean(outs, 0)
        rmse = float(np.sqrt(np.mean(((avg[:, :-1] - X[:, :-1]) / PARK["sd"])[Mask[:, :-1]] ** 2)))
        out["res"][m] = {"rmse": rmse, "reg": pooled([logit(des(o), o[:, -1]) for o in outs], n - 4, PARK["ref"]), "time": time.time() - t0}
      except Exception as ex:
        out["res"][m] = {"error": f"{type(ex).__name__}: {ex}"}; print(f"WARNING parkinsons rep {r} {m}: {ex}", flush=True)
    return "parkinsons", out

# ------------------------------------------------------------------ part 4: Parkinson's Telemonitoring population
TELE = {}
VOICE = ["Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP", "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
         "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"]
OTHER = ["age", "sex", "test_time", "motor_UPDRS", "total_UPDRS"]
KEY = ["HNR", "PPE", "DFA"]
def load_telemonitoring(path):
    d = pd.read_csv(path)
    miss = [c for c in VOICE + OTHER if c not in d.columns]
    if miss: raise SystemExit(f"telemonitoring file lacks columns {miss}; found {list(d.columns)}")
    X = d[VOICE + OTHER].to_numpy(float); v = len(VOICE)
    key = [VOICE.index(c) for c in KEY]; iage, isex, iy = v, v + 1, v + 4
    design = lambda Y: np.column_stack([np.ones(len(Y)), Y[:, iage], Y[:, isex], Y[:, key[0]], Y[:, key[1]], Y[:, key[2]]])
    za = (X[:, iage] - X[:, iage].mean()) / X[:, iage].std(); lo, hi = -10, 10
    for _ in range(60):                                      # intercept giving 30% missingness under MAR in the population
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if np.mean(1 / (1 + np.exp(-(mid + za)))) > 0.3 else (mid, hi)
    TELE.update(X=X, v=v, key=key, iage=iage, iy=iy, design=design, a=mid, age_mu=X[:, iage].mean(), age_sd=X[:, iage].std(),
                truth_mean=X[:, key].mean(0), truth_reg=ols(design(X), X[:, iy])[0], sd=X[:, :v].std(0))

def tele_task(args):
    mech, r, methods, path, n = args
    if not TELE: load_telemonitoring(path)
    X, des, v, key, iy = TELE["X"], TELE["design"], TELE["v"], TELE["key"], TELE["iy"]; rng = np.random.default_rng(950_000 + r)
    D = X[rng.choice(len(X), n, replace=False)]; Mask = np.zeros_like(D, bool)
    if mech == "MCAR": Mask[:, :v] = rng.random((n, v)) < 0.2
    else:
        pm = 1 / (1 + np.exp(-(TELE["a"] + (D[:, TELE["iage"]] - TELE["age_mu"]) / TELE["age_sd"]))); Mask[:, :v] = rng.random((n, v)) < pm[:, None]
    tm, tr = TELE["truth_mean"], TELE["truth_reg"]; k = 6
    out = {"rep": r, "miss_rate": float(Mask[:, :v].mean()), "res": {}}
    out["complete"] = {"mean": [rec(D[:, j].mean(), D[:, j].std(ddof=1) / np.sqrt(n), n - 1, n - 1, tm[i]) for i, j in enumerate(key)], "reg": single(ols(des(D), D[:, iy]), n - k, tr)}
    cc = ~Mask[:, key].any(1)
    out["cc"] = {"mean": [rec(D[~Mask[:, j], j].mean(), D[~Mask[:, j], j].std(ddof=1) / np.sqrt((~Mask[:, j]).sum()), (~Mask[:, j]).sum() - 1, (~Mask[:, j]).sum() - 1, tm[i]) for i, j in enumerate(key)],
                 "reg": single(ols(des(D[cc]), D[cc, iy]), cc.sum() - k, tr)}
    for m in methods:
      try:
        t0 = time.time(); outs, _ = impute(m, D, Mask, 950_000 + r + 7); avg = np.mean(outs, 0)
        means = pooled([(np.array([o[:, j].mean() for j in key]), np.diag([o[:, j].var(ddof=1) / n for j in key])) for o in outs], n - 1, tm)
        rmse = float(np.sqrt(np.mean(((avg[:, :v] - D[:, :v]) / TELE["sd"])[Mask[:, :v]] ** 2)))
        out["res"][m] = {"rmse": rmse, "mean": means, "reg": pooled([ols(des(o), o[:, iy]) for o in outs], n - k, tr), "time": time.time() - t0}
      except Exception as ex:
        out["res"][m] = {"error": f"{type(ex).__name__}: {ex}"}; print(f"WARNING telemonitoring {mech} rep {r} {m}: {ex}", flush=True)
    return f"telemonitoring_{mech}", out

# ------------------------------------------------------------------ driver
def done(fn): return {json.loads(l)["rep"] for l in open(fn)} if os.path.exists(fn) else set()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sim", "diabetes", "parkinsons", "telemonitoring"], required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--settings", nargs="*", default=list(SIM))
    ap.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    ap.add_argument("--diabetes", default="diabetes_prediction_dataset.csv")
    ap.add_argument("--parkinsons", default="parkinsons.data")
    ap.add_argument("--telemonitoring", default="parkinsons_updrs.data")
    ap.add_argument("--n", type=int, default=None, help="sample size drawn from the diabetes population")
    a = ap.parse_args()
    if a.part == "sim":
        tasks = [(nm, r, a.methods) for nm in a.settings for r in range(a.reps) if r not in done(f"reg_sim_{nm}.jsonl")]
        func = sim_task
    elif a.part == "diabetes":
        load_diabetes(a.diabetes); print(f"diabetes population: {len(DIAB['X'])} patients; true HbA1c model coefficients {np.round(DIAB['truth_reg'], 4)}", flush=True)
        tasks = [(mech, r, a.methods, a.diabetes, a.n or 1000) for mech in ["MCAR", "MAR"] for r in range(a.reps) if r not in done(f"reg_diabetes_{mech}.jsonl")]
        func = diab_task
    elif a.part == "telemonitoring":
        load_telemonitoring(a.telemonitoring); n = a.n or 300
        print(f"telemonitoring population: {len(TELE['X'])} recordings; true coefficients of total_UPDRS on age, sex, HNR, PPE, DFA: {np.round(TELE['truth_reg'], 4)}", flush=True)
        tasks = [(mech, r, a.methods, a.telemonitoring, n) for mech in ["MCAR", "MAR"] for r in range(a.reps) if r not in done(f"reg_telemonitoring_{mech}.jsonl")]
        func = tele_task
    else:
        load_parkinsons(a.parkinsons); print(f"parkinsons: {len(PARK['X'])} patients, {len(PARK['feats'])} features; model: status ~ {PARK['pick']}", flush=True)
        tasks = [(r, a.methods, a.parkinsons) for r in range(a.reps) if r not in done("reg_parkinsons.jsonl")]
        func = park_task
    print(f"tasks to run: {len(tasks)} with {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (key, out) in enumerate(pool.imap_unordered(func, tasks), 1):
            open(f"reg_{key}.jsonl", "a").write(json.dumps(out) + "\n")
            el = time.time() - t0; print(f"[{i}/{len(tasks)}] {key} rep {out['rep']}  elapsed {el/60:.1f} min, about {el/i*(len(tasks)-i)/60:.0f} min left", flush=True)
    print("DONE", flush=True)
