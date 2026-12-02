"""Pilot simulation for ASLMI (corrected Algorithm 1) vs baselines.

Design: X ~ N(0, AR(1) rho) with p-q columns, fully observed.
q incomplete targets Y_j = sum_{k in S_j} f_jk(X_k) + eps, |S_j| = s, SNR = var(signal)/var(eps).
MAR missingness in Y_j depends on two always-observed X columns.
Estimand: population mean of each Y_j (computed by Monte Carlo).
"""
import numpy as np, time, warnings
from scipy import stats
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LassoCV, ElasticNetCV, BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
warnings.filterwarnings("ignore")

FTYPES = ["linear", "poly", "sin", "step"]

def make_f(ftype, rng):
    if ftype == "linear":
        b = rng.uniform(0.5, 1.5) * rng.choice([-1, 1]); return lambda x: b * x
    if ftype == "poly":
        b1, b2 = rng.uniform(-1, 1, 2); b2 = np.sign(b2) * max(abs(b2), 0.5)
        return lambda x: b1 * x + b2 * x ** 2
    if ftype == "sin":
        A = rng.uniform(0.5, 1.5); w = rng.uniform(1.5, 2.5); ph = rng.uniform(0, np.pi)
        return lambda x: A * np.sin(w * x + ph)
    if ftype == "step":
        cuts = np.sort(rng.normal(0, 0.7, 2)); c = rng.uniform(-1.5, 1.5, 3)
        return lambda x: c[np.digitize(x, cuts)]
    raise ValueError

def generate(n, p, q, s, rho, rate, mech, snr, ftype, rng, X=None):
    # X: optional matrix of REAL covariates (standardized); then n, p, rho are taken from it
    real = X is not None
    if real:
        n, px = X.shape; p = px + q
    else:
        px = p - q
        idx = np.arange(px)
        L = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
        X = rng.standard_normal((n, px)) @ L.T
    zbig = rng.standard_normal(200000)
    Y = np.zeros((n, q)); truth_mean = np.zeros(q); active = []
    mar_cols = [0, 1]                           # always-observed drivers of MAR
    for j in range(q):
        S = rng.choice(np.arange(2, px), s, replace=False)
        extra_mean = 0.0
        if ftype == "inter":      # 2 additive terms + 3 pairwise interactions among the 5 active covariates
            fs = [make_f("linear", rng), make_f("sin", rng)]
            pairs = [(S[2], S[3]), (S[3], S[4]), (S[0], S[4])]
            bs = rng.uniform(0.8, 1.5, 3) * rng.choice([-1, 1], 3)
            sig = sum(f(X[:, k]) for f, k in zip(fs, S[:2])) + sum(b * X[:, a] * X[:, c] for b, (a, c) in zip(bs, pairs))
            extra_mean = sum(b * (np.mean(X[:, a] * X[:, c]) if real else rho ** abs(a - c)) for b, (a, c) in zip(bs, pairs))
        else:
            types = [FTYPES[i % 4] for i in range(s)] if ftype == "mixed" else [ftype] * s
            fs = [make_f(t, rng) for t in types]
            sig = sum(f(X[:, k]) for f, k in zip(fs, S))
        sig_var = sum(np.var(f(zbig)) for f in fs)   # approx (ignores AR cross terms)
        sig_var = max(np.var(sig), 1e-6)
        noise_sd = np.sqrt(sig_var / snr)
        Y[:, j] = sig + rng.normal(0, noise_sd, n)
        truth_mean[j] = sum((np.mean(f(X[:, k])) if real else np.mean(f(zbig))) for f, k in zip(fs, S)) + extra_mean
        active.append(set(S + q))                # column index in full matrix [Y, X]
    D = np.hstack([Y, X])
    M = np.zeros_like(Y, dtype=bool)
    for j in range(q):
        if mech == "MCAR":
            M[:, j] = rng.random(n) < rate
        else:
            Sx = sorted(active[j]); Sx = [k - q for k in Sx][:2]   # observed X columns that drive Y_j
            z = (X[:, Sx[0]] + X[:, Sx[1]]) / np.sqrt(2) if mech == "MAR" else (Y[:, j] - Y[:, j].mean()) / Y[:, j].std()
            z = 1.5 * z
            a = stats.norm.ppf(rate) * 1.0
            # choose intercept so that mean missing prob = rate
            lo, hi = -10, 10
            for _ in range(50):
                mid = (lo + hi) / 2
                if np.mean(1 / (1 + np.exp(-(mid + 1.0 * z)))) > rate: hi = mid
                else: lo = mid
            M[:, j] = rng.random(n) < 1 / (1 + np.exp(-(mid + 1.0 * z)))
    Mfull = np.zeros_like(D, dtype=bool); Mfull[:, :q] = M
    return D, Mfull, truth_mean, active

# ---------------------------------------------------------------- predictor prescreening
MAX_PRED = None   # None = use all other variables; an integer = keep that many predictors
                  # per incomplete variable, ranked by |correlation| on its observed rows
def candidate_preds(Y, obs_rows, j, p):
    allp = np.array([k for k in range(p) if k != j])
    if MAX_PRED is None or len(allp) <= MAX_PRED:
        return allp
    Yo = Y[obs_rows]
    yc = Yo[:, j] - Yo[:, j].mean()
    Xc = Yo[:, allp] - Yo[:, allp].mean(0)
    den = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12
    r = np.abs(Xc.T @ yc) / den
    return np.sort(allp[np.argsort(-r)[:MAX_PRED]])

# ---------------------------------------------------------------- ASLMI
def group_sqrt_lasso(Z, y, K, lam, iters=120, outer=6):
    """Scaled-lasso iteration for the group square-root Lasso.
    Z: n x (G*K), each group orthonormalised so Z_g^T Z_g = n I."""
    n = len(y); G = Z.shape[1] // K
    yc = y - y.mean()
    sigma = np.std(yc) + 1e-8
    beta = np.zeros(Z.shape[1])
    Lc = np.linalg.norm(Z, 2) ** 2 / n
    for _ in range(outer):
        t = lam * sigma / Lc
        b, yk, tk = beta.copy(), beta.copy(), 1.0
        for it in range(iters):
            g = -Z.T @ (yc - Z @ yk) / n
            v = (yk - g / Lc).reshape(G, K)
            nr = np.linalg.norm(v, axis=1, keepdims=True)
            bn = (np.maximum(0, 1 - t / np.maximum(nr, 1e-12)) * v).ravel()
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            yk = bn + (tk - 1) / tn * (bn - b)
            if it > 10 and np.max(np.abs(bn - b)) < 1e-5: b = bn; break
            b, tk = bn, tn
        beta = b
        new_sigma = np.linalg.norm(yc - Z @ beta) / np.sqrt(n)
        if abs(new_sigma - sigma) < 1e-4 * sigma: sigma = new_sigma; break
        sigma = max(new_sigma, 1e-6)
    sel = np.where(np.linalg.norm(beta.reshape(G, K), axis=1) > 0)[0]
    return sel

def aslmi(D, Mask, Mimp=5, T=5, K=5, c=1.0, alpha0=0.05, rng=None, refit=True, boot=True, lam_rule="sim", ridge=0.0):
    n, p = D.shape
    inc = np.where(Mask.any(0))[0]
    inc = inc[np.argsort(Mask[:, inc].sum(0))]
    outs, sels = [], []
    lam_cache = {}
    for m in range(Mimp):
        Y = D.copy()
        for j in inc:
            obs = ~Mask[:, j]
            Y[Mask[:, j], j] = rng.choice(D[obs, j], Mask[:, j].sum())
        sel_last = {}
        for t in range(T):
            for j in inc:
                obs = np.where(~Mask[:, j])[0]; mis = np.where(Mask[:, j])[0]
                rows = rng.choice(obs, len(obs), replace=True) if boot else obs
                preds = candidate_preds(Y, obs, j, p)
                st = SplineTransformer(n_knots=K - 1, degree=3, include_bias=False)  # K basis? -> n_knots+degree-1-1
                Xb = Y[rows][:, preds]
                st.fit(Xb)
                B = st.transform(Xb); Kb = B.shape[1] // len(preds)
                Bm = B.mean(0); B = B - Bm
                Bg = B.reshape(len(rows), len(preds), Kb).transpose(1, 0, 2)
                Q, R = np.linalg.qr(Bg)                     # batched
                Z = (Q * np.sqrt(len(rows))).transpose(1, 0, 2).reshape(len(rows), -1)
                nj = len(rows)
                if lam_rule == "union":
                    lam = c / np.sqrt(nj) * (np.sqrt(Kb) + np.sqrt(2 * np.log((len(preds)) / alpha0)))
                elif j in lam_cache:
                    lam = lam_cache[j]
                else:  # simulated pivotal quantile (sigma-free): max_g ||Z_g'e|| / (sqrt(n)||e||)
                    E = rng.standard_normal((nj, 200)); E -= E.mean(0)
                    stat = np.linalg.norm((Z.T @ E).reshape(len(preds), Kb, -1), axis=1).max(0) / (
                        np.sqrt(nj) * np.linalg.norm(E, axis=0))
                    lam = c * np.quantile(stat, 1 - alpha0); lam_cache[j] = lam
                sel = group_sqrt_lasso(Z, Y[rows, j], Kb, lam)
                # post-selection least-squares refit on selected spline groups
                Bmis = st.transform(Y[mis][:, preds]) - Bm
                if len(sel) == 0:
                    mu = np.full(len(mis), Y[rows, j].mean())
                    resid = Y[rows, j] - Y[rows, j].mean(); df = 1
                else:
                    cols = np.concatenate([np.arange(g * Kb, (g + 1) * Kb) for g in sel])
                    A = np.column_stack([np.ones(nj), B[:, cols]])
                    if ridge > 0:   # small ridge stabilises the post-selection refit
                        P = ridge * np.trace(A[:, 1:].T @ A[:, 1:]) / max(A.shape[1] - 1, 1) * np.eye(A.shape[1]); P[0, 0] = 0
                        coef = np.linalg.solve(A.T @ A + P, A.T @ Y[rows, j])
                    else:
                        coef, *_ = np.linalg.lstsq(A, Y[rows, j], rcond=None)
                    resid = Y[rows, j] - A @ coef; df = min(A.shape[1], nj - 2)
                    mu = coef[0] + Bmis[:, cols] @ coef[1:]
                sig = np.sqrt(resid @ resid / max(nj - df, 1))
                Y[mis, j] = mu + sig * rng.standard_normal(len(mis))
                sel_last[j] = set(preds[sel])
        outs.append(Y); sels.append(sel_last)
    return outs, sels

# ---------------------------------------------------------------- baselines
def _cv_kwargs(n=20):
    """scikit-learn >= 1.8 replaced n_alphas by an integer `alphas`; same behaviour (a grid of n alphas)."""
    import inspect
    from sklearn.linear_model import LassoCV
    return {"n_alphas": n} if "n_alphas" in inspect.signature(LassoCV.__init__).parameters else {"alphas": n}

def _sigma(res, df, n): return np.sqrt(res @ res / max(n - df, 1))

def regmi(D, Mask, Mimp=5, T=5, kind="durr_lasso", rng=None):
    n, p = D.shape
    inc = np.where(Mask.any(0))[0]; inc = inc[np.argsort(Mask[:, inc].sum(0))]
    outs, sels = [], []
    for m in range(Mimp):
        Y = D.copy()
        for j in inc:
            obs = ~Mask[:, j]; Y[Mask[:, j], j] = rng.choice(D[obs, j], Mask[:, j].sum())
        sel_last = {}
        for t in range(T):
            for j in inc:
                obs = np.where(~Mask[:, j])[0]; mis = np.where(Mask[:, j])[0]
                preds = candidate_preds(Y, obs, j, p)
                rs = int(rng.integers(1e9))
                if kind.startswith("durr"):
                    rows = rng.choice(obs, len(obs), replace=True)
                    est = (LassoCV(cv=5, **_cv_kwargs(20), random_state=rs) if kind == "durr_lasso"
                           else ElasticNetCV(l1_ratio=0.5, cv=5, **_cv_kwargs(20), random_state=rs))
                    est.fit(Y[rows][:, preds], Y[rows, j])
                    res = Y[rows, j] - est.predict(Y[rows][:, preds])
                    sig = _sigma(res, 1 + np.sum(est.coef_ != 0), len(rows))
                    Y[mis, j] = est.predict(Y[mis][:, preds]) + sig * rng.standard_normal(len(mis))
                    sel_last[j] = set(preds[est.coef_ != 0])
                else:  # IURR: lasso selection, then Bayesian linear regression draw
                    est = LassoCV(cv=5, **_cv_kwargs(20), random_state=rs).fit(Y[obs][:, preds], Y[obs, j])
                    S = preds[est.coef_ != 0][: max(1, len(obs) - 10)]
                    A = np.column_stack([np.ones(len(obs)), Y[obs][:, S]])
                    coef, *_ = np.linalg.lstsq(A, Y[obs, j], rcond=None)
                    res = Y[obs, j] - A @ coef; dfree = max(len(obs) - A.shape[1], 1)
                    s2 = res @ res / rng.chisquare(dfree)
                    cov = s2 * np.linalg.pinv(A.T @ A)
                    bdraw = rng.multivariate_normal(coef, cov)
                    Am = np.column_stack([np.ones(len(mis)), Y[mis][:, S]])
                    Y[mis, j] = Am @ bdraw + np.sqrt(s2) * rng.standard_normal(len(mis))
                    sel_last[j] = set(S)
        outs.append(Y); sels.append(sel_last)
    return outs, sels

def mice_br(D, Mask, Mimp=5, T=5, rng=None):
    Dn = D.copy(); Dn[Mask] = np.nan; outs = []
    for m in range(Mimp):
        imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=T,
                               random_state=int(rng.integers(1e9)), skip_complete=True,
                               n_nearest_features=MAX_PRED)
        outs.append(imp.fit_transform(Dn))
    return outs, None

def missforest(D, Mask, Mimp=5, T=5, rng=None):
    Dn = D.copy(); Dn[Mask] = np.nan; outs = []
    for m in range(Mimp):
        rs = int(rng.integers(1e9))
        imp = IterativeImputer(estimator=RandomForestRegressor(n_estimators=50, max_features="sqrt",
                               random_state=rs, n_jobs=1), max_iter=T, initial_strategy="mean",
                               random_state=rs, skip_complete=True, n_nearest_features=MAX_PRED)
        outs.append(imp.fit_transform(Dn))
    return outs, None

def mean_imp(D, Mask, Mimp=5, T=5, rng=None):
    Y = D.copy()
    for j in np.where(Mask.any(0))[0]:
        Y[Mask[:, j], j] = D[~Mask[:, j], j].mean()
    return [Y] * Mimp, None

# ---------------------------------------------------------------- evaluation
def evaluate(outs, sels, D, Mask, truth, active, q):
    Mimp = len(outs); n = D.shape[0]
    rmse = []
    for j in range(q):
        mj = Mask[:, j]; sd = D[:, j].std()
        avg = np.mean([o[mj, j] for o in outs], axis=0)
        rmse.append(np.sqrt(np.mean((avg - D[mj, j]) ** 2)) / sd)
    bias, cover = [], []
    for j in range(q):
        ests = np.array([o[:, j].mean() for o in outs]); W = np.mean([o[:, j].var(ddof=1) / n for o in outs])
        Bv = ests.var(ddof=1) if Mimp > 1 else 0.0
        Tv = W + (1 + 1 / Mimp) * Bv; qbar = ests.mean()
        if Bv > 0:
            r = (1 + 1 / Mimp) * Bv / W; nu = (Mimp - 1) * (1 + 1 / r) ** 2
        else: nu = 1e6
        tq = stats.t.ppf(0.975, nu)
        sdj = D[:, j].std()
        bias.append(abs(qbar - truth[j]) / sdj)
        cover.append(abs(qbar - truth[j]) <= tq * np.sqrt(Tv))
    f1 = np.nan
    if sels is not None:
        fs = []
        for sl in sels:
            for j in range(q):
                S = sl.get(j, set()); A = active[j]
                tp = len(S & A); pr = tp / len(S) if S else 0; rc = tp / len(A)
                fs.append(0 if tp == 0 else 2 * pr * rc / (pr + rc))
        f1 = np.mean(fs)
    return dict(rmse=np.mean(rmse), bias=np.mean(bias), cover=np.mean(cover), f1=f1)

METHODS = {
    "Mean": mean_imp,
    "MICE": mice_br,
    "Lasso-MI (IURR)": lambda D, M, Mimp, T, rng: regmi(D, M, Mimp, T, "iurr", rng),
    "DURR": lambda D, M, Mimp, T, rng: regmi(D, M, Mimp, T, "durr_lasso", rng),
    "Elastic Net-MI": lambda D, M, Mimp, T, rng: regmi(D, M, Mimp, T, "durr_enet", rng),
    "MissForest": missforest,
    "ASLMI": lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng),
    "ASLMI (ridge refit)": lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, ridge=0.01),
    "ASLMI (no bootstrap)": lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, boot=False),
    "ASLMI (union-bound c=1.1)": lambda D, M, Mimp, T, rng: aslmi(D, M, Mimp, T, rng=rng, c=1.1, lam_rule="union"),
}

def run_one(cfg, seed, methods=None, Mimp=5, T=5):
    rng = np.random.default_rng(seed)
    D, Mask, truth, active = generate(rng=rng, **cfg)
    res = {}
    for name in (methods or METHODS):
        t0 = time.time()
        outs, sels = METHODS[name](D, Mask, Mimp=Mimp, T=T, rng=np.random.default_rng(seed + 7))
        r = evaluate(outs, sels, D, Mask, truth, active, cfg["q"]); r["time"] = time.time() - t0
        res[name] = r
    return res
