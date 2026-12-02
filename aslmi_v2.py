"""ASLMI variants: effective degrees of freedom (edf=True) and Bayesian bootstrap (bayes=True).
Everything else is identical to aslmi_sim.aslmi (same basis, penalty rule, solver, ridge term)."""
import inspect, numpy as np
from sklearn.preprocessing import SplineTransformer
import aslmi_sim
from aslmi_sim import candidate_preds
_src = inspect.getsource(aslmi_sim.group_sqrt_lasso).replace("def group_sqrt_lasso(", "def gsl_nocenter(").replace("yc = y - y.mean()", "yc = y")
_ns = {"np": np}; exec(_src, _ns); gsl_nocenter = _ns["gsl_nocenter"]   # same solver, response already (weighted-)centred

def aslmi2(D, Mask, Mimp=5, T=4, K=5, c=1.0, alpha0=0.05, rng=None, ridge=0.01, edf=False, bayes=False):
    n, p = D.shape
    inc = np.where(Mask.any(0))[0]; inc = inc[np.argsort(Mask[:, inc].sum(0))]
    outs, sels, lam_cache = [], [], {}
    for m in range(Mimp):
        Y = D.copy()
        for j in inc:
            obs = ~Mask[:, j]; Y[Mask[:, j], j] = rng.choice(D[obs, j], Mask[:, j].sum())
        sel_last = {}
        for t in range(T):
            for j in inc:
                obs = np.where(~Mask[:, j])[0]; mis = np.where(Mask[:, j])[0]
                if bayes:
                    rows = obs; w = rng.dirichlet(np.ones(len(obs))) * len(obs)      # Bayesian bootstrap weights, mean 1
                else:
                    rows = rng.choice(obs, len(obs), replace=True); w = np.ones(len(obs))
                preds = candidate_preds(Y, obs, j, p)
                st = SplineTransformer(n_knots=K - 1, degree=3, include_bias=False)
                Xb = Y[rows][:, preds]; st.fit(Xb)
                B = st.transform(Xb); Kb = B.shape[1] // len(preds)
                Bm = np.average(B, axis=0, weights=w); B = B - Bm
                sw = np.sqrt(w); nj = len(rows)
                Bg = (B * sw[:, None]).reshape(nj, len(preds), Kb).transpose(1, 0, 2)
                Q, R = np.linalg.qr(Bg)
                Z = (Q * np.sqrt(nj)).transpose(1, 0, 2).reshape(nj, -1)
                if j in lam_cache: lam = lam_cache[j]
                else:
                    E = rng.standard_normal((nj, 200)); E -= E.mean(0)
                    stat = np.linalg.norm((Z.T @ E).reshape(len(preds), Kb, -1), axis=1).max(0) / (np.sqrt(nj) * np.linalg.norm(E, axis=0))
                    lam = c * np.quantile(stat, 1 - alpha0); lam_cache[j] = lam
                yb = Y[rows, j]; ybar = np.average(yb, weights=w)
                sel = gsl_nocenter(Z, sw * (yb - ybar), Kb, lam)
                Bmis = st.transform(Y[mis][:, preds]) - Bm
                if len(sel) == 0:
                    mu = np.full(len(mis), ybar); rss = np.sum(w * (yb - ybar) ** 2); df = 1.0
                else:
                    cols = np.concatenate([np.arange(g * Kb, (g + 1) * Kb) for g in sel])
                    A = np.column_stack([np.ones(nj), B[:, cols]]); AtWA = A.T @ (A * w[:, None])
                    P = ridge * np.trace(AtWA[1:, 1:]) / max(A.shape[1] - 1, 1) * np.eye(A.shape[1]); P[0, 0] = 0
                    coef = np.linalg.solve(AtWA + P, A.T @ (w * yb))
                    rss = np.sum(w * (yb - A @ coef) ** 2)
                    df = float(np.trace(np.linalg.solve(AtWA + P, AtWA))) if edf else float(A.shape[1])
                    df = min(df, nj - 2)
                    mu = coef[0] + Bmis[:, cols] @ coef[1:]
                sig = np.sqrt(rss / max(nj - df, 1))
                Y[mis, j] = mu + sig * rng.standard_normal(len(mis))
                sel_last[j] = set(preds[sel])
        outs.append(Y); sels.append(sel_last)
    return outs, sels
