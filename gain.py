"""GAIN (Yoon, Jordon & van der Schaar, ICML 2018) in PyTorch, CPU-friendly.

Plugs into aslmi_sim.py: gain_mi(D, Mask, Mimp, T, rng) -> (list of completed arrays, None).
GAIN gives single imputations, so - as for MissForest - it is trained M times with
different seeds and the M completed datasets are pooled with Rubin's rules.
"""
import numpy as np
import torch
import torch.nn as nn

# Defaults from the original paper (batch 128, hint rate 0.9, alpha 100, 10,000 iterations).
DEFAULTS = dict(batch_size=128, hint_rate=0.9, alpha=100.0, iterations=10000, lr=1e-3)


def _mlp(dim):
    net = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(),
                        nn.Linear(dim, dim), nn.ReLU(),
                        nn.Linear(dim, dim), nn.Sigmoid())
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    return net


def gain_impute(X, mask, seed=0, batch_size=128, hint_rate=0.9, alpha=100.0,
                iterations=10000, lr=1e-3):
    """X: n x p array (values at missing positions are ignored).
    mask: n x p boolean, True where the value is MISSING.
    Returns a completed copy of X (observed values unchanged)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, p = X.shape
    M = (~mask).astype(np.float32)                       # 1 = observed (paper's convention)

    # min-max scale each column using observed values only
    Xo = np.where(mask, np.nan, X)
    lo = np.nanmin(Xo, axis=0); hi = np.nanmax(Xo, axis=0)
    rngw = np.where(hi - lo > 0, hi - lo, 1.0)
    Xs = np.nan_to_num((Xo - lo) / rngw, nan=0.0).astype(np.float32)

    G, Dn = _mlp(p), _mlp(p)
    optG = torch.optim.Adam(G.parameters(), lr=lr)
    optD = torch.optim.Adam(Dn.parameters(), lr=lr)
    Xt, Mt = torch.from_numpy(Xs), torch.from_numpy(M)
    bs = min(batch_size, n)

    for _ in range(iterations):
        idx = torch.from_numpy(rng.choice(n, bs, replace=False))
        xb, mb = Xt[idx], Mt[idx]
        z = torch.rand(bs, p) * 0.01
        hb = (torch.rand(bs, p) < hint_rate).float() * mb      # hint vector
        xin = mb * xb + (1 - mb) * z

        # discriminator step
        with torch.no_grad():
            g = G(torch.cat([xin, mb], 1))
        xhat = mb * xb + (1 - mb) * g
        dprob = Dn(torch.cat([xhat, hb], 1))
        lossD = -torch.mean(mb * torch.log(dprob + 1e-8) + (1 - mb) * torch.log(1 - dprob + 1e-8))
        optD.zero_grad(); lossD.backward(); optD.step()

        # generator step
        g = G(torch.cat([xin, mb], 1))
        xhat = mb * xb + (1 - mb) * g
        dprob = Dn(torch.cat([xhat, hb], 1))
        lossG_adv = -torch.mean((1 - mb) * torch.log(dprob + 1e-8))
        mse = torch.sum((mb * xb - mb * g) ** 2) / torch.sum(mb)
        lossG = lossG_adv + alpha * mse
        optG.zero_grad(); lossG.backward(); optG.step()

    with torch.no_grad():
        z = torch.rand(n, p) * 0.01
        xin = Mt * Xt + (1 - Mt) * z
        g = G(torch.cat([xin, Mt], 1)).numpy()
    imp = M * Xs + (1 - M) * g
    out = imp * rngw + lo
    out[~mask] = X[~mask]                                  # keep observed values exactly
    return out


def gain_mi(D, Mask, Mimp=5, T=5, rng=None, **kw):
    """Interface used by aslmi_sim.run_one. T is unused (GAIN trains by iterations)."""
    opts = {**DEFAULTS, **kw}
    outs = []
    for m in range(Mimp):
        seed = int(rng.integers(1e9)) if rng is not None else m
        outs.append(gain_impute(D, Mask, seed=seed, **opts))
    return outs, None
