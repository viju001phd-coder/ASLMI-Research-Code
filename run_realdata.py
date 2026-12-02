"""Real-data evaluation for Tables 7 and 8 of the ASLMI paper.

Protocol: start from the observed entries of a real dataset, hide (mask) a random
10%, 20% or 30% of them, impute with every method, and compare the imputed values
with the hidden true values. Repeat for several random maskings.

Usage examples:
  python run_realdata.py --csv spectf.csv --name SPECTF --label-col diagnosis
  python run_realdata.py --csv genes.csv  --name GENE --max-pred 100 --methods ASLMI DURR MissForest
  python run_realdata.py --csv air.csv    --name AIR
  python run_realdata.py --summary SPECTF          # print Table 7/8 rows from saved results

Input CSV: one row per observation, numeric columns only (plus an optional label column
for the downstream-accuracy table). Existing missing values (empty cells / NaN) are allowed:
they stay missing, are imputed, but are NOT scored, because their true values are unknown.
Results go to real_<name>.jsonl, one line per (masking, rate, method); reruns resume.
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import aslmi_sim
from aslmi_sim import METHODS

ALL_METHODS = ["MICE", "Lasso-MI (IURR)", "DURR", "Elastic Net-MI", "MissForest", "ASLMI (ridge refit)", "GAIN"]


def get_method(name):
    if name == "GAIN":
        from gain import gain_mi            # needs PyTorch
        return gain_mi
    return METHODS[name]


def downstream_accuracy(completed, y, rng):
    """Mean 5-fold CV accuracy of logistic regression, averaged over the M completed datasets."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    accs = []
    for Yc in completed:
        cv = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9)))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        accs.append(cross_val_score(clf, Yc, y, cv=cv, scoring="accuracy").mean())
    return float(np.mean(accs))


def run(args):
    df = pd.read_csv(args.csv)
    y = None
    if args.label_col:
        y = df.pop(args.label_col).to_numpy()
    df = df.select_dtypes("number")
    df = df.loc[:, df.std(skipna=True) > 0]                 # drop constant columns
    X = df.to_numpy(dtype=float)
    n, p = X.shape
    orig_missing = np.isnan(X)
    print(f"{args.name}: n={n}, p={p}, existing missing = {100 * orig_missing.mean():.1f}%")

    # standardize with observed values (makes RMSE/MAE comparable across variables)
    mu = np.nanmean(X, 0); sd = np.nanstd(X, 0)
    Z = (X - mu) / sd

    aslmi_sim.MAX_PRED = args.max_pred
    fn = f"real_{args.name}.jsonl"
    done = set()
    if os.path.exists(fn):
        for l in open(fn):
            r = json.loads(l); done.add((r["masking"], r["rate"], r["method"]))

    for b in range(args.maskings):
        for rate in args.rates:
            rng = np.random.default_rng(args.seed + 1000 * b + int(100 * rate))
            # mask a random `rate` share of the OBSERVED entries (MCAR masking)
            obs_idx = np.argwhere(~orig_missing)
            if args.targets:      # only a fixed random subset of variables receives masked entries
                tcols = np.random.default_rng(args.seed).choice(p, args.targets, replace=False)
                obs_idx = obs_idx[np.isin(obs_idx[:, 1], tcols)]
            pick = obs_idx[rng.choice(len(obs_idx), int(rate * len(obs_idx)), replace=False)]
            scored = np.zeros_like(orig_missing); scored[pick[:, 0], pick[:, 1]] = True
            Mask = orig_missing | scored
            D = np.where(orig_missing, 0.0, Z)                  # true values kept for scoring;
            # values under Mask are never read by the methods (they start from random draws/means)
            for name in args.methods:
                if (b, rate, name) in done:
                    continue
                t0 = time.time()
                outs, _ = get_method(name)(D, Mask, Mimp=args.M, T=args.T,
                                           rng=np.random.default_rng(args.seed + b))
                avg = np.mean(outs, axis=0)
                err = avg[scored] - Z[scored]
                rec = dict(masking=b, rate=rate, method=name,
                           rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
                           time=time.time() - t0)
                if y is not None:
                    rec["accuracy"] = downstream_accuracy(outs, y, np.random.default_rng(args.seed + b))
                with open(fn, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(rec, flush=True)


def summary(name):
    rows = pd.DataFrame([json.loads(l) for l in open(f"real_{name}.jsonl")])
    cols = [c for c in ["rmse", "mae", "accuracy", "time"] if c in rows]
    g = rows.groupby(["rate", "method"])
    mean, se, k = g[cols].mean(), g[cols].sem(), g.size()
    pd.set_option("display.width", 250)
    for c in cols:
        tab = mean[c].map("{:.3f}".format) + se[c].map(lambda v: "" if np.isnan(v) else f" ({v:.3f})")
        print(f"\n{name}: {c.upper()}  mean (SE over {k.min()}-{k.max()} maskings)")
        print(tab.unstack("method").reindex(columns=[m for m in ALL_METHODS if m in set(rows.method)]).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--name", required=False)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--maskings", type=int, default=10, help="independent random maskings")
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--M", type=int, default=5); ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--max-pred", type=int, default=None,
                    help="predictors per variable, ranked by |correlation| (use e.g. 100 for p=2000)")
    ap.add_argument("--targets", type=int, default=None, help="mask entries only in this many randomly chosen variables (for p >> n)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--summary", default=None, help="dataset name to summarize")
    a = ap.parse_args()
    summary(a.summary) if a.summary else run(a)
