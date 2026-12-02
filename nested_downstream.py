"""Fold-specific (nested) downstream evaluation for WDBC and SPECTF.
For each masking (same masks as run_realdata.py, 20% rate) and each stratified 5-fold split (same split for all methods):
  1. standardize with TRAINING-fold observed means/SDs only;
  2. impute the training rows alone (M = 5, T = 4);
  3. impute the test rows by running the same method on [completed training rows; test rows] with only the
     test rows' missing entries unknown (training rows never see test rows; labels are never used);
  4. fit StandardScaler + logistic regression on each completed training set, score on the matching test set.
Results (resumable): nested_<NAME>.jsonl, one line per (masking, method)."""
import json, os, sys, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from aslmi_sim import METHODS
RATE, SEED, M, T = 0.2, 2026, 5, 4
def run(csv, name, methods):
    df = pd.read_csv(csv); y = df.pop("diagnosis").to_numpy()
    X = df.select_dtypes("number").to_numpy(float); n, p = X.shape
    fn = f"nested_{name}.jsonl"
    done = {(json.loads(l)["masking"], json.loads(l)["method"]) for l in open(fn)} if os.path.exists(fn) else set()
    for b in range(3):
        rng = np.random.default_rng(SEED + 1000 * b + int(100 * RATE))          # identical masks to run_realdata.py
        idx = np.argwhere(np.ones_like(X, bool)); pick = idx[rng.choice(len(idx), int(RATE * len(idx)), replace=False)]
        mask = np.zeros_like(X, bool); mask[pick[:, 0], pick[:, 1]] = True
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED + b).split(X, y))
        for meth in methods:
            if (b, meth) in done: continue
            accs = []
            for k, (tr, te) in enumerate(folds):
                Xo = np.where(mask, np.nan, X)
                mu, sd = np.nanmean(Xo[tr], 0), np.nanstd(Xo[tr], 0); sd[sd == 0] = 1
                Z = (X - mu) / sd
                Dtr = np.where(mask[tr], 0.0, Z[tr])
                outs_tr, _ = METHODS[meth](Dtr, mask[tr], Mimp=M, T=T, rng=np.random.default_rng(SEED + 100 * b + k))
                for m in range(M):
                    Dst = np.vstack([outs_tr[m], np.where(mask[te], 0.0, Z[te])])
                    Mst = np.vstack([np.zeros_like(mask[tr]), mask[te]])
                    out_te, _ = METHODS[meth](Dst, Mst, Mimp=1, T=T, rng=np.random.default_rng(SEED + 100 * b + 10 * k + m))
                    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(outs_tr[m], y[tr])
                    accs.append(clf.score(out_te[0][len(tr):], y[te]))
            open(fn, "a").write(json.dumps({"masking": b, "method": meth, "accuracy": float(np.mean(accs))}) + "\n")
            print(name, b, meth, round(float(np.mean(accs)), 4), flush=True)
if __name__ == "__main__":
    for csv, name in [("spectf.csv", "SPECTF"), ("wdbc.csv", "WDBC")]:
        run(csv, name, ["MICE", "DURR", "MissForest", "ASLMI (ridge refit)"])
    print("DONE", flush=True)
