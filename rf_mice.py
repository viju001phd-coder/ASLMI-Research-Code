"""RF-MICE: random forest within multiple imputation by chained equations, following the approach of
CALIBERrfimpute (Shah et al., Am J Epidemiol 2014; evaluated by Hong & Lynn, BMC Med Res Methodol 2020).

For each incomplete variable Y_j, in every iteration of every chain:
  1. draw a bootstrap sample of the rows where Y_j is observed;
  2. fit a random-forest regression of Y_j on all other variables (current completed data) to that sample;
  3. impute each missing Y_ij as  prediction + N(0, sigma^2),  sigma^2 = out-of-bag mean squared error of the forest.
The bootstrap carries parameter uncertainty into the between-imputation variance, so the M imputations are
multiple imputations in the sense of Rubin's rules (unlike single-imputation missForest).

Defaults mirror R randomForest for regression (mtry = p/3, nodesize = 5) with ntree = 10 as recommended by Shah et al.
This is a re-implementation in Python, not the CALIBERrfimpute R package; report it as "RF-MICE (CALIBERrfimpute-style)".
Interface identical to the other methods in aslmi_sim.py:  outs, sels = rf_mice(D, Mask, Mimp, T, rng)
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import aslmi_sim


def rf_mice(D, Mask, Mimp=5, T=4, rng=None, n_trees=None, max_features=1/3, min_samples_leaf=5, boot=True):
    if n_trees is None: n_trees = int(os.environ.get("RFMICE_TREES", 10))   # set by run_rfmice.py --trees
    n, p = D.shape
    inc = np.where(Mask.any(0))[0]
    inc = inc[np.argsort(Mask[:, inc].sum(0))]          # same visiting order as the other methods
    outs = []
    for m in range(Mimp):
        Y = D.copy()
        for j in inc:                                     # same initialisation as the other methods
            obs = ~Mask[:, j]
            Y[Mask[:, j], j] = rng.choice(D[obs, j], Mask[:, j].sum())
        for t in range(T):
            for j in inc:
                obs = np.where(~Mask[:, j])[0]; mis = np.where(Mask[:, j])[0]
                preds = aslmi_sim.candidate_preds(Y, obs, j, p)          # all other variables unless MAX_PRED is set
                rows = rng.choice(obs, len(obs), replace=True) if boot else obs
                rf = RandomForestRegressor(n_estimators=n_trees, max_features=max_features, min_samples_leaf=min_samples_leaf,
                                           bootstrap=True, oob_score=True, n_jobs=1, random_state=int(rng.integers(1e9)))
                X_fit, y_fit = Y[rows][:, preds], Y[rows, j]
                rf.fit(X_fit, y_fit)
                oob = rf.oob_prediction_
                ok = ~np.isnan(oob)
                sigma = np.sqrt(np.mean((y_fit[ok] - oob[ok]) ** 2)) if ok.sum() > 1 else np.std(y_fit)
                Y[mis, j] = rf.predict(Y[mis][:, preds]) + sigma * rng.standard_normal(len(mis))
        outs.append(Y)
    return outs, None


def rf_mice_100(D, Mask, Mimp=5, T=4, rng=None):
    """Variant with 100 trees, as a robustness check."""
    return rf_mice(D, Mask, Mimp, T, rng, n_trees=100)


# register under names usable by run_one() and run_realdata.py
aslmi_sim.METHODS["RF-MICE"] = rf_mice
aslmi_sim.METHODS["RF-MICE (100 trees)"] = rf_mice_100
