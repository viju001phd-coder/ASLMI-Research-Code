"""Check the forest baseline with 100 trees (missForest's default) on the non-linear real datasets."""
import argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
import aslmi_sim, run_realdata
def missforest100(D, Mask, Mimp=5, T=5, rng=None):
    Dn = D.copy(); Dn[Mask] = np.nan; outs = []
    for m in range(Mimp):
        rs = int(rng.integers(1e9))
        imp = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, max_features="sqrt", random_state=rs, n_jobs=1),
                               max_iter=T, initial_strategy="mean", random_state=rs, skip_complete=True)
        outs.append(imp.fit_transform(Dn))
    return outs, None
aslmi_sim.METHODS["MissForest100"] = missforest100
for csv, name in [("airfoil.csv", "AIRFOIL"), ("concrete.csv", "CONCRETE"), ("enb.csv", "ENB"), ("autompg.csv", "AUTOMPG"), ("california.csv", "CALIFORNIA")]:
    run_realdata.run(argparse.Namespace(csv=csv, name=name, label_col=None, rates=[0.1, 0.2, 0.3], maskings=3,
                     methods=["MissForest100"], M=5, T=4, max_pred=None, targets=None, seed=2026))
print("DONE", flush=True)
