"""Figure 2 of the ASLMI paper: example imputations for four function types.

One illustrative dataset per panel: n = 120 rows, 20 covariates X ~ N(0, 1), one active
covariate (X_1), target Y = f(X_1) + noise (signal-to-noise ratio 4), and 36 of the target's
values missing completely at random. ASLMI and DURR each produce M = 5 imputations (T = 4);
each plotted point is the average of the 5 imputed values for one missing row.

Requires aslmi_sim.py in the same folder.  Run:  python figure2_example_imputations.py
Outputs: figure2_data.csv, figure2_example_imputations.png, figure2_example_imputations.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from aslmi_sim import aslmi, regmi

N, P_COV, N_MISS = 120, 20, 36
FUNCS = {
    "Linear": lambda x: 1.2 * x,
    "Polynomial": lambda x: 0.9 * x + 0.8 * x ** 2 - 0.6,
    "Sinusoidal": lambda x: 1.3 * np.sin(2 * x),
    "Step": lambda x: np.where(x < -0.5, -1.0, np.where(x < 0.6, 0.3, 1.2)),
}


def make_data():
    rng = np.random.default_rng(7)          # same seed as the published figure
    rows, scores = [], []
    for name, f in FUNCS.items():
        X = rng.standard_normal((N, P_COV))
        signal = f(X[:, 0])
        y = signal + rng.normal(0, np.std(signal) / 2, N)            # SNR = 4
        D = np.column_stack([y, X])
        mask = np.zeros_like(D, dtype=bool)
        miss = rng.choice(N, N_MISS, replace=False)
        mask[miss, 0] = True
        out_a, _ = aslmi(D, mask, 5, 4, rng=np.random.default_rng(1), ridge=0.01)
        out_d, _ = regmi(D, mask, 5, 4, "durr_lasso", np.random.default_rng(1))
        x_m = X[miss, 0]
        y_a = np.mean([o[miss, 0] for o in out_a], axis=0)
        y_d = np.mean([o[miss, 0] for o in out_d], axis=0)
        truth = f(x_m)
        scores.append({"function": name,
                       "ASLMI_rmse_to_truth": np.sqrt(np.mean((y_a - truth) ** 2)),
                       "DURR_rmse_to_truth": np.sqrt(np.mean((y_d - truth) ** 2))})
        for x in np.linspace(-2.2, 2.2, 23):
            rows.append({"function": name, "series": "True function", "x": x, "y": float(f(x))})
        for x, a, d in zip(x_m, y_a, y_d):
            rows.append({"function": name, "series": "ASLMI", "x": x, "y": a})
            rows.append({"function": name, "series": "DURR", "x": x, "y": d})
    return pd.DataFrame(rows), pd.DataFrame(scores)


def plot(df, path_stem):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, name in zip(axes.ravel(), FUNCS):
        d = df[df.function == name]
        c = d[d.series == "True function"]
        ax.plot(c.x, c.y, color="0.35", lw=1.5, label="True function")
        a, u = d[d.series == "ASLMI"], d[d.series == "DURR"]
        ax.scatter(u.x, u.y, s=22, facecolors="none", edgecolors="black", lw=0.9, label="DURR imputations")
        ax.scatter(a.x, a.y, s=18, color="#2f7ed8", alpha=0.85, label="ASLMI imputations")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("ASLMI follows non-linear functions that a linear Lasso imputation misses",
                 x=0.02, ha="left", fontweight="bold")
    fig.supxlabel("The one active covariate")
    fig.supylabel("Imputed value of the target")
    fig.tight_layout()
    fig.savefig(path_stem + ".png", dpi=300)
    fig.savefig(path_stem + ".pdf")


if __name__ == "__main__":
    data, scores = make_data()
    data.to_csv("figure2_data.csv", index=False)
    print(scores.round(2).to_string(index=False))
    plot(data, "figure2_example_imputations")
    print("Saved figure2_data.csv, figure2_example_imputations.png and .pdf")
