"""
Reliability diagrams of all models in one figure (test years, time split).

Layout: 2 x 2 panels
    (a) PST, Norkyst        (b) PST, Norkyst+NFSA
    (c) DST, Norkyst        (d) DST, Norkyst+NFSA
Each panel shows leads 0, 1 and 2 weeks. The test-year predictions are binned in
quantile bins and bootstrapped (n_bins, n_bootstrap: ExperimentConfig.json ->
evaluation); points are the bin medians, bars the 95%
intervals, lines the linear regression through the medians. The statistics of each
model are in 00_stats/all_stats.csv (08_collect_stats.py).

Output: 00_figures/reliability_all_models.png
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, model_dir  # noqa: E402
from datasets import read_test  # noqa: E402
from plotting import panel_title, style_probability_axes  # noqa: E402

N_BOOTSTRAP = CONFIG["evaluation"]["n_bootstrap"]
N_BINS = CONFIG["evaluation"]["n_bins"]
SEED = CONFIG["evaluation"]["random_seed"]
TOXINS = ["PSP", "DSP"]                      # rows
STRATEGIES = CONFIG["strategies"]            # columns
LEADS = CONFIG["leads"]
# one hue per approach (as in the other figures), darker for shorter leads
COLORS = {"norkyst": ["#0b3c6e", "#1f77b4", "#7fb3dd"],
          "nfsa": ["#9a4300", "#e8710a", "#f5b26b"]}
MARKERS = ["o", "s", "^"]
OUT_FILE = os.path.join(FIG_DIR, "reliability_all_models.png")
FS = 16  # base font size (pt)


def bootstrap_reliability(y, p, rng):
    """Median and 95% interval of the reliability curve over bootstrap resamples."""
    rows = []
    n = len(y)
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        prob_true, prob_pred = calibration_curve(y[idx], p[idx], n_bins=N_BINS, strategy="quantile")
        rows.append(pd.DataFrame({"bin": range(len(prob_true)), "freq": prob_true * 100,
                                  "prob": prob_pred * 100}))
    g = pd.concat(rows).groupby("bin")
    return pd.DataFrame({"x": g.prob.median(), "y": g.freq.median(),
                         "y_lo": g.freq.quantile(0.025), "y_hi": g.freq.quantile(0.975)})


def draw_panel(ax, toxin, strategy, rng):
    """Reliability curves of the three leads of one model."""
    ax.plot([0, 100], [0, 100], "k--", lw=1.5, zorder=1)
    for k, lead in enumerate(LEADS):
        with open(os.path.join(model_dir(toxin, strategy, lead), "model.pkl"), "rb") as f:
            model = pickle.load(f)
        y, X = read_test(toxin, strategy, lead)
        rel = bootstrap_reliability(y.values, model.predict_proba(X)[:, 1], rng)
        col = COLORS[strategy][k]
        ax.vlines(rel.x, rel.y_lo, rel.y_hi, colors=col, alpha=0.55, lw=2, zorder=2)
        # bin medians as points, and a linear regression line through them
        ax.plot(rel.x, rel.y, ls="none", marker=MARKERS[k], ms=7, color=col, mec="white",
                mew=0.6, zorder=3)
        slope, intercept = np.polyfit(rel.x, rel.y, 1)
        xr = np.array([rel.x.min(), rel.x.max()])
        ax.plot(xr, intercept + slope * xr, color=col, lw=2.2, zorder=3)
        ax.plot([], [], marker=MARKERS[k], ms=7, color=col, mec="white", mew=0.6, lw=2.2,
                label=f"Lead {lead}")  # legend entry: point and line
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.91), frameon=False)


def main():
    """Build and save the figure."""
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 2,
                         "ytick.labelsize": FS - 2, "legend.fontsize": FS - 3})
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharex=True, sharey=True)
    rng = np.random.default_rng(SEED)
    letters = iter("abcd")
    for r, tox in enumerate(TOXINS):
        for c, strat in enumerate(STRATEGIES):
            ax = axes[r, c]
            draw_panel(ax, tox, strat, rng)
            panel_title(ax, next(letters), tox, strat, FS)
            style_probability_axes(ax, r, c, xlabel="Predicted probability (%)", lower=0)
            print(f"{tox} {strat}: done", flush=True)
    plt.tight_layout()
    fig.savefig(OUT_FILE, dpi=300)
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
