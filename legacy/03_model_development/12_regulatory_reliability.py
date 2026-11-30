"""
Docstring for 03_model_development.12_regulatory_reliability

Reliability diagrams comparing the predicted toxin-event probability with the observed
frequency of regulatory exceedances. Models were calibrated on the original thresholds
(ExperimentConfig.json), but here the event is defined by the regulatory limits:
    - DST (DSP): >= 160 ug/kg
    - PST (PSP): >= 400 ug/kg

Only the reliability diagram (with Pearson correlation in the stats box) is produced.
Figures are saved in each model folder, as in 07_testmodel.py.
"""

# Library
import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, MODELS_DIR  # noqa: E402

# 0 INPUT
ML_MODEL = "XGBoost"
N_BINS = 10
N_BOOTSTRAP = 100  # as in 07_testmodel.py
REG_THRESHOLDS = {"DSP": 160, "PSP": 400}
# calibrated thresholds (ExperimentConfig.json DSP_th=21, PSP_th=121), rounded for axis labels
CAL_LABEL_THRESHOLDS = {"DSP": 20, "PSP": 120}
TOXIN_UNITS = {"DSP": "μg.kg⁻¹", "PSP": "μgSTX.kg⁻¹"}
MODEL_CONFIGS = [
    ("norkyst", "0"),
    ("norkyst", "1"),
    ("norkyst", "2"),
    ("nfsa", "0"),
    ("nfsa", "1"),
    ("nfsa", "2"),
]
TOXINS = ["DSP", "PSP"]
TOXIN_LABELS = {"DSP": "DST", "PSP": "PST"}
train_test_path = os.path.join(DATA_DIR, "train_test.csv")


# 1 FUNCTIONS
def read_xy(toxin, model_strategy, lead):
    """Load test data, label regulatory exceedances and return target and predictors."""
    with open(CONFIG_FILE, "r", encoding="utf-8") as f_i:
        config = json.load(f_i)
        test_years = config.get("test_years")
        predictors = config.get(model_strategy)[lead]

    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i["year"] = df_i["date"].dt.year
    df_i = df_i[df_i["year"].isin(test_years)].copy()

    # common sample set across all model strategies (as in 07_testmodel.py)
    df_i = df_i.dropna()
    df_i[f"{toxin}_event"] = (df_i[toxin] >= REG_THRESHOLDS[toxin]).astype(int)
    df_i = df_i.set_index(["location", "date"])
    df_i = df_i[~df_i.index.duplicated(keep="first")]

    y_i = df_i[f"{toxin}_event"]
    X_i = df_i[predictors]
    return y_i, X_i


def compute_regulatory_stats(y_true, y_prob, n_bins=N_BINS):
    """Calibration curve and Pearson correlation between predicted and observed frequencies."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    r, p = pearsonr(prob_pred, prob_true)
    return prob_true, prob_pred, r, p


def compute_bootstrap_calibration_curve(y_true, y_prob, n_bins=N_BINS, n_bootstraps=N_BOOTSTRAP):
    """Bootstrap calibration curves (row resampling with replacement, as in 07_testmodel.py)."""
    rng = np.random.default_rng(0)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    results = []
    for i in range(n_bootstraps):
        idx = rng.integers(0, len(y_true), len(y_true))
        prob_true, prob_pred = calibration_curve(y_true[idx], y_prob[idx],
                                                 n_bins=n_bins, strategy="quantile")
        results.append(pd.DataFrame({
            "bin": range(len(prob_true)),
            "freq": prob_true * 100,
            "probability": prob_pred * 100,
            "instance": i,
        }))
    return pd.concat(results, ignore_index=True)


def plot_regulatory_reliability(df_boot, prob_true, prob_pred, y_prob, r, p, n_events, n_total,
                                toxin, model_strategy, lead, out_path):
    """Reliability diagram with bootstrap error bars, histogram and regression stats."""
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(6, 6))

    # point estimates (used for regression statistics)
    x_pct = prob_pred * 100
    y_pct = prob_true * 100

    # bootstrap medians and 95% intervals (as in 07_testmodel.py)
    grouped = df_boot.groupby("bin")
    median_x = grouped["probability"].median()
    median_y = grouped["freq"].median()
    x_low = grouped["probability"].quantile(0.025)
    x_high = grouped["probability"].quantile(0.975)
    y_low = grouped["freq"].quantile(0.025)
    y_high = grouped["freq"].quantile(0.975)

    ax1.plot(median_x.values, median_y.values, "o", markersize=5,
             color="#1f77b4", alpha=0.9)
    sns.regplot(x=median_x.values, y=median_y.values, ax=ax1, ci=None,
                scatter=False, truncate=False,
                color="#1f77b4", line_kws={"lw": 1.5, "label": "Model"})
    for i in median_x.index:
        ax1.vlines(x=median_x.loc[i], ymin=y_low.loc[i], ymax=y_high.loc[i],
                   colors="#1f77b4", alpha=0.6, linewidth=2)
        ax1.hlines(y=median_y.loc[i], xmin=x_low.loc[i], xmax=x_high.loc[i],
                   colors="#1f77b4", alpha=0.6, linewidth=2)
    ax1.plot([0, 100], [0, 100], "k--", lw=2, label="Perfect calibration")

    ax1.set_xlabel(f"Predicted Probability Above {CAL_LABEL_THRESHOLDS[toxin]} {TOXIN_UNITS[toxin]}",
                   fontsize=14, weight="bold")
    ax1.set_ylabel(f"Observed Frequency Above {REG_THRESHOLDS[toxin]} {TOXIN_UNITS[toxin]}",
                   fontsize=14, weight="bold")
    ax1.set_xlim(-10, 100)
    ax1.set_ylim(-10, 100)
    ax1.set_xticks(np.arange(0, 101, 10))
    ax1.set_yticks(np.arange(0, 101, 10))
    ax1.grid(True, linestyle=":", linewidth=1, alpha=0.7)
    ax1.legend(loc="upper left", frameon=True, fontsize=10)

    # histogram of predicted probabilities (log scale counts)
    ax2 = ax1.twinx()
    ax2.hist(y_prob * 100, bins=np.arange(0, 101, 10), color="gray", alpha=0.25,
             edgecolor="black", log=True)
    ax2.set_ylabel("N", fontsize=13)
    ax2.yaxis.label.set_color("gray")
    ax2.tick_params(axis="y", colors="gray", labelsize=11)
    ax2.grid(False)

    star = "*" if p < 0.05 else ""
    slope, intercept = np.polyfit(x_pct, y_pct, 1)
    r2 = r ** 2
    stats_text = (
        f"N: {n_total}\n"
        f"Events: {n_events} ({100 * n_events / n_total:.1f}%)\n"
        f"R²: {r2:.2f}{star}\n"
        f"p-value: {p:.3f}\n"
        f"Intercept: {intercept:.2f}\n"
        f"Slope: {slope:.2f}"
    )
    ax1.text(
        0.98, 0.02, stats_text,
        fontsize=11,
        bbox=dict(facecolor="white", alpha=0.95, edgecolor="gray"),
        ha="right", va="bottom",
        transform=ax1.transAxes
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# 2 RUN FOR ALL TOXINS AND MODELS
for TOXIN in TOXINS:
    for MODEL_STRATEGY, LEAD in MODEL_CONFIGS:
        model_path = os.path.join(MODELS_DIR, TOXIN, MODEL_STRATEGY, LEAD)
        with open(os.path.join(model_path, "model.pkl"), "rb") as f:
            model = pickle.load(f)

        y, X = read_xy(TOXIN, MODEL_STRATEGY, LEAD)
        if len(y) == 0 or y.nunique() < 2:
            print(f"Skipping {TOXIN} {MODEL_STRATEGY} {LEAD}: no events/non-events in test set.")
            continue

        y_prob = model.predict_proba(X)[:, 1]
        prob_true, prob_pred, r, p = compute_regulatory_stats(y.values, y_prob)
        df_boot = compute_bootstrap_calibration_curve(y.values, y_prob)

        out_path = os.path.join(model_path, f"reliability_regulatory_{TOXIN}_{MODEL_STRATEGY}_{LEAD}.png")
        plot_regulatory_reliability(
            df_boot, prob_true, prob_pred, y_prob, r, p,
            n_events=int(y.sum()), n_total=int(len(y)),
            toxin=TOXIN, model_strategy=MODEL_STRATEGY, lead=LEAD,
            out_path=out_path
        )
        print(f"Saved {out_path} (Pearson r={r:.3f}, p={p:.3f})")
