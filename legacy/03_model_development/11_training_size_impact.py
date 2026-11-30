"""
Script to evaluate the impact of training sample size on test set performance metrics
(Brier Score, Reliability, and Resolution) for XGBoost models.

For a given toxin (DSP, PSP) and model strategies ('norkyst', 'nfsa') at LEAD 0:
- Increase training set size by sampling N samples (e.g. 50, 100, 200, 500, 1000, max).
- Train model using rank 1 best hyperparameters.
- Evaluate on the fixed test set and compute BS, REL, RES.
- Repeat over multiple bootstrap iterations for confidence intervals.
- Save a figure with 3 subplots showing metric trajectories vs. training size.
"""

# Library
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, FIG_DIR, MODELS_DIR, STATS_DIR  # noqa: E402
import ModelPipelines  # noqa: E402

# 0 INPUT
SAMPLE_SIZES = [50, 100, 250, 500, 1000, 1500, 2000]
N_REPEATS = 100  # Random subsamples for each size
ML_MODEL = "XGBoost"
LEAD = "0"

train_test_path = os.path.join(DATA_DIR, "train_test.csv")
figoutput_path = FIG_DIR
os.makedirs(figoutput_path, exist_ok=True)
stats_output_path = STATS_DIR
os.makedirs(stats_output_path, exist_ok=True)


# 1 FUNCTIONS
def read_bestparams(toxin, model_strategy, lead, rank=0):
    path_cv = os.path.join(MODELS_DIR, toxin, model_strategy, lead, "cv_hyperopt.csv"
    )
    df_cv = pd.read_csv(path_cv)
    df_cv = df_cv.sort_values("loss", ascending=True)
    best_params_i = df_cv.iloc[rank].to_dict()
    del best_params_i["loss"]
    del best_params_i["trial"]
    best_params_i["n_estimators"] = int(best_params_i["n_estimators"])
    best_params_i["max_depth"] = int(best_params_i["max_depth"])
    return best_params_i


def read_data(toxin, model_strategy, lead):
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
        train_years = config.get("train_years")
        test_years = config.get("test_years")
        toxin_th = config.get(toxin + "_th")
        predictors = config.get(model_strategy)[lead]
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i["year"] = df_i["date"].dt.year
    df_i.set_index(["location", "date"], inplace=True)
    df_i = df_i.reset_index()
    df_i[toxin + "_contamination"] = 0
    df_toxin_contindex = df_i[df_i[toxin] >= toxin_th].index
    df_i.loc[df_toxin_contindex, toxin + "_contamination"] = 1
    df_i = df_i.dropna(subset=[toxin + "_contamination"] + predictors)
    # Train dataset
    df_train = df_i[df_i.year.isin(train_years)].copy()
    y_train = df_train[toxin + "_contamination"]
    X_train = df_train[predictors]
    # Test dataset
    df_test = df_i[df_i.year.isin(test_years)].copy()
    df_test = df_test.drop_duplicates(subset=["location", "date"])
    y_test = df_test[toxin + "_contamination"]
    X_test = df_test[predictors]
    return X_train, y_train, X_test, y_test

def compute_metrics(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    bin_edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    n_samples, _ = np.histogram(y_prob, bins=bin_edges)
    n_k = n_samples[n_samples > 0]
    n = len(y_true)
    o_bar = np.mean(y_true)
    rel = np.sum(n_k * ((prob_pred - prob_true) ** 2)) / n
    res = np.sum(n_k * ((prob_true - o_bar) ** 2)) / n
    bs = brier_score_loss(y_true, y_prob)
    return bs, rel, res


def power_law_decay(N, a, b, c):
    """Exponential/power law saturation model: y = a + b * N**(-c)"""
    return a + b * (N ** (-c))


# 2 EXPERIMENT LOOP
results_list = []
for toxin in ["DSP", "PSP"]:
    for strategy in ["norkyst", "nfsa"]:
        best_params = read_bestparams(toxin, strategy, LEAD, rank=0)
        X_train_full, y_train_full, X_test, y_test = read_data(
            toxin, strategy, LEAD
        )
        max_train_samples = len(X_train_full)

        # Include sample sizes strictly from SAMPLE_SIZES that fall within training data size
        curr_sample_sizes = [s for s in SAMPLE_SIZES if s <= max_train_samples]

        for n_samples in curr_sample_sizes:
            for rep in range(N_REPEATS):
                # Stratified subsample to preserve positive instance ratio
                pos_idx = np.where(y_train_full == 1)[0]
                neg_idx = np.where(y_train_full == 0)[0]
                pos_ratio = len(pos_idx) / len(y_train_full)

                n_pos = int(np.round(n_samples * pos_ratio))
                n_neg = n_samples - n_pos

                # Clip to ensure valid indices count
                n_pos = max(1, min(n_pos, len(pos_idx)))
                n_neg = max(1, min(n_neg, len(neg_idx)))

                sampled_pos = np.random.choice(pos_idx, size=n_pos, replace=False)
                sampled_neg = np.random.choice(neg_idx, size=n_neg, replace=False)

                idx = np.concatenate([sampled_pos, sampled_neg])
                np.random.shuffle(idx)

                X_sub = X_train_full.iloc[idx]
                y_sub = y_train_full.iloc[idx]

                pipe_model = ModelPipelines.xgb_classifier_pipeline
                model = pipe_model(**best_params)
                model.fit(X_sub, y_sub)

                y_prob = model.predict_proba(X_test)[:, 1]
                bs, rel, res = compute_metrics(y_test, y_prob)

                results_list.append(
                    {
                        "toxin": toxin,
                        "strategy": strategy,
                        "sample_size": n_samples,
                        "repeat": rep,
                        "BS": bs,
                        "REL": rel,
                        "RES": res,
                    }
                )

df_results = pd.DataFrame(results_list)

# 3 SAVE RESULTS
df_results.to_csv(
    os.path.join(stats_output_path, "train_size_impact_stats.csv"), index=False
)
print(f"Saved learning curve results to {stats_output_path}")


# 4 PLOT LEARNING CURVES AND EXTRAPOLATIONS
x_extrap = np.linspace(50, 10000, 300)

for toxin in ["DSP", "PSP"]:
    df_toxin = df_results[df_results["toxin"] == toxin]

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
    sns.set_theme(style="whitegrid")

    metrics = [("BS", "Brier Score (BS)"), ("REL", "Reliability (REL)"), ("RES", "Resolution (RES)")]
    strategy_colors = {"norkyst": "#1f77b4", "nfsa": "#ff7f0e"}

    for ax, (metric_col, metric_label) in zip(axes, metrics):
        for strategy in ["norkyst", "nfsa"]:
            df_strat = df_toxin[df_toxin["strategy"] == strategy]
            color = strategy_colors[strategy]

            # Aggregate empirical observations by sample size
            grouped = df_strat.groupby("sample_size")[metric_col].agg(["mean", "std"]).reset_index()
            x_data = grouped["sample_size"].values
            y_data = grouped["mean"].values

            # Plot empirical data points & connecting line up to max training sample size
            ax.plot(x_data, y_data, "o-", label=f"{strategy} (Observed)", color=color, linewidth=2, markersize=5)

            # Fit power-law saturation curve: y = a + b * N**(-c)
            try:
                # Initial parameter guesses: a ~ asymptote, b ~ scale, c ~ decay exponent (~0.5)
                p0 = [y_data[-1], y_data[0] - y_data[-1], 0.5]
                bounds = ([-np.inf, -np.inf, 0.01], [np.inf, np.inf, 3.0])
                popt, _ = curve_fit(power_law_decay, x_data, y_data, p0=p0, bounds=bounds, maxfev=5000)

                # Predict extrapolated curve up to 10,000 samples
                y_fit = power_law_decay(x_extrap, *popt)

                # Plot extrapolation as dashed line starting from max observed training size
                x_fit_extrap = x_extrap[x_extrap >= x_data.max()]
                y_fit_extrap = power_law_decay(x_fit_extrap, *popt)

                ax.plot(x_fit_extrap, y_fit_extrap, "--", color=color, linewidth=2, alpha=0.8, label=f"{strategy} (Fitted Extrapolation)")
            except Exception as e:
                print(f"Curve fitting failed for {toxin} {strategy} {metric_col}: {e}")

        ax.set_title(metric_label, fontsize=13, weight="bold")
        ax.set_xlabel("Training Sample Size", fontsize=12, weight="bold")
        ax.set_ylabel(metric_label, fontsize=12, weight="bold")
        ax.set_xlim(0, 10200)
        ax.grid(True, linestyle=":", linewidth=1, alpha=0.7)

    plt.tight_layout()
    fig_file = os.path.join(figoutput_path, f"learning_curve_{toxin}.png")
    plt.savefig(fig_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved figure to {fig_file}")
