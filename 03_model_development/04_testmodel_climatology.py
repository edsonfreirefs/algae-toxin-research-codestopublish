"""
Climatology baseline: the forecast probability is the monthly event frequency of the
training years, evaluated on the test years.

The rows are those with complete data in every column (as for the models, but
without removing duplicated samples).

Output: 00_models/<toxin>/clim/clim_stats.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, mean_squared_error
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG  # noqa: E402
from datasets import add_event, read_table  # noqa: E402
from evaluation import event_stats, resolution_reliability, save_baseline  # noqa: E402

STRATEGY = "clim"
N_BINS = CONFIG["evaluation"]["n_bins"]


def read_events(toxin):
    """Events of the training and test years (complete rows), with the month."""
    df = read_table().dropna()
    df["month"] = df["date"].dt.month
    df = add_event(df, toxin)
    return (df[df.year.isin(CONFIG["train_years"])], df[df.year.isin(CONFIG["test_years"])])


def compute_statistics(y_true, y_prob):
    """
    Brier score, ROC AUC, climatology and Brier score decomposition.

    The climatology takes only 12 values, so the quantile bins are not filled
    evenly; the decomposition assumes N / n_bins samples per bin.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=N_BINS, strategy="quantile")
    o_bar = np.mean(y_true)
    n = len(y_prob)
    n_k = n / N_BINS
    r = pearsonr(prob_pred, prob_true)[0]
    stats = {
        "N": n,
        "Brier_Score": brier_score_loss(y_true, y_prob),
        **event_stats(y_true, y_prob),
        **resolution_reliability(prob_true, prob_pred, o_bar, n_k, n),
        "R2": r ** 2,
        "RMSE": np.sqrt(mean_squared_error(prob_true, prob_pred)),
    }
    return pd.DataFrame({"stats": stats})


def main():
    """Both toxins."""
    for toxin in CONFIG["toxins"]:
        df_train, df_test = read_events(toxin)
        event = toxin + "_contamination"
        monthly_freq = df_train.groupby("month")[event].mean()
        y_prob = df_test["month"].map(monthly_freq).astype(float).values
        save_baseline(compute_statistics(df_test[event].values, y_prob), toxin, STRATEGY)


if __name__ == "__main__":
    main()
