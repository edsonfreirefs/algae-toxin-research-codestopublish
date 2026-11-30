"""Shared parts of the test-year statistics of the models and baselines."""
import os
import numpy as np
from sklearn.metrics import roc_auc_score
from paths import model_dir


def event_stats(y_true, y_prob):
    """ROC AUC, observed event frequency (Clim, %) and uncertainty term UNC of the Brier score."""
    o_bar = np.mean(y_true)
    return {"AUC": roc_auc_score(y_true, y_prob), "Clim": o_bar * 100,
            "UNC": o_bar * (1 - o_bar)}


def resolution_reliability(prob_true, prob_pred, o_bar, n_k, n):
    """
    Resolution (RES) and reliability (REL) terms of the Brier score decomposition.

    :param prob_true, prob_pred: observed frequency and mean probability of each bin
    :param n_k: number of samples in each bin
    """
    return {"RES": np.sum(n_k * (prob_true - o_bar) ** 2) / n,
            "REL": np.sum(n_k * (prob_pred - prob_true) ** 2) / n}


def save_baseline(df_stats, toxin, strategy):
    """Save the statistics of a baseline to 00_models/<toxin>/<strategy>/ and print them."""
    path_out = model_dir(toxin, strategy)
    os.makedirs(path_out, exist_ok=True)
    df_stats.to_csv(os.path.join(path_out, f"{strategy}_stats.csv"))
    print(f"{toxin} {strategy}: " + ", ".join(
        f"{k} = {v:.4f}" for k, v in df_stats["stats"].items()))
