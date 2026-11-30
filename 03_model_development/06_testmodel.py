"""
Test-year statistics of every model: Brier score (BS), skill scores against
climatology (SSc) and persistence (SSp), ROC AUC, observed event frequency (Clim)
and the Brier score decomposition (UNC, RES, REL) with the R2 of the reliability
curve (10 quantile bins).

Input: the baselines of 04_testmodel_climatology.py and 05_testmodel_persistence.py
Output: 00_models/<toxin>/<strategy>/<lead>/XGBoost_<toxin>_<strategy>_stats.csv
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, model_dir  # noqa: E402
from datasets import read_test  # noqa: E402
from evaluation import event_stats, resolution_reliability  # noqa: E402

N_BINS = CONFIG["evaluation"]["n_bins"]


def baseline_bs(toxin, strategy):
    """Brier score of a baseline (clim or per)."""
    df = pd.read_csv(os.path.join(model_dir(toxin, strategy), f"{strategy}_stats.csv"),
                     index_col=0)
    return float(df.loc["Brier_Score", "stats"])


def compute_statistics(y_true, y_prob, bs_clim, bs_per):
    """Statistics of one model; n_k are the sample numbers of the quantile bins."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=N_BINS, strategy="quantile")
    bin_edges = np.quantile(y_prob, np.linspace(0, 1, N_BINS + 1))
    n_samples, _ = np.histogram(y_prob, bins=bin_edges)
    n_k = n_samples[n_samples > 0]
    n = len(y_true)
    o_bar = np.mean(y_true)
    bs = brier_score_loss(y_true, y_prob)
    stats = {
        "N": n,
        "BS": bs,
        "SSc": 1.0 - bs / bs_clim,
        "SSp": 1.0 - bs / bs_per,
        **event_stats(y_true, y_prob),
        **resolution_reliability(prob_true, prob_pred, o_bar, n_k, n),
        "R2": pearsonr(prob_pred, prob_true)[0] ** 2,
    }
    return pd.DataFrame({"stats": stats})


def main():
    """All toxins, strategies and leads."""
    for toxin in CONFIG["toxins"]:
        bs_clim, bs_per = baseline_bs(toxin, "clim"), baseline_bs(toxin, "per")
        for strategy in CONFIG["strategies"]:
            for lead in CONFIG["leads"]:
                path = model_dir(toxin, strategy, lead)
                with open(os.path.join(path, "model.pkl"), "rb") as f:
                    model = pickle.load(f)
                y, X = read_test(toxin, strategy, lead)
                prob = model.predict_proba(X)[:, 1]
                df_stats = compute_statistics(y.values.astype(float), prob, bs_clim, bs_per)
                df_stats.to_csv(os.path.join(path, f"XGBoost_{toxin}_{strategy}_stats.csv"))
                print(f"{toxin} {strategy} lead {lead}: AUC = {df_stats.loc['AUC', 'stats']:.3f}")


if __name__ == "__main__":
    main()
