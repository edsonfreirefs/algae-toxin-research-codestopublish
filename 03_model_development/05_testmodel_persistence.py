"""
Persistence baseline: the forecast is 1 if the last available measurement
(toxin_lag_weeks before) was an event, else 0, evaluated on the test years.

The rows are those with complete data in every column (as for the models, but
without removing duplicated samples).

Output: 00_models/<toxin>/per/per_stats.csv
"""
import os
import sys
import pandas as pd
from sklearn.metrics import brier_score_loss
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG  # noqa: E402
from datasets import add_event, read_table  # noqa: E402
from evaluation import event_stats, save_baseline  # noqa: E402

STRATEGY = "per"
LAG = CONFIG["preprocessing"]["toxin_lag_weeks"]


def compute_statistics(y_true, y_prob):
    """Brier score, ROC AUC (one point: binary forecasts) and climatology."""
    stats = {"N": len(y_prob), "Brier_Score": brier_score_loss(y_true, y_prob),
             **event_stats(y_true, y_prob)}
    return pd.DataFrame({"stats": stats})


def main():
    """Both toxins."""
    for toxin in CONFIG["toxins"]:
        df = add_event(read_table().dropna(), toxin)
        df = df[df.year.isin(CONFIG["test_years"])]
        y_prob = (df[f"{toxin}_lag{LAG}"] >= CONFIG[toxin + "_th"]).astype(int)
        save_baseline(compute_statistics(df[toxin + "_contamination"], y_prob), toxin, STRATEGY)


if __name__ == "__main__":
    main()
