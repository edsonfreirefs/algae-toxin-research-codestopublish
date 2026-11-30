"""
Statistics of all models and baselines in one table (rounded to 4 decimals).

Output: 00_stats/all_stats.csv (one row per toxin / strategy / lead)
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, STATS_DIR, model_dir  # noqa: E402

COLUMNS = ["toxin", "strategy", "lead", "N", "BS", "SSc", "SSp", "AUC", "Clim", "UNC", "RES",
           "REL", "R2", "RMSE"]


def read_stats(path, toxin, strategy, lead):
    """One row: the statistics in a <...>_stats.csv file (Brier_Score renamed to BS)."""
    stats = pd.read_csv(path, index_col=0)["stats"].rename({"Brier_Score": "BS"})
    return {"toxin": toxin, "strategy": strategy, "lead": lead, **stats.to_dict()}


def main():
    """Collect and save."""
    records = []
    for toxin in CONFIG["toxins"]:
        for baseline in ("clim", "per"):
            records.append(read_stats(os.path.join(model_dir(toxin, baseline),
                                                   f"{baseline}_stats.csv"),
                                      toxin, baseline, "-"))
        for strategy in CONFIG["strategies"]:
            for lead in CONFIG["leads"]:
                records.append(read_stats(os.path.join(model_dir(toxin, strategy, lead),
                                                       f"XGBoost_{toxin}_{strategy}_stats.csv"),
                                          toxin, strategy, lead))
    df = pd.DataFrame(records)
    df = df[[c for c in COLUMNS if c in df.columns]]
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].round(4)
    os.makedirs(STATS_DIR, exist_ok=True)
    out_file = os.path.join(STATS_DIR, "all_stats.csv")
    df.to_csv(out_file, index=False)
    print(f"Saved {out_file} ({len(df)} rows)")


if __name__ == "__main__":
    main()
