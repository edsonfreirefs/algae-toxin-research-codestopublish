"""
Photoperiod (day length, h) at each toxin sample position, on the sampling date and
at the lags of ocean_lags_days (ExperimentConfig.json -> preprocessing).

Output: 00_data/photoperiod.csv (columns photoperiod_lag_<days>)
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, DATA_DIR  # noqa: E402
from monitoring import read_samples  # noqa: E402
from photoperiod import compute_photoperiod  # noqa: E402

OUT_FILE = os.path.join(DATA_DIR, "photoperiod.csv")


def main():
    """Photoperiod of every sample and lag."""
    df = read_samples()
    dates = pd.to_datetime(df.date)
    columns = []
    for lag in CONFIG["preprocessing"]["ocean_lags_days"]:
        lag_dates = dates - pd.Timedelta(days=lag)
        col = f"photoperiod_lag_{lag}"
        df[col] = [compute_photoperiod(lat, lon, d)
                   for lat, lon, d in zip(df.lat, df.lon, lag_dates)]
        columns.append(col)
    df[["location", "date"] + columns].to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
