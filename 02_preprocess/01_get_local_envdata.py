"""
Norkyst predictors at the toxin stations: SST, SSS, N2 and flow speed (FS) on the
sampling date and at the lags of ocean_lags_days (ExperimentConfig.json -> preprocessing),
computed as described in 00_utils/norkyst_station.py.

Input: 00_data/norkyst_index.csv, the Norkyst hindcast files (norkyst_hist_path)
Output: 00_data/norkyst.csv (columns <variable>_lag<days>)
"""
import os
import sys
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import DATA_DIR, NORKYST_DIR  # noqa: E402
from norkyst_station import hindcast_files, try_station_features  # noqa: E402

INDEX_FILE = os.path.join(DATA_DIR, "norkyst_index.csv")
OUT_FILE = os.path.join(DATA_DIR, "norkyst.csv")


def main():
    """Extract the predictors of every sample, station (grid cell) by station."""
    df_yx = pd.read_csv(INDEX_FILE, parse_dates=["date"])
    files = hindcast_files(NORKYST_DIR)
    all_dfs = []
    for _, df_station in df_yx.groupby(["y", "x"]):
        name = df_station["location"].iloc[0]
        results = Parallel(n_jobs=-1)(
            delayed(try_station_features)(files, row.y, row.x, row.date, row.location)
            for row in tqdm(df_station.itertuples(index=False), total=len(df_station),
                            desc=f"{name} dates", leave=False))
        all_dfs.append(pd.concat(results))  # samples without data (None) are dropped
    pd.concat(all_dfs, ignore_index=True).to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
