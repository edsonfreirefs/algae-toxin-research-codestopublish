"""
Daily Norkyst predictors at the use-case station (ExperimentConfig.json -> usecase:
station, years) for every day with hindcast data, computed as at the sampling dates
(00_utils/norkyst_station.py). Days with a missing lag day are left out.

Input: 00_data/norkyst_index.csv, the Norkyst hindcast files (norkyst_hist_path)
Output: 00_data/norkyst_<station>_daily_<first year>_<last year>.csv
"""
import os
import sys
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, DATA_DIR, NORKYST_DIR  # noqa: E402
from norkyst_station import hindcast_files, try_station_features  # noqa: E402

STATION = CONFIG["usecase"]["station"]
FIRST_YEAR, LAST_YEAR = CONFIG["usecase"]["years"]
INDEX_FILE = os.path.join(DATA_DIR, "norkyst_index.csv")
OUT_FILE = os.path.join(DATA_DIR,
                        f"norkyst_{STATION.lower()}_daily_{FIRST_YEAR}_{LAST_YEAR}.csv")


def station_cell(location):
    """Projected Norkyst coordinates (y, x) of the station cell."""
    df = pd.read_csv(INDEX_FILE)
    df = df[df["location"] == location].dropna(subset=["y", "x"])
    if df.empty:
        raise ValueError(f"No Norkyst cell for location: {location}")
    return float(df["y"].iloc[0]), float(df["x"].iloc[0])


def main():
    """Extract every day with a hindcast file."""
    y, x = station_cell(STATION)
    files = hindcast_files(NORKYST_DIR)
    days = [d for d in pd.date_range(f"{FIRST_YEAR}-01-01", f"{LAST_YEAR}-12-31", freq="D")
            if (d.year, d.month, d.day) in files]
    print(f"{STATION}: Norkyst cell Y={y}, X={x}; {len(days)} days with hindcast files")
    results = Parallel(n_jobs=-1)(
        delayed(try_station_features)(files, y, x, d, STATION)
        for d in tqdm(days, desc=f"Extracting {STATION}"))
    results = [r for r in results if r is not None]
    if not results:
        print(f"No records extracted for {STATION}.")
        return
    df = pd.concat(results, ignore_index=True).sort_values(by="date").reset_index(drop=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(df)} daily records to {OUT_FILE}")


if __name__ == "__main__":
    main()
