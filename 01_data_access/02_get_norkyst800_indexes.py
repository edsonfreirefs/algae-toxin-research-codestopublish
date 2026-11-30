"""
Find the Norkyst grid cell (projected Y, X coordinates) of every toxin sample position.

The nearest cell in lat/lon is used if it is closer than max_station_distance_deg
(ExperimentConfig.json -> preprocessing); otherwise the sample gets no cell.

Output: 00_data/norkyst_index.csv (location, date, y, x)
"""
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, DATA_DIR, NORKYST_DIR, RAW_FILE  # noqa: E402  # pylint: disable=wrong-import-position

PREP = CONFIG["preprocessing"]
REFERENCE_FILE = os.path.join(NORKYST_DIR, "norkyst800-20161222.nc")  # any file: same grid
OUT_FILE = os.path.join(DATA_DIR, "norkyst_index.csv")


def find_nearest_index(ds, lat, lon):
    """(Y, X) of the grid cell nearest to (lat, lon), or NaN if it is too far."""
    distances = ((ds.lat - lat) ** 2 + (ds.lon - lon) ** 2) ** 0.5
    ind_y, ind_x, *_ = np.unravel_index(np.argmin(distances.values), distances.shape)
    if distances[ind_y, ind_x].item() < PREP["max_station_distance_deg"]:
        return ds.Y[ind_y].item(), ds.X[ind_x].item()
    return np.nan, np.nan


def main():
    """Match every unique sample position to a grid cell."""
    df = pd.read_csv(RAW_FILE)
    df = df[df.year >= PREP["first_year"]].dropna(subset=["DSP", "PSP"], how="all")
    positions = df[["lat", "lon"]].drop_duplicates().dropna()
    ds = xr.open_dataset(REFERENCE_FILE)
    results = Parallel(n_jobs=-1)(
        delayed(find_nearest_index)(ds, row.lat, row.lon)
        for row in tqdm(positions.itertuples(index=False), total=len(positions),
                        desc="Matching coordinates"))
    df_yx = pd.DataFrame(results, columns=["y", "x"], index=positions.index).join(positions)
    df_yx = pd.merge(df, df_yx, on=["lat", "lon"])[["location", "date", "y", "x"]]
    df_yx.to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
