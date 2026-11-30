"""
Norkyst predictors at a station, from the local hindcast files (norkyst_hist_path).

For a target date, the hourly fields of that day and of each lag day are averaged to
daily means over a window of +-station_window_cells grid cells around the station
cell and over the upper layer (0 to norkyst_max_depth_m), ExperimentConfig.json ->
preprocessing:
- SST, SSS, FS: surface values (FS = sqrt(u^2 + v^2));
- N2: mean over the upper layer of the buoyancy frequency profile.
"""
import os
import glob
import numpy as np
import pandas as pd
import xarray as xr
from paths import CONFIG
from norkyst_maps import VARS, buoyancy_frequency

PREP = CONFIG["preprocessing"]


def hindcast_files(norkyst_dir):
    """{(year, month, day): path} of the local Norkyst files (norkyst800-YYYYMMDD.nc)."""
    files = {}
    for path in glob.glob(os.path.join(norkyst_dir, "*.nc")):
        date_str = os.path.basename(path).split(".")[0].split("-")[-1]
        try:
            files[int(date_str[0:4]), int(date_str[4:6]), int(date_str[6:8])] = path
        except ValueError:  # not a daily hindcast file
            continue
    return files


def station_features(files, y, x, date, location, lags=None):
    """
    Lagged Norkyst predictors of one station and date (one row).

    :param files: output of hindcast_files()
    :param y, x: projected Norkyst coordinates of the station cell (m)
    :param lags: lags in days (default: ocean_lags_days)
    :return: DataFrame with one row: date, location and <variable>_lag<days>
    :raises KeyError: a lag day is missing in the hindcast files
    """
    lags = PREP["ocean_lags_days"] if lags is None else lags
    window = PREP["station_window_cells"] * PREP["norkyst_grid_m"]
    base_date = pd.Timestamp(date)
    dates = [base_date - pd.Timedelta(days=lag) for lag in lags]
    paths = [files[key] for key in ((d.year, d.month, d.day) for d in dates) if key in files]

    def preprocess(data):
        return data[VARS].sel(X=slice(x - window, x + window), Y=slice(y - window, y + window),
                              depth=slice(0, PREP["norkyst_max_depth_m"]))

    ds = xr.open_mfdataset(paths, preprocess=preprocess)
    ds_mean = ds.resample(time="1D").mean().sel(time=dates).mean(dim=("X", "Y"))
    # N2 profile of each day (time, depth), averaged over the upper layer
    n2 = buoyancy_frequency(ds_mean.salinity.values, ds_mean.temperature.values,
                            ds_mean.depth.values[None, :], axis=1)
    df = ds_mean.sel(depth=0).to_dataframe()
    df["n2"] = n2.mean(axis=1)
    df["flowspeed"] = np.sqrt(df.u_eastward ** 2 + df.v_northward ** 2)
    df = df.drop(columns=["depth", "u_eastward", "v_northward"])
    # one row: <variable>_lag<days>
    df["lag"] = [f"lag{(base_date - t).days}" for t in df.index]
    df["date"] = base_date
    df = df.pivot(columns="lag", index="date")
    df.columns = [f"{var}_{lag}" for var, lag in df.columns]
    df["location"] = location
    return df.reset_index()


def try_station_features(files, y, x, date, location):
    """station_features(), or None if a file or value is missing."""
    try:
        return station_features(files, y, x, date, location)
    except (KeyError, IndexError, OSError, ValueError, RuntimeError):
        return None
