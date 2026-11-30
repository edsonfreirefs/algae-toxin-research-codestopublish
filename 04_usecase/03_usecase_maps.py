"""
Coast-wide Norkyst predictor fields and event probability on the Norkyst grid, for
the dates of ExperimentConfig.json -> usecase -> coast_map_dates (model: map_toxin,
map_strategy, map_lead).

The predictors are computed on every grid cell as at the stations (daily means,
upper layer; 00_utils/norkyst_maps.py), at the lags of the model. The file holds the
lag-0 predictors and the probability; it is used by the study region figure
(02_preprocess/07_study_region_figure.py) and the operational workflow figure.

Input: the Norkyst hindcast files (norkyst_hist_path)
Output: <project>/nc/<toxin>_<strategy>_<lead>_<date>.nc
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import xarray as xr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, NC_DIR, NORKYST_DIR, model_dir  # noqa: E402
from norkyst_maps import VARS, buoyancy_frequency, model_lags  # noqa: E402
from norkyst_station import hindcast_files  # noqa: E402
from photoperiod import compute_photoperiod  # noqa: E402

UC = CONFIG["usecase"]
TOXIN, STRATEGY, LEAD = UC["map_toxin"], UC["map_strategy"], UC["map_lead"]
MAX_DEPTH = CONFIG["preprocessing"]["norkyst_max_depth_m"]


def lagged_fields(files, dates):
    """Daily-mean surface fields, upper-layer N2 and photoperiod of each date (time, Y, X)."""
    paths = [files[(d.year, d.month, d.day)] for d in dates]
    ds = xr.open_mfdataset(paths, preprocess=lambda d: d[VARS].sel(depth=slice(0, MAX_DEPTH)))
    ds_mean = ds.resample(time="1D").mean().sel(time=dates)
    n2 = buoyancy_frequency(ds_mean.salinity, ds_mean.temperature,
                            ds_mean.depth.values[None, :, None, None], axis=1).mean(axis=1)
    surf = ds_mean.sel(depth=0).copy()
    surf["n2"] = xr.DataArray(n2, dims=("time", "Y", "X"),
                              coords={"time": surf.time, "Y": surf.Y, "X": surf.X})
    surf["flowspeed"] = np.sqrt(surf.u_eastward ** 2 + surf.v_northward ** 2)
    lat, lon = surf.lat.values.ravel(), surf.lon.values.ravel()
    phot = [[compute_photoperiod(la, lo, t) for la, lo in zip(lat, lon)] for t in surf.time.values]
    surf["photoperiod"] = xr.DataArray(np.reshape(phot, (len(dates),) + surf.lat.shape),
                                       dims=("time", "Y", "X"),
                                       coords={"time": surf.time, "Y": surf.Y, "X": surf.X})
    return surf


def predictor_table(surf, lags):
    """One row per grid cell, columns <variable>_lag<days> (photoperiod_lag_<days>)."""
    surf = surf.assign_coords(time=[f"lag{lag}" for lag in lags])
    df = surf.to_dataframe().unstack("time")
    df.columns = [f"{var}_{lag}" for var, lag in df.columns]
    df.columns = [c.replace("photoperiod_lag", "photoperiod_lag_") for c in df.columns]
    return df


def coast_map(model, predictors, files, date):
    """Lag-0 predictors and the event probability of one date."""
    lags = model_lags(predictors)
    surf = lagged_fields(files, [date - pd.Timedelta(days=lag) for lag in lags])
    df = predictor_table(surf, lags)
    X = df[predictors].dropna()
    prob = pd.Series(model.predict_proba(X)[:, 1], index=X.index).reindex(df.index)
    out = surf.isel(time=0).drop_vars(["u_eastward", "v_northward", "depth"])
    out = out.assign_coords(time=date)
    prob = prob.unstack("X")
    out[f"{TOXIN}_prob"] = xr.DataArray(prob.to_numpy(), dims=("Y", "X"),
                                        coords={"Y": prob.index, "X": prob.columns})
    out.attrs = {
        "title": f"{TOXIN} event probability and Norkyst predictors (lag 0)",
        "summary": ("Event probability of the toxin ML model and its lag-0 predictors "
                    "(SST, SSS, N2, flow speed, photoperiod) from the Norkyst hindcast."),
        "source": f"Norkyst hindcast (MET Norway) and {TOXIN} {STRATEGY} lead {LEAD} model",
        "time_coverage_start": f"{date:%Y-%m-%d}",
        "time_coverage_end": f"{date:%Y-%m-%d}",
        "Conventions": "CF-1.8, ACDD-1.3",
        "license": "https://spdx.org/licenses/CC-BY-4.0 (CC-BY-4.0)",
    }
    return out


def main():
    """Maps of all coast_map_dates (existing files are kept)."""
    os.makedirs(NC_DIR, exist_ok=True)
    with open(os.path.join(model_dir(TOXIN, STRATEGY, LEAD), "model.pkl"), "rb") as f:
        model = pickle.load(f)
    predictors = CONFIG[STRATEGY][LEAD]
    files = hindcast_files(NORKYST_DIR)
    for date in pd.to_datetime(UC["coast_map_dates"]):
        out_file = os.path.join(NC_DIR, f"{TOXIN}_{STRATEGY}_{LEAD}_{date:%Y-%m-%d}.nc")
        if os.path.exists(out_file):
            print(f"Exists, skipped: {out_file}")
            continue
        coast_map(model, predictors, files, date).to_netcdf(out_file, engine="h5netcdf")
        print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
