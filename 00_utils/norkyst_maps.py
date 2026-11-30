"""
Norkyst predictor fields and toxin probability maps on the Norkyst grid.

The predictors are computed as at the stations (02_preprocess/01_get_local_envdata.py):
- daily mean of the hourly fields in the upper layer (0 to norkyst_max_depth_m);
- SST, SSS: surface (depth 0) temperature and salinity;
- FS: surface flow speed sqrt(u^2 + v^2);
- N2: mean over the upper layer of the buoyancy frequency from the density profile;
- photoperiod: day length (h) at each grid cell;
each at the lags (days before the target date) used by the model.

For the zoom areas, the fields are read from the MET Norway THREDDS server
(OPeNDAP, ExperimentConfig.json -> norkyst_opendap_url) for a sub-area only, and
the daily means are cached as NetCDF, so maps can be redrawn without downloading again.
"""
import os
import re
import time
import numpy as np
import pandas as pd
import xarray as xr
import seawater as sw
from paths import CONFIG
from photoperiod import compute_photoperiod

DAP_URL = CONFIG["norkyst_opendap_url"]
MAX_DEPTH = CONFIG["preprocessing"]["norkyst_max_depth_m"]
GRAVITY = 9.81  # m s-2
VARS = ["temperature", "salinity", "u_eastward", "v_northward"]


def model_lags(predictors):
    """Lags (days) of the Norkyst predictors of a model, e.g. [0, 7, 14, 21] for lead 0."""
    return sorted({int(m.group(1)) for p in predictors
                   for m in [re.match(r"temperature_lag(\d+)$", p)] if m})


def buoyancy_frequency(salinity, temperature, depth, axis):
    """N2 profile (s-2) from salinity, temperature and depth (positive down) along `axis`."""
    density = sw.dens(salinity, temperature, depth)
    drho_dz = np.gradient(density, -np.asarray(depth).ravel(), axis=axis)
    return -(GRAVITY / density) * drho_dz


def grid_box(extent, cache_file, margin=(0.3, 0.15)):
    """
    Y/X index slices of the Norkyst grid that cover extent = [lon0, lon1, lat0, lat1]
    (plus a margin in degrees). The grid lat/lon is cached in cache_file (npz).
    """
    if os.path.exists(cache_file):
        grid = np.load(cache_file)
        lat, lon = grid["lat"], grid["lon"]
    else:
        ds = xr.open_dataset(DAP_URL.format(date=pd.Timestamp("2024-01-01")))
        lat, lon = ds["lat"].values, ds["lon"].values
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez_compressed(cache_file, lat=lat, lon=lon)
    inside = ((lon >= extent[0] - margin[0]) & (lon <= extent[1] + margin[0])
              & (lat >= extent[2] - margin[1]) & (lat <= extent[3] + margin[1]))
    iy, ix = np.where(inside)
    return slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)


def daily_mean(day, box, cache_dir, region, retries=4):
    """
    Daily mean (upper layer) of temperature, salinity, u and v in a sub-area, cached.

    :param box: (Y slice, X slice) from grid_box()
    """
    day = pd.Timestamp(day)
    out = os.path.join(cache_dir, f"{region}_{day:%Y%m%d}.nc")
    if os.path.exists(out):
        return xr.open_dataset(out).load()
    for attempt in range(retries):
        try:
            ds = xr.open_dataset(DAP_URL.format(date=day))
            ds = ds[VARS + ["lat", "lon"]].isel(Y=box[0], X=box[1])
            ds = ds.sel(depth=slice(0, MAX_DEPTH)).load().mean("time", keep_attrs=True)
            ds = ds.assign_coords(date=day)
            os.makedirs(cache_dir, exist_ok=True)
            ds.to_netcdf(out + ".part")
            os.replace(out + ".part", out)
            return ds
        except (OSError, RuntimeError):  # network/OPeNDAP errors: retry with back-off
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    return None


def lag_features(ds_day, date_lag):
    """SST, SSS, FS, upper-layer mean N2 and photoperiod of one daily-mean field."""
    depth = ds_day.depth.values
    n2 = buoyancy_frequency(ds_day.salinity.values, ds_day.temperature.values,
                            depth[:, None, None], axis=0).mean(axis=0)
    surf = ds_day.sel(depth=0)
    lat, lon = ds_day.lat.values, ds_day.lon.values
    sea = np.isfinite(surf.temperature.values)
    phot = np.full(lat.shape, np.nan)
    phot[sea] = [compute_photoperiod(la, lo, date_lag) for la, lo in zip(lat[sea], lon[sea])]
    return {
        "temperature": surf.temperature.values,
        "salinity": surf.salinity.values,
        "n2": n2,
        "flowspeed": np.sqrt(surf.u_eastward.values ** 2 + surf.v_northward.values ** 2),
        "photoperiod": phot,
    }


def table_from_features(feats):
    """
    Predictor table (one row per grid cell) from the features of each lag.

    :param feats: dict {lag in days: output of lag_features() for that day}
    :return: DataFrame with columns <var>_lag<L> and photoperiod_lag_<L>, and the grid shape
    """
    cols = {}
    for lag, feat in feats.items():
        for var, arr in feat.items():
            name = f"photoperiod_lag_{lag}" if var == "photoperiod" else f"{var}_lag{lag}"
            cols[name] = arr.ravel()
    shape = next(iter(feats.values()))["temperature"].shape
    return pd.DataFrame(cols), shape


def probability_map(model, predictors, table, shape):
    """Event probability for every cell with complete predictors (NaN elsewhere)."""
    X = table[predictors]
    ok = X.notna().all(axis=1).values
    prob = np.full(len(X), np.nan)
    prob[ok] = model.predict_proba(X[ok])[:, 1]
    return prob.reshape(shape)
