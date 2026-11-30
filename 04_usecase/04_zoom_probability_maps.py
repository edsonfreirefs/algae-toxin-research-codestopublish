"""
Zoomed toxin probability maps (Norkyst models) for the zoom areas of
ExperimentConfig.json -> usecase -> zoom (Lyngenfjord and Trondheimsfjord), in the
selected months of a reference year.

period = "month": monthly mean of the daily probability maps (every day of the month);
period = "day":   one date per month (day_of_month).

Figure: 4 rows x 4 columns
    rows 1-2: first area, PST and DST
    rows 3-4: second area, PST and DST
    columns: the months.

The Norkyst hindcast is read from MET Norway THREDDS (OPeNDAP) for each area only
(00_utils/norkyst_maps.py) and cached in <project>/zoom/norkyst; the daily and period
probability maps are cached in <project>/zoom/prob. Delete the cache to recompute.

Each station in the maps is labelled with the probability of the nearest grid cell
with a value; of stations closer than STATION_MIN_KM to each other, only the one with
most samples is labelled.

Output: 00_figures/zoom_probability_maps_<period>.png
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, ZOOM_DIR, model_dir  # noqa: E402
from stations import station_table  # noqa: E402
import norkyst_maps as nm  # noqa: E402

ZOOM = CONFIG["usecase"]["zoom"]
STRATEGY, LEAD, YEAR, PERIOD = ZOOM["strategy"], ZOOM["lead"], ZOOM["year"], ZOOM["period"]
REGIONS = {name: (r["label"], r["extent"]) for name, r in ZOOM["regions"].items()}
TOXINS = ["PSP", "DSP"]                      # row order within each area
TOXIN_LABEL = {"PSP": "PST", "DSP": "DST"}
PREDICTORS = CONFIG[STRATEGY][LEAD]
LAGS = nm.model_lags(PREDICTORS)
N_JOBS = 4                                   # parallel downloads from THREDDS
STATION_MIN_KM = 5.0                         # label one station per group closer than this
# label position (offset in points, ha, va) for stations whose labels would overlap;
# default: above right of the station
LABEL_POS = {
    "Askerholmen": (-9, 7, "right", "bottom"),            # above left
    "Skalnestangen,Inderøy": (-9, -7, "right", "top"),   # below left
    "Rundhaugen": (0, 10, "center", "bottom"),           # above
    "Levanger": (0, -11, "center", "top"),               # below
}
NORKYST_CACHE = os.path.join(ZOOM_DIR, "norkyst")
PROB_CACHE = os.path.join(ZOOM_DIR, "prob")
OUT_FILE = os.path.join(FIG_DIR, f"zoom_probability_maps_{PERIOD}.png")
FS = 20  # base font size (pt)
PC = ccrs.PlateCarree()
CMAP = plt.get_cmap("turbo")  # wide range of hues to show the variability
LAND = cfeature.NaturalEarthFeature("physical", "land", "10m", facecolor="#e6e2d8",
                                    edgecolor="#555555", linewidth=0.5)


def periods():
    """Columns of the figure: {key: list of target dates}."""
    if PERIOD == "month":
        return {f"{YEAR}-{m:02d}": list(pd.date_range(f"{YEAR}-{m:02d}-01", freq="D",
                                                      periods=pd.Period(f"{YEAR}-{m:02d}")
                                                      .days_in_month))
                for m in ZOOM["months"]}
    day = ZOOM["day_of_month"]
    return {f"{YEAR}-{m:02d}-{day:02d}": [pd.Timestamp(f"{YEAR}-{m:02d}-{day:02d}")]
            for m in ZOOM["months"]}


# 1 PROBABILITY MAPS (cached)
def prob_file(region, key):
    """Map of one period (a month: monthly mean; a date: that day)."""
    return os.path.join(PROB_CACHE, f"{region}_{STRATEGY}_{LEAD}_{key}.nc")


def daily_prob_file(region, date):
    """Probability map of one day."""
    return os.path.join(PROB_CACHE, "daily", f"{region}_{STRATEGY}_{LEAD}_{date:%Y-%m-%d}.nc")


def daily_maps(region, box, targets, models):
    """Daily probability maps of the target dates (the features of each day computed once)."""
    feats, grid = {}, None
    for n, date in enumerate(targets):
        for lag in LAGS:
            day = date - pd.Timedelta(days=lag)
            if day not in feats:
                ds_day = nm.daily_mean(day, box, NORKYST_CACHE, region)
                feats[day] = nm.lag_features(ds_day, day)
                grid = grid or (ds_day.lat.values, ds_day.lon.values)
        table, shape = nm.table_from_features(
            {lag: feats[date - pd.Timedelta(days=lag)] for lag in LAGS})
        ds_out = xr.Dataset(coords={"lat": (("Y", "X"), grid[0]), "lon": (("Y", "X"), grid[1])})
        for tox in TOXINS:
            ds_out[f"{tox}_prob"] = (("Y", "X"),
                                     nm.probability_map(models[tox], PREDICTORS, table, shape))
        ds_out.attrs = {"date": f"{date:%Y-%m-%d}", "region": region,
                        "model": f"{STRATEGY} lead {LEAD}",
                        "source": "Norkyst hindcast (MET Norway THREDDS) and toxin ML models"}
        os.makedirs(os.path.dirname(daily_prob_file(region, date)), exist_ok=True)
        ds_out.to_netcdf(daily_prob_file(region, date))
        for old in [d for d in feats if d < date - pd.Timedelta(days=max(LAGS))]:
            del feats[old]  # keep memory low
        if (n + 1) % 10 == 0:
            print(f"  {region}: {n + 1}/{len(targets)} daily maps", flush=True)


def compute_region(region, extent, models):
    """Period maps (mean of the daily maps) of one area; existing maps are kept."""
    todo = {k: dates for k, dates in periods().items() if not os.path.exists(prob_file(region, k))}
    if not todo:
        return
    box = nm.grid_box(extent, os.path.join(ZOOM_DIR, "norkyst_grid.npz"))
    targets = sorted({d for dates in todo.values() for d in dates
                      if not os.path.exists(daily_prob_file(region, d))})
    # daily Norkyst fields of every day needed (targets and their lags), in parallel
    days = sorted({d - pd.Timedelta(days=lag) for d in targets for lag in LAGS})
    print(f"{region}: {len(targets)} daily maps, {len(days)} days of Norkyst to read", flush=True)
    Parallel(n_jobs=N_JOBS)(delayed(nm.daily_mean)(day, box, NORKYST_CACHE, region)
                            for day in days)
    daily_maps(region, box, targets, models)
    for key, dates in todo.items():
        ds = xr.concat([xr.open_dataset(daily_prob_file(region, d)) for d in dates], dim="day")
        ds_mean = ds.mean("day", keep_attrs=True)
        ds_mean.attrs.update({"period": key, "n_days": len(dates),
                              "first_day": f"{dates[0]:%Y-%m-%d}",
                              "last_day": f"{dates[-1]:%Y-%m-%d}",
                              "statistic": "mean of the daily event probabilities"})
        ds_mean.attrs.pop("date", None)
        ds_mean.to_netcdf(prob_file(region, key))
        print(f"{region} {key}: map saved ({len(dates)} days)", flush=True)


# 2 FIGURE
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def stations_to_label(stations):
    """Keep one station (most samples) of every group closer than STATION_MIN_KM."""
    keep = []
    for _, row in stations.sort_values("n_samples", ascending=False).iterrows():
        if all(haversine_km(row.lat, row.lon, k.lat, k.lon) >= STATION_MIN_KM for k in keep):
            keep.append(row)
    return pd.DataFrame(keep)


def nearest_value(da, lat, lon):
    """Value of the grid cell with data nearest to (lat, lon)."""
    vals = da.values
    ok = np.isfinite(vals)
    dist = haversine_km(lat, lon, da.lat.values[ok], da.lon.values[ok])
    return vals[ok][np.argmin(dist)]


def aspect(extent):
    """Approximate height/width of the map box."""
    lat_c = np.deg2rad(np.mean(extent[2:]))
    return (extent[3] - extent[2]) / ((extent[1] - extent[0]) * np.cos(lat_c))


def draw_map(ax, ds, var, stations, labelled):
    """Probability map (%) of one toxin with the stations and their probabilities."""
    mesh = ax.pcolormesh(ds.lon, ds.lat, ds[var] * 100, cmap=CMAP, vmin=0, vmax=100,
                         transform=PC, shading="auto", rasterized=True)
    ax.add_feature(LAND, zorder=2)
    ax.scatter(stations.lon, stations.lat, s=60, c="k", edgecolor="w", lw=0.8, zorder=4,
               transform=PC)
    for _, row in labelled.iterrows():
        value = nearest_value(ds[var], row.lat, row.lon) * 100
        dx, dy, ha, va = LABEL_POS.get(row.location, (9, 7, "left", "bottom"))
        ax.annotate(f"{value:.0f}%", xy=(row.lon, row.lat),
                    xycoords=PC._as_mpl_transform(ax),  # pylint: disable=protected-access
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS - 4, weight="bold", zorder=11,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none",
                          "alpha": 0.85})
    return mesh


def make_figure():
    """Figure of all areas, toxins and periods."""
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 2,
                         "ytick.labelsize": FS - 2, "legend.fontsize": FS - 2})
    stations = station_table()
    cols = periods()
    # one group of rows (PST, DST) per area, with the area name as a title above it
    group_h = [len(TOXINS) * aspect(extent) for _, extent in REGIONS.values()]
    fig = plt.figure(figsize=(20, 20 * 0.22 * sum(group_h) + 4.0))
    outer = fig.add_gridspec(len(REGIONS), 1, height_ratios=group_h, hspace=0.2,
                             left=0.06, right=0.99, top=0.925, bottom=0.1)
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    mesh = None
    for g, (region, (label, extent)) in enumerate(REGIONS.items()):
        proj = ccrs.LambertConformal(central_longitude=np.mean(extent[:2]),
                                     central_latitude=np.mean(extent[2:]))
        st = stations[(stations.lon.between(extent[0], extent[1]))
                      & (stations.lat.between(extent[2], extent[3]))]
        labelled = stations_to_label(st)
        print(f"{label}: labelled stations: {', '.join(labelled.location)}")
        inner = outer[g].subgridspec(len(TOXINS), len(cols), hspace=0.05, wspace=0.04)
        box = outer[g].get_position(fig)
        fig.text(0.5 * (box.x0 + box.x1), box.y1 + 0.045, label, ha="center", va="bottom",
                 fontsize=FS + 4, weight="bold")
        for i, tox in enumerate(TOXINS):
            for j, key in enumerate(cols):
                ax = fig.add_subplot(inner[i, j], projection=proj)
                ax.set_extent(extent, crs=PC)
                ax.set_facecolor("#f0f0f0")
                mesh = draw_map(ax, xr.open_dataset(prob_file(region, key)), f"{tox}_prob",
                                st, labelled)
                ax.text(0.015, 0.975, f"({next(letters)})", transform=ax.transAxes, ha="left",
                        va="top", fontsize=FS, weight="bold", zorder=10,
                        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none",
                              "alpha": 0.85})
                if i == 0:
                    title = (f"{pd.Timestamp(key):%B %Y}" if PERIOD == "month"
                             else f"{pd.Timestamp(key):%d %b %Y}")
                    ax.set_title(title, fontsize=FS + 1)
                if j == 0:
                    ax.text(-0.03, 0.5, TOXIN_LABEL[tox], transform=ax.transAxes, rotation=90,
                            ha="right", va="center", fontsize=FS + 2, weight="bold")
    cbar = fig.colorbar(mesh, cax=fig.add_axes([0.3, 0.05, 0.5, 0.014]),
                        orientation="horizontal")
    cbar.set_label("Detection probability (%)", fontsize=FS)
    fig.savefig(OUT_FILE, dpi=300)
    print(f"Saved {OUT_FILE}")


def main():
    """Compute (or read cached) maps and draw the figure."""
    models = {}
    for tox in TOXINS:
        with open(os.path.join(model_dir(tox, STRATEGY, LEAD), "model.pkl"), "rb") as f:
            models[tox] = pickle.load(f)
    for region, (_, extent) in REGIONS.items():
        compute_region(region, extent, models)
    make_figure()


if __name__ == "__main__":
    main()
