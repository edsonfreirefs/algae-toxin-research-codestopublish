"""
Assign every monitoring station to a region block (ExperimentConfig.json ->
spatial -> region_blocks), for the spatial block validation.

A station is assigned by its median position, so all samples of a station are
always in the same block. This avoids leakage between training and test sets
through samples from the same station. Stations without coordinates get no
block and are not used in the spatial test.

Output: 00_data/region_blocks.csv, 00_figures/spatial/region_blocks_map.png
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import DATA_DIR, SPATIAL_FIG_DIR  # noqa: E402
from spatial import CONFIG, SP, all_predictors  # noqa: E402

# 0 INPUT
BLOCKS = SP["region_blocks"]
os.makedirs(SPATIAL_FIG_DIR, exist_ok=True)


def assign_block(lat, lon):
    for block in BLOCKS:
        if lat < block.get("lat_max", np.inf) and lon >= block.get("lon_min", -np.inf):
            return block["name"]
    return np.nan


# 1 STATION POSITIONS (raw monitoring data after spatial QC)
raw = pd.read_csv(os.path.join(DATA_DIR, "toxins_spatialqcapplied.csv"),
                  usecols=["location", "lat", "lon"])
coords = raw.groupby("location")[["lat", "lon"]].median()

# samples per station in the modelling table (complete predictors of all models)
df = pd.read_csv(os.path.join(DATA_DIR, "train_test.csv"))
df = df[~df.duplicated()]
complete = df[["DSP", "PSP"] + all_predictors()].notna().all(axis=1)
stations = pd.DataFrame({
    "n_samples": df.groupby("location").size(),
    "n_common": df[complete].groupby("location").size(),
    "n_DSP_events": (df["DSP"] >= CONFIG["DSP_th"]).groupby(df["location"]).sum(),
    "n_PSP_events": (df["PSP"] >= CONFIG["PSP_th"]).groupby(df["location"]).sum(),
}).fillna(0).astype(int)
stations = stations.join(coords, how="left")

# 2 ASSIGN BLOCKS
no_coords = stations["lat"].isna() | stations["lon"].isna()
if no_coords.any():
    print("Stations without coordinates (no block):", stations.index[no_coords].tolist())
stations = stations[~no_coords].copy()
stations["block"] = [assign_block(la, lo) for la, lo in zip(stations.lat, stations.lon)]
stations.index.name = "location"
stations = stations.reset_index()[["location", "lat", "lon", "block", "n_samples", "n_common",
                                   "n_DSP_events", "n_PSP_events"]]
stations.to_csv(os.path.join(DATA_DIR, "region_blocks.csv"), index=False)

summary = stations.groupby("block").agg(stations=("location", "size"),
                                        samples=("n_samples", "sum"),
                                        common=("n_common", "sum"),
                                        DSP_events=("n_DSP_events", "sum"),
                                        PSP_events=("n_PSP_events", "sum"))
print(summary.to_string())

# 3 MAP
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    fig = plt.figure(figsize=(6, 8))
    ax = plt.axes(projection=ccrs.LambertConformal(central_longitude=13, central_latitude=64))
    ax.set_extent([3.5, 22, 57.5, 71], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#eeeeee")
    ax.coastlines(resolution="50m", linewidth=0.5)
    kw = {"transform": ccrs.PlateCarree()}
except ImportError:
    fig, ax = plt.subplots(figsize=(6, 8))
    kw = {}
colors = plt.get_cmap("tab10")
for i, block in enumerate(BLOCKS):
    sub = stations[stations.block == block["name"]]
    ax.scatter(sub.lon, sub.lat, s=8 + sub.n_samples / 2, alpha=0.8, color=colors(i),
               edgecolor="k", linewidth=0.3,
               label=f"{block['name']} ({len(sub)} st., {sub.n_samples.sum()} samples)", **kw)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Region blocks (marker size = number of samples)")
plt.tight_layout()
fig.savefig(os.path.join(SPATIAL_FIG_DIR, "region_blocks_map.png"), dpi=150)
plt.close(fig)
