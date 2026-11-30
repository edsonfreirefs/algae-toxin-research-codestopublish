"""
Study region figure (portrait): six maps in 2 rows x 3 columns, filled row by row,
then two time series over the full width.

(a)     the Norwegian coast and adjacent seas, the Norkyst domain, the toxin
        monitoring stations and the use-case station (star);
(b)-(f) the Norkyst predictors on one day: SST, SSS, N2 (upper-layer mean), flow
        speed (FS) and photoperiod. MAP_AREA = "coast" shows the whole coast;
        MAP_AREA = "zoom" shows the use-case area (Lyngenfjord zoom) instead;
(g)-(h) algae and toxins at the use-case station in the example year; filled
        markers: above detection (event), open markers: below detection.

Settings: ExperimentConfig.json -> usecase (station, example_year, coast_map_dates).
Input: the coast-wide map of the first coast_map_dates day, made by
04_usecase/03_usecase_maps.py (run that script first).
Output: 00_figures/study_region.png
"""
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, NC_DIR, RAW_FILE  # noqa: E402
from stations import station_table  # noqa: E402

UC = CONFIG["usecase"]
STATION, STATION_LABEL, YEAR = UC["station"], UC["station_label"], UC["example_year"]
MAP_DATE = UC["coast_map_dates"][0]
MAP_FILE = os.path.join(NC_DIR, f"{UC['map_toxin']}_{UC['map_strategy']}_{UC['map_lead']}_"
                                f"{MAP_DATE}.nc")
MAP_AREA = "coast"      # Norkyst maps: "coast" (whole coast) or "zoom" (use-case area)
ZOOM_EXTENT = CONFIG["usecase"]["zoom"]["regions"]["lyngenfjord"]["extent"]
OVERVIEW_EXTENT = [0.5, 33.5, 56.3, 72.3]  # lon_min, lon_max, lat_min, lat_max
COAST_EXTENT = [3.0, 31.5, 57.6, 71.4]
COAST_STRIDE = 2        # plot every 2nd Norkyst cell on the whole-coast maps
OUT_FILE = os.path.join(FIG_DIR, "study_region.png")

ALGAE = {  # column: label (algae predictors of the Norkyst+NFSA models)
    "D. acuminata": "$D.\\ acuminata$",
    "D. acuta": "$D.\\ acuta$",
    "D. norvegica": "$D.\\ norvegica$",
    "Alexandrium sp.": "$Alexandrium$ spp.",
    "Alexandrium tamarense": "$A.\\ tamarense$",
}
TOXINS = {"DSP": "DST (µg kg$^{-1}$)", "PSP": "PST (µg STX kg$^{-1}$)"}
TOXIN_COLORS = {"DSP": "#1f77b4", "PSP": "#d62728"}
NORKYST_PANELS = [  # variable, title, colorbar label, colormap, scale
    ("temperature", "(b) SST", "SST (°C)", "RdYlBu_r", None),
    ("salinity", "(c) SSS", "SSS (psu)", "viridis", None),
    ("n2", "(d) N$^{2}$ (0–25 m)", "N$^{2}$ (s$^{-2}$)", "magma", "log"),
    ("flowspeed", "(e) FS", "FS (m s$^{-1}$)", "cividis", None),
    ("photoperiod", "(f) Photoperiod", "Photoperiod (h)", "plasma", None),
]
FS = 20  # base font size (pt): about 10 pt when the figure is printed at A4 width
PC = ccrs.PlateCarree()
LAND = cfeature.NaturalEarthFeature("physical", "land", "10m", facecolor="#e6e2d8",
                                    edgecolor="#555555", linewidth=0.5)


def panel_label(ax, text):
    """Panel letter and title inside the top-left corner of the axes."""
    ax.text(0.015, 0.975, text, transform=ax.transAxes, ha="left", va="top", fontsize=FS + 0.5,
            weight="bold", zorder=10,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.85})


def add_gridlines(ax, xlocs, ylocs, left=True):
    """Lat/lon grid lines, labelled on the left only."""
    grid = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, lw=0.5,
                        color="grey", alpha=0.5, xlocs=xlocs, ylocs=ylocs)
    grid.rotate_labels = False
    grid.right_labels = grid.bottom_labels = grid.top_labels = False
    grid.left_labels = left
    grid.xlabel_style = grid.ylabel_style = {"size": FS - 3}


def read_maps():
    """Norkyst map of MAP_DATE (subset for plotting), its domain outline and projection."""
    ds = xr.open_dataset(MAP_FILE)
    lat, lon = ds["lat"].values, ds["lon"].values
    outline = (np.concatenate([lon[0, :], lon[:, -1], lon[-1, ::-1], lon[::-1, 0]]),
               np.concatenate([lat[0, :], lat[:, -1], lat[-1, ::-1], lat[::-1, 0]]))
    if MAP_AREA == "zoom":
        # the zoom box (plus a margin) only, to keep plotting light
        box = ((lon > ZOOM_EXTENT[0] - 1) & (lon < ZOOM_EXTENT[1] + 1)
               & (lat > ZOOM_EXTENT[2] - 0.5) & (lat < ZOOM_EXTENT[3] + 0.5))
        iy, ix = np.where(box)
        ds_map = ds.isel(Y=slice(iy.min(), iy.max() + 1), X=slice(ix.min(), ix.max() + 1))
        proj = ccrs.LambertConformal(central_longitude=np.mean(ZOOM_EXTENT[:2]),
                                     central_latitude=np.mean(ZOOM_EXTENT[2:]))
    else:
        # whole coast: every COAST_STRIDE-th grid cell is enough at this panel size
        ds_map = ds.isel(Y=slice(None, None, COAST_STRIDE), X=slice(None, None, COAST_STRIDE))
        proj = ccrs.LambertConformal(central_longitude=15, central_latitude=65)
    # photoperiod is defined on land too: keep only the ocean cells
    ds_map["photoperiod"] = ds_map["photoperiod"].where(np.isfinite(ds_map["temperature"]))
    return ds_map, outline, proj


def draw_overview(fig, slot, stations, outline):
    """(a) Study region: coast, Norkyst domain, stations and the use-case station."""
    ax = fig.add_subplot(slot, projection=ccrs.LambertConformal(central_longitude=15,
                                                                 central_latitude=65))
    ax.set_extent(OVERVIEW_EXTENT, crs=PC)
    ax.set_facecolor("#dbe9f4")
    ax.add_feature(LAND)
    ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land",
                                                "10m", facecolor="none", edgecolor="#333333"),
                   linewidth=1.2, zorder=3)
    ax.plot(*outline, color="#1f4e79", lw=1.6, ls="--", transform=PC, label="Norkyst domain")
    station = stations.set_index("location").loc[STATION]
    others = stations[stations.location != STATION]
    ax.scatter(others.lon, others.lat, s=40, c="k", edgecolor="w", lw=0.6, zorder=4,
               transform=PC, label=f"Toxin stations ({len(stations)})")
    ax.scatter(station.lon, station.lat, s=550, marker="*", c="#d62728", edgecolor="k",
               lw=0.9, zorder=5, transform=PC, label=STATION_LABEL)
    if MAP_AREA == "zoom":
        x0, x1, y0, y1 = ZOOM_EXTENT
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#d62728", lw=1,
                transform=PC, zorder=5, label="Area of panels (b)–(f)")
    for name, lon, lat in [("North\nSea", 3.2, 58.2), ("Norwegian\nSea", 4.0, 66.0),
                           ("Barents\nSea", 31.0, 70.6), ("NORWAY", 9.4, 61.2)]:
        country = name.isupper()
        ax.text(lon, lat, name, transform=PC, ha="center", va="center",
                fontsize=FS - 7 if country else FS - 3,
                style="normal" if country else "italic", weight="bold" if country else "normal",
                color="#444444" if country else "#1f4e79", linespacing=0.95, zorder=6)
    add_gridlines(ax, range(-10, 50, 10), range(56, 76, 4))
    panel_label(ax, "(a) Study region")
    # invisible colorbar so that (a) has the same size and alignment as the Norkyst maps
    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(), ax=ax, orientation="vertical",
                        pad=0.02, fraction=0.045, aspect=25)
    cbar.ax.set_visible(False)
    ax.legend(loc="lower right", fontsize=FS - 4, frameon=True, framealpha=0.9,
              handletextpad=0.3, borderpad=0.3, labelspacing=0.25, handlelength=1.5)


def draw_norkyst_map(fig, slot, ds_map, proj, panel, column):
    """One Norkyst predictor map (colour range: 2nd-98th percentile)."""
    var, title, cb_label, cmap, scale = panel
    ax = fig.add_subplot(slot, projection=proj)
    ax.set_extent(ZOOM_EXTENT if MAP_AREA == "zoom" else COAST_EXTENT, crs=PC)
    ax.set_facecolor("#f0f0f0")  # sea outside the Norkyst domain
    vals = ds_map[var].values[np.isfinite(ds_map[var].values)]
    if scale == "log":
        norm = mcolors.LogNorm(*np.nanpercentile(vals[vals > 0], [2, 98]))
    else:
        norm = mcolors.Normalize(*np.nanpercentile(vals, [2, 98]))
    mesh = ax.pcolormesh(ds_map.lon, ds_map.lat, ds_map[var], cmap=cmap, norm=norm,
                         transform=PC, shading="auto", rasterized=True)
    ax.add_feature(LAND, zorder=2)
    if MAP_AREA == "zoom":
        add_gridlines(ax, range(18, 24), np.arange(69, 71, 0.5), left=column == 0)
    else:
        add_gridlines(ax, range(0, 40, 10), range(56, 74, 4), left=column == 0)
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02, fraction=0.045,
                        aspect=25, extend="both")
    cbar.set_label(cb_label, fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 1)
    if scale is None:
        cbar.locator = mticker.MaxNLocator(5)
        cbar.update_ticks()
    panel_label(ax, title)
    ax.text(0.98, 0.02, f"Norkyst, {pd.Timestamp(MAP_DATE):%d %b %Y}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FS - 4, color="#333333", zorder=10,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})


def draw_time_series(fig, slot, ts):
    """(g) algae and (h) toxins at the use-case station."""
    inner = slot.subgridspec(2, 1, hspace=0.08)
    ax_a = fig.add_subplot(inner[0])
    ax_t = fig.add_subplot(inner[1], sharex=ax_a)
    for color, (col, label) in zip(plt.get_cmap("tab10").colors, ALGAE.items()):
        d = ts[["date", col]].dropna()
        ax_a.plot(d.date, d[col], marker="o", ms=6, lw=2, color=color, label=label)
    ax_a.set_yscale("symlog", linthresh=10)
    ax_a.set_ylim(-1, 5e4)
    ax_a.set_yticks([0, 10, 100, 1000, 10000])
    ax_a.set_ylabel("Cells L$^{-1}$")
    ax_a.legend(ncol=5, loc="upper left", bbox_to_anchor=(0.0, 0.83), frameon=False,
                columnspacing=0.9, handlelength=1.4, handletextpad=0.4, fontsize=FS - 3)
    panel_label(ax_a, f"(g) Algae, {STATION_LABEL} {YEAR}")

    for tox, label in TOXINS.items():
        threshold, color = CONFIG[f"{tox}_th"], TOXIN_COLORS[tox]
        d = ts[["date", tox]].dropna()
        det = d[tox] >= threshold
        ax_t.plot(d.date, d[tox], lw=2, color=color, label=label)
        ax_t.scatter(d.date[det], d[tox][det], s=70, fc=color, ec=color, zorder=3)
        ax_t.scatter(d.date[~det], d[tox][~det], s=70, fc="white", ec=color, lw=1.6, zorder=3)
        ax_t.axhline(threshold, color=color, ls="--", lw=1.4, alpha=0.8)
    ax_t.set_yscale("log")
    ax_t.set_yticks([20, 50, 100, 200, 500])
    ax_t.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_t.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_t.set_ylim(15, 15000)
    ax_t.set_ylabel("Concentration")
    handles, labels = ax_t.get_legend_handles_labels()
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="grey", mec="grey", ms=9),
                plt.Line2D([], [], ls="", marker="o", mfc="white", mec="grey", ms=9, mew=1.6),
                plt.Line2D([], [], color="grey", ls="--", lw=1.4)]
    labels += ["above detection", "below detection", "detection threshold"]
    ax_t.legend(handles, labels, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 0.83),
                frameon=False, columnspacing=0.9, handlelength=1.4, handletextpad=0.4,
                fontsize=FS - 3)
    panel_label(ax_t, f"(h) Toxins, {STATION_LABEL} {YEAR}")

    for ax in (ax_a, ax_t):
        ax.axvline(pd.Timestamp(MAP_DATE), color="grey", lw=1.4, ls=":")  # day of the maps
        ax.grid(True, ls=":", alpha=0.5)
    ax_t.set_xlim(pd.Timestamp(f"{YEAR}-02-15"), pd.Timestamp(f"{YEAR}-11-15"))
    ax_t.xaxis.set_major_locator(mdates.MonthLocator())
    ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    plt.setp(ax_a.get_xticklabels(), visible=False)


def main():
    """Build and save the figure."""
    raw = pd.read_csv(RAW_FILE, parse_dates=["date"])
    ts = raw[(raw.location == STATION) & (raw.date.dt.year == YEAR)].sort_values("date")
    ds_map, outline, proj = read_maps()

    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 1,
                         "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1})
    fig = plt.figure(figsize=(20.0, 18.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.15, 1], hspace=0.07,
                             left=0.06, right=0.94, top=0.993, bottom=0.035)
    grid = outer[0].subgridspec(2, 3, hspace=0.06, wspace=0.28)
    slots = [grid[r, c] for r in range(2) for c in range(3)]
    draw_overview(fig, slots[0], station_table(), outline)
    for k, panel in enumerate(NORKYST_PANELS):
        draw_norkyst_map(fig, slots[k + 1], ds_map, proj, panel, column=(k + 1) % 3)
    draw_time_series(fig, outer[1], ts)
    fig.savefig(OUT_FILE, dpi=300)
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
