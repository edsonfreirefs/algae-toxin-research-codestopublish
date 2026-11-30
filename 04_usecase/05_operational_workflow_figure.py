"""
Operational workflow of the two forecast approaches (schematic figure).

Columns: 1 data sources -> 2 predictors -> 3 forecast models -> 4 operational outputs.
Lanes:   A Norkyst (ocean model only; runs on every Norkyst grid cell -> coast-wide maps)
         B Norkyst+NFSA (adds the monitoring data; runs at the sampling stations).

The thumbnails are drawn from the project data:
- Norkyst SST and the coast-wide DST probability: map of 04_usecase/03_usecase_maps.py;
- monitoring stations and the use-case station series: 00_data;
- zoomed probability: monthly map of 04_zoom_probability_maps.py (last zoom month);
- station forecast: 00_data/usecase_lyngenfjord_probabilities.csv (02_ts_demo.py);
- skill (AUC): 00_stats/all_stats.csv.

Output: 00_figures/operational_workflow.png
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, DATA_DIR, FIG_DIR, NC_DIR, RAW_FILE, STATS_DIR, ZOOM_DIR  # noqa: E402
from stations import station_table  # noqa: E402

UC = CONFIG["usecase"]
ZOOM = UC["zoom"]
MAP_FILE = os.path.join(NC_DIR, f"{UC['map_toxin']}_{UC['map_strategy']}_{UC['map_lead']}_"
                                f"{UC['coast_map_dates'][0]}.nc")
ZOOM_FILE = os.path.join(ZOOM_DIR, "prob", f"lyngenfjord_{ZOOM['strategy']}_{ZOOM['lead']}_"
                                           f"{ZOOM['year']}-{ZOOM['months'][-1]:02d}.nc")
PROB_FILE = os.path.join(DATA_DIR, "usecase_lyngenfjord_probabilities.csv")  # 02_ts_demo.py
OUT_FILE = os.path.join(FIG_DIR, "operational_workflow.png")
STATION, STATION_LABEL, YEAR = UC["station"], UC["station_label"], UC["example_year"]
COAST_EXTENT = [3.0, 31.5, 57.6, 71.4]
ZOOM_EXTENT = ZOOM["regions"]["lyngenfjord"]["extent"]

FS = 15
C_OCEAN = "#1f77b4"      # Norkyst / model A
C_NFSA = "#e8710a"       # monitoring / model B
C_DATA_BG = {"ocean": "#e8f1fa", "nfsa": "#fdf0e3"}
C_TEXT = "#222222"
C_MUTED = "#555555"
PC = ccrs.PlateCarree()
LAND = cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="#e6e2d8",
                                    edgecolor="#777777", linewidth=0.3)
# columns (x0, x1) and lanes (y0, y1), in figure fractions
COLS = [(0.012, 0.207), (0.235, 0.425), (0.466, 0.668), (0.696, 0.988)]
TITLES = ["Data sources", "Predictors", "Forecast models", "Operational outputs"]
LANE_A, LANE_B = (0.505, 0.885), (0.085, 0.465)


class Canvas:
    """Figure with a background axes in figure fractions, and drawing helpers."""

    def __init__(self):
        plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans"})
        self.fig = plt.figure(figsize=(16, 9.6))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set_xlim(0, 1)
        self.bg.set_ylim(0, 1)
        self.bg.axis("off")

    def box(self, x, y, w, h, fc, ec, *, lw=1.6, rounding=0.012, z=1):
        """Rounded rectangle."""
        self.bg.add_patch(FancyBboxPatch((x, y), w, h,
                                         boxstyle=f"round,pad=0,rounding_size={rounding}",
                                         fc=fc, ec=ec, lw=lw, zorder=z,
                                         transform=self.bg.transAxes))

    def text(self, x, y, s, *, size=FS, color=C_TEXT, weight="normal", ha="left", va="top",
             **kw):
        """Text in figure fractions."""
        self.bg.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va,
                     transform=self.bg.transAxes, zorder=5, **kw)

    def line(self, xs, ys, color, **kw):
        """Line in figure fractions."""
        self.bg.plot(xs, ys, color=color, transform=self.bg.transAxes, **kw)

    def arrow(self, start, end, color, lw=3):
        """Straight arrow from start (x, y) to end (x, y)."""
        self.bg.add_patch(FancyArrowPatch(start, end, transform=self.bg.transAxes,
                                          arrowstyle="-|>,head_length=0.9,head_width=0.5",
                                          connectionstyle="arc3,rad=0.0", color=color, lw=lw,
                                          zorder=0, shrinkA=0, shrinkB=0, mutation_scale=14))

    def map_axes(self, rect, extent, center=(15, 65)):
        """Small map axes (Lambert conformal)."""
        ax = self.fig.add_axes(rect, projection=ccrs.LambertConformal(
            central_longitude=center[0], central_latitude=center[1]))
        ax.set_extent(extent, crs=PC)
        ax.set_facecolor("#f4f4f4")
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
        return ax

    def badge(self, x, y, label, value, color):
        """Small skill tag: label on colour, value on white."""
        w1, w2, h = 0.052, 0.068, 0.036
        self.box(x, y, w1, h, color, color, lw=1, rounding=0.006, z=3)
        self.box(x + w1, y, w2, h, "white", color, lw=1, rounding=0.006, z=3)
        self.text(x + w1 / 2, y + h / 2, label, size=FS - 3, color="white", weight="bold",
                  ha="center", va="center")
        self.text(x + w1 + w2 / 2, y + h / 2, value, size=FS - 3, ha="center", va="center")

    def lane_box(self, col, lane, title, subtitle, *, color, fc="white", sub_size=FS - 2):
        """Box of one column and lane with its title; returns (x0, x1, y0, y1)."""
        (x0, x1), (y0, y1) = COLS[col], lane
        self.box(x0, y0, x1 - x0, y1 - y0, fc, color)
        self.text(x0 + 0.012, y1 - 0.012, title, size=FS + 1, weight="bold", color=color)
        self.text(x0 + 0.012, y1 - 0.048, subtitle, size=sub_size, color=C_MUTED)
        return x0, x1, y0, y1


def skill(stats, toxin, strategy, col):
    """Range of a statistic over the leads (one value if they agree to 0.005)."""
    v = stats[(stats.toxin == toxin) & (stats.strategy == strategy)][col]
    return f"{v.min():.2f}–{v.max():.2f}" if v.max() - v.min() >= 0.005 else f"{v.mean():.2f}"


def draw_headers(cv):
    """Numbered column titles."""
    for i, ((x0, _), title) in enumerate(zip(COLS, TITLES)):
        cv.bg.add_patch(Circle((x0 + 0.016, 0.948), 0.016, transform=cv.bg.transAxes,
                               fc="#333333", ec="none", zorder=3))
        cv.text(x0 + 0.016, 0.948, str(i + 1), color="white", weight="bold", ha="center",
                va="center")
        cv.text(x0 + 0.040, 0.948, title, size=FS + 4, weight="bold", va="center")


def draw_data_sources(cv, ds, ts):
    """Column 1: Norkyst and NFSA monitoring."""
    x0, _, y0, _ = cv.lane_box(0, LANE_A, "Norkyst ocean model", "MET Norway, THREDDS",
                               color=C_OCEAN, fc=C_DATA_BG["ocean"], sub_size=FS - 3)
    for k in (2, 1):  # stacked layers behind the map: variables and time steps
        cv.box(x0 + 0.012 + 0.006 * k, y0 + 0.118 + 0.009 * k, 0.118, 0.17, "white", "#9bbbd8",
               lw=1, rounding=0.004, z=1)
    ax = cv.map_axes([x0 + 0.012, y0 + 0.118, 0.118, 0.17], COAST_EXTENT)
    ax.pcolormesh(ds.lon, ds.lat, ds.temperature, cmap="RdYlBu_r", transform=PC,
                  shading="auto", rasterized=True, vmin=6, vmax=18)
    ax.add_feature(LAND)
    cv.text(x0 + 0.012, y0 + 0.098, "800 m, hourly, 0–25 m:\nT, S and currents, whole coast",
            size=FS - 2, linespacing=1.15)

    x0, _, y0, _ = cv.lane_box(0, LANE_B, "NFSA monitoring", "Norwegian Food Safety Authority",
                               color=C_NFSA, fc=C_DATA_BG["nfsa"], sub_size=FS - 3)
    stations = station_table()
    ax = cv.map_axes([x0 + 0.012, y0 + 0.118, 0.08, 0.17], [4, 31, 57.8, 71.3])
    ax.add_feature(LAND)
    ax.scatter(stations.lon, stations.lat, s=7, c="k", transform=PC, zorder=3)
    axs = cv.fig.add_axes([x0 + 0.103, y0 + 0.205, 0.08, 0.083])
    d = ts[["date", "D. acuminata"]].dropna()
    axs.fill_between(d.date, d["D. acuminata"], color="#2ca02c", alpha=0.35, lw=0)
    axs.plot(d.date, d["D. acuminata"], color="#2ca02c", lw=1.2)
    axs.set_title("algae", fontsize=FS - 4, pad=2, color=C_MUTED)
    axs2 = cv.fig.add_axes([x0 + 0.103, y0 + 0.118, 0.08, 0.065])
    d = ts[["date", "DSP"]].dropna()
    axs2.plot(d.date, d["DSP"], color="#1f4e79", lw=1.2, marker="o", ms=2.5)
    axs2.set_title("toxins", fontsize=FS - 4, pad=2, color=C_MUTED)
    for a in (axs, axs2):
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_edgecolor("#999999")
    cv.text(x0 + 0.012, y0 + 0.098, f"{len(stations)} sampling stations,\nweekly algae and toxins",
            size=FS - 2, linespacing=1.15)


def draw_predictors(cv):
    """Column 2: ocean predictors (with the lag timeline) and monitoring predictors."""
    x0, x1, y0, y1 = cv.lane_box(1, LANE_A, "Ocean predictors", "for every 800 m cell",
                                 color=C_OCEAN)
    items = [("SST", "surface temperature"), ("SSS", "surface salinity"),
             ("N²", "stratification, 0–25 m"), ("FS", "surface flow speed"),
             ("Phot.", "photoperiod")]
    for i, (key, value) in enumerate(items):
        yy = y1 - 0.098 - i * 0.036
        cv.text(x0 + 0.016, yy, key, size=FS - 1, weight="bold", color=C_OCEAN)
        cv.text(x0 + 0.066, yy, value, size=FS - 2)
    # lag timeline: daily means at 0, 7, 14, 21 days before the forecast date
    ty = y0 + 0.062
    tx0, tx1 = x0 + 0.025, x1 - 0.025
    cv.line([tx0, tx1], [ty, ty], "#888888", lw=1.5, zorder=3)
    for j, lab in enumerate(["−21 d", "−14 d", "−7 d", "0"]):
        xx = tx0 + j * (tx1 - tx0) / 3
        cv.line(xx, ty, C_OCEAN, marker="o", ms=9, zorder=4)
        cv.text(xx, ty - 0.014, lab, size=FS - 3, ha="center", color=C_MUTED)
    cv.text((tx0 + tx1) / 2, ty + 0.032, "4 lags → 20 predictors", size=FS - 3, ha="center",
            va="bottom")

    x0, _, _, y1 = cv.lane_box(1, LANE_B, "Monitoring predictors", "at each sampling station",
                               color=C_NFSA)
    cv.text(x0 + 0.016, y1 - 0.098, "Algae counts, last 4 weeks", size=FS - 2, weight="bold")
    cv.text(x0 + 0.016, y1 - 0.130, "$D.\\ acuminata$, $D.\\ acuta$,\n$D.\\ norvegica$,\n"
            "$Alexandrium$ spp.,\n$A.\\ tamarense$", size=FS - 2, linespacing=1.2)
    cv.text(x0 + 0.016, y1 - 0.268, "Last toxin measurement", size=FS - 2, weight="bold")
    cv.text(x0 + 0.016, y1 - 0.300, "DST and PST", size=FS - 2)


def draw_trees(cv, x, y, color):
    """Three small decision-tree glyphs (gradient-boosted trees)."""
    for t in range(3):
        bx = x + t * 0.03
        nodes = [(bx, y), (bx - 0.009, y - 0.03), (bx + 0.009, y - 0.03),
                 (bx - 0.014, y - 0.058), (bx - 0.004, y - 0.058)]
        for a, b in [(0, 1), (0, 2), (1, 3), (1, 4)]:
            cv.line([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color, lw=1.4,
                    zorder=3)
        for nx, ny in nodes:
            cv.line(nx, ny, color, marker="o", ms=6, mec="white", mew=0.8, zorder=4)


def draw_models(cv, stats):
    """Column 3: the two model families with their AUC."""
    x0, x1 = COLS[2]
    for (y0, y1), color, name, strat, where in [
            (LANE_A, C_OCEAN, "Model A · Norkyst", "norkyst", "anywhere in the\nNorkyst domain"),
            (LANE_B, C_NFSA, "Model B · Norkyst+NFSA", "nfsa", "at the sampling\nstations")]:
        cv.box(x0, y0, x1 - x0, y1 - y0, "white", color, lw=2.4)
        cv.box(x0, y1 - 0.06, x1 - x0, 0.06, color, color, lw=2.4)
        cv.text(x0 + 0.012, y1 - 0.03, name, size=FS - 1, weight="bold", color="white",
                va="center")
        draw_trees(cv, x0 + 0.03, y1 - 0.085, color)
        cv.text(x0 + 0.115, y1 - 0.078, "XGBoost\nclassifiers", size=FS - 2, weight="bold",
                linespacing=1.15)
        cv.text(x0 + 0.012, y1 - 0.165, f"1 per toxin × lead\nlead 0, 1, 2 weeks\nruns {where}",
                size=FS - 2, linespacing=1.25)
        for r, tox in enumerate(["DSP", "PSP"]):
            yb = y0 + 0.058 - r * 0.044
            cv.text(x0 + 0.012, yb + 0.018, tox.replace("SP", "ST"), size=FS - 2, weight="bold",
                    va="center", color=color)
            cv.badge(x0 + 0.052, yb, "AUC", skill(stats, tox, strat, "AUC"), color)


def draw_maps_output(cv, ds):
    """Column 4, lane A: coast-wide map with the zoom."""
    x0, _, y0, y1 = cv.lane_box(3, LANE_A, "Coast-wide risk maps",
                                "daily detection probability for every 800 m cell",
                                color=C_OCEAN)
    cv.text(x0 + 0.012, y1 - 0.078, "NetCDF · GeoTIFF · animations", size=FS - 3)
    ax = cv.map_axes([x0 + 0.012, y0 + 0.05, 0.115, 0.215], COAST_EXTENT)
    mesh = ax.pcolormesh(ds.lon, ds.lat, ds.DSP_prob * 100, cmap="turbo", vmin=0, vmax=100,
                         transform=PC, shading="auto", rasterized=True)
    ax.add_feature(LAND)
    lon0, lon1, lat0, lat1 = ZOOM_EXTENT
    ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color="k", lw=1.2,
            transform=PC, zorder=5)
    dz = xr.open_dataset(ZOOM_FILE)
    axz = cv.map_axes([x0 + 0.145, y0 + 0.105, 0.135, 0.16], ZOOM_EXTENT,
                      center=(np.mean(ZOOM_EXTENT[:2]), np.mean(ZOOM_EXTENT[2:])))
    axz.pcolormesh(dz.lon, dz.lat, dz.DSP_prob * 100, cmap="turbo", vmin=0, vmax=100,
                   transform=PC, shading="auto", rasterized=True)
    axz.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m", facecolor="#e6e2d8",
                                                 edgecolor="#777777", linewidth=0.3))
    cv.text(x0 + 0.145, y0 + 0.268, f"zoom: {STATION_LABEL}", size=FS - 4, color=C_MUTED,
            va="bottom")
    cbar = cv.fig.colorbar(mesh, cax=cv.fig.add_axes([x0 + 0.145, y0 + 0.07, 0.135, 0.012]),
                           orientation="horizontal")
    cbar.set_ticks([0, 50, 100])
    cbar.ax.tick_params(labelsize=FS - 5, length=2, pad=1)
    cbar.set_label("DST detection probability (%)", fontsize=FS - 5, labelpad=1)


def draw_station_output(cv, ts):
    """Column 4, lane B: DST station forecast of the use-case station."""
    x0, x1, y0, _ = cv.lane_box(3, LANE_B, "Station forecasts",
                                "detection probability 0–2 weeks ahead", color=C_NFSA)
    df_p = pd.read_csv(PROB_FILE, parse_dates=["date"])
    df_p = df_p[(df_p.toxin == "DSP") & (df_p.date.dt.year == YEAR)]
    axt = cv.fig.add_axes([x0 + 0.052, y0 + 0.11, x1 - x0 - 0.11, 0.17])
    d = df_p[df_p.strategy == "norkyst_0"].set_index("date")["prob"].sort_index()
    d = d[~d.index.duplicated()].asfreq("D")  # gaps without Norkyst data stay empty
    axt.plot(d.index, d.values, color=C_OCEAN, lw=1.1, label="Model A (daily)")
    d = df_p[df_p.strategy == "nfsa_0"]
    axt.scatter(d.date, d.prob, s=34, color=C_NFSA, edgecolor="white", lw=0.5, zorder=3,
                label="Model B (sampling days)")
    axt.set_ylim(0, 100)
    axt.set_ylabel("Probability (%)", fontsize=FS - 4)
    axt.tick_params(labelsize=FS - 5, length=2, pad=1)
    axt.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axt.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axt.set_xlim(pd.Timestamp(f"{YEAR}-01-01"), pd.Timestamp(f"{YEAR}-12-31"))
    axt.grid(True, ls=":", alpha=0.5)
    axo = axt.twinx()
    obs = ts[["date", "DSP"]].dropna()
    det = obs["DSP"] >= CONFIG["DSP_th"]
    axo.scatter(obs.date[det], obs.DSP[det], s=28, fc="black", ec="black", zorder=4,
                label="observed, above detection")
    axo.scatter(obs.date[~det], obs.DSP[~det], s=28, fc="white", ec="black", lw=1, zorder=4,
                label="observed, below detection")
    axo.set_ylim(0, 300)
    axo.set_ylabel("DST (µg kg⁻¹)", fontsize=FS - 4)
    axo.tick_params(labelsize=FS - 5, length=2, pad=1)
    h1, l1 = axt.get_legend_handles_labels()
    h2, l2 = axo.get_legend_handles_labels()
    axt.set_title(f"{STATION_LABEL}, DST {YEAR}", fontsize=FS - 4, pad=3)
    cv.fig.legend(h1 + h2, l1 + l2, fontsize=FS - 5, loc="lower center",
                  bbox_to_anchor=((x0 + x1) / 2, y0 + 0.008), ncol=2, frameon=False,
                  handletextpad=0.3, columnspacing=1.0, labelspacing=0.3)


def draw_arrows(cv):
    """Arrows between the columns; the ocean predictors also feed model B."""
    gap = 0.004
    ya_mid, yb_mid = np.mean(LANE_A), np.mean(LANE_B)
    cv.arrow((COLS[0][1] + gap, ya_mid), (COLS[1][0] - gap, ya_mid), C_OCEAN)
    cv.arrow((COLS[0][1] + gap, yb_mid), (COLS[1][0] - gap, yb_mid), C_NFSA)
    cv.arrow((COLS[1][1] + gap, ya_mid), (COLS[2][0] - gap, ya_mid), C_OCEAN)
    # right-angled connector through the column gap, from the ocean predictors to model B
    xm = COLS[1][1] + 0.018
    ya, yb = LANE_A[0] + 0.06, LANE_B[1] - 0.12
    cv.line([COLS[1][1] + gap, xm, xm], [ya, ya, yb], C_OCEAN, lw=3, solid_joinstyle="round",
            solid_capstyle="butt", zorder=0)
    cv.arrow((xm - 0.0015, yb), (COLS[2][0] - gap, yb), C_OCEAN)
    cv.arrow((COLS[1][1] + gap, yb_mid), (COLS[2][0] - gap, yb_mid), C_NFSA)
    cv.arrow((COLS[2][1] + gap, ya_mid), (COLS[3][0] - gap, ya_mid), C_OCEAN)
    cv.arrow((COLS[2][1] + gap, yb_mid), (COLS[3][0] - gap, yb_mid), C_NFSA)


def main():
    """Build and save the figure."""
    ds = xr.open_dataset(MAP_FILE).isel(Y=slice(None, None, 3), X=slice(None, None, 3))
    raw = pd.read_csv(RAW_FILE, parse_dates=["date"])
    ts = raw[(raw.location == STATION) & (raw.date.dt.year == YEAR)].sort_values("date")
    stats = pd.read_csv(os.path.join(STATS_DIR, "all_stats.csv"))

    cv = Canvas()
    draw_headers(cv)
    draw_data_sources(cv, ds, ts)
    draw_predictors(cv)
    draw_models(cv, stats)
    draw_maps_output(cv, ds)
    draw_station_output(cv, ts)
    draw_arrows(cv)
    cv.text(0.5, 0.032,
            f"Event: toxin above detection (DST ≥ {CONFIG['DSP_th']} µg kg⁻¹, "
            f"PST ≥ {CONFIG['PSP_th']} µg STX kg⁻¹)  ·  Lead L: predictors end L weeks before "
            f"the target date  ·  Trained {CONFIG['train_years'][0]}–{CONFIG['train_years'][-1]}"
            f", tested {CONFIG['test_years'][0]}–{CONFIG['test_years'][-1]}",
            size=FS - 3, color=C_MUTED, ha="center", va="center")
    cv.fig.savefig(OUT_FILE, dpi=300)
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
