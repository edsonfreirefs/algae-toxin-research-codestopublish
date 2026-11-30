"""
Example time series at the use-case station (ExperimentConfig.json -> usecase:
station, example_year): algae cell counts (symmetric log scale) and toxins, as two
separate figures.

Output: 00_figures/ts_algae_<station>_<year>.png, 00_figures/ts_toxins_<station>_<year>.png
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, RAW_FILE  # noqa: E402

STATION = CONFIG["usecase"]["station"]
YEAR = CONFIG["usecase"]["example_year"]
ALGAE = ["Alexandrium tamarense", "Alexandrium sp.", "D. acuminata", "D. acuta",
         "D. norvegica", "Pseudo-nitzschia sp.", "Pseudo-nitzschia seriata"]
TOXINS = ["DSP", "PSP"]
MARKERS = ["o", "s", "^", "D", "v", "<", ">"]
DPI = 300


def read_station_year():
    """Raw monitoring data of the station in the example year, sorted by date."""
    df = pd.read_csv(RAW_FILE, parse_dates=["date"])
    df = df[(df["location"] == STATION) & (df["date"].dt.year == YEAR)]
    return df.sort_values(by="date").reset_index(drop=True)


def plot_series(df, columns, palette, out_file, **style):
    """Line plot of each column against the date (one figure)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, col in enumerate(columns):
        d = df[["date", col]].dropna()
        if not d.empty:
            ax.plot(d["date"], d[col], label=col, color=palette[i], marker=MARKERS[i],
                    linewidth=1.5, **style)
    ax.set_xlim(pd.Timestamp(f"{YEAR}-01-01"), pd.Timestamp(f"{YEAR}-12-31"))
    ax.set_xlabel("Date", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return fig, ax, out_file


def save(fig, out_file):
    """Save and close a figure."""
    fig.tight_layout()
    fig.savefig(out_file, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def main():
    """Algae and toxin figures."""
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    df = read_station_year()
    tag = f"{STATION.lower()}_{YEAR}"

    # algae
    fig, ax, out = plot_series(df, ALGAE, sns.color_palette("tab10", n_colors=len(ALGAE)),
                               os.path.join(FIG_DIR, f"ts_algae_{tag}.png"),
                               markersize=5, alpha=0.85)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylabel(r"Algae Abundance ($\mathrm{cells \cdot L^{-1}}$)", fontsize=12)
    ax.legend(title="Algae Species", loc="upper left", frameon=True)
    save(fig, out)

    # toxins
    fig, ax, out = plot_series(df, TOXINS, sns.color_palette("Set1", n_colors=len(TOXINS)),
                               os.path.join(FIG_DIR, f"ts_toxins_{tag}.png"),
                               markersize=6, alpha=0.9)
    ax.set_ylabel(r"Toxin Concentration ($\mu\mathrm{g \cdot kg^{-1}}$ / "
                  r"$\mu\mathrm{gSTX \cdot kg^{-1}}$)", fontsize=12)
    ax.legend(title="Toxins", loc="upper right", frameon=True)
    save(fig, out)


if __name__ == "__main__":
    main()
