"""
Operational use case at the use-case station (ExperimentConfig.json -> usecase):
lead-0 event probabilities of both approaches in the test years, with the observed
toxins.

- Norkyst: daily probabilities from the daily Norkyst series of 01_extract_ts_nordreisa.py
  (line, broken where days have no Norkyst data);
- Norkyst+NFSA: probabilities on the days with algae and past toxin data (points);
- observed toxins (right axis): filled circles above detection (event), open below.

Output: 00_figures/usecase_lyngenskjell_timeseries.png,
        00_data/usecase_lyngenfjord_probabilities.csv (used by 05_operational_workflow_figure.py)
"""
import os
import sys
import pickle
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import seaborn as sns  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, DATA_DIR, FIG_DIR, RAW_FILE, model_dir  # noqa: E402
from datasets import read_table  # noqa: E402
from photoperiod import compute_photoperiod  # noqa: E402

STATION = CONFIG["usecase"]["station"]
FIRST_YEAR, LAST_YEAR = CONFIG["usecase"]["years"]
LEAD = "0"
DAILY_FILE = os.path.join(DATA_DIR,
                          f"norkyst_{STATION.lower()}_daily_{FIRST_YEAR}_{LAST_YEAR}.csv")
PROB_FILE = os.path.join(DATA_DIR, "usecase_lyngenfjord_probabilities.csv")
OUT_FILE = os.path.join(FIG_DIR, "usecase_lyngenskjell_timeseries.png")
STRATEGY_STYLE = {"norkyst": ("Norkyst", "#1f77b4"), "nfsa": ("Norkyst+NFSA", "#ff7f0e")}
TOXIN_UNITS = {"DSP": "DST ($μg.kg^{-1}$)", "PSP": "PST ($μgSTX.kg^{-1}$)"}


def station_position():
    """Position (lat, lon) of the station in the raw monitoring data."""
    df = pd.read_csv(RAW_FILE)
    df = df[df["location"] == STATION].dropna(subset=["lat", "lon"])
    return float(df["lat"].iloc[0]), float(df["lon"].iloc[0])


def read_daily_norkyst():
    """Daily Norkyst predictors with the photoperiod at every lag."""
    df = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    lat, lon = station_position()
    for lag in CONFIG["preprocessing"]["ocean_lags_days"]:
        col = f"photoperiod_lag_{lag}"
        if col not in df.columns:
            df[col] = [compute_photoperiod(lat, lon, d - pd.Timedelta(days=lag))
                       for d in df["date"]]
    return df


def read_monitoring(file_name):
    """Lagged algae or toxin table of the station (02_preprocess)."""
    df = pd.read_csv(os.path.join(DATA_DIR, file_name), parse_dates=["date"])
    return df[df["location"] == STATION].drop(columns=["location"])


def predict(toxin, strategy, df):
    """Lead-0 probabilities (%) of one model on the rows with all its predictors."""
    predictors = CONFIG[strategy][LEAD]
    with open(os.path.join(model_dir(toxin, strategy, LEAD), "model.pkl"), "rb") as f:
        model = pickle.load(f)
    df = df.dropna(subset=predictors)
    return pd.DataFrame({"prob": model.predict_proba(df[predictors].reset_index(drop=True))[:, 1],
                         "date": df["date"].values, "toxin": toxin,
                         "strategy": f"{strategy}_{LEAD}"})


def probabilities():
    """Probabilities of both toxins and approaches (Norkyst: daily; NFSA: monitoring days)."""
    df_daily = read_daily_norkyst()
    df_nfsa = df_daily[df_daily["date"].dt.year.isin(CONFIG["test_years"])]
    df_nfsa = pd.merge(df_nfsa, read_monitoring("algae.csv"), on="date", how="inner")
    df_nfsa = pd.merge(df_nfsa, read_monitoring("toxinlag.csv"), on="date", how="inner")
    df_nfsa = df_nfsa.dropna(subset=CONFIG["nfsa"][LEAD]).drop_duplicates(subset=["date"])
    frames = []
    for toxin in CONFIG["toxins"]:
        frames += [predict(toxin, "norkyst", df_daily), predict(toxin, "nfsa", df_nfsa)]
    df_prob = pd.concat(frames, ignore_index=True)
    df_prob["prob"] = df_prob.prob * 100
    return df_prob


def draw_panel(ax, df_prob, df_obs, toxin):
    """Probabilities (left axis) and observed toxin (right axis) of one toxin."""
    label, color = STRATEGY_STYLE["norkyst"]
    line = (df_prob[df_prob.strategy == f"norkyst_{LEAD}"]
            .assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["prob"]
            .sort_index())
    # daily series: asfreq inserts NaN on days without data, so the line breaks at gaps
    line = line[~line.index.duplicated()].asfreq("D")
    ax.plot(line.index, line.values, color=color, linewidth=1.5, label=label, zorder=0)
    label, color = STRATEGY_STYLE["nfsa"]
    sns.scatterplot(data=df_prob[df_prob.strategy == f"nfsa_{LEAD}"], x="date", y="prob",
                    color=color, marker="o", s=45, alpha=1, edgecolor="w", linewidth=0.5,
                    ax=ax, label=label, zorder=1)
    ax.set_ylabel("Probability (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", linewidth=1, alpha=0.7)
    locator = mdates.MonthLocator(interval=1)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    plt.setp(ax.get_xticklabels(), rotation=90)

    # observed toxin: values below detection are reported at the detection limit
    # (DST 20, PST 100-120); the event thresholds sit just above them
    ax2 = ax.twinx()
    detected = df_obs[toxin] >= CONFIG[toxin + "_th"]
    ax2.scatter(df_obs.loc[detected, "date"], df_obs.loc[detected, toxin], s=45,
                facecolor="black", edgecolor="black", linewidth=1,
                label="Observed toxin (above detection)", zorder=3)
    ax2.scatter(df_obs.loc[~detected, "date"], df_obs.loc[~detected, toxin], s=45,
                facecolor="none", edgecolor="black", linewidth=1,
                label="Observed toxin (below detection)", zorder=3)
    ax2.grid(False)
    ax2.set_ylabel(TOXIN_UNITS[toxin], fontsize=12)
    ax2.set_ylim(0, 500)
    return ax2


def main():
    """Probabilities table and figure."""
    df_prob = probabilities()
    df_prob.to_csv(PROB_FILE, index=False)
    df_obs = read_table()
    df_obs = df_obs[df_obs.year.isin(CONFIG["test_years"]) & (df_obs.location == STATION)]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 6), sharex=False)
    for i, toxin in enumerate(["PSP", "DSP"]):
        ax = axes[i]
        ax2 = draw_panel(ax, df_prob[df_prob.toxin == toxin], df_obs[["date", toxin]].dropna(),
                         toxin)
        ax.set_title(toxin.replace("SP", "ST"), fontsize=14, weight="bold")
        ax.text(0.0, 1.03, f"({'ab'[i]})", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=14, weight="bold")
        if i == 0:
            ax.set_xlabel("")
            ax.legend(title="", loc="upper left")
            ax2.legend(loc="upper right")
        else:
            ax.set_xlabel("Date", fontsize=12)
            ax.get_legend().remove()
    sns.despine()
    plt.tight_layout()
    fig.savefig(OUT_FILE, dpi=300)
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
