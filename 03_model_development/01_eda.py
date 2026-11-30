"""
Exploratory data analysis of the modelling table.

- hist.png: distributions of the events, toxins and lag-0 predictors in the
  training and test years (algae and toxins as log10(x + 1));
- correlation_matrix.png: Pearson correlations between events, past toxins and
  lag-0 predictors.

Output: 00_figures/hist.png, 00_figures/correlation_matrix.png
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR  # noqa: E402
from datasets import read_table  # noqa: E402

HIST_VARS = {  # column: x-axis label
    "DSP_cont": "DSP contamination",
    "PSP_cont": "PSP contamination",
    "DSP": r"DSP ($1 + \log_{10} \mu g.kg^{-1}$)",
    "PSP": r"PSP ($1 + \log_{10} \mu gSTX.kg^{-1}$)",
    "temperature_lag0": r"SST ($^\circ C$)",
    "salinity_lag0": "SSS ($PSU$)",
    "n2_lag0": "$N^{2}$ mean",
    "flowspeed_lag0": "FS ($m.s^{-1}$)",
    "photoperiod_lag_0": "Phot. ($h$)",
    "D. acuminata_lag0": r"D. acuminata ($1 + \log_{10} cells.L^{-1}$)",
    "D. acuta_lag0": r"D. acuta ($1 + \log_{10} cells.L^{-1}$)",
    "D. norvegica_lag0": r"D. norvegica ($1 + \log_{10} cells.L^{-1}$)",
    "Pseudo-nitzschia sp._lag0": r"Pseudo-nitzschia sp. ($1 + \log_{10} cells.L^{-1}$)",
    "Pseudo-nitzschia seriata_lag0": r"Pseudo-nitzschia seriata ($1 + \log_{10} cells.L^{-1}$)",
    "Alexandrium sp._lag0": r"Alexandrium sp. ($1 + \log_{10} cells.L^{-1}$)",
    "Alexandrium tamarense_lag0": r"Alexandrium tamarense ($1 + \log_{10} cells.L^{-1}$)",
}
CORR_VARS = {  # column: tick label
    "DSP_cont": "DSP cont.",
    "PSP_cont": "PSP cont.",
    "DSP_lag4": "DSP L4",
    "PSP_lag4": "PSP L4",
    "temperature_lag0": "SST",
    "salinity_lag0": "SSS",
    "n2_lag0": "N2",
    "flowspeed_lag0": "FS",
    "photoperiod_lag_0": "Phot",
    "D. acuminata_lag0": "D.acum",
    "D. acuta_lag0": "D.acuta",
    "D. norvegica_lag0": "D.norv",
    "Pseudo-nitzschia sp._lag0": "P.nitz",
    "Pseudo-nitzschia seriata_lag0": "P.seri ",
    "Alexandrium sp._lag0": "Alex",
    "Alexandrium tamarense_lag0": "A.tama",
}
# columns shown as log10(x + 1); only exact column names match, i.e. the DSP and PSP
# targets (the lagged algae columns have a _lag suffix and are not transformed)
LOG_COLUMNS = ["D. acuminata", "D. acuta", "D. norvegica", "Pseudo-nitzschia", "Alexandrium",
               "DSP", "PSP"]


def read_features():
    """Modelling table with the dataset (train/test), events and log-transformed toxins."""
    df = read_table().dropna(how="all")
    df.loc[df.year.isin(CONFIG["train_years"]), "Dataset"] = "train"
    df.loc[df.year.isin(CONFIG["test_years"]), "Dataset"] = "test"
    for tox in ("DSP", "PSP"):
        df[f"{tox}_cont"] = (df[tox] >= CONFIG[f"{tox}_th"]).astype(int)
    for col in df.columns.intersection(LOG_COLUMNS):
        df[col] = np.log10(df[col] + 1)
    return df


def plot_hist(df):
    """Histograms (percent of each dataset) in a 4 x 4 grid."""
    fig = plt.figure(figsize=(12, 8))
    for i, (var, label) in enumerate(HIST_VARS.items()):
        ax = plt.subplot(4, 4, i + 1)
        sns.histplot(x=var, hue="Dataset", stat="percent", common_norm=False, alpha=0.5,
                     bins=10, data=df, legend=var == "DSP_cont", ax=ax)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Percent (%)")
        ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "hist.png"), dpi=300)
    plt.close(fig)


def plot_pearson_matrix(df):
    """Pearson correlation matrix."""
    corr = df[list(CORR_VARS)].corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    labels = [CORR_VARS[var] for var in corr.columns]
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels, rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "correlation_matrix.png"), dpi=300)
    plt.close(fig)


def main():
    """Both figures."""
    os.makedirs(FIG_DIR, exist_ok=True)
    df = read_features()
    plot_hist(df)
    plot_pearson_matrix(df)


if __name__ == "__main__":
    main()
