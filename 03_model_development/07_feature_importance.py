"""
Grouped permutation feature importance (Brier score) on the test years.

All lags of a predictor (e.g. SST at lags 0, 7, 14 and 21 days) are permuted together
with the same row permutation, so the importance is that of the predictor as a whole
(00_utils/importance.py). For each toxin and lead, the Norkyst and Norkyst+NFSA models
are shown side by side; predictors used by one approach only (e.g. algae) leave an
empty slot for the other.

Output: 00_figures/feature_importance_<toxin>_lead<lead>.png,
        00_stats/feature_importance_grouped.csv
"""
import os
import sys
import pickle
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, STATS_DIR, model_dir  # noqa: E402
from datasets import read_test  # noqa: E402
from importance import grouped_importance_table  # noqa: E402

EVAL = CONFIG["evaluation"]
STRATEGY_LABELS = {"norkyst": "Norkyst", "nfsa": "Norkyst+NFSA"}
STRATEGY_COLORS = {"norkyst": "#1f77b4", "nfsa": "#ff7f0e"}


def compute_feature_importance(toxin, strategy, lead):
    """Grouped permutation importance of one model."""
    with open(os.path.join(model_dir(toxin, strategy, lead), "model.pkl"), "rb") as f:
        model = pickle.load(f)
    y, X = read_test(toxin, strategy, lead)
    df_fi = grouped_importance_table(model, X, y, n_repeats=EVAL["importance_repeats"],
                                     random_state=EVAL["random_seed"])
    df_fi["strategy"] = STRATEGY_LABELS[strategy]
    df_fi["toxin"] = toxin
    df_fi["lead"] = lead
    return df_fi


def plot_comparison(df_fi, out_file):
    """Horizontal bars of both approaches, predictors ordered by mean importance."""
    order = (df_fi.groupby("feature")["importance"].mean()
             .sort_values(ascending=False).index.tolist())
    hue_order = [STRATEGY_LABELS[s] for s in CONFIG["strategies"]]
    palette = {STRATEGY_LABELS[s]: STRATEGY_COLORS[s] for s in CONFIG["strategies"]}
    # complete grid so that missing approach-predictor pairs keep an empty slot
    full_index = pd.MultiIndex.from_product([order, hue_order], names=["feature", "strategy"])
    df_plot = df_fi.set_index(["feature", "strategy"]).reindex(full_index).reset_index()

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.barplot(x="importance", y="feature", hue="strategy", hue_order=hue_order, order=order,
                data=df_plot, palette=palette, alpha=0.9, dodge=True, ax=ax)
    # symmetric log scale: positive and negative importances around zero
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlim(-1e0, 1e0)
    ax.axvline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Importance (BS)", fontsize=14, weight="bold")
    ax.set_ylabel("Predictor", fontsize=14, weight="bold")
    ax.grid(True, linestyle=":", linewidth=1, alpha=0.7)
    ax.legend(title="Approach", loc="upper left", frameon=True, fontsize=8)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


def main():
    """All toxins and leads."""
    os.makedirs(FIG_DIR, exist_ok=True)
    all_fi = []
    for toxin in CONFIG["toxins"]:
        for lead in CONFIG["leads"]:
            df_fi = pd.concat([compute_feature_importance(toxin, s, lead)
                               for s in CONFIG["strategies"]], ignore_index=True)
            out_file = os.path.join(FIG_DIR, f"feature_importance_{toxin}_lead{lead}.png")
            plot_comparison(df_fi, out_file)
            all_fi.append(df_fi)
            print(f"Saved {out_file}")
    pd.concat(all_fi, ignore_index=True).to_csv(
        os.path.join(STATS_DIR, "feature_importance_grouped.csv"), index=False)


if __name__ == "__main__":
    main()
