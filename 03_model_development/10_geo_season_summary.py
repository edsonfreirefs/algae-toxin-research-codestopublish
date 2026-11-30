"""
Seasonal and geographical validation of all models in one figure (test years, time split).

Layout: 2 x 2 panels
    (a) PST, Norkyst        (b) PST, Norkyst+NFSA
    (c) DST, Norkyst        (d) DST, Norkyst+NFSA
For each month (season) and each station (geography) with at least
min_samples_per_group test samples, the mean predicted probability is compared with
the observed event frequency. The means are bootstrapped within each group
(n_bootstrap resamples; ExperimentConfig.json -> evaluation); points are the medians,
bars the 95% intervals, lines the linear regression through the medians. The panels
show PLOT_LEAD; the block in each panel gives the R2 of the medians (Pearson;
* p < 0.05) for every lead (L0, L1, L2).

Output: 00_figures/geo_season_all_models.png, 00_stats/geo_season_r2.csv
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG, FIG_DIR, STATS_DIR, model_dir  # noqa: E402
from datasets import read_test  # noqa: E402
from plotting import panel_title, style_probability_axes  # noqa: E402

EVAL = CONFIG["evaluation"]
TOXINS = ["PSP", "DSP"]                      # rows
STRATEGIES = CONFIG["strategies"]            # columns
LEADS = CONFIG["leads"]
PLOT_LEAD = "0"
GROUPS = {"month": ("Season", "#1b9e77", "o"), "location": ("Geography", "#7b3294", "s")}
OUT_FILE = os.path.join(FIG_DIR, "geo_season_all_models.png")
OUT_STATS = os.path.join(STATS_DIR, "geo_season_r2.csv")
FS = 16  # base font size (pt)


def evaluation_table(toxin, strategy, lead):
    """Test-year predictions and events, with the station and month."""
    with open(os.path.join(model_dir(toxin, strategy, lead), "model.pkl"), "rb") as f:
        model = pickle.load(f)
    y, X = read_test(toxin, strategy, lead)
    df_eval = pd.DataFrame({"probability": model.predict_proba(X)[:, 1], "event": y.values},
                           index=X.index).reset_index()
    df_eval["month"] = df_eval["date"].dt.month
    return df_eval


def group_bootstrap(df_eval, group, rng):
    """Median and 95% interval of the group means over bootstrap resamples within groups."""
    counts = df_eval[group].value_counts()
    d = df_eval[df_eval[group].isin(counts[counts >= EVAL["min_samples_per_group"]].index)]
    boots = []
    for _ in range(EVAL["n_bootstrap"]):
        sample = d.groupby(group).sample(frac=1.0, replace=True,
                                         random_state=int(rng.integers(1e9)))
        boots.append(sample.groupby(group)[["probability", "event"]].mean())
    g = pd.concat(boots).groupby(group)
    out = pd.DataFrame({"x": g.probability.median() * 100, "y": g.event.median() * 100,
                        "x_lo": g.probability.quantile(0.025) * 100,
                        "x_hi": g.probability.quantile(0.975) * 100,
                        "y_lo": g.event.quantile(0.025) * 100,
                        "y_hi": g.event.quantile(0.975) * 100})
    r, p = pearsonr(out.x, out.y)
    return out, r ** 2, p


def draw_group(ax, res, group, with_legend):
    """Medians with 95% intervals and the regression line of one grouping."""
    label, color, marker = GROUPS[group]
    ax.vlines(res.x, res.y_lo, res.y_hi, colors=color, alpha=0.35, lw=1.5, zorder=2)
    ax.hlines(res.y, res.x_lo, res.x_hi, colors=color, alpha=0.35, lw=1.5, zorder=2)
    ax.plot(res.x, res.y, ls="none", marker=marker, ms=7, color=color, mec="white", mew=0.6,
            zorder=3)
    slope, intercept = np.polyfit(res.x, res.y, 1)
    xr = np.array([res.x.min(), res.x.max()])
    ax.plot(xr, intercept + slope * xr, color=color, lw=2.2, zorder=3)
    if with_legend:  # one shared legend for the figure
        units = "months" if group == "month" else "stations"
        ax.plot([], [], marker=marker, ms=8, color=color, mec="white", mew=0.6, lw=2.2,
                label=f"{label} ({units}, n = {len(res)})")


def draw_panel(ax, toxin, strategy, rng, records, with_legend):
    """One model: PLOT_LEAD plotted, R2 of all leads in a table."""
    ax.plot([0, 100], [0, 100], "k--", lw=1.5, zorder=1)
    table = ["R²   Season  Geogr."]
    for lead in LEADS:
        df_eval = evaluation_table(toxin, strategy, lead)
        r2s = {}
        for group, (label, _, _) in GROUPS.items():
            res, r2, p = group_bootstrap(df_eval, group, rng)
            r2s[label] = f"{r2:.2f}{'*' if p < 0.05 else ' '}"
            records.append({"toxin": toxin, "strategy": strategy, "lead": lead, "group": label,
                            "n_groups": len(res), "R2": r2, "p": p})
            if lead == PLOT_LEAD:
                draw_group(ax, res, group, with_legend)
        table.append(f"L{lead}   {r2s['Season']:>6}  {r2s['Geography']:>6}")
    ax.text(0.03, 0.905, "\n".join(table), transform=ax.transAxes, ha="left", va="top",
            fontsize=FS - 3, linespacing=1.35, family="DejaVu Sans Mono",
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#aaaaaa", "alpha": 0.95})


def main():
    """Build and save the figure and the R2 table."""
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 2,
                         "ytick.labelsize": FS - 2, "legend.fontsize": FS - 3})
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharex=True, sharey=True)
    rng = np.random.default_rng(EVAL["random_seed"])
    records = []
    letters = iter("abcd")
    for r, tox in enumerate(TOXINS):
        for c, strat in enumerate(STRATEGIES):
            ax = axes[r, c]
            draw_panel(ax, tox, strat, rng, records, with_legend=(r == 0 and c == 0))
            panel_title(ax, next(letters), tox, strat, FS)
            style_probability_axes(ax, r, c, xlabel="Mean predicted probability (%)", lower=-3)
            print(f"{tox} {strat}: done", flush=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=FS - 1,
               bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUT_FILE, dpi=300)
    pd.DataFrame(records).round(4).to_csv(OUT_STATS, index=False)
    print(f"Saved {OUT_FILE} and {OUT_STATS}")


if __name__ == "__main__":
    main()
