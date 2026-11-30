"""
Evaluate the out-of-block predictions of every toxin / strategy / lead on the
common sample (rows with complete predictors of all models of the toxin).

- Statistics (BS, REL, RES, UNC, R2, SSc, SSp) pooled over all held-out
  blocks and per block, with 95% paired bootstrap intervals of SSc.
- Reliability diagram with bootstrap 95% intervals.
- Geographical (per station) and seasonal (per month) validation with bootstrap.
- Permutation feature importance (Brier score) of each fold model on its
  held-out block, pooled over folds and over the lags of each predictor.

Output: 00_models/spatial/<toxin>/<strategy>/<lead>/
        XGBoost_<toxin>_<strategy>_<lead>_spatial_stats.csv, feature_importance.csv, figures
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
from spatial import (SP, SEED, EVENT, FINAL_FOLD, configurations, predictors,  # noqa: E402
                     read_dataset, common_mask, get_folds, split_fold, model_dir, baseline_dir,
                     skill_statistics, reliability_bins)

# 0 INPUT
N_BOOT = SP["n_bootstrap"]
N_BINS = SP["n_bins"]
MIN_GROUP = SP["min_samples_per_group"]
FI_REPEATS = SP["fi_repeats"]


def base_feature_name(name):
    """Map a lagged feature name to its base predictor label (as in 07_testmodel.py)."""
    for key, label in [("temperature", "SST"), ("salinity", "SSS"), ("n2", "N$^{2}$"),
                       ("flowspeed", "FS"), ("photoperiod", "Phot."),
                       ("D. acuminata", "D. acum."), ("D. acuta", "D. acuta"),
                       ("D. norvegica", "D. norv."), ("Alexandrium sp.", "Alex. spp."),
                       ("Alexandrium tamarense", "A. tam."), ("PSP", "PST (Last meas.)"),
                       ("DSP", "DST (Last meas.)")]:
        if key in name:
            return label
    return name


def bootstrap_ssc(df_i, n_boot, rng):
    """95% paired bootstrap interval of SSc (model and climatology on the same rows)."""
    y = df_i[EVENT].values
    err_m = (df_i["probability"].values - y) ** 2
    err_c = (df_i["clim"].values - y) ** 2
    ssc = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        ssc.append(1.0 - err_m[idx].mean() / err_c[idx].mean())
    return np.quantile(ssc, 0.025), np.quantile(ssc, 0.975)


def plot_reliability(df_eval, stats_all, path, rng):
    boot = []
    for i in range(N_BOOT):
        idx = rng.integers(0, len(df_eval), len(df_eval))
        b = reliability_bins(df_eval[EVENT].values[idx], df_eval["probability"].values[idx], N_BINS)
        boot.append(b.assign(instance=i).reset_index())
    g = pd.concat(boot).groupby("bin")
    mx, my = g.prob_pred.median() * 100, g.prob_true.median() * 100
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(6, 6))
    ax1.plot(mx, my, "o", color="#1f77b4", label="Model median")
    ax1.vlines(mx, g.prob_true.quantile(0.025) * 100, g.prob_true.quantile(0.975) * 100,
               colors="#1f77b4", alpha=0.6, linewidth=2)
    ax1.hlines(my, g.prob_pred.quantile(0.025) * 100, g.prob_pred.quantile(0.975) * 100,
               colors="#1f77b4", alpha=0.6, linewidth=2)
    ax1.plot([0, 100], [0, 100], "k--", lw=2)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Predicted Probability (%)", fontsize=14, weight="bold")
    ax1.set_ylabel("Observed Frequency (%)", fontsize=14, weight="bold")
    ax2 = ax1.twinx()
    hist_vals, _, _ = ax2.hist(df_eval["probability"] * 100, bins=np.arange(0, 101, 10),
                               color="gray", alpha=0.25, edgecolor="black", log=True)
    ax2.set_ylim(1, max(hist_vals) * 1.5)
    ax2.set_ylabel("N", color="gray")
    ax2.grid(False)
    text = (f"N: {stats_all['N']:.0f}\nOF: {stats_all['Clim']:.1f}%\nSSc: {stats_all['SSc']:.2f}\n"
            f"SSp: {stats_all.get('SSp', np.nan):.2f}\n"
            f"AUC: {stats_all.get('AUC', np.nan):.2f}\n"
            f"BS: {stats_all['BS']:.3f}\nRES: {stats_all['RES']:.3f}\nREL: {stats_all['REL']:.3f}")
    ax1.text(0.98, 0.02, text, fontsize=11, ha="right", va="bottom", transform=ax1.transAxes,
             bbox=dict(facecolor="white", alpha=0.95, edgecolor="gray"))
    plt.tight_layout()
    fig.savefig(os.path.join(path, "reliability_diagram.png"), dpi=150)
    plt.close(fig)


def bootstrap_group_means(df_i, group, rng):
    counts = df_i[group].value_counts()
    df_i = df_i[df_i[group].isin(counts[counts >= MIN_GROUP].index)]
    out = []
    for i in range(N_BOOT):
        sample = df_i.groupby(group).sample(frac=1.0, replace=True, random_state=int(rng.integers(1e9)))
        out.append(sample.groupby(group)[["probability", EVENT]].mean().assign(instance=i))
    return pd.concat(out)


def plot_geo_season(df_eval, path, rng, fname="geo_season_val.png"):
    """Returns the seasonal and geographical R2 of the bootstrap medians."""
    fig, ax = plt.subplots(figsize=(6, 6))
    lines, r2s = [], {}
    for group, color, label in [("month", "tab:blue", "Season"), ("location", "tab:orange", "Geography")]:
        gb = bootstrap_group_means(df_eval, group, rng).groupby(level=0)
        x, y = gb["probability"].median() * 100, gb[EVENT].median() * 100
        ax.plot(x, y, "o", markersize=4, color=color, label=label)
        ax.vlines(x, gb[EVENT].quantile(0.025) * 100, gb[EVENT].quantile(0.975) * 100, colors=color, alpha=0.4)
        ax.hlines(y, gb["probability"].quantile(0.025) * 100, gb["probability"].quantile(0.975) * 100,
                  colors=color, alpha=0.4)
        if len(x) > 2:
            r, p = pearsonr(x, y)
            r2s[label] = r ** 2
            lines.append(f"{label} $R^2$: {r ** 2:.2f}{'*' if p < 0.05 else ''}")
    ax.plot([0, 100], [0, 100], "k--", lw=2)
    ax.set_xlim(-10, 100)
    ax.set_ylim(-10, 100)
    ax.set_xlabel("Predicted Probability (%)", fontsize=14, weight="bold")
    ax.set_ylabel("Observed Frequency (%)", fontsize=14, weight="bold")
    ax.legend(loc="upper left")
    ax.text(0.98, 0.02, "\n".join(lines), fontsize=11, ha="right", va="bottom", transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.95, edgecolor="gray"))
    plt.tight_layout()
    fig.savefig(os.path.join(path, fname), dpi=150)
    plt.close(fig)
    return r2s


def feature_importance(toxin, strategy, lead, path):
    df = read_dataset(toxin, strategy, lead)
    df = df[common_mask(df)]
    preds = predictors(strategy, lead)
    fi_list = []
    for fold, test_blocks in get_folds():
        if fold == FINAL_FOLD:
            continue
        _, df_test = split_fold(df, test_blocks)
        if df_test[EVENT].nunique() < 2:
            continue
        with open(os.path.join(model_dir(toxin, strategy, lead, fold), "model.pkl"), "rb") as f:
            model = pickle.load(f)
        fi = permutation_importance(model, df_test[preds], df_test[EVENT], n_repeats=FI_REPEATS,
                                    scoring="neg_brier_score", random_state=SEED, n_jobs=1)
        fi_list.append(pd.DataFrame(fi.importances, index=[base_feature_name(c) for c in preds]))
    df_fi = pd.concat(fi_list, axis=1)
    df_fi = pd.DataFrame([{"feature": feat, "importance": vals.values.mean(), "std": vals.values.std()}
                          for feat, vals in df_fi.groupby(level=0)]).sort_values("importance", ascending=False)
    df_fi.to_csv(os.path.join(path, "feature_importance.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x="importance", y="feature", data=df_fi, color="#1f77b4", ax=ax)
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.axvline(0, color="k", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Importance (BS)", fontsize=14, weight="bold")
    ax.set_ylabel("Predictor", fontsize=14, weight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(path, "feature_importance.png"), dpi=150)
    plt.close(fig)


# 1 RUN
if __name__ == "__main__":
    for toxin, strategy, lead in configurations():
        rng = np.random.default_rng(SEED)
        path = model_dir(toxin, strategy, lead)
        df_oob = pd.read_csv(os.path.join(path, "oob_predictions.csv"), parse_dates=["date"])
        df_base = pd.read_csv(os.path.join(baseline_dir(toxin), "baselines.csv")).set_index("row_id")
        df_oob["clim"] = df_oob["row_id"].map(df_base["clim"])
        df_oob["per"] = df_oob["row_id"].map(df_base["per"])
        assert df_oob["clim"].notna().all(), "run 03_baselines.py first"
        df_eval = df_oob[df_oob["common"]].copy()

        rows = {"all": skill_statistics(df_eval, N_BINS)}
        for block, df_b in df_eval.groupby("block"):
            rows[block] = skill_statistics(df_b, N_BINS)
        for key in rows:
            df_k = df_eval if key == "all" else df_eval[df_eval["block"] == key]
            rows[key]["SSc_q025"], rows[key]["SSc_q975"] = bootstrap_ssc(df_k, N_BOOT, rng)
        plot_reliability(df_eval, rows["all"], path, rng)
        r2s = plot_geo_season(df_eval, path, rng)
        rows["all"]["R2_season"] = r2s.get("Season", np.nan)
        rows["all"]["R2_geo"] = r2s.get("Geography", np.nan)
        df_stats = pd.DataFrame(rows).T
        df_stats.index.name = "test_block"
        df_stats.to_csv(os.path.join(path, f"XGBoost_{toxin}_{strategy}_{lead}_spatial_stats.csv"))
        feature_importance(toxin, strategy, lead, path)
        s = rows["all"]
        print(f"[{toxin}/{strategy}/{lead}] N = {s['N']}, BS = {s['BS']:.4f}, SSc = {s['SSc']:.3f}, "
              f"SSp = {s.get('SSp', np.nan):.3f}", flush=True)
