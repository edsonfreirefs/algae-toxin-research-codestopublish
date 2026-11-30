"""
Compare the spatial block validation with the time-split validation.

Four evaluations per toxin / strategy / lead:
- time_published : time-split statistics as in 00_stats/all_stats.csv (the
                   climatology and persistence there were scored on other rows
                   than the model, so SSc/SSp are not strictly paired)
- time_rescored  : the time-split models (00_models/<toxin>/<strategy>/<lead>/model.pkl)
                   re-scored on their 2021-2024 test rows with climatology
                   (training years, same months) and persistence on the same rows
- spatial_same   : out-of-block predictions on exactly the same rows as time_rescored
- spatial_all    : out-of-block predictions on the whole common sample (2012-2024)

Statistics are those of the time split (N, BS, SSc, SSp, Clim, UNC, RES, REL,
R2). BS of time_rescored and spatial_same are directly comparable (identical
rows); the paired bootstrap of their difference is reported.

Output: 00_stats/time_vs_spatial.csv, time_vs_spatial_blocks.csv,
        time_vs_spatial_feature_importance.csv, report/figures/*.png
"""
import os
import sys
import shutil
import pickle
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_DIR, DATA_DIR, MODELS_DIR, STATS_DIR, SPATIAL_FIG_DIR  # noqa: E402
from spatial import (CONFIG, SP, SEED, EVENT, TOXINS, STRATEGIES, LEADS, TIME_TRAIN_YEARS,  # noqa: E402
                     configurations, predictors, all_predictors, time_split_test_ids, model_dir,
                     baseline_dir, skill_statistics, reliability_bins)

N_BOOT = SP["n_bootstrap"]
N_BINS = SP["n_bins"]
FI_REPEATS = SP["fi_repeats"]
REPORT_FIG = os.path.join(ROOT_DIR, "report", "figures")
os.makedirs(REPORT_FIG, exist_ok=True)
testmodel = __import__("04_testmodel")  # base_feature_name, bootstrap_ssc

# chart styling (reference categorical palette, slots 1-3 in fixed order)
C_TIME, C_SAME, C_ALL = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE,
                     "figure.facecolor": SURFACE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 0.8})

# 1 DATA (all rows of train_test.csv, exact duplicates removed, row_id = file position)
full = pd.read_csv(os.path.join(DATA_DIR, "train_test.csv"), parse_dates=["date"])
full = full[~full.duplicated()].copy()
full.index.name = "row_id"
full["year"] = full["date"].dt.year
full["month"] = full["date"].dt.month
blocks = pd.read_csv(os.path.join(DATA_DIR, "region_blocks.csv")).set_index("location")["block"]
full["block"] = full["location"].map(blocks).fillna("no_block")
common_full = full[["DSP", "PSP"] + all_predictors()].notna().all(axis=1)
test_ids = sorted(time_split_test_ids())
published = pd.read_csv(os.path.join(STATS_DIR, "all_stats.csv"))


def time_eval_table(toxin):
    """Time-split test rows with event, climatology (training years) and persistence."""
    th = CONFIG[toxin + "_th"]
    df = full.copy()
    df[EVENT] = (df[toxin] >= th).astype(int)
    train = df[common_full & df["year"].isin(TIME_TRAIN_YEARS) & df[toxin].notna()]
    clim = train.groupby("month")[EVENT].mean()
    test = df.loc[test_ids].copy()
    test["clim"] = test["month"].map(clim).fillna(train[EVENT].mean())
    lag = test[toxin + "_lag4"]
    test["per"] = (lag >= th).astype(float).where(lag.notna())
    return test


def paired_delta_bs(a, b, rng):
    """Mean and 95% interval of BS(b) - BS(a) on the same rows."""
    d = b - a
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    return d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


records, block_records, fi_records, curves = [], [], [], {}
for toxin, strategy, lead in configurations():
    rng = np.random.default_rng(SEED)
    tag = dict(toxin=toxin, strategy=strategy, lead=lead)
    preds = predictors(strategy, lead)

    # 1.1 time split, published
    pub = published[(published.toxin == toxin) & (published.strategy == strategy)
                    & (published.lead.astype(str) == lead)]
    if len(pub):
        records.append({**tag, "evaluation": "time_published", **pub.iloc[0].drop(["toxin", "strategy", "lead"]).dropna().to_dict()})

    # 1.2 time split, re-scored with same-row baselines
    df_t = time_eval_table(toxin)
    with open(os.path.join(MODELS_DIR, toxin, strategy, lead, "model.pkl"), "rb") as f:
        model_t = pickle.load(f)
    df_t["probability"] = model_t.predict_proba(df_t[preds])[:, 1]

    # 1.3 spatial out-of-block predictions with spatial baselines
    path_s = model_dir(toxin, strategy, lead)
    df_s = pd.read_csv(os.path.join(path_s, "oob_predictions.csv"), parse_dates=["date"])
    base = pd.read_csv(os.path.join(baseline_dir(toxin), "baselines.csv")).set_index("row_id")
    df_s["clim"] = df_s["row_id"].map(base["clim"])
    df_s["per"] = df_s["row_id"].map(base["per"])
    df_s_all = df_s[df_s["common"]].set_index("row_id")
    same = sorted(set(df_t.index) & set(df_s_all.index))
    df_s_same = df_s_all.loc[same]
    df_t_same = df_t.loc[same]

    for name, df_i in [("time_rescored", df_t), ("time_rescored_same", df_t_same),
                       ("spatial_same", df_s_same), ("spatial_all", df_s_all)]:
        st = skill_statistics(df_i, N_BINS)
        st["SSc_q025"], st["SSc_q975"] = testmodel.bootstrap_ssc(df_i, N_BOOT, rng)
        if name in ("time_rescored_same", "spatial_same"):
            err_t = ((df_t_same["probability"] - df_t_same[EVENT]) ** 2).values
            err_s = ((df_s_same["probability"] - df_s_same[EVENT]) ** 2).values
            st["dBS_spatial_minus_time"], st["dBS_q025"], st["dBS_q975"] = paired_delta_bs(err_t, err_s, rng)
        if name != "time_rescored_same":
            # seasonal and geographical R2 (bootstrap medians per month / station, as in 07_testmodel.py)
            r2s = testmodel.plot_geo_season(df_i.reset_index(), path_s, rng, fname=f"geo_season_val_{name}.png")
            st["R2_season"], st["R2_geo"] = r2s.get("Season", np.nan), r2s.get("Geography", np.nan)
        records.append({**tag, "evaluation": name, **st})
        if name in ("time_rescored", "spatial_all"):
            for block, df_b in df_i.groupby("block"):
                if df_b[EVENT].nunique() < 2 or len(df_b) < 20:
                    continue
                sb = skill_statistics(df_b, N_BINS)
                block_records.append({**tag, "evaluation": name, "block": block,
                                      **{k: sb.get(k) for k in ["N", "BS", "Clim", "SSc", "SSp", "REL", "RES"]}})
        curves[(toxin, strategy, lead, name)] = df_i[[EVENT, "probability"]]

    # 1.4 permutation importance of the time-split model on its test rows
    fi = permutation_importance(model_t, df_t[preds], df_t[EVENT], n_repeats=FI_REPEATS,
                                scoring="neg_brier_score", random_state=SEED, n_jobs=1)
    df_fi = pd.DataFrame(fi.importances, index=[testmodel.base_feature_name(c) for c in preds])
    for feat, vals in df_fi.groupby(level=0):
        fi_records.append({**tag, "validation": "time", "feature": feat, "importance": vals.values.mean()})
    df_fs = pd.read_csv(os.path.join(path_s, "feature_importance.csv"))
    for _, r in df_fs.iterrows():
        fi_records.append({**tag, "validation": "spatial", "feature": r.feature, "importance": r.importance})
    print(f"[{toxin}/{strategy}/{lead}] same rows N = {len(same)} of {len(df_t)}", flush=True)

df_cmp = pd.DataFrame(records)
first = ["toxin", "strategy", "lead", "evaluation", "N", "BS", "SSc", "SSc_q025", "SSc_q975", "SSp", "AUC",
         "dBS_spatial_minus_time", "dBS_q025", "dBS_q975",
         "Clim", "UNC", "RES", "REL", "R2", "R2_season", "R2_geo", "BS_clim", "BS_per"]
df_cmp = df_cmp[[c for c in first if c in df_cmp] + [c for c in df_cmp if c not in first]]
df_cmp.round(4).to_csv(os.path.join(STATS_DIR, "time_vs_spatial.csv"), index=False)
df_blocks = pd.DataFrame(block_records)
df_blocks.round(4).to_csv(os.path.join(STATS_DIR, "time_vs_spatial_blocks.csv"), index=False)
df_fi_all = pd.DataFrame(fi_records)
df_fi_all.round(6).to_csv(os.path.join(STATS_DIR, "time_vs_spatial_feature_importance.csv"), index=False)


# 2 FIGURES
def get(evaluation, metric, toxin, strategy, lead):
    r = df_cmp[(df_cmp.evaluation == evaluation) & (df_cmp.toxin == toxin)
               & (df_cmp.strategy == strategy) & (df_cmp.lead == lead)]
    return r[metric].iloc[0] if len(r) and metric in r else np.nan


CFG_LABELS = [(s, l) for s in STRATEGIES for l in LEADS]
SERIES = [("time_rescored", "Time split (2021–24)", C_TIME),
          ("spatial_same", "Spatial, same rows", C_SAME),
          ("spatial_all", "Spatial, all years", C_ALL)]

# 2.1 skill scores, grouped bars with 95% intervals
for metric, ylabel, fname in [("SSc", "SSc (skill vs. climatology)", "skill_ssc.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    width = 0.26
    for ax, toxin in zip(axes, TOXINS):
        x = np.arange(len(CFG_LABELS))
        for k, (ev, label, color) in enumerate(SERIES):
            vals = np.array([get(ev, metric, toxin, s, l) for s, l in CFG_LABELS])
            lo = np.array([get(ev, metric + "_q025", toxin, s, l) for s, l in CFG_LABELS])
            hi = np.array([get(ev, metric + "_q975", toxin, s, l) for s, l in CFG_LABELS])
            pos = x + (k - 1) * (width + 0.02)
            ax.bar(pos, vals, width, color=color, label=label, edgecolor=SURFACE, linewidth=1)
            ax.errorbar(pos, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\nlead {l}" for s, l in CFG_LABELS], fontsize=9)
        ax.set_title("DST (DSP)" if toxin == "DSP" else "PST (PSP)", color=INK, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_FIG, fname), dpi=150)
    plt.close(fig)

# 2.2 per-block skill (spatial, all years) vs time split per block
for metric, fname in [("SSc", "block_ssc.png")]:
    block_names = [b["name"] for b in SP["region_blocks"]]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    for ax, toxin in zip(axes, TOXINS):
        x = np.arange(len(block_names))
        cfgs = [("norkyst", "0"), ("nfsa", "0")]
        width = 0.2
        k = 0
        for strategy, lead in cfgs:
            for ev, label, color, hatch in [("time_rescored", "time split", C_TIME, None),
                                            ("spatial_all", "spatial", C_ALL, None)]:
                sub = df_blocks[(df_blocks.toxin == toxin) & (df_blocks.strategy == strategy)
                                & (df_blocks.lead == lead) & (df_blocks.evaluation == ev)].set_index("block")
                vals = [sub[metric].get(b, np.nan) for b in block_names]
                pos = x + (k - 1.5) * (width + 0.02)
                ax.bar(pos, vals, width, color=color, alpha=1.0 if strategy == "nfsa" else 0.45,
                       label=f"{strategy} lead {lead}, {label}", edgecolor=SURFACE, linewidth=1)
                k += 1
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_ylabel(metric)
        ax.set_title("DST (DSP)" if toxin == "DSP" else "PST (PSP)", color=INK, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(max(ax.get_ylim()[0], -1.0), None)
    axes[1].set_xticks(np.arange(len(block_names)))
    axes[1].set_xticklabels(block_names)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="lower center")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(REPORT_FIG, fname), dpi=150)
    plt.close(fig)

# 2.3 reliability, time vs spatial (lead 0, both strategies)
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for i, toxin in enumerate(TOXINS):
    for j, strategy in enumerate(STRATEGIES):
        ax = axes[i, j]
        for ev, label, color, marker in [("time_rescored", "Time split", C_TIME, "o"),
                                         ("spatial_all", "Spatial", C_ALL, "s")]:
            d = curves[(toxin, strategy, "0", ev)]
            b = reliability_bins(d[EVENT], d["probability"], N_BINS)
            ax.plot(b.prob_pred * 100, b.prob_true * 100, marker=marker, color=color, linewidth=2,
                    markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
        ax.plot([0, 100], [0, 100], "--", color=INK2, linewidth=1)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f"{'DST' if toxin == 'DSP' else 'PST'} · {strategy} · lead 0", loc="left", fontsize=10)
        if i == 1:
            ax.set_xlabel("Predicted probability (%)")
        if j == 0:
            ax.set_ylabel("Observed frequency (%)")
axes[0, 0].legend(frameon=False, loc="upper left")
plt.tight_layout()
fig.savefig(os.path.join(REPORT_FIG, "reliability_time_vs_spatial.png"), dpi=150)
plt.close(fig)

# 2.4 feature importance, time vs spatial (nfsa lead 0)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, toxin in zip(axes, TOXINS):
    sub = df_fi_all[(df_fi_all.toxin == toxin) & (df_fi_all.strategy == "nfsa") & (df_fi_all.lead == "0")]
    piv = sub.pivot(index="feature", columns="validation", values="importance")
    piv = piv.loc[piv.max(axis=1).sort_values().index]
    y = np.arange(len(piv))
    ax.barh(y + 0.2, piv["time"], 0.38, color=C_TIME, label="Time split", edgecolor=SURFACE)
    ax.barh(y - 0.2, piv["spatial"], 0.38, color=C_ALL, label="Spatial", edgecolor=SURFACE)
    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, fontsize=9)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlabel("Permutation importance (ΔBS)")
    ax.set_title(f"{'DST' if toxin == 'DSP' else 'PST'} · nfsa · lead 0", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
axes[0].legend(frameon=False, loc="lower right")
plt.tight_layout()
fig.savefig(os.path.join(REPORT_FIG, "feature_importance_time_vs_spatial.png"), dpi=150)
plt.close(fig)

shutil.copy(os.path.join(SPATIAL_FIG_DIR, "region_blocks_map.png"), os.path.join(REPORT_FIG, "region_blocks_map.png"))

cols = ["toxin", "strategy", "lead", "evaluation", "N", "BS", "SSc", "SSp", "REL", "dBS_spatial_minus_time"]
print(df_cmp[[c for c in cols if c in df_cmp]].round(3).to_string(index=False))
