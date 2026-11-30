"""
Shared helpers for the spatial block validation (03_model_development/spatial).

- read the dataset with region blocks and the binary toxin event
- build the spatial folds (leave one region block out)
- read tuned hyperparameters
- verification statistics (Brier score decomposition and skill scores)

Rows of train_test.csv are identified by `row_id` (their position in the file,
after removing exact duplicate rows), so predictions of different models and
baselines can be matched one to one.
"""
import os
import json
import itertools
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import brier_score_loss, roc_auc_score
from paths import CONFIG_FILE, DATA_DIR, SPATIAL_MODELS_DIR

with open(CONFIG_FILE, "r", encoding="utf-8") as _f:
    CONFIG = json.load(_f)
SP = CONFIG["spatial"]
TOXINS = SP["toxins"]
STRATEGIES = SP["strategies"]
LEADS = SP["leads"]
SEED = SP["random_seed"]
N_JOBS = SP["n_jobs"]
EVENT = "event"
FINAL_FOLD = "all_blocks"
TRAIN_TEST_PATH = os.path.join(DATA_DIR, "train_test.csv")
BLOCKS_PATH = os.path.join(DATA_DIR, "region_blocks.csv")
TIME_TEST_YEARS = CONFIG["test_years"]
TIME_TRAIN_YEARS = CONFIG["train_years"]


def predictors(strategy, lead):
    return CONFIG[strategy][lead]


def all_predictors():
    """Union of the predictors of every strategy and lead."""
    cols = [predictors(s, l) for s in STRATEGIES for l in LEADS]
    return list(dict.fromkeys(itertools.chain.from_iterable(cols)))


def configurations():
    """All (toxin, strategy, lead) combinations of the spatial test."""
    return list(itertools.product(TOXINS, STRATEGIES, LEADS))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def read_table():
    """
    train_test.csv without exact duplicate rows, with row_id, year, month and
    region block (stations without a block are dropped).
    """
    df = pd.read_csv(TRAIN_TEST_PATH, parse_dates=["date"])
    df = df[~df.duplicated()].copy()
    df.index.name = "row_id"
    df = df.reset_index()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    blocks = pd.read_csv(BLOCKS_PATH).set_index("location")["block"]
    df["block"] = df["location"].map(blocks)
    return df[df["block"].notna()].reset_index(drop=True)


def add_event(df, toxin):
    """Binary event column: toxin >= regulatory threshold (as in the time split)."""
    df = df[df[toxin].notna()].copy()
    df[EVENT] = (df[toxin] >= CONFIG[toxin + "_th"]).astype(int)
    return df


def read_dataset(toxin, strategy, lead):
    """Rows with an observed toxin value and complete predictors of this model."""
    df = add_event(read_table(), toxin)
    return df.dropna(subset=predictors(strategy, lead)).reset_index(drop=True)


def common_mask(df):
    """
    Common evaluation sample: rows with both toxins and the predictors of
    every strategy and lead, so all models of a toxin are scored on the same
    samples (the time split also used one common test sample).
    """
    return df[["DSP", "PSP"] + all_predictors()].notna().all(axis=1)


def time_split_test_ids():
    """
    row_id of the time-split test sample, built as in 07_testmodel.py
    (all columns complete, test years, duplicates removed).
    """
    df = pd.read_csv(TRAIN_TEST_PATH, parse_dates=["date"])
    df = df[df["date"].dt.year.isin(TIME_TEST_YEARS)].dropna()
    df = df[~df.duplicated()]
    return set(df.index)


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------
def block_code(block_name):
    """'B3_West' -> 'B3'."""
    return block_name.split("_")[0]


def fold_name(test_blocks):
    return "test_" + "-".join(block_code(b) for b in test_blocks)


def get_folds(include_final=None):
    """List of (fold_name, test_blocks); adds the all-blocks model if configured."""
    folds = [(fold_name(tb), tb) for tb in SP["outer_folds"]]
    if include_final is None:
        include_final = SP.get("train_final_model", False)
    if include_final:
        folds.append((FINAL_FOLD, []))
    return folds


def split_fold(df, test_blocks):
    """Train = blocks not in test_blocks, test = test_blocks."""
    test_mask = df["block"].isin(test_blocks)
    return df[~test_mask], df[test_mask]


def model_dir(toxin, strategy, lead, fold=None):
    parts = [SPATIAL_MODELS_DIR, toxin, strategy, lead] + ([fold] if fold else [])
    path = os.path.join(*parts)
    os.makedirs(path, exist_ok=True)
    return path


def baseline_dir(toxin):
    path = os.path.join(SPATIAL_MODELS_DIR, toxin, "baselines")
    os.makedirs(path, exist_ok=True)
    return path


def read_bestparams(path_cv, rank=0):
    """Hyperparameters of the rank-th best trial in a cv_hyperopt.csv file."""
    df_cv = pd.read_csv(path_cv)
    params = df_cv.sort_values("loss").iloc[rank].to_dict()
    for key in ["loss", "trial"]:
        params.pop(key, None)
    params["n_estimators"] = int(params["n_estimators"])
    params["max_depth"] = int(params["max_depth"])
    # categorical choices are read back from csv as strings/floats
    params["stand"] = params["stand"] if params["stand"] in ("standard", "robust") else 0
    for key in ["log_bool", "pca_bool", "zerotoone_scaler"]:
        params[key] = int(params[key])
    return params


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def reliability_bins(y_true, y_prob, n_bins=10):
    """Quantile bins of predicted probability: mean prediction, observed frequency and count."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=min(n_bins, len(df)), labels=False)
    return df.groupby("bin").agg(prob_pred=("p", "mean"), prob_true=("y", "mean"), n=("y", "size"))


def compute_statistics(y_true, y_prob, n_bins=10):
    """Brier score, ROC AUC, the Brier score decomposition (REL, RES, UNC) and R2 of the
    reliability curve."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    o_bar = y_true.mean()
    bins = reliability_bins(y_true, y_prob, n_bins)
    rel = np.sum(bins.n * (bins.prob_pred - bins.prob_true) ** 2) / n
    res = np.sum(bins.n * (bins.prob_true - o_bar) ** 2) / n
    if len(bins) > 2 and bins.prob_pred.std() > 0 and bins.prob_true.std() > 0:
        r2 = pearsonr(bins.prob_pred, bins.prob_true)[0] ** 2
    else:
        r2 = np.nan
    # ROC AUC needs both outcomes in the sample
    auc = roc_auc_score(y_true, y_prob) if 0 < o_bar < 1 else np.nan
    return {"N": n, "BS": brier_score_loss(y_true, y_prob), "AUC": auc, "Clim": o_bar * 100,
            "UNC": o_bar * (1 - o_bar), "RES": res, "REL": rel, "R2": r2}


def skill_statistics(df_i, n_bins=10):
    """
    Statistics of a table with columns event, probability, clim and per.
    SSc uses the climatology of the same rows; SSp the rows that have a
    persistence forecast.
    """
    stats = compute_statistics(df_i[EVENT], df_i["probability"], n_bins=n_bins)
    bs_clim = ((df_i["clim"] - df_i[EVENT]) ** 2).mean()
    stats["BS_clim"] = bs_clim
    stats["SSc"] = 1.0 - stats["BS"] / bs_clim if bs_clim > 0 else np.nan
    df_p = df_i[df_i["per"].notna()]
    if len(df_p) > 0:
        bs_per = ((df_p["per"] - df_p[EVENT]) ** 2).mean()
        bs_model_p = ((df_p["probability"] - df_p[EVENT]) ** 2).mean()
        stats["BS_per"] = bs_per
        stats["SSp"] = 1.0 - bs_model_p / bs_per if bs_per > 0 else np.nan
        stats["N_per"] = len(df_p)
    return stats


def paired_bootstrap_ssc(df_i, n_boot, rng):
    """95% interval of SSc from paired bootstrap resamples (model and climatology on the same rows)."""
    err_m = ((df_i["probability"] - df_i[EVENT]) ** 2).values
    err_c = ((df_i["clim"] - df_i[EVENT]) ** 2).values
    ssc = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df_i), len(df_i))
        ssc.append(1.0 - err_m[idx].mean() / err_c[idx].mean())
    return np.quantile(ssc, 0.025), np.quantile(ssc, 0.975)
