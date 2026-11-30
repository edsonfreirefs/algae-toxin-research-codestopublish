"""
Resumable hyperopt (TPE) tuning of the XGBoost pipeline for the spatial block
validation, one run per toxin / strategy / lead / outer fold.

For each outer fold the search uses only the training blocks. The loss is the
Brier score of a block cross-validation inside them (one training block left
out per inner fold). The search space is the same as for the time split
(ExperimentConfig.json -> modelspace). Trials are saved after every evaluation
(trials.pkl), so a run can be stopped and restarted, and spatial -> max_evals
can be raised later to continue the search.

Usage:
    python 01_hyperopt.py                          # every job, one after the other
    python 01_hyperopt.py --list                   # print one job per line (for xargs -P)
    python 01_hyperopt.py DSP nfsa 0 test_B1       # a single job

Output: 00_models/spatial/<toxin>/<strategy>/<lead>/<fold>/trials.pkl, cv_hyperopt.csv
"""
import os
import sys
import pickle
import functools
import numpy as np
import pandas as pd
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
import CrossValMethod  # noqa: E402
from spatial import (CONFIG, SP, SEED, N_JOBS, EVENT, configurations, predictors,  # noqa: E402
                     read_dataset, get_folds, split_fold, model_dir)

# 0 INPUT
HYPERSPACE = CONFIG["modelspace"]["XGBoost"]
MAX_EVALS = int(os.environ.get("SPATIAL_MAX_EVALS", SP["max_evals"]))  # env override for quick tests
N_STARTUP = SP["n_startup_jobs"]
CHOICES = {"log_bool": "log_bool_choice",
           "pca_bool": "pca_bool_choice",
           "stand": "stand_choice",
           "zerotoone_scaler": "0_1scale_choice"}

SPACE = {
    "log_bool": hp.choice("log_bool", HYPERSPACE["log_bool_choice"]),
    "pca_bool": hp.choice("pca_bool", HYPERSPACE["pca_bool_choice"]),
    "stand": hp.choice("stand", HYPERSPACE["stand_choice"]),
    "zerotoone_scaler": hp.choice("zerotoone_scaler", HYPERSPACE["0_1scale_choice"]),
    "n_estimators": hp.uniformint("n_estimators", HYPERSPACE["n_estimators_min"],
                                  HYPERSPACE["n_estimators_max"]),
    "max_depth": hp.uniformint("max_depth", HYPERSPACE["max_depth_min"],
                               HYPERSPACE["max_depth_max"]),
    "learning_rate": hp.loguniform("learning_rate", np.log(HYPERSPACE["learning_rate_min"]),
                                   np.log(HYPERSPACE["learning_rate_max"])),
    "subsample": hp.uniform("subsample", HYPERSPACE["subsample_min"],
                            HYPERSPACE["subsample_max"]),
    "colsample_bytree": hp.uniform("colsample_bytree", HYPERSPACE["colsample_bytree_min"],
                                   HYPERSPACE["colsample_bytree_max"]),
    "gamma": hp.loguniform("gamma", np.log(HYPERSPACE["gamma_min"]),
                           np.log(HYPERSPACE["gamma_max"])),
    "reg_lambda": hp.loguniform("reg_lambda", np.log(HYPERSPACE["reg_lambda_min"]),
                                np.log(HYPERSPACE["reg_lambda_max"])),
}


# 1 FUNCTIONS
def objective(params, X, y, blocks):
    params = dict(params)
    params["n_estimators"] = int(params["n_estimators"])
    params["max_depth"] = int(params["max_depth"])
    params["n_jobs"] = N_JOBS
    loss = CrossValMethod.perform_xgboost_classifier_blockcv(params, X, y, blocks)
    return {"loss": loss, "status": STATUS_OK}


def trials_to_dataframe(trials):
    """One row per trial with decoded hyperparameters and loss."""
    rows = []
    for i, trial in enumerate(trials.trials):
        row = {k: v[0] for k, v in trial["misc"]["vals"].items()}
        for key, choice in CHOICES.items():
            row[key] = HYPERSPACE[choice][int(row[key])]
        row["trial"] = i
        row["loss"] = trial["result"]["loss"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("loss")


def run_job(toxin, strategy, lead, fold, test_blocks):
    tag = f"{toxin}/{strategy}/{lead}/{fold}"
    df_train, _ = split_fold(read_dataset(toxin, strategy, lead), test_blocks)
    X, y, blocks = df_train[predictors(strategy, lead)], df_train[EVENT], df_train["block"]
    print(f"[{tag}] training blocks: {sorted(blocks.unique())}, "
          f"N = {len(y)}, events = {int(y.sum())}", flush=True)
    path_out = model_dir(toxin, strategy, lead, fold)
    trials_path = os.path.join(path_out, "trials.pkl")
    if os.path.exists(trials_path):
        with open(trials_path, "rb") as f:
            trials = pickle.load(f)
        print(f"[{tag}] resuming from {len(trials.trials)} saved trials", flush=True)
    else:
        trials = Trials()
    fn = functools.partial(objective, X=X, y=y, blocks=blocks)
    algo = functools.partial(tpe.suggest, n_startup_jobs=N_STARTUP)
    while len(trials.trials) < MAX_EVALS:
        n_done = len(trials.trials)
        fmin(fn=fn, space=SPACE, algo=algo, max_evals=n_done + 1, trials=trials,
             rstate=np.random.default_rng(SEED + n_done), show_progressbar=False)
        with open(trials_path + ".tmp", "wb") as f:
            pickle.dump(trials, f)
        os.replace(trials_path + ".tmp", trials_path)
        if (n_done + 1) % 10 == 0:
            print(f"[{tag}] {n_done + 1}/{MAX_EVALS} trials, "
                  f"best loss = {min(trials.losses()):.4f}", flush=True)
    df_cv = trials_to_dataframe(trials)
    df_cv.to_csv(os.path.join(path_out, "cv_hyperopt.csv"), index=False)
    print(f"[{tag}] done, best loss = {df_cv['loss'].iloc[0]:.4f}", flush=True)


def all_jobs():
    return [(t, s, l, f, tb) for t, s, l in configurations() for f, tb in get_folds()]


# 2 RUN
if __name__ == "__main__":
    args = sys.argv[1:]
    jobs = all_jobs()
    if args == ["--list"]:
        for t, s, l, f, _ in jobs:
            print(t, s, l, f)
        sys.exit(0)
    if args:
        jobs = [j for j in jobs if list(j[:4]) == args]
        if not jobs:
            sys.exit(f"unknown job: {args}")
    for job in jobs:
        run_job(*job)
