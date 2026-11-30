"""
Hyperparameter search of the XGBoost pipeline for every toxin, strategy and lead.

Tree-structured Parzen estimator (hyperopt TPE) over the search space of
ExperimentConfig.json -> modelspace; the loss is the Brier score of shuffled
k-fold cross-validation on the training years (ExperimentConfig.json -> hyperopt).

Output: 00_models/<toxin>/<strategy>/<lead>/cv_hyperopt.csv (all trials, sorted by loss)
"""
import os
import sys
import functools
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, model_dir  # noqa: E402
from datasets import read_train  # noqa: E402
import CrossValMethod  # noqa: E402

SPACE_CFG = CONFIG["modelspace"]["XGBoost"]
HYPEROPT = CONFIG["hyperopt"]
# categorical choices: hyperopt parameter -> list of options in modelspace
CHOICES = {"log_bool": "log_bool_choice", "pca_bool": "pca_bool_choice",
           "stand": "stand_choice", "zerotoone_scaler": "0_1scale_choice"}


def search_space():
    """Hyperopt search space: preprocessing switches and XGBoost hyperparameters."""
    space = {name: hp.choice(name, SPACE_CFG[key]) for name, key in CHOICES.items()}
    for name in ("n_estimators", "max_depth"):
        space[name] = hp.uniformint(name, SPACE_CFG[f"{name}_min"], SPACE_CFG[f"{name}_max"])
    for name in ("subsample", "colsample_bytree"):
        space[name] = hp.uniform(name, SPACE_CFG[f"{name}_min"], SPACE_CFG[f"{name}_max"])
    for name in ("learning_rate", "gamma", "reg_lambda"):
        space[name] = hp.loguniform(name, np.log(SPACE_CFG[f"{name}_min"]),
                                    np.log(SPACE_CFG[f"{name}_max"]))
    return space


def trials_table(trials):
    """All trials with their parameters (choices decoded to their values) and loss."""
    rows = []
    for i, trial in enumerate(trials.trials):
        row = {k: v[0] for k, v in trial["misc"]["vals"].items()}
        row["trial"] = i
        for name, key in CHOICES.items():
            row[name] = SPACE_CFG[key][row[name]]
        row["loss"] = trial["result"]["loss"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("loss", ascending=True)


def tune(toxin, strategy, lead):
    """Run the search for one model and save the trials."""
    y, X = read_train(toxin, strategy, lead)

    def objective(params):
        loss = CrossValMethod.perform_xgboost_classifier_kfold(
            params, X, y, n_folds=HYPEROPT["cv_folds"], n_repeats=HYPEROPT["cv_repeats"])
        return {"loss": loss, "status": STATUS_OK}

    trials = Trials()
    fmin(fn=objective, space=search_space(),
         algo=functools.partial(tpe.suggest, n_startup_jobs=HYPEROPT["n_startup_jobs"]),
         max_evals=HYPEROPT["max_evals"], trials=trials, verbose=1, show_progressbar=True)
    df_trials = trials_table(trials)
    print(df_trials.head())
    path_out = model_dir(toxin, strategy, lead)
    os.makedirs(path_out, exist_ok=True)
    df_trials.to_csv(os.path.join(path_out, "cv_hyperopt.csv"), index=None)


def main():
    """All toxins, strategies and leads."""
    for toxin in CONFIG["toxins"]:
        for strategy in CONFIG["strategies"]:
            for lead in CONFIG["leads"]:
                tune(toxin, strategy, lead)


if __name__ == "__main__":
    main()
