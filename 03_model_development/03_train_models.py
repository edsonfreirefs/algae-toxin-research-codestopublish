"""
Train the final model of every toxin, strategy and lead on all training years, with
the hyperparameters of the lowest cross-validation loss in cv_hyperopt.csv.

Output: 00_models/<toxin>/<strategy>/<lead>/model.pkl
"""
import os
import sys
import pickle
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, model_dir  # noqa: E402
from datasets import read_train  # noqa: E402
import ModelPipelines  # noqa: E402


def best_params(toxin, strategy, lead):
    """Pipeline parameters of the trial with the lowest loss."""
    df_cv = pd.read_csv(os.path.join(model_dir(toxin, strategy, lead), "cv_hyperopt.csv"))
    params = df_cv.sort_values("loss", ascending=True).iloc[0].to_dict()
    del params["loss"], params["trial"]
    params["n_estimators"] = int(params["n_estimators"])
    params["max_depth"] = int(params["max_depth"])
    return params


def train(toxin, strategy, lead):
    """Fit and save one model."""
    y, X = read_train(toxin, strategy, lead)
    model = ModelPipelines.xgb_classifier_pipeline(**best_params(toxin, strategy, lead))
    model.fit(X, y)
    with open(os.path.join(model_dir(toxin, strategy, lead), "model.pkl"), "wb") as f:
        pickle.dump(model, f)


def main():
    """All toxins, strategies and leads."""
    for toxin in CONFIG["toxins"]:
        for strategy in CONFIG["strategies"]:
            for lead in CONFIG["leads"]:
                train(toxin, strategy, lead)


if __name__ == "__main__":
    main()
