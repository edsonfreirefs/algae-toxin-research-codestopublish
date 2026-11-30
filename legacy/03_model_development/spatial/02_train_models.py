"""
Train one model per toxin / strategy / lead / spatial fold with its best
hyperopt configuration and predict the held-out region block.

The predictions of all outer folds are pooled into out-of-block predictions:
every sample is predicted by a model that never saw its region.

Output:
    00_models/spatial/<toxin>/<strategy>/<lead>/<fold>/model.pkl, predictions.csv
    00_models/spatial/<toxin>/<strategy>/<lead>/oob_predictions.csv
"""
import os
import sys
import pickle
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
import ModelPipelines  # noqa: E402
from spatial import (N_JOBS, EVENT, FINAL_FOLD, configurations, predictors,  # noqa: E402
                     read_dataset, get_folds, split_fold, model_dir, read_bestparams,
                     common_mask)

KEEP = ["row_id", "location", "date", "year", "month", "block"]

for toxin, strategy, lead in configurations():
    df = read_dataset(toxin, strategy, lead)
    df["common"] = common_mask(df)
    preds = predictors(strategy, lead)
    oob_list = []
    for fold, test_blocks in get_folds():
        path_out = model_dir(toxin, strategy, lead, fold)
        path_cv = os.path.join(path_out, "cv_hyperopt.csv")
        if not os.path.exists(path_cv):
            raise FileNotFoundError(f"run 01_hyperopt.py first: {path_cv}")
        df_train, df_test = split_fold(df, test_blocks)
        params = read_bestparams(path_cv, rank=0)
        model = ModelPipelines.xgb_classifier_pipeline(**params, n_jobs=N_JOBS)
        model.fit(df_train[preds], df_train[EVENT])
        with open(os.path.join(path_out, "model.pkl"), "wb") as f:
            pickle.dump(model, f)
        if fold == FINAL_FOLD:
            continue
        df_pred = df_test[KEEP + [toxin, EVENT, "common"]].copy()
        df_pred["probability"] = model.predict_proba(df_test[preds])[:, 1]
        df_pred["fold"] = fold
        df_pred.to_csv(os.path.join(path_out, "predictions.csv"), index=False)
        oob_list.append(df_pred)
    df_oob = pd.concat(oob_list).sort_values("row_id")
    assert not df_oob["row_id"].duplicated().any(), "a sample is in more than one test fold"
    df_oob.to_csv(os.path.join(model_dir(toxin, strategy, lead), "oob_predictions.csv"), index=False)
    print(f"[{toxin}/{strategy}/{lead}] out-of-block predictions: N = {len(df_oob)}, "
          f"common sample N = {int(df_oob['common'].sum())}", flush=True)
