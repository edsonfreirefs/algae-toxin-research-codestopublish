"""Cross-validation loss of the XGBoost pipeline (hyperopt objective)."""
# pylint: disable=invalid-name  # module name kept for continuity with the trained models
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
import ModelPipelines


def perform_xgboost_classifier_kfold(params, X, y, n_folds, n_repeats):
    """
    Brier score of shuffled k-fold cross-validation on the training data.

    The rows are shuffled and split into n_folds folds; each fold is predicted by a
    pipeline fitted on the other folds, and the Brier score of the pooled
    out-of-fold predictions is computed. This is done n_repeats times with a new
    shuffle; as in the runs that produced the models, the score of the last
    repetition is returned.

    :param params: pipeline parameters (see ModelPipelines.xgb_classifier_pipeline)
    :param X: predictors (DataFrame)
    :param y: binary target (Series, same index as X)
    :return: Brier score of the out-of-fold predictions
    """
    brier_score = np.nan
    for _ in range(n_repeats):
        shuffled_ids = np.random.permutation(X.index)
        predictions, observed, index = [], [], []
        for test_index in np.array_split(shuffled_ids, n_folds):
            pipeline = ModelPipelines.xgb_classifier_pipeline(**params)
            pipeline.fit(X.drop(index=test_index), y.drop(index=test_index))
            predictions.extend(pipeline.predict_proba(X.loc[test_index])[:, 1])
            observed.extend(y.loc[test_index])
            index.extend(test_index)
        df = pd.DataFrame({"predictions": predictions, "measurements": observed}, index=index)
        brier_score = brier_score_loss(df.measurements, df.predictions)
    return brier_score
