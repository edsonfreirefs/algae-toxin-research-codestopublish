"""
XGBoost classification pipeline with optional preprocessing steps.

The pipeline is: log10(x + 1) of algae and toxin predictors -> PCA -> standard or
robust scaling -> min-max scaling -> XGBoost classifier. Each preprocessing step
is switched on or off by its `execute` flag, which hyperopt tunes together with
the XGBoost hyperparameters (ExperimentConfig.json -> modelspace).

The trained models (00_models/**/model.pkl) are pickled instances of these
classes: the module name, class names and attributes must not be changed, or the
models can no longer be loaded.
"""
# pylint: disable=invalid-name  # module and class names are fixed by the pickled models
# pylint: disable=unused-argument  # y is part of the scikit-learn transformer interface
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from xgboost import XGBClassifier
import numpy as np
import pandas as pd

# predictors given as concentrations or cell counts (log-transformed when log_bool = 1)
LOG_COLUMNS = ["D. acuminata", "D. acuta", "D. norvegica", "Alexandrium", "PSP", "DSP"]


class logscale_lice_transformer(BaseEstimator, TransformerMixin):
    """log10(x + 1) of the algae and toxin predictors (if execute)."""

    def __init__(self, execute):
        self.execute = execute
        self.X_transformed = None

    def fit(self, X, y=None):
        """Nothing to fit."""
        return self

    def transform(self, X, y=None):
        """Log-transform the algae and toxin columns."""
        if not self.execute:
            return X
        X_out = X.copy()
        cols = [col for col in X.columns if any(sub in col for sub in LOG_COLUMNS)]
        if cols:
            X_out[cols] = np.log10(X_out[cols] + 1)
        return X_out


class standardize_transformer(BaseEstimator, TransformerMixin):
    """Standard ("standard") or robust ("robust") scaling; no scaling otherwise."""

    def __init__(self, execute):
        self.execute = execute
        self.standardize = None
        self.X_transformed = None

    def fit(self, X, y=None):
        """Fit the scaler on the training predictors."""
        if self.execute == "standard":
            self.standardize = StandardScaler().fit(X.values)
        elif self.execute == "robust":
            self.standardize = RobustScaler().fit(X.values)
        return self

    def transform(self, X, y=None):
        """Scale the predictors with the fitted scaler."""
        if self.execute in ("standard", "robust"):
            return pd.DataFrame(self.standardize.transform(X.values), columns=X.columns,
                                index=X.index)
        return X


class pca_transformer(BaseEstimator, TransformerMixin):
    """Principal components of the predictors (if execute)."""

    def __init__(self, execute):
        self.execute = execute
        self.pca = None
        self.X_transformed = None

    def fit(self, X, y=None):
        """Fit the PCA on the training predictors."""
        self.pca = PCA()
        self.pca.fit(X.values)
        return self

    def transform(self, X, y=None):
        """Project the predictors on all principal components."""
        if self.execute == True:  # pylint: disable=singleton-comparison  # 1 or True
            values = self.pca.transform(X.values)
            columns = [f"PCA_{i}" for i in range(1, values.shape[1] + 1)]
            return pd.DataFrame(values, columns=columns, index=X.index)
        return X


class zerotoone_transformer(BaseEstimator, TransformerMixin):
    """Min-max scaling to [0, 1] of the training range (if execute)."""

    def __init__(self, execute):
        self.execute = execute
        self.pca = None
        self.standardize = None
        self.X_transformed = None

    def fit(self, X, y=None):
        """Fit the min-max scaler on the training predictors."""
        self.standardize = MinMaxScaler()
        self.standardize.fit(X.values)
        return self

    def transform(self, X, y=None):
        """Scale the predictors (new data can fall outside [0, 1])."""
        if not self.execute:
            return X
        return pd.DataFrame(self.standardize.transform(X.values), columns=X.columns,
                            index=X.index)


def xgb_classifier_pipeline(*, n_estimators, max_depth,  # pylint: disable=too-many-arguments
                            learning_rate, subsample, colsample_bytree, gamma, reg_lambda,
                            log_bool, pca_bool, stand, zerotoone_scaler, n_jobs=-1):
    """
    Preprocessing steps and XGBoost classifier with the given hyperparameters
    (keyword arguments: the parameter dicts of hyperopt and cv_hyperopt.csv).
    """
    model = XGBClassifier(
        device="cpu",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        gamma=gamma,
        reg_lambda=reg_lambda,
        verbosity=0,
        use_label_encoder=False,
        n_jobs=n_jobs,
    )
    return Pipeline([
        ("log", logscale_lice_transformer(log_bool)),
        ("pca", pca_transformer(pca_bool)),
        ("standardize", standardize_transformer(stand)),
        ("zerotoone_scaler", zerotoone_transformer(zerotoone_scaler)),
        ("xgb_classifier", model),
    ])
