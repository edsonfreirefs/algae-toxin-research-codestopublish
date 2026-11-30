"""
Grouped permutation feature importance (Brier score), used by
03_model_development/07_feature_importance.py.

All lags of a predictor (e.g. SST at lags 0, 7, 14, ... days) are permuted together with
the same row permutation, so the importance is that of the predictor as a whole, not an
average of the importances of its single lags.
"""
import numpy as np
import pandas as pd


# base predictor label of the lagged predictor names (first matching key is used)
BASE_NAMES = {
    "temperature": "SST",
    "salinity": "SSS",
    "n2": "N$^{2}$",
    "flowspeed": "FS",
    "photoperiod": "Phot.",
    "D. acuminata": "D. acum.",
    "D. acuta": "D. acuta",
    "D. norvegica": "D. norv.",
    "Alexandrium sp.": "Alex. spp.",
    "Alexandrium tamarense": "A. tam.",
    "PSP": "PST (Last meas.)",
    "DSP": "DST (Last meas.)",
}


def get_base_feature_name(name):
    """Map a lagged predictor name (e.g. temperature_lag7) to its base predictor label."""
    return next((label for key, label in BASE_NAMES.items() if key in name), name)


def grouped_permutation_importance(model, X, y, groups, n_repeats, random_state=0):
    """
    Permutation importance of groups of columns (Brier score).

    Importance = BS(permuted) - BS(original); positive = the model gets worse without
    the predictor.

    :param groups: dict {group name: list of column names}
    :return: dict {group name: array of n_repeats importances}
    """
    rng = np.random.RandomState(random_state)  # pylint: disable=no-member
    y_arr = np.asarray(y, dtype=float)

    def brier(X_in):
        return np.mean((model.predict_proba(X_in)[:, 1] - y_arr) ** 2)

    bs_ref = brier(X)
    out = {}
    for name, cols in groups.items():
        col_idx = [X.columns.get_loc(c) for c in cols]
        vals = np.empty(n_repeats)
        for r in range(n_repeats):
            X_perm = X.copy()
            perm = rng.permutation(len(X))
            X_perm.iloc[:, col_idx] = X.iloc[perm, col_idx].values
            vals[r] = brier(X_perm) - bs_ref
        out[name] = vals
    return out


def grouped_importance_table(model, X, y, n_repeats, random_state=0):
    """Mean and SD of the grouped importance of every base predictor of X."""
    groups = {}
    for col in X.columns:
        groups.setdefault(get_base_feature_name(col), []).append(col)
    imp = grouped_permutation_importance(model, X, y, groups, n_repeats, random_state)
    return pd.DataFrame([{"feature": feat, "importance": np.mean(vals), "std": np.std(vals),
                          "n_columns": len(groups[feat])} for feat, vals in imp.items()])
