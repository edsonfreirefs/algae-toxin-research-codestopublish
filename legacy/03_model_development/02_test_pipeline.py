"""
Docstring for 03_model_development.02_test_pipeline

This script test the feature engineering pipeline of
processing data before feeding the ML models available
int ModelPipelines.py
"""
# library
import os
import json
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR  # noqa: E402
import ModelPipelines  # noqa: E402

# 0 INPUT
ML_MODEL = "XGBoost"
TOXIN = "DSP"
MODEL_STRATEGY = "monthly"
LEAD = "4"

# 1 PATHS
train_test_path = os.path.join(DATA_DIR, "train_test.csv")

# 2 READ DATA
def read_xy():
    """
    Docstring for read_xy

    Read predictors and target variables
    """
    # experiment config
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
        train_years = config.get("train_years")
        toxin_th =  config.get(TOXIN+"_th")
        predictors = config.get(MODEL_STRATEGY)[LEAD]
    # target
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i['year'] = df_i['date'].dt.year
    df_i.set_index(['location', 'date'], inplace=True)
    df_i = df_i.reset_index()
    df_i = df_i[df_i.year.isin(train_years)]
    df_i[TOXIN+"_contamination"] = 0
    df_toxin_contindex = df_i[df_i[TOXIN]>=toxin_th].index
    df_i.loc[df_toxin_contindex, TOXIN+"_contamination"] = 1
    df_i = df_i.dropna(subset=[TOXIN+"_contamination"]+predictors)
    # Subset predictors and target
    y_i = df_i[TOXIN+"_contamination"]
    x_i = df_i[predictors]
    return y_i, x_i

y, X = read_xy()

# 3 TEST FE
logtransform_dict = {}
pca_dict = {}
stand_dict = {}
zoscale_dict = {}
for log_bool in [False, True]:
    logtransform_dict[log_bool] = ModelPipelines.logscale_lice_transformer(
        log_bool).fit(
            X=X).transform(
                X)
    for pca_bool in [True, False]:
        pca_dict[log_bool, pca_bool] = ModelPipelines.pca_transformer(
            pca_bool).fit(logtransform_dict[log_bool]).transform(logtransform_dict[log_bool])
        for stand_options in ["standard", "robust", "False"]:
            stand_dict[log_bool, pca_bool, stand_options] = ModelPipelines.standardize_transformer(
            stand_options).fit(pca_dict[log_bool, pca_bool]).transform(pca_dict[log_bool, pca_bool])
            for zos_bool in [True, False]:
                zoscale_dict[log_bool,
                             pca_bool,
                             stand_options,
                             zos_bool] = ModelPipelines.zerotoone_transformer(
                                 zos_bool).fit(
                                     stand_dict[log_bool,
                                                pca_bool,
                                                stand_options]).transform(
                                                    stand_dict[log_bool,
                                                               pca_bool,
                                                               stand_options])

# 4 CHECK FOR INF AND NANS IN ALL DATA TRANSFORMATIONS
checks = []
for keys, transformed_data in zoscale_dict.items():
    df_temp = pd.DataFrame(transformed_data)
    has_nans = df_temp.isna().any().any()
    has_infs = df_temp.isin([np.inf, -np.inf]).any().any()
    checks.append({
        "log_bool": keys[0],
        "stand_options": keys[1],
        "pca_bool": keys[2],
        "zos_bool": keys[3],
        "has_nans": has_nans,
        "has_infs": has_infs
    })

df_transformation_checks = pd.DataFrame(checks)
print(df_transformation_checks)

# 5 CHECK IF OUTPUTS DEPENDING ON THE TRANFORMATION CHOICE GENERATE DIFFERENT OUTPUTS
def compare_outputs(arrs_i):
    """
    Docstring for compare_outputs
    Compare if outputs in arrs_i are equal
    :param arrs_i: list of arrays
    """
    list_bool_check = []
    for i in enumerate(arrs_i):
        for j in range(i + 1, len(arrs_i)):
            bool_result = (arrs_i[i].values == arrs_i[j].values).all().all()
            list_bool_check.append(bool_result)
    bool_output = pd.DataFrame(list_bool_check).all().item()
    bool_output = bool_output==False
    return bool_output

results = []

# Level 1: logtransform
results.append({
    "transformation_level": "log",
    "parent_options": "None",
    "outputs_are_different": compare_outputs([logtransform_dict[False], logtransform_dict[True]])
})

# Level 2: pca
log_bool = False
arrs = [pca_dict[log_bool, pca_bool] for pca_bool in [True, False]]
results.append({
    "transformation_level": "pca",
    "parent_options": f"log={log_bool}",
    "outputs_are_different": compare_outputs(arrs)
        })

# Level 3: standardization
pca_bool = False
arrs = [stand_dict[log_bool, pca_bool, opt] for opt in ["standard", "robust", "False"]]
results.append({
    "transformation_level": "stand",
    "parent_options": f"log={log_bool}, pca={pca_bool}",
    "outputs_are_different": compare_outputs(arrs)
})

# Level 4: zero-to-one scale
stand_options = "False"
arrs = [zoscale_dict[log_bool, pca_bool, stand_options, zos_bool] for zos_bool in [True, False]]
results.append({
    "transformation_level": "zoscale",
    "parent_options": f"log={log_bool}, pca={pca_bool}, stand={stand_options},",
    "outputs_are_different": compare_outputs(arrs)
})

df_differences = pd.DataFrame(results)
print(df_differences)
