# library
import pickle
import json
import os
import numpy as np
from scipy.stats import pearsonr
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, FIG_DIR, MODELS_DIR  # noqa: E402
import ModelPipelines  # noqa: E402


# 0 INPUT
ML_MODEL = "XGBoost"
N_BOOTSTRAP = 10  # reliability diagram and feature importance

train_test_path = os.path.join(DATA_DIR, "train_test.csv")

figoutput_path = FIG_DIR
os.makedirs(figoutput_path, exist_ok=True)


# 1 FUNCTIONS
def read_xy(toxin, model_strategy, lead):
    # experiment config
    with open(CONFIG_FILE, "r", encoding="utf-8") as f_i:
        config = json.load(f_i)
        test_years = config.get("test_years")
        toxin_th = config.get(toxin + "_th")
        predictors = config.get(model_strategy)[lead]
    # target
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i["year"] = df_i["date"].dt.year
    df_i.set_index(["location", "date"], inplace=True)
    df_i = df_i.reset_index()
    df_i = df_i[df_i.year.isin(test_years)]
    df_i[toxin + "_contamination"] = 0
    df_toxin_contindex = df_i[df_i[toxin] >= toxin_th].index
    df_i.loc[df_toxin_contindex, toxin + "_contamination"] = 1
    df_i = df_i.dropna()
    df_i = df_i.drop_duplicates()
    df_i.set_index(["location", "date"], inplace=True)
    # Subset predictors and target
    y_i = df_i[toxin + "_contamination"]
    X_i = df_i[predictors]
    return y_i, X_i

def compute_statistics(df_eval_i, n_bins=10):
    y_true = df_eval_i["event"]
    y_prob = df_eval_i["probability"]
    prob_true, prob_pred = calibration_curve(
        y_true,
        y_prob,
        n_bins=n_bins,
        strategy="quantile"
    )
    bin_edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    n_samples, _ = np.histogram(y_prob, bins=bin_edges)
    n_k = n_samples[n_samples > 0]
    n = len(y_true)
    o_bar = np.mean(y_true)
    unc = o_bar * (1 - o_bar)
    rel = (np.sum( n_k * ((prob_pred - prob_true) ** 2)) / n)
    res = (np.sum( n_k * ((prob_true - o_bar) ** 2) ) / n)
    bs = brier_score_loss( y_true, y_prob)
    r, _ = pearsonr( prob_pred,prob_true)
    r2 = r ** 2
    df_stats_i = pd.DataFrame({
        "N": n,
        "BS": [bs],
        "Clim": [o_bar * 100],
        "UNC": [unc],
        "RES": [res],
        "REL": [rel],
        "R2": [r2]
    }).T
    df_stats_i.columns = ["stats"]
    return df_stats_i

def read_bestparams(toxin, model_strategy, lead, rank):
    filename = "cv_hyperopt.csv"
    path_cv = os.path.join(MODELS_DIR, toxin,
        model_strategy,
        lead,
        filename)
    df_cv = pd.read_csv(path_cv)
    df_cv = df_cv.sort_values( "loss",ascending=True)
    best_params_i = df_cv.iloc[rank].to_dict()
    del best_params_i["loss"]
    del best_params_i["trial"]
    best_params_i["n_estimators"] = int(best_params_i["n_estimators"] )
    best_params_i["max_depth"] = int(best_params_i["max_depth"])
    return best_params_i

def read_trainxy(toxin, model_strategy, lead):
    """Training data, as used in 04_train_models.py."""
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
        train_years = config.get("train_years")
        toxin_th = config.get(toxin + "_th")
        predictors = config.get(model_strategy)[lead]
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i["year"] = df_i["date"].dt.year
    df_i.set_index(["location", "date"], inplace=True)
    df_i = df_i.reset_index()
    df_i = df_i[df_i.year.isin(train_years)]
    df_i[toxin + "_contamination"] = 0
    df_toxin_contindex = df_i[df_i[toxin] >= toxin_th].index
    df_i.loc[df_toxin_contindex, toxin + "_contamination"] = 1
    df_i = df_i.dropna(subset=[toxin + "_contamination"] + predictors)
    y_i = df_i[toxin + "_contamination"]
    X_i = df_i[predictors]
    return y_i, X_i

def read_trainbootstrapxy(toxin, model_strategy, lead):
    # experiment config
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)
        train_years = config.get("train_years")
        toxin_th = config.get(toxin + "_th")
        predictors = config.get(model_strategy)[lead]
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i["year"] = df_i["date"].dt.year
    df_i.set_index(["location", "date"], inplace=True)
    df_i = df_i.reset_index()
    df_i = df_i[df_i.year.isin(train_years)]
    df_i[toxin + "_contamination"] = 0
    df_toxin_contindex = df_i[df_i[toxin] >= toxin_th].index
    df_i.loc[df_toxin_contindex,toxin + "_contamination"] = 1
    df_i = df_i.dropna(subset=[toxin + "_contamination"] + predictors)
    # Resample
    df_i = resample(df_i,stratify=df_i[toxin + "_contamination"])
    # Subset predictors and target
    y_i = df_i[toxin + "_contamination"]
    X_i = df_i[predictors]
    return y_i, X_i

# 2 UNCERTAINTY RUN
for TOXIN in ["DSP", "PSP"]:
    # Collect results from both model strategies
    toxin_results = []
    for MODEL_STRATEGY in ["nfsa", "norkyst"]:
        for LEAD in ["0", "1", "2"]:
            # ---------------------------------------------------------
            # Hyperparameter uncertainty
            # ---------------------------------------------------------
            y, X = read_xy(TOXIN, MODEL_STRATEGY, LEAD)
            hyper_list = []
            # the 10 best hyperopt configurations are refitted on the training
            # data (same procedure as 04_train_models.py, which keeps only rank 1)
            y_train, X_train = read_trainxy(TOXIN, MODEL_STRATEGY, LEAD)
            for rank in range(1, 11):
                params_rank = read_bestparams(TOXIN, MODEL_STRATEGY, LEAD, rank=rank - 1)
                model = ModelPipelines.xgb_classifier_pipeline(**params_rank)
                model.fit(X_train, y_train)
                prob = model.predict_proba(X)[:, 1]
                df_eval = pd.DataFrame(
                    (prob, y),
                    index=[
                        "probability",
                        "event"
                    ]
                ).T
                df_eval.index = X.index
                df_stats = compute_statistics(
                    df_eval,
                    n_bins=10
                )
                df_stats["instance"] = rank - 1
                hyper_list.append(df_stats)
            df_hyper = pd.concat(hyper_list)
            df_hyper["experiment"] = "hyperparameters"
            # --------------------------------------------------------
            # Test dataset uncertainty
            # ---------------------------------------------------------
            modelfilename = "model.pkl"
            model_path = os.path.join(MODELS_DIR, TOXIN,
                MODEL_STRATEGY,
                LEAD)
            with open(
                os.path.join(
                    model_path,
                    modelfilename
                ),
                "rb") as f:
                model = pickle.load(f)
            df_test = pd.merge(
                X.reset_index(),
                y.reset_index(),
                on=["location", "date"]
            ).set_index(["location", "date"])
            test_list = []
            for i in range(0, N_BOOTSTRAP):
                df_test_sub = resample(
                    df_test,
                    stratify=df_test[
                        TOXIN + "_contamination"
                    ])
                X_sub = df_test_sub.drop(
                    TOXIN + "_contamination",
                    axis=1 )
                y_sub = df_test_sub[
                    TOXIN + "_contamination"
                ]
                prob = model.predict_proba(
                    X_sub
                )[:, 1]
                df_eval = pd.DataFrame(
                    (prob, y_sub),
                    index=[
                        "probability",
                        "event"
                    ]).T
                df_eval.index = X_sub.index
                df_stats = compute_statistics(
                    df_eval,
                    n_bins=10)
                df_stats["instance"] = i
                test_list.append(df_stats)
            df_testboot = pd.concat(test_list)
            df_testboot["experiment"] = "test_bootstrap"
            # ---------------------------------------------------------
            # Train data uncertainty
            # ---------------------------------------------------------
            best_params = read_bestparams(
                TOXIN,
                MODEL_STRATEGY,
                LEAD,
                rank=0)
            train_list = []
            for i in range(0, N_BOOTSTRAP):
                y_res, X_res = read_trainbootstrapxy(
                    TOXIN,
                    MODEL_STRATEGY,
                    LEAD)
                pipe_model = ModelPipelines.xgb_classifier_pipeline
                model = pipe_model(**best_params)
                model.fit(X_res,y_res)
                prob = model.predict_proba(X)[:, 1]
                df_eval = pd.DataFrame((prob, y), index=["probability","event"]).T
                df_eval.index = X.index
                df_stats = compute_statistics(df_eval,n_bins=10)
                df_stats["instance"] = i
                train_list.append(df_stats)
            df_trainboot = pd.concat(train_list)
            df_trainboot["experiment"] = "train_bootstrap"
            # ---------------------------------------------------------
            # Concatenate uncertainty experiments
            # ---------------------------------------------------------
            df = pd.concat([df_hyper,df_testboot, df_trainboot])
            df["model_strategy"] = f"{MODEL_STRATEGY}_{LEAD}"
            toxin_results.append(df)
    # -------------------------------------------------------------
    #  Concatenate all leads for this model strategy
    # -------------------------------------------------------------
    df_strategy = pd.concat(toxin_results)

    # 3 PLOT BOXPLOTS
    # -------------------------------------------------------------
    # Combine both model strategies
    # -------------------------------------------------------------
    # Select Brier Score
    df_bs = df_strategy.loc["BS"].copy()
    # -------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------
    fig = plt.figure(figsize=(8, 4))
    ax = plt.subplot(1,1,1)
    sns.boxplot(
        x="model_strategy",
        y="stats",
        order=["norkyst_0", "norkyst_1", "norkyst_2", "nfsa_0", "nfsa_1", "nfsa_2"],
        data=df_bs,
        hue="experiment",
        ax=ax
    )
    ax.set_ylim((0.05, 0.2))
    ax.set_ylabel("BS")
    ax.set_xlabel("")
    handles, labels = ax.get_legend_handles_labels()
    label_mapping = {
        "hyperparameters": "Hyperparameter Choice",
        "test_bootstrap": "Testing Data Selection",
        "train_bootstrap": "Training Data Selection"
    }
    new_labels = [label_mapping.get(label,label) for label in labels]
    ax.legend(handles, new_labels,title="")
    ax.set_xticklabels([
        "Norkyst\nLead 0",
        "Norkyst\nLead 1",
        "Norkyst\nLead 2",
        "Norkyst+NFSA\nLead 0",
        "Norkyst+NFSA\nLead 1",
        "Norkyst+NFSA\nLead 2"
    ])
    plt.tight_layout()
    fig.savefig(os.path.join(figoutput_path,f"model_unce_{TOXIN}.png"), dpi=150)
