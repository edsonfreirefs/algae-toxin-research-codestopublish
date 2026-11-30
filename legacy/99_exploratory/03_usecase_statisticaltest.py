"""
Docstring for 99_exploratory.03_usecase_statisticaltest

Estimate reliability diagrams for the stations of use cases.
"""
# library
import os
import pickle
import json
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from scipy.stats import pearsonr
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, FIG_DIR, MODELS_DIR  # noqa: E402

# 0 INPUT
ML_MODEL = "XGBoost"
N_BOOTSTRAP = 1000 # reliabiliy diagram and feature importance
COMPANY = "lyngenskjell"
path_out = os.path.join(FIG_DIR, "usecasetest")
os.makedirs(path_out, exist_ok=True)
train_test_path = os.path.join(DATA_DIR, "train_test.csv")

usecase_dict = {"lyngenskjell": ["Nordreisa"],
                "norgeskjell": ["Straumen,Rissa",
                                "Gjøvika",
                                "Møriholmen",
                                "Heggbærvika",
                                "Askerholmen",
                                "TjuvholmenStrandholmen",
                                "Breivika",
                                "Kobbskjæret",
                                "Skogvika,Leirfjord"]}

def read_xy():
    """
    Docstring for read_xy
    read test predictors and predicted values.
    """
    # experiment config
    with open(CONFIG_FILE, "r", encoding="utf-8") as f_i:
        config = json.load(f_i)
        test_years = config.get("test_years")
        toxin_th =  config.get(TOXIN+"_th")
        predictors = config.get(MODEL_STRATEGY)[LEAD]
    # target
    df_i = pd.read_csv(train_test_path)
    df_i["date"] = pd.to_datetime(df_i["date"])
    df_i['year'] = df_i['date'].dt.year
    df_i.set_index(['location', 'date'], inplace=True)
    locations_i = usecase_dict[COMPANY]
    df_i = df_i.loc[locations_i]
    df_i = df_i.reset_index()
    df_i = df_i[df_i.year.isin(test_years)]
    df_i[TOXIN+"_contamination"] = 0
    df_toxin_contindex = df_i[df_i[TOXIN]>=toxin_th].index
    df_i.loc[df_toxin_contindex, TOXIN+"_contamination"] = 1
    df_i = df_i.dropna()#(subset=[TOXIN+"_contamination"]+predictors)
    df_i.set_index(['location', 'date'], inplace=True)
    df_i = df_i.drop_duplicates()
    # Subset predictors and target
    y_i = df_i[TOXIN+"_contamination"]
    x_i = df_i[predictors]
    return y_i, x_i

def compute_statistics(df_eval_i, bs_per_i, bs_clim_i, n_bins=10):
    y_true = df_eval_i["event"]
    y_prob = df_eval_i['probability']
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
    bin_edges = np.quantile(y_prob, np.linspace(0,1,n_bins+1))
    n_samples, _ = np.histogram(y_prob, bins=bin_edges)
    n_k = n_samples[n_samples > 0]
    n = len(y_true)
    o_bar = np.mean(y_true)
    unc = o_bar * (1 - o_bar)
    rel = np.sum(n_k * ((prob_pred - prob_true) ** 2)) / n
    res = np.sum(n_k * ((prob_true - o_bar) ** 2)) / n
    bs = brier_score_loss(y_true, y_prob)
    r, _ = pearsonr(prob_pred, prob_true)
    r2 = r**2
    ssc = 1.0 - (bs / bs_clim_i)
    ssp = 1.0 - (bs / bs_per_i)
    df_stats_i = pd.DataFrame({
        'N': n,
        'BS': [bs],
        "SSc": [ssc],
        "SSp": [ssp],
        'Clim': [o_bar*100],
        'UNC': [unc],
        'RES': [res],
        'REL': [rel],
        'R2': [r2]
    }).T
    df_stats_i.columns = ['stats']
    return df_stats_i

def compute_bootstrap_calibration_curve(df_eval_i, n_bins=10, n_bootstraps=1000):
    bootstrap_results = []
    for i in range(n_bootstraps):
        df_resampled = df_eval_i.sample(frac=1.0, replace=True)
        y_true = df_resampled["event"]
        y_prob = df_resampled["probability"]
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
        # include bin index so we can group across bootstraps
        bins = list(range(len(prob_true)))
        df_calcurve_i = pd.DataFrame({
            'bin': bins,
            'freq': prob_true * 100,
            'probability': prob_pred * 100,
            'instance': i
        })
        bootstrap_results.append(df_calcurve_i)
    return pd.concat(bootstrap_results, ignore_index=True)

def plot_reliability_diagram(df_calcurve_i, stats_dict_i):
    plt.figure(figsize=(6, 6))
    sns.set_theme(style="whitegrid")
    ax1 = plt.gca()
    # Aggregate bootstrap
    grouped = df_calcurve_i.groupby('bin')
    median_x = grouped['probability'].median()
    median_y = grouped['freq'].median()
    x_low = grouped['probability'].quantile(0.025)
    x_high = grouped['probability'].quantile(0.975)
    y_low = grouped['freq'].quantile(0.025)
    y_high = grouped['freq'].quantile(0.975)
    # Plot median curve
    ax1.plot(median_x.values,
            median_y.values,
            "o",
            markersize=5,
            linewidth=1.5,
            color="#1f77b4",
            alpha=0.9,
            label="Model median")
    sns.regplot(x=median_x.values,
                y=median_y.values,
                color="#1f77b4",
                scatter=False,
                ci=None)
    # 95% CI
    for i in median_x.index:
        mx = median_x.loc[i]
        my = median_y.loc[i]
        xl = x_low.loc[i]
        xh = x_high.loc[i]
        yl = y_low.loc[i]
        yh = y_high.loc[i]
        ax1.vlines(x=mx, ymin=yl, ymax=yh, colors="#1f77b4", alpha=0.6, linewidth=2)
        ax1.hlines(y=my, xmin=xl, xmax=xh, colors="#1f77b4", alpha=0.6, linewidth=2)
    ax1.plot([0, 100],
            [0, 100],
            "k--",
            lw=2)
    ax1.set_xlabel("Predicted Probability (%)", fontsize=14, weight="bold")
    ax1.set_ylabel("Observed Frequency (%)", fontsize=14, weight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.set_xticks(np.arange(0, 101, 10))
    ax1.set_yticks(np.arange(0, 101, 10))
    ax1.grid(True, linestyle=":", linewidth=1, alpha=0.7)
    sns.despine(ax=ax1)
    # histogram
    ax2 = ax1.twinx()
    hist_vals, _, _ = ax2.hist(df_eval["probability"] * 100,
                                bins=np.arange(0, 101, 10),
                                color="gray",
                                alpha=0.25,
                                edgecolor="black",
                                log=True)
    ax2.set_ylim(1, max(hist_vals)*1.5)
    ax2.set_ylabel("N", fontsize=13)
    ax2.yaxis.label.set_color("gray")
    ax2.tick_params(axis='y', colors='gray', labelsize=11)
    ax2.grid(False)
    # Add text with stats in the plot
    stats_text = (
        f"N: {stats_dict_i['N']:.0f}\n"
        f"OF: {stats_dict_i['Clim']:.1f}%\n"
        f"SSc: {stats_dict_i['SSc']:.2f}\n"
        f"SSp: {stats_dict_i['SSp']:.2f}\n"
        f"BS: {stats_dict_i['BS']:.3f}\n"
        f"RES: {stats_dict_i['RES']:.3f}\n"
        f"REL: {stats_dict_i['REL']:.3f}\n"
        f"$R^2$: {stats_dict_i['R2']:.2f}"
    )
    # stats text box
    ax1.text(
        0.98, 0.02,
        stats_text,
        fontsize=12,
        bbox=dict(facecolor='white', alpha=0.95, edgecolor='gray'),
        ha='right', va='bottom',
        transform=ax1.transAxes
    )
    plt.tight_layout()
    plt.savefig(os.path.join(path_out,
                            f"{COMPANY}_{TOXIN}_{MODEL_STRATEGY}_{LEAD}_reliability_diagram.png"),
                            dpi=150)
    plt.close()

# 1 STATISTICS
df_stats_all = []

for TOXIN in ["DSP", "PSP"]:
    # climatology benchmark
    path_clim = os.path.join(MODELS_DIR, TOXIN,
                                "clim",
                                "clim_stats.csv")
    df_climstats = pd.read_csv(path_clim, index_col=0)
    bs_clim = float(df_climstats.loc['Brier_Score', 'stats'])

    # persistence benchmark (for monthy strategy)
    path_per = os.path.join(MODELS_DIR, TOXIN,
                            "per",
                            "per_stats.csv")
    df_perstats = pd.read_csv(path_per, index_col=0)
    bs_per = float(df_perstats.loc['Brier_Score', 'stats'])

    for MODEL_STRATEGY, LEAD in zip(["norkyst", "norkyst", "norkyst", "nfsa", "nfsa", "nfsa"],
                                    ["0", "1", "2", "0", "1", "2"]):
        # ml model
        modelfilename = "model.pkl"
        model_path = os.path.join(MODELS_DIR, TOXIN, MODEL_STRATEGY, LEAD)
        with open(os.path.join(model_path, modelfilename), "rb") as f:
            model = pickle.load(f)

        # target and predictors
        y, X = read_xy()

        # predict test data
        prob = model.predict_proba(X)[:,1]
        df_eval = pd.DataFrame((prob, y),
                               index=["probability",
                                      "event"]).T
        df_eval.index = X.index

        # stats
        df_stats = compute_statistics(df_eval,
                                      bs_clim_i=bs_clim,
                                      bs_per_i=bs_per,
                                      n_bins=10)

        # add identifiers
        df_stats["TOXIN"] = TOXIN
        df_stats["MODEL_STRATEGY"] = MODEL_STRATEGY
        df_stats["LEAD"] = LEAD

        # collect statistics
        df_stats_all.append(df_stats)

        stats_dict = df_stats.to_dict()["stats"]

        # calbration curve bootstraping
        df_calcurve = compute_bootstrap_calibration_curve(df_eval,
                                                          n_bins=10,
                                                          n_bootstraps=N_BOOTSTRAP)

        # reliability diagram
        plot_reliability_diagram(df_calcurve, stats_dict)

# 2 SAVE ALL STATISTICS
df_stats_all = pd.concat(df_stats_all)

df_stats_all.to_csv(os.path.join(path_out,
                                 f"{COMPANY}_all_stats.csv"))