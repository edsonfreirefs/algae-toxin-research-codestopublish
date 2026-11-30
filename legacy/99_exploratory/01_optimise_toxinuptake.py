"""
Docstring for 99_exploratory.01_optimise_toxinuptake

Grid search optimization of uptake rate constant (beta) and depuration rate constant (gamma)
for the toxin uptake differential equation:
    dT / dt = beta * C(t) - gamma * T(t)

Using the whole training dataset (all stations, train years).
Continuous segments are created per station where the time gap between consecutive observations <= 35 days.
Generates 2D heatmaps of R^2 and MAE across the beta and gamma parameter space for both PSP and DSP.
"""

# Library
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, FIG_DIR  # noqa: E402

# 0 CONFIGURATION & PATHS
MAX_GAP_DAYS = 35
PATH_RAW_DATA = os.path.join(DATA_DIR, "toxins_spatialqcapplied.csv")
PATH_CONFIG = CONFIG_FILE
FIGOUTPUT_PATH = FIG_DIR
os.makedirs(FIGOUTPUT_PATH, exist_ok=True)

# Parameter search grid
# beta (uptake rate): [0.001 to 0.5]
# gamma (depuration rate): [0.01 to 0.5]
BETA_VALUES = np.round(np.linspace(0.001, 0.1, 10), 4)
GAMMA_VALUES = np.round(np.linspace(0.001, 0.1, 10), 4)


# 1 LOAD AND PREPARE TRAINING DATASET
def load_training_data():
    """Load and prepare training data with continuous segments <= max_gap_days."""
    with open(PATH_CONFIG, "r", encoding="utf-8") as f_cfg:
        config = json.load(f_cfg)
        train_years = config.get("train_years", list(range(2012, 2021)))

    df = pd.read_csv(PATH_RAW_DATA)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["year"].isin(train_years)]
    df = df.sort_values(by=["location", "date"]).reset_index(drop=True)
    algae_cols = [
        "Alexandrium tamarense",
        "Alexandrium sp.",
        "D. acuminata",
        "D. acuta",
        "D. norvegica",
        "Pseudo-nitzschia sp.",
        "Pseudo-nitzschia seriata"
    ]
    for col in algae_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)
    # Combined target species concentrations
    if "Alexandrium tamarense" in df.columns and "Alexandrium sp." in df.columns:
        df["PSP_algae"] = df["Alexandrium tamarense"] + df["Alexandrium sp."]
    elif "Alexandrium tamarense" in df.columns:
        df["PSP_algae"] = df["Alexandrium tamarense"]
    elif "Alexandrium sp." in df.columns:
        df["PSP_algae"] = df["Alexandrium sp."]
    else:
        df["PSP_algae"] = 0.0
    dinophysis_cols = [c for c in ["D. acuminata", "D. acuta", "D. norvegica"] if c in df.columns]
    if dinophysis_cols:
        df["DSP_algae"] = df[dinophysis_cols].sum(axis=1)
    else:
        df["DSP_algae"] = 0.0
    return df


def extract_continuous_segments(df_loc, max_gap_days=MAX_GAP_DAYS):
    """Split station records into sub-sequences where interval between observations <= max_gap_days."""
    segments = []
    current_seg = []
    prev_date = None

    for _, row in df_loc.iterrows():
        curr_date = row["date"]
        if prev_date is None or (curr_date - prev_date).days <= max_gap_days:
            current_seg.append(row)
        else:
            if len(current_seg) >= 2:
                segments.append(pd.DataFrame(current_seg))
            current_seg = [row]
        prev_date = curr_date

    if len(current_seg) >= 2:
        segments.append(pd.DataFrame(current_seg))

    return segments


def prepare_fast_segment_arrays(df, toxin_col, algae_col, max_gap_days=MAX_GAP_DAYS):
    """Pre-interpolate daily algal concentrations and extract observation indices per segment."""
    prepared = []
    for _, df_loc in df.groupby("location"):
        df_sub = df_loc.dropna(subset=[toxin_col, algae_col])
        if len(df_sub) < 2:
            continue
        segs = extract_continuous_segments(df_sub, max_gap_days=max_gap_days)
        for seg in segs:
            seg = seg.sort_values(by="date").reset_index(drop=True)
            daily_dates = pd.date_range(seg["date"].min(), seg["date"].max(), freq="D")
            df_daily = pd.DataFrame({"date": daily_dates})
            df_daily = pd.merge(df_daily, seg[["date", algae_col, toxin_col]], on="date", how="left")
            df_daily = df_daily.set_index("date")
            df_daily[algae_col] = df_daily[algae_col].interpolate(method="time").fillna(0.0)

            obs_mask = ~df_daily[toxin_col].isna()
            obs_indices = np.where(obs_mask)[0]
            obs_values = df_daily[toxin_col].values[obs_indices]
            c_array = df_daily[algae_col].values

            if len(obs_indices) >= 2:
                prepared.append((c_array, obs_indices, obs_values))

    return prepared


# 2 FAST EVALUATION OVER PARAMETER GRID
def evaluate_grid(prepared_segments, beta_vals, gamma_vals, dt_days=1.0):
    """Evaluate R^2 and MAE across 2D grid of beta and gamma values."""
    n_beta = len(beta_vals)
    n_gamma = len(gamma_vals)

    r2_grid = np.zeros((n_gamma, n_beta), dtype=float)
    mae_grid = np.zeros((n_gamma, n_beta), dtype=float)

    for g_idx, gamma in enumerate(gamma_vals):
        exp_factor = np.exp(-gamma * dt_days)
        one_minus_exp = 1.0 - exp_factor

        for b_idx, beta in enumerate(beta_vals):
            coeff = (beta * dt_days) if gamma == 0 else (beta / gamma) * one_minus_exp

            all_obs = []
            all_preds = []

            for c_arr, obs_idx, obs_vals in prepared_segments:
                n_days = len(c_arr)
                t_arr = np.zeros(n_days, dtype=float)
                t_curr = 0.0

                for d in range(n_days):
                    if gamma > 0:
                        t_curr = t_curr * exp_factor + coeff * c_arr[d]
                    else:
                        t_curr = t_curr + coeff * c_arr[d]
                    t_arr[d] = max(0.0, t_curr)

                all_preds.extend(t_arr[obs_idx])
                all_obs.extend(obs_vals)

            obs_np = np.array(all_obs)
            preds_np = np.array(all_preds)

            # Compute MAE
            mae_grid[g_idx, b_idx] = mean_absolute_error(obs_np, preds_np)

            # Compute R^2
            if np.std(preds_np) > 1e-6 and np.std(obs_np) > 1e-6:
                r_val, _ = pearsonr(obs_np, preds_np)
                r2_grid[g_idx, b_idx] = max(0.0, r_val ** 2)
            else:
                r2_grid[g_idx, b_idx] = 0.0

    return r2_grid, mae_grid


# 3 RUN GRID SEARCH FOR PSP AND DSP
df_train = load_training_data()
print(f"Loaded training data across {df_train['location'].nunique()} locations.")

psp_segments = prepare_fast_segment_arrays(df_train, toxin_col="PSP", algae_col="PSP_algae")
dsp_segments = prepare_fast_segment_arrays(df_train, toxin_col="DSP", algae_col="DSP_algae")

print(f"PSP: {len(psp_segments)} continuous segments prepared.")
print(f"DSP: {len(dsp_segments)} continuous segments prepared.")

r2_psp, mae_psp = evaluate_grid(psp_segments, BETA_VALUES, GAMMA_VALUES)
r2_dsp, mae_dsp = evaluate_grid(dsp_segments, BETA_VALUES, GAMMA_VALUES)

# Optimal parameters
best_psp_r2_idx = np.unravel_index(np.argmax(r2_psp), r2_psp.shape)
best_psp_mae_idx = np.unravel_index(np.argmin(mae_psp), mae_psp.shape)
best_dsp_r2_idx = np.unravel_index(np.argmax(r2_dsp), r2_dsp.shape)
best_dsp_mae_idx = np.unravel_index(np.argmin(mae_dsp), mae_dsp.shape)

print("\n--- OPTIMIZATION RESULTS ---")
print(f"PSP Best R²:  {r2_psp[best_psp_r2_idx]:.4f} at beta={BETA_VALUES[best_psp_r2_idx[1]]}, gamma={GAMMA_VALUES[best_psp_r2_idx[0]]}")
print(f"PSP Best MAE: {mae_psp[best_psp_mae_idx]:.4f} at beta={BETA_VALUES[best_psp_mae_idx[1]]}, gamma={GAMMA_VALUES[best_psp_mae_idx[0]]}")
print(f"DSP Best R²:  {r2_dsp[best_dsp_r2_idx]:.4f} at beta={BETA_VALUES[best_dsp_r2_idx[1]]}, gamma={GAMMA_VALUES[best_dsp_r2_idx[0]]}")
print(f"DSP Best MAE: {mae_dsp[best_dsp_mae_idx]:.4f} at beta={BETA_VALUES[best_dsp_mae_idx[1]]}, gamma={GAMMA_VALUES[best_dsp_mae_idx[0]]}")


# 4 PLOT HEATMAPS FOR R2 AND MAE
sns.set_theme(style="white")
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(16, 12))

gamma_labels = [f"{g:.3f}" for g in GAMMA_VALUES]
beta_labels = [f"{b:.3f}" for b in BETA_VALUES]

# 4.1 PSP R2 Heatmap
sns.heatmap(
    r2_psp,
    ax=axes[0, 0],
    cmap="viridis",
    xticklabels=beta_labels,
    yticklabels=gamma_labels,
    cbar_kws={"label": "R²"}
)
axes[0, 0].set_title("PST - Coefficient of Determination (R²)", fontsize=13, weight="bold")
axes[0, 0].set_xlabel("Uptake Rate (β, day⁻¹)", fontsize=11)
axes[0, 0].set_ylabel("Depuration Rate (γ, day⁻¹)", fontsize=11)
axes[0, 0].invert_yaxis()

# 4.2 PSP MAE Heatmap
sns.heatmap(
    mae_psp,
    ax=axes[0, 1],
    cmap="viridis_r",
    xticklabels=beta_labels,
    yticklabels=gamma_labels,
    cbar_kws={"label": "MAE (μgSTX.kg⁻¹)"}
)
axes[0, 1].set_title("PST - Mean Absolute Error (MAE)", fontsize=13, weight="bold")
axes[0, 1].set_xlabel("Uptake Rate (β, day⁻¹)", fontsize=11)
axes[0, 1].set_ylabel("Depuration Rate (γ, day⁻¹)", fontsize=11)
axes[0, 1].invert_yaxis()

# 4.3 DSP R2 Heatmap
sns.heatmap(
    r2_dsp,
    ax=axes[1, 0],
    cmap="viridis",
    xticklabels=beta_labels,
    yticklabels=gamma_labels,
    cbar_kws={"label": "R²"}
)
axes[1, 1].set_title("DST - Mean Absolute Error (MAE)", fontsize=13, weight="bold")
axes[1, 0].set_title("DST - Coefficient of Determination (R²)", fontsize=13, weight="bold")
axes[1, 0].set_xlabel("Uptake Rate (β, day⁻¹)", fontsize=11)
axes[1, 0].set_ylabel("Depuration Rate (γ, day⁻¹)", fontsize=11)
axes[1, 0].invert_yaxis()

# 4.4 DSP MAE Heatmap
sns.heatmap(
    mae_dsp,
    ax=axes[1, 1],
    cmap="viridis_r",
    xticklabels=beta_labels,
    yticklabels=gamma_labels,
    cbar_kws={"label": "MAE (μg.kg⁻¹)"}
)
axes[1, 1].set_xlabel("Uptake Rate (β, day⁻¹)", fontsize=11)
axes[1, 1].set_ylabel("Depuration Rate (γ, day⁻¹)", fontsize=11)
axes[1, 1].invert_yaxis()

plt.tight_layout()
output_fig_file = os.path.join(FIGOUTPUT_PATH, "99_toxinuptake_parameter_heatmaps.png")
fig.savefig(output_fig_file, dpi=200)
print(f"\nHeatmap figure successfully saved to {output_fig_file}")
