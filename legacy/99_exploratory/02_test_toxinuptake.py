"""
Docstring for 99_exploratory.02_test_toxinuptake

Simulates toxin uptake and depuration dynamics based on the differential equation:
    dT / dt = beta * C(t) - gamma * T(t)

Where:
    - T(t) : Toxin concentration in shellfish at time t
    - C(t) : Phytoplankton cell concentration at time t (e.g. Alexandrium tamarense / sp. for PSP, Dinophysis for DSP)
    - beta : Uptake rate constant (default: 0.03 day^-1)
    - gamma : Depuration rate constant (default: 0.15 day^-1)
    - t : Time in days

The script runs forward numerical integration on a daily grid (interpolating algal concentrations)
and plots a time series comparing observed toxin concentrations with the model-estimated toxin profile
for a configurable station (default: Nordreisa).
"""

# Library
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import CONFIG_FILE, DATA_DIR, FIG_DIR  # noqa: E402

# 0 INPUT & CONFIGURATION
STATION_NAME = "Nordreisa"
BETA = 0.1     # Uptake rate constant (day^-1)
GAMMA = 0.1    # Depuration rate constant (day^-1)

# Paths
PATH_RAW_DATA = os.path.join(DATA_DIR, "toxins_spatialqcapplied.csv")
PATH_CONFIG = CONFIG_FILE
FIGOUTPUT_PATH = FIG_DIR
os.makedirs(FIGOUTPUT_PATH, exist_ok=True)

# 1 DATA PREPARATION FOR STATION
def load_station_data(station_name, path_data=PATH_RAW_DATA, min_year=2012):
    """
    Load monitoring data for the specified station, filter by start year, and sort by date.
    """
    df = pd.read_csv(path_data)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["location"] == station_name]
    df = df[df["year"] >= min_year]   
    df = df.sort_values(by="date").reset_index(drop=True)
    # Combined target species concentrations
    df["PSP_algae"] = df["Alexandrium tamarense"]
    df["DSP_algae"] = df["D. acuminata"] +  df["D. acuta"]*5 + df["D. norvegica"]/4
    return df


# 2 NUMERICAL INTEGRATION OF TOXIN UPTAKE & DEPURATION MODEL
def simulate_toxin_dynamics(df_station, algae_col, beta=BETA, gamma=GAMMA, dt_days=1.0):
    """
    Simulate toxin dynamics on a daily continuous time grid:
        dT/dt = beta * C(t) - gamma * T(t)
    
    Using exact integration per step:
        T(t + dt) = T(t) * exp(-gamma * dt) + (beta * C(t) / gamma) * (1 - exp(-gamma * dt))
    """
    if df_station.empty or df_station["date"].nunique() < 2:
        return pd.DataFrame()
    # Create daily regular date range
    start_date = df_station["date"].min()
    end_date = df_station["date"].max()
    daily_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    # Resample / reindex algae concentration to daily grid with linear interpolation
    df_daily = pd.DataFrame({"date": daily_dates})
    df_sub = df_station[["date", algae_col]].dropna(subset=["date"]).drop_duplicates(subset=["date"])
    df_daily = pd.merge(df_daily, df_sub, on="date", how="left")
    # Interpolate algae concentrations across days (linearly, fill leading/trailing with 0)
    df_daily = df_daily.set_index("date")
    df_daily[algae_col] = df_daily[algae_col].interpolate(method="time").fillna(0.0)
    df_daily = df_daily.reset_index()
    # Forward simulation
    n_days = len(df_daily)
    c_arr = df_daily[algae_col].values
    t_arr = np.zeros(n_days, dtype=float)
    # Initial state
    t_curr = 0.0
    for i in range(n_days):
        c_val = c_arr[i]
        # Analytic solution for constant C over step dt
        if gamma > 0:
            t_curr = t_curr * np.exp(-gamma * dt_days) + (beta * c_val / gamma) * (1.0 - np.exp(-gamma * dt_days))
        else:
            t_curr = t_curr + beta * c_val * dt_days
        t_arr[i] = max(0.0, t_curr)
    df_daily["toxin_est"] = t_arr
    return df_daily


def simulate_toxin_dynamics_assimilated(df_station, algae_col, toxin_col, beta=BETA, gamma=GAMMA, nudge_factor=0.5, dt_days=1.0):
    """
    Simulate toxin dynamics with data assimilation (nudging) towards observed toxin measurements.
    
    When an observation T_obs is available on day t:
        T_assimilated(t) = T_model(t) + nudge_factor * (T_obs(t) - T_model(t))
    
    Parameters:
        df_station : pd.DataFrame
            Station data containing date, algae, and observed toxin columns.
        algae_col : str
            Column name for phytoplankton concentration.
        toxin_col : str
            Column name for observed toxin concentration.
        beta : float
            Uptake rate constant (day^-1).
        gamma : float
            Depuration rate constant (day^-1).
        nudge_factor : float
            Weight for assimilation (0 = pure model, 1 = full replacement with observation).
        dt_days : float
            Integration time step in days.
    """
    if df_station.empty or df_station["date"].nunique() < 2:
        return pd.DataFrame()

    # Create daily regular date range
    start_date = df_station["date"].min()
    end_date = df_station["date"].max()
    daily_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df_daily = pd.DataFrame({"date": daily_dates})

    # Merge algae and observed toxin
    df_sub = df_station[["date", algae_col, toxin_col]].dropna(subset=["date"]).drop_duplicates(subset=["date"])
    df_daily = pd.merge(df_daily, df_sub, on="date", how="left")

    # Interpolate algae concentrations across days
    df_daily = df_daily.set_index("date")
    df_daily[algae_col] = df_daily[algae_col].interpolate(method="time").fillna(0.0)
    df_daily = df_daily.reset_index()

    # Forward simulation with nudging
    n_days = len(df_daily)
    c_arr = df_daily[algae_col].values
    obs_arr = df_daily[toxin_col].values
    t_arr = np.zeros(n_days, dtype=float)

    t_curr = 0.0
    for i in range(n_days):
        c_val = c_arr[i]
        # Analytic integration step
        if gamma > 0:
            t_curr = t_curr * np.exp(-gamma * dt_days) + (beta * c_val / gamma) * (1.0 - np.exp(-gamma * dt_days))
        else:
            t_curr = t_curr + beta * c_val * dt_days

        # Nudge state if observed measurement exists
        if not np.isnan(obs_arr[i]):
            t_curr = t_curr + nudge_factor * (obs_arr[i] - t_curr)

        t_curr = max(0.0, t_curr)
        t_arr[i] = t_curr

    df_daily["toxin_est"] = t_arr
    return df_daily


# 3 RUN SIMULATION FOR STATION
df_station = load_station_data(STATION_NAME)

# Run model for PSP (Alexandrium tamarense / Alexandrium sp.)
df_sim_psp = simulate_toxin_dynamics(df_station, algae_col="PSP_algae", beta=BETA, gamma=GAMMA)

# Run model for DSP (Dinophysis species)
df_sim_dsp = simulate_toxin_dynamics(df_station, algae_col="DSP_algae", beta=BETA, gamma=GAMMA)

# 4 PLOT TIME SERIES COMPARISON
toxin_configs = [
    {
        "name": "PSP",
        "title": "PST",
        "ylabel_toxin": "PST ($μgSTX.kg^{-1}$)",
        "ylabel_algae": "Alexandrium ($cells.L^{-1}$)",
        "df_sim": df_sim_psp,
        "algae_col": "PSP_algae",
        "obs_col": "PSP"
    },
    {
        "name": "DSP",
        "title": "DST",
        "ylabel_toxin": "DST ($μg.kg^{-1}$)",
        "ylabel_algae": "Dinophysis ($cells.L^{-1}$)",
        "df_sim": df_sim_dsp,
        "algae_col": "DSP_algae",
        "obs_col": "DSP"
    }
]
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 8), sharex=False)
for i, df_i, toxin_name in zip([0, 1], [df_sim_psp, df_sim_dsp], ["PSP", "DSP"]):
    ax = axes[i]
    # Calculate R2 between observed toxin and model estimated toxin on matching observation dates
    df_eval = pd.merge(
        df_station[["date", toxin_name]].dropna(),
        df_i[["date", "toxin_est"]].dropna(),
        on="date",
        how="inner"
    )
    if len(df_eval) > 2 and df_eval[toxin_name].nunique() > 1 and df_eval["toxin_est"].nunique() > 1:
        r_val, p_val = pearsonr(df_eval[toxin_name], df_eval["toxin_est"])
        r2_val = r_val ** 2
        sig_str = "*" if p_val < 0.05 else ""
        stats_label = f" (R² = {r2_val:.2f}{sig_str})"
    else:
        stats_label = ""

    # 4.1 Plot Model Estimated Toxin (Continuous line)
    sns.lineplot(
        data=df_i,
        x="date",
        y="toxin_est",
        color="#1f77b4",
        linewidth=1.8,
        label=rf"Estimated Toxin ($\beta={BETA}, \gamma={GAMMA}$){stats_label}",
        ax=ax,
        zorder=2
    )
    # 4.2 Plot Observed Toxin Concentrations (Points)
    sns.scatterplot(
        data=df_station,
        x="date",
        y=toxin_name,
        color="black",
        s=45,
        alpha=0.8,
        edgecolor="w",
        linewidth=0.5,
        label=f"Observed {toxin_name}",
        ax=ax,
        zorder=3
    )
    title_name = "PST" if toxin_name == "PSP" else "DST"
    ylabel_name = "PST ($μgSTX.kg^{-1}$)" if toxin_name == "PSP" else "DST ($μg.kg^{-1}$)"
    ax.set_title(title_name, fontsize=14, weight="bold")
    ax.set_ylabel(ylabel_name, fontsize=12)
    ax.legend(title="", loc="upper left")
    plt.setp(ax.get_xticklabels(), rotation=90)
    if i == 1:
        ax.set_xlabel("Date", fontsize=12)
    else:
        ax.set_xlabel("")

sns.despine()
plt.tight_layout()
output_fig_file = os.path.join(FIGOUTPUT_PATH, f"99_toxinuptake_model_{STATION_NAME.lower()}.png")
fig.savefig(output_fig_file, dpi=150)
print(f"Comparison plot successfully saved to {output_fig_file}")
