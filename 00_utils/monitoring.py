"""
Toxin and algae monitoring data (00_data/toxins_spatialqcapplied.csv) and their
weekly lags, used as predictors of the Norkyst+NFSA models.
"""
import pandas as pd
from paths import CONFIG, RAW_FILE


def read_samples():
    """Toxin samples of the study period (first_year onwards, DSP or PSP measured)."""
    df = pd.read_csv(RAW_FILE)
    df = df[df.year >= CONFIG["preprocessing"]["first_year"]]
    return df.dropna(subset=["DSP", "PSP"], how="all")


def weekly(df):
    """
    One row per station and calendar week (Year-Week, weeks starting on Monday): the
    first non-missing value of every column in that week.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df.date)
    df["dateweek"] = df["date"].dt.strftime("%Y-%W")
    return df.groupby(["location", "dateweek"]).first()


def lagged_values(df_ref, df_src, columns, lag):
    """
    Values of `columns` measured at the same station `lag` weeks before each sample.

    :param df_ref: weekly() table of the samples to predict
    :param df_src: weekly() table of the measurements
    :param lag: lag in weeks (0 = same week)
    :return: DataFrame with location, date (of the sample) and <column>_lag<lag>
    """
    rows = []
    for (location, week), date in df_ref["date"].items():
        week_start = pd.to_datetime(week + "-1", format="%Y-%W-%w")
        past_week = (week_start - pd.DateOffset(weeks=lag)).strftime("%Y-%W")
        if (location, past_week) not in df_src.index:
            continue
        row = df_src.loc[(location, past_week), columns].to_frame().T
        row.columns = [f"{col}_lag{lag}" for col in row.columns]
        row["location"] = location
        row["date"] = date.strftime("%Y-%m-%d")
        rows.append(row.reset_index(drop=True))
    return pd.concat(rows)
