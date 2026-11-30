"""
Training and test data of the toxin event models, read from 00_data/train_test.csv.

An event is a toxin value at or above the detection threshold <toxin>_th of
ExperimentConfig.json. The time split uses train_years and test_years.
"""
import pandas as pd
from paths import CONFIG, TRAIN_TEST_FILE


def read_table():
    """The modelling table with a parsed date and the year (one row per sample)."""
    df = pd.read_csv(TRAIN_TEST_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    return df


def add_event(df, toxin):
    """Add the binary event column <toxin>_contamination (value >= threshold)."""
    df[toxin + "_contamination"] = (df[toxin] >= CONFIG[toxin + "_th"]).astype(int)
    return df


def read_train(toxin, strategy, lead):
    """
    Training years: rows with the target and all predictors of the model.

    :return: y (events), X (predictors); the index is the row number in train_test.csv
    """
    predictors = CONFIG[strategy][lead]
    df = read_table()
    df = add_event(df[df.year.isin(CONFIG["train_years"])].copy(), toxin)
    df = df.dropna(subset=[toxin + "_contamination"] + predictors)
    return df[toxin + "_contamination"], df[predictors]


def read_test(toxin, strategy, lead):
    """
    Test years: rows with complete data in every column (the same rows for all models),
    without duplicated samples.

    :return: y (events), X (predictors), indexed by (location, date)
    """
    predictors = CONFIG[strategy][lead]
    df = read_table()
    df = add_event(df[df.year.isin(CONFIG["test_years"])].copy(), toxin)
    df = df.dropna().set_index(["location", "date"]).drop_duplicates()
    return df[toxin + "_contamination"], df[predictors]
