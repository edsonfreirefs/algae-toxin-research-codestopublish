"""
Modelling table: toxin targets merged with all predictors (Norkyst, photoperiod,
algae and past toxin) by location and date.

Missing predictors are kept as NaN: each model drops the rows that miss its own
predictors (00_utils/datasets.py).

Output: 00_data/train_test.csv
"""
import os
import sys
from functools import reduce
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import DATA_DIR, TRAIN_TEST_FILE  # noqa: E402
from monitoring import read_samples  # noqa: E402

PREDICTOR_FILES = ["norkyst.csv", "photoperiod.csv", "algae.csv", "toxinlag.csv"]


def main():
    """Merge the targets and the predictor tables."""
    df_target = read_samples()[["location", "date", "DSP", "PSP"]]
    frames = [df_target] + [pd.read_csv(os.path.join(DATA_DIR, f)) for f in PREDICTOR_FILES]
    df = reduce(lambda a, b: pd.merge(a, b, on=["date", "location"], how="outer"), frames)
    df = df.dropna(subset=["DSP", "PSP"], how="all")
    df["date"] = pd.to_datetime(df.date)
    df.to_csv(TRAIN_TEST_FILE, index=False)


if __name__ == "__main__":
    main()
