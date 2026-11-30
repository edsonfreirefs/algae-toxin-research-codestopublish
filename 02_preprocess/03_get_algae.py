"""
Algae cell counts measured at the toxin stations in the same week as each toxin
sample and in the weeks before (algae_lags_weeks, ExperimentConfig.json -> preprocessing).

Output: 00_data/algae.csv (columns <species>_lag<weeks>)
"""
import os
import sys
from functools import reduce
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, DATA_DIR, RAW_FILE  # noqa: E402
from monitoring import lagged_values, read_samples, weekly  # noqa: E402

PREP = CONFIG["preprocessing"]
OUT_FILE = os.path.join(DATA_DIR, "algae.csv")


def main():
    """Lagged algae counts of every toxin sample."""
    df_ref = weekly(read_samples())
    df_algae = weekly(pd.read_csv(RAW_FILE))  # all years: lags can reach before first_year
    frames = [lagged_values(df_ref, df_algae, PREP["algae_species"], lag)
              for lag in PREP["algae_lags_weeks"]]
    df_out = reduce(lambda a, b: pd.merge(a, b, on=["location", "date"], how="outer"), frames)
    df_out.to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
