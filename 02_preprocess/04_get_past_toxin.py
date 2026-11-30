"""
Last available toxin measurement at each station: DSP and PSP measured toxin_lag_weeks
weeks before each sample (ExperimentConfig.json -> preprocessing). It is a predictor of
the Norkyst+NFSA models and the persistence baseline.

Output: 00_data/toxinlag.csv (columns DSP_lag<weeks>, PSP_lag<weeks>)
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
# pylint: disable=wrong-import-position
from paths import CONFIG, DATA_DIR, RAW_FILE  # noqa: E402
from monitoring import lagged_values, read_samples, weekly  # noqa: E402

OUT_FILE = os.path.join(DATA_DIR, "toxinlag.csv")


def main():
    """Lagged toxin values of every sample."""
    df_ref = weekly(read_samples())
    df_toxin = weekly(pd.read_csv(RAW_FILE))
    df_out = lagged_values(df_ref, df_toxin, ["PSP", "DSP"],
                           CONFIG["preprocessing"]["toxin_lag_weeks"])
    df_out.to_csv(OUT_FILE, index=False)


if __name__ == "__main__":
    main()
