"""
Reference forecasts for the spatial block validation, on the same rows and
spatial folds as the models.

- Climatology: monthly event frequency in the training blocks of each fold
  (common sample), applied to the held-out block. Months without training
  data get the overall training frequency.
- Persistence: event state of the last toxin measurement 4 weeks before
  (<toxin>_lag4, as in the time split). Rows without it have no persistence
  forecast and are left out of SSp.

Output: 00_models/spatial/<toxin>/baselines/baselines.csv, baseline_stats.csv
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
from spatial import (CONFIG, SP, EVENT, FINAL_FOLD, TOXINS, read_table, add_event,  # noqa: E402
                     common_mask, get_folds, split_fold, baseline_dir, compute_statistics)

N_BINS = SP["n_bins"]
KEEP = ["row_id", "location", "date", "year", "month", "block"]

for toxin in TOXINS:
    df = add_event(read_table(), toxin)
    df["common"] = common_mask(df)

    # 1 CLIMATOLOGY (from the common sample of the training blocks)
    clim_list = []
    for fold, test_blocks in get_folds(include_final=False):
        df_train, df_test = split_fold(df[df["common"]], test_blocks)
        clim = df_train.groupby("month")[EVENT].mean()
        _, df_test_all = split_fold(df, test_blocks)
        df_c = df_test_all[KEEP + [EVENT, "common"]].copy()
        df_c["clim"] = df_test_all["month"].map(clim).fillna(df_train[EVENT].mean())
        df_c["fold"] = fold
        clim_list.append(df_c)
    df_base = pd.concat(clim_list).sort_values("row_id")

    # 2 PERSISTENCE (last measurement 4 weeks before)
    lag = df.set_index("row_id")[toxin + "_lag4"]
    per = (lag >= CONFIG[toxin + "_th"]).astype(float).where(lag.notna())
    df_base["per"] = df_base["row_id"].map(per)
    df_base.to_csv(os.path.join(baseline_dir(toxin), "baselines.csv"), index=False)

    # 3 STATISTICS (common sample)
    df_e = df_base[df_base["common"]]
    stats = {"clim": compute_statistics(df_e[EVENT], df_e["clim"], n_bins=N_BINS)}
    df_p = df_e[df_e["per"].notna()]
    stats["per"] = {"N": len(df_p), "BS": ((df_p["per"] - df_p[EVENT]) ** 2).mean(),
                    "Clim": 100 * df_p[EVENT].mean()}
    df_stats = pd.DataFrame(stats).T
    df_stats.index.name = "baseline"
    df_stats.to_csv(os.path.join(baseline_dir(toxin), "baseline_stats.csv"))
    print(toxin, "\n", df_stats.round(4).to_string(), flush=True)
