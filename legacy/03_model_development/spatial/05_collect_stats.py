"""
Collect the spatial baseline statistics and the statistics of every toxin /
strategy / lead (pooled and per held-out block).

Output: 00_stats/spatial_all_stats.csv
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00_utils"))
from paths import STATS_DIR  # noqa: E402
from spatial import TOXINS, configurations, model_dir, baseline_dir  # noqa: E402

os.makedirs(STATS_DIR, exist_ok=True)
records = []
for toxin in TOXINS:
    df_b = pd.read_csv(os.path.join(baseline_dir(toxin), "baseline_stats.csv"), index_col=0)
    for baseline, row in df_b.iterrows():
        records.append({"toxin": toxin, "strategy": baseline, "lead": "-", "test_block": "all",
                        **row.dropna().to_dict()})
for toxin, strategy, lead in configurations():
    path = os.path.join(model_dir(toxin, strategy, lead), f"XGBoost_{toxin}_{strategy}_{lead}_spatial_stats.csv")
    if not os.path.exists(path):
        print(f"not evaluated yet: {toxin}/{strategy}/{lead}")
        continue
    for _, row in pd.read_csv(path).iterrows():
        records.append({"toxin": toxin, "strategy": strategy, "lead": lead, **row.to_dict()})

df_all = pd.DataFrame(records)
first = ["toxin", "strategy", "lead", "test_block", "N", "BS", "SSc", "SSc_q025", "SSc_q975", "SSp", "AUC",
         "Clim", "UNC", "RES", "REL", "R2", "R2_season", "R2_geo"]
df_all = df_all[[c for c in first if c in df_all] + [c for c in df_all if c not in first]]
df_all.round(4).to_csv(os.path.join(STATS_DIR, "spatial_all_stats.csv"), index=False)
print(df_all[df_all.test_block == "all"].round(3).to_string(index=False))
