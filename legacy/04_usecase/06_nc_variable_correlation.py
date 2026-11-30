"""
Docstring for 04_usecase.06_nc_variable_correlation

Compute spatial correlations (R²) between toxin probability maps and environmental
variables from NetCDF files for a target date.

Target toxins:
- DSP_prob (from DSP_norkyst_0_<date>.nc)
- PSP_prob / PST_prob (from PSP_norkyst_0_<date>.nc)

Target variables:
- temperature
- salinity
- n2mean (mapped from variable 'n2')
- photoperiod
- flowspeed
"""

# library
import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import NC_DIR, STATS_DIR  # noqa: E402


# 0 INPUT
TARGET_DATE = "2021-07-31"
MODEL_STRATEGY = "norkyst"
LEAD = "0"
PATH_NC = NC_DIR
PATH_OUT = STATS_DIR
os.makedirs(PATH_OUT, exist_ok=True)


def _flatten_valid_pair(da_x, da_y):
    """Flatten two DataArrays and keep only finite aligned pairs."""
    x = da_x.values.ravel()
    y = da_y.values.ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _pearson_stats(da_x, da_y):
    """Pearson r, p-value and number of aligned finite pairs."""
    x, y = _flatten_valid_pair(da_x, da_y)
    n = int(len(x))
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, n
    r, p = pearsonr(x, y)
    return float(r), float(p), n


# 1 FILES
file_dsp = os.path.join(PATH_NC, f"DSP_{MODEL_STRATEGY}_{LEAD}_{TARGET_DATE}.nc")
file_psp = os.path.join(PATH_NC, f"PSP_{MODEL_STRATEGY}_{LEAD}_{TARGET_DATE}.nc")

if not os.path.exists(file_dsp):
    raise FileNotFoundError(f"Missing file: {file_dsp}")
if not os.path.exists(file_psp):
    raise FileNotFoundError(f"Missing file: {file_psp}")


# 2 OPEN DATASETS
ds_dsp = xr.open_dataset(file_dsp)
ds_psp = xr.open_dataset(file_psp)

# PST typo handling: prefer PSP_prob, fallback to PST_prob
if "PSP_prob" in ds_psp.data_vars:
    psp_prob_name = "PSP_prob"
elif "PST_prob" in ds_psp.data_vars:
    psp_prob_name = "PST_prob"
else:
    raise KeyError("Could not find PSP_prob or PST_prob in PSP NetCDF file.")

# requested variables and aliases
# n2mean requested by user maps to variable n2 in current datasets
var_map = {
    "temperature": "temperature",
    "salinity": "salinity",
    "n2mean": "n2",
    "photoperiod": "photoperiod",
    "flowspeed": "flowspeed",
}


# 3 COMPUTE CORRELATION TABLE (wide: one row per variable)
rows = []
for out_var, ds_var in var_map.items():
    row = {"date": TARGET_DATE, "variable": out_var}
    for label, ds_i, prob_name in [
        ("DSP_prob", ds_dsp, "DSP_prob"),
        (psp_prob_name, ds_psp, psp_prob_name),
    ]:
        if ds_var in ds_i.data_vars:
            r, p, n = _pearson_stats(ds_i[prob_name], ds_i[ds_var])
        else:
            r, p, n = np.nan, np.nan, 0
        row[f"{label}_r"] = r
        row[f"{label}_p"] = p
        row[f"{label}_n"] = n
    rows.append(row)

df_r_wide = pd.DataFrame(rows)


# 4 SAVE OUTPUT
out_wide = os.path.join(PATH_OUT, f"14_nc_r_correlations_{TARGET_DATE}_wide.csv")
df_r_wide.to_csv(out_wide, index=False)

print(df_r_wide.to_string(index=False))
print(f"\nSaved: {out_wide}")

# close datasets
ds_dsp.close()
ds_psp.close()
