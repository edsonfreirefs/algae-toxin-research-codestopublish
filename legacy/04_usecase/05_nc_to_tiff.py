# library
import os
import xarray as xr
import rioxarray  # noqa: F401
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import NC_DIR, TIF_DIR  # noqa: E402

# 0  INPUT
TARGET_DATE = "2021-07-31"
PATH_NC = NC_DIR
ML_MODEL = "XGBoost"
MODEL_STRATEGY = "norkyst"
LEAD = "0"
TOXIN = "PSP"
# Variables to export: e.g. ["prob"], ["prob", "sst", "sss", "n2", "flowspeed"], ["all"], etc.
# Aliases supported: 'sst' -> 'temperature', 'sss' -> 'salinity', 'prob' / 'toxin' -> '{TOXIN}_prob'
EXPORT_VARS =  ["PSP_prob"]

PATH_OUT = TIF_DIR
os.makedirs(PATH_OUT, exist_ok=True)

# 1 CRS DEFINITION
# CRS adapted to the actual X/Y coordinates in this dataset
CRS_STEREO = (
    "+proj=stere "
    "+lat_0=90 "
    "+lat_ts=60 "
    "+lon_0=70 "
    "+x_0=3369600 "
    "+y_0=1844800 "
    "+a=6378137 "
    "+b=6356752.3142 "
    "+units=m "
    "+no_defs "
    "+type=crs"
)

# 2 READ NC
nc_filename = f"{TOXIN}_{MODEL_STRATEGY}_{LEAD}_{TARGET_DATE}.nc"
nc_path = os.path.join(PATH_NC, nc_filename)
ds = xr.open_dataset(nc_path)

# Map common aliases to NetCDF data variable names
alias_mapping = {
    "prob": f"{TOXIN}_prob",
    "toxin": f"{TOXIN}_prob",
    f"{TOXIN.lower()}_prob": f"{TOXIN}_prob",
    "sst": "temperature",
    "temperature": "temperature",
    "sss": "salinity",
    "salinity": "salinity",
    "n2": "n2",
    "stratification": "n2",
    "flowspeed": "flowspeed",
    "current_speed": "flowspeed",
    "photoperiod": "photoperiod"
}

# Resolve list of variables to export
if "all" in [v.lower() for v in EXPORT_VARS]:
    vars_to_export = list(ds.data_vars)
else:
    vars_to_export = []
    for var in EXPORT_VARS:
        var_key = var.lower()
        nc_var_name = alias_mapping.get(var_key, var)
        if nc_var_name in ds.data_vars:
            vars_to_export.append(nc_var_name)
        else:
            print(f"Warning: variable '{var}' (resolved as '{nc_var_name}') not found in {nc_filename}. Available: {list(ds.data_vars)}")

# 3 EXPORT VARIABLES TO GEOTIFF
for var_name in vars_to_export:
    da = ds[var_name]

    # Y must run north -> south in the raster
    da = da.sortby("Y", ascending=False)

    da = da.rio.set_spatial_dims(
        x_dim="X",
        y_dim="Y"
    )
    da = da.rio.write_crs(CRS_STEREO)

    # Output filename based on variable type
    if var_name == f"{TOXIN}_prob":
        out_filename = f"{TOXIN}_{MODEL_STRATEGY}_{LEAD}_{TARGET_DATE}.tif"
    else:
        out_filename = f"{var_name}_{TARGET_DATE}.tif"

    out_filepath = os.path.join(PATH_OUT, out_filename)
    da.rio.to_raster(out_filepath, dtype="float32")
    print(f"Exported {var_name} to {out_filepath}")

