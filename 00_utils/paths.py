"""
Project paths and experiment configuration.

All scripts import their input/output folders and the settings of
ExperimentConfig.json from here, so the repository can be run from any working
directory.

- Small outputs (tables, figures, trained models) are kept in the repository.
- Large spatial outputs (NetCDF maps, caches) are written to an external project
  folder: <project_path>/<project_name>, as set in ExperimentConfig.json.
"""
import os
import json

# Repository folders
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT_DIR, "ExperimentConfig.json")
DATA_DIR = os.path.join(ROOT_DIR, "00_data")        # preprocessed tables
MODELS_DIR = os.path.join(ROOT_DIR, "00_models")    # <toxin>/<strategy>/<lead>/
FIG_DIR = os.path.join(ROOT_DIR, "00_figures")
STATS_DIR = os.path.join(ROOT_DIR, "00_stats")

# Experiment configuration
with open(CONFIG_FILE, "r", encoding="utf-8") as _f:
    CONFIG = json.load(_f)

# External folders (from ExperimentConfig.json)
PROJECT_DIR = os.path.join(CONFIG["project_path"], CONFIG["project_name"])
NC_DIR = os.path.join(PROJECT_DIR, "nc")             # coast-wide daily maps (NetCDF)
ZOOM_DIR = os.path.join(PROJECT_DIR, "zoom")         # zoom-area caches (Norkyst, probabilities)
NORKYST_DIR = CONFIG["norkyst_hist_path"]            # local Norkyst hindcast files

# Raw monitoring data (toxins and algae after spatial quality control; input, not produced here)
RAW_FILE = os.path.join(DATA_DIR, "toxins_spatialqcapplied.csv")
TRAIN_TEST_FILE = os.path.join(DATA_DIR, "train_test.csv")


def model_dir(toxin, strategy, lead=None):
    """Folder of one model (<toxin>/<strategy>/<lead>) or baseline (<toxin>/<strategy>)."""
    if lead is None:
        return os.path.join(MODELS_DIR, toxin, strategy)
    return os.path.join(MODELS_DIR, toxin, strategy, str(lead))
