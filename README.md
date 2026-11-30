# algae-toxin-probabilistic-forecast-research

Code of the manuscript on probabilistic forecasts of shellfish toxin events (DST and
PST) along the Norwegian coast with XGBoost classifiers. Two approaches are compared:

- **Norkyst**: predictors from the Norkyst ocean hindcast (SST, SSS, N², flow speed)
  and the photoperiod; the model can run on every Norkyst grid cell;
- **Norkyst+NFSA**: the Norkyst predictors plus the algae counts and the last toxin
  measurement of the NFSA monitoring programme; the model runs at the sampling stations.

Forecasts are made for lead times of 0, 1 and 2 weeks, trained on 2012–2020 and tested
on 2021–2024 against climatology and persistence. In the data files, DSP and PSP denote
the diarrhetic (DST) and paralytic (PST) shellfish toxins.

This branch contains only the code behind the tables and figures of the manuscript.
Earlier analyses (spatial block validation, uncertainty, training-size and regulatory
analyses, toxin uptake model, animations, GeoTIFF export) are kept in `legacy/`
unchanged and are not maintained.

---

## 1. Repository structure

```
├── ExperimentConfig.json   all scientific settings (see section 4)
├── environment.yml         conda environment
├── .pylintrc               pylint settings
├── 00_data/                input and preprocessed tables
├── 00_models/<toxin>/<strategy>/<lead>/   cv_hyperopt.csv, model.pkl, statistics
├── 00_figures/             manuscript figures
├── 00_stats/               manuscript tables
├── 00_utils/               shared code (imported by the scripts)
├── 01_data_access/         Norkyst download and station grid cells
├── 02_preprocess/          predictor tables, modelling table, data figures
├── 03_model_development/   tuning, training, evaluation, summary figures
├── 04_usecase/             operational use case: station series and maps
└── legacy/                 material not used in the manuscript
```

`00_utils/`:

| Module | Content |
|---|---|
| `paths.py` | folders and the configuration (`CONFIG`) |
| `datasets.py` | training/test rows of each model (events, time split) |
| `monitoring.py` | weekly lags of the algae and toxin observations |
| `photoperiod.py` | day length |
| `norkyst_station.py` | Norkyst predictors at a station (local hindcast) |
| `norkyst_maps.py` | Norkyst predictors and probability maps on the grid (THREDDS) |
| `stations.py` | station positions and sample numbers |
| `ModelPipelines.py` | preprocessing + XGBoost pipeline (class names fixed by the saved models) |
| `CrossValMethod.py` | cross-validation loss of the hyperparameter search |
| `importance.py` | grouped permutation importance |
| `evaluation.py`, `plotting.py` | shared statistics and figure layout |

Large spatial outputs are written outside the repository, to
`<project_path>/<project_name>` (`ExperimentConfig.json`): `nc/` (coast-wide maps) and
`zoom/` (THREDDS cache and zoom-area probability maps). The Norkyst hindcast files are
read from `norkyst_hist_path`. To run on another machine, change these three entries.

---

## 2. Environment

```bash
conda env create -f environment.yml      # once (add --solver classic if libmamba fails)
conda activate toxin_risk
```

Package versions are pinned to those used to train the saved models, so the
`model.pkl` files load correctly.

Code check: `pylint 00_utils 0*_*/*.py` (settings in `.pylintrc`; the scripts score 10/10).

---

## 3. Run order

Run the scripts from any folder, in this order (`python <folder>/<script>.py`):

| # | Script | Output |
|---|---|---|
| 1 | `01_data_access/01_download_norkyst800.py` | Norkyst hindcast files (`norkyst_hist_path`) |
| 2 | `01_data_access/02_get_norkyst800_indexes.py` | `00_data/norkyst_index.csv` |
| 3 | `02_preprocess/01_get_local_envdata.py` | `00_data/norkyst.csv` |
| 4 | `02_preprocess/02_get_photoperiod.py` | `00_data/photoperiod.csv` |
| 5 | `02_preprocess/03_get_algae.py` | `00_data/algae.csv` |
| 6 | `02_preprocess/04_get_past_toxin.py` | `00_data/toxinlag.csv` |
| 7 | `02_preprocess/05_create_train_test_datasets.py` | `00_data/train_test.csv` |
| 8 | `02_preprocess/06_ts_example.py` | `ts_algae_nordreisa_2021.png`, `ts_toxins_nordreisa_2021.png` |
| 9 | `03_model_development/01_eda.py` | `hist.png`, `correlation_matrix.png` |
| 10 | `03_model_development/02_hyperopt.py` | `00_models/.../cv_hyperopt.csv` (long) |
| 11 | `03_model_development/03_train_models.py` | `00_models/.../model.pkl` |
| 12 | `03_model_development/04_testmodel_climatology.py` | `00_models/<toxin>/clim/clim_stats.csv` |
| 13 | `03_model_development/05_testmodel_persistence.py` | `00_models/<toxin>/per/per_stats.csv` |
| 14 | `03_model_development/06_testmodel.py` | `00_models/.../XGBoost_<toxin>_<strategy>_stats.csv` |
| 15 | `03_model_development/07_feature_importance.py` | `feature_importance_*.png`, `feature_importance_grouped.csv` |
| 16 | `03_model_development/08_collect_stats.py` | `00_stats/all_stats.csv` |
| 17 | `03_model_development/09_reliability_summary.py` | `reliability_all_models.png` |
| 18 | `03_model_development/10_geo_season_summary.py` | `geo_season_all_models.png`, `geo_season_r2.csv` |
| 19 | `04_usecase/01_extract_ts_nordreisa.py` | `00_data/norkyst_nordreisa_daily_2021_2024.csv` |
| 20 | `04_usecase/02_ts_demo.py` | `usecase_lyngenskjell_timeseries.png`, `00_data/usecase_lyngenfjord_probabilities.csv` |
| 21 | `04_usecase/03_usecase_maps.py` | coast-wide map `nc/DSP_norkyst_0_2021-07-30.nc` |
| 22 | `02_preprocess/07_study_region_figure.py` | `study_region.png` (needs step 21) |
| 23 | `04_usecase/04_zoom_probability_maps.py` | `zoom_probability_maps_month.png` (reads THREDDS, long) |
| 24 | `04_usecase/05_operational_workflow_figure.py` | `operational_workflow.png` (needs 16, 20, 21, 23) |

Steps 1–3, 19 and 21 need the Norkyst hindcast files; step 23 downloads its data from
THREDDS and caches it. The trained models and all tables are in the repository, so
steps 8–9 and 12–24 can be re-run without them.

### Manuscript figures and tables

| Output | Script |
|---|---|
| `00_figures/study_region.png` | `02_preprocess/07_study_region_figure.py` |
| `00_figures/hist.png`, `correlation_matrix.png` | `03_model_development/01_eda.py` |
| `00_figures/ts_*_nordreisa_2021.png` | `02_preprocess/06_ts_example.py` |
| `00_figures/feature_importance_<toxin>_lead<lead>.png` | `03_model_development/07_feature_importance.py` |
| `00_figures/usecase_lyngenskjell_timeseries.png` | `04_usecase/02_ts_demo.py` |
| `00_figures/zoom_probability_maps_month.png` | `04_usecase/04_zoom_probability_maps.py` |
| `00_figures/operational_workflow.png` | `04_usecase/05_operational_workflow_figure.py` |
| `00_figures/reliability_all_models.png` | `03_model_development/09_reliability_summary.py` |
| `00_figures/geo_season_all_models.png` | `03_model_development/10_geo_season_summary.py` |
| `00_stats/all_stats.csv` | `03_model_development/08_collect_stats.py` |

---

## 4. Experiment settings (`ExperimentConfig.json`)

| Entry | Meaning |
|---|---|
| `project_path`, `project_name`, `norkyst_hist_path` | external folders |
| `norkyst_url`, `norkyst_opendap_url`, `norkyst_download_period` | Norkyst hindcast on MET Norway THREDDS |
| `toxins`, `strategies`, `leads` | models: DSP/PSP × norkyst/nfsa × lead 0, 1, 2 weeks |
| `train_years`, `test_years` | time split (2012–2020 / 2021–2024) |
| `DSP_th`, `PSP_th` | event threshold: toxin value ≥ threshold (above detection) |
| `preprocessing` | first year, Norkyst lags (days), upper-layer depth, station window, algae species and lags (weeks), toxin lag |
| `norkyst`, `nfsa` | predictors of each lead (lead L uses the lags shifted by L weeks) |
| `hyperopt` | evaluations, random start-up trials, CV folds and repeats |
| `modelspace` | hyperparameter search space |
| `evaluation` | reliability bins, bootstrap resamples, minimum samples per month/station, permutation repeats, random seed |
| `usecase` | use-case station, years, coast-map date, zoom areas, months and period |

## 5. Data

`00_data/toxins_spatialqcapplied.csv` is the toxin and algae monitoring dataset of the
Norwegian Food Safety Authority (NFSA) after spatial quality control. It is an input and
is not produced by the scripts.

**The NFSA monitoring data are not distributed with this repository.** The raw dataset
and every table derived from the sample-level observations (`00_data/algae.csv`,
`00_data/toxinlag.csv`, `00_data/train_test.csv`, and in `legacy/` the spatial-test
predictions and baselines) have been removed. To rerun the workflow, request the data
from the NFSA, save it as `00_data/toxins_spatialqcapplied.csv` and run the steps in
order. The code, trained models, statistics and figures are kept.

The Norkyst hindcast (NorKyst v3, MET Norway) is available at
https://thredds.met.no/thredds/catalog/romshindcast/norkyst_v3/zdepth/catalog.html.
