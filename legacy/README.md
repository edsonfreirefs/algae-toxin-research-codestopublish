# Legacy material

Code, figures and tables that are not used in the manuscript, kept for reference.
The files keep their original folder structure (e.g. `legacy/03_model_development/spatial/`).
They are not maintained: the scripts were written for the earlier repository layout and
configuration (`legacy/ExperimentConfig.json`) and may not run on the publication branch
without changes.

| Item | Content |
|---|---|
| `03_model_development/spatial/`, `00_utils/spatial.py`, `02_preprocess/07_define_region_blocks.py`, `report/` | spatial block validation (leave-one-region-out) and its report |
| `03_model_development/02_test_pipeline.py` | quick test of the model pipeline |
| `03_model_development/10_model_uncertainty.py` | uncertainty from hyperparameters, training and test data |
| `03_model_development/11_training_size_impact.py` | learning curves |
| `03_model_development/12_regulatory_reliability.py` | reliability for the regulatory limits |
| `04_usecase/04_create_animation.py`, `05_nc_to_tiff.py`, `06_nc_variable_correlation.py` | animations, GeoTIFF export, map correlations |
| `99_exploratory/` | toxin uptake model, use-case statistical tests |
| `01_data_access/*.md`, `02_preprocess/*.md`, `03_model_development/*.md` | early method notes (partly outdated) |
| `00_figures/`, `00_stats/`, `00_data/`, `00_models/` | outputs of the scripts above, and the per-model diagnostic figures of the earlier `07_testmodel.py` |
