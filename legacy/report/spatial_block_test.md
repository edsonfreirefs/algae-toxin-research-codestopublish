# Spatial block test of the shellfish toxin forecast models

**Branch:** `spatial_bloc_test` · **Date:** 22 November 2026
**Toxins:** DST (DSP, ≥ 21) and PST (PSP, ≥ 121) · **Leads:** 0, 1, 2 weeks
**Strategies:** `norkyst` (NorKyst800 + photoperiod) and `nfsa` (adds algae counts and the last toxin measurement)

---

## Summary

The published models were validated with a **time split**: trained on 2012–2020 and tested on
2021–2024 at the same stations. Here the same models are validated with a **spatial block
test**, following the coastal pollution project. The 55 stations with coordinates are grouped
into five coastal regions. Each region is withheld in turn and predicted by a model that never
saw any of its stations. Statistics are the same as for the time split: BS, SSc, SSp, Clim,
UNC, RES, REL, R², and the seasonal and geographical R².

Main findings:

- **The full models (`nfsa`) keep their skill in unseen regions.**
  - **DST:** SSc 0.52–0.55 spatially, against 0.57–0.58 for the time split. On the same 481
    test rows, BS rises slightly (+0.012 to +0.020, significant).
  - **PST:** SSc 0.23–0.25, against 0.19–0.21. The BS difference on the same rows is not
    significant.
  - **SSp stays clearly positive** (DST 0.30–0.35, PST 0.39–0.41).
  - **Calibration is as good or better** (REL ≤ 0.004, R² 0.96–1.00).
  - **Geographical R² is maintained:** DST 0.77–0.80, PST 0.63–0.69.
- **The ocean-only DST models (`norkyst`) do not transfer.**
  - SSc falls from 0.19–0.22 to 0.06–0.11, and BS on the same rows rises by 0.06 (significant).
  - The reliability R² drops from 0.95–0.97 to 0.02–0.24.
  - **Geographical R² collapses from 0.48–0.50 to 0.01–0.02**, and seasonal R² from 0.53–0.77
    to 0.02–0.06.
  - Their time-split skill came mainly from recognising the region of a sample (above all
    Skagerrak, where 60% of samples are events), not from transferable relations.
- **The ocean-only PST models (`norkyst`) keep their small skill.** SSc is 0.11–0.13 against
  0.06–0.09, BS on the same rows is not significantly different, and seasonal R² is 0.64–0.74.
- **The last toxin measurement is the dominant predictor in both validations.**

---

## 1. Method

### 1.1 Region blocks

Each station is assigned to a block by its median position, so all samples of a station are in
the same block (no leakage through repeated samples of one station). The coastal pollution
project's latitude edges would give very uneven blocks here (one with ~38 samples), and would
mix Skagerrak with Rogaland. Five regional blocks were used instead (`ExperimentConfig.json →
spatial → region_blocks`):

| Block | Rule | Stations | Samples (common sample) | DST events | PST events |
|---|---|---:|---:|---:|---:|
| B1_Skagerrak | lat < 60.5, lon ≥ 7.5 | 9 | 400 | 60.5% | 12.2% |
| B2_Southwest | lat < 59.5 | 7 | 170 | 25.9% | 22.4% |
| B3_West | 59.5 ≤ lat < 62.5 | 7 | 199 | 24.1% | 21.1% |
| B4_MoreTrondelag | 62.5 ≤ lat < 64.2 | 14 | 366 | 16.1% | 30.9% |
| B5_North | lat ≥ 64.2 | 18 | 313 | 16.0% | 30.4% |

![Region blocks](figures/region_blocks_map.png)

`Nappsraumen,Lofoten` has no coordinates and is not used. None of its rows were in the
time-split test sample.

### 1.2 Validation design

| | Time split (published) | Spatial block test (this branch) |
|---|---|---|
| Test set | 2021–2024, same stations | one region block, all years 2012–2024 |
| Outer folds | 1 | 5 (leave one block out) |
| Tuning CV | random 3-fold | leave one training block out |
| Hyperopt trials | 500 | 100 per fold (resumable, can be raised) |
| Search space | `modelspace` | same |
| Climatology | monthly, training years | monthly, training blocks |
| Persistence | last measurement (lag 4) | same |

- **Training data:** each model is trained on the rows with complete predictors of its own
  strategy and lead, as in the time split. Exact duplicate rows (243) were removed.
- **Evaluation sample:** all models of a toxin are scored on one **common sample**: 1448 rows
  with both toxins and all predictors complete.
- **Out-of-block predictions:** the predictions from the 5 folds are pooled, so every sample is
  predicted exactly once by a model that never saw its region.

### 1.3 Comparison

Three evaluations are compared for every toxin, strategy and lead:

1. **Time split (re-scored).** The published time-split models
   (`00_models/<toxin>/<strategy>/<lead>/model.pkl`) on their 481 test rows (2021–24). For this
   comparison, climatology and persistence are scored on the *same rows* as the model.
   - The published SSc/SSp used baselines computed on other samples (e.g. N = 1168 for DST
     climatology). This is why SSc differs slightly from `00_stats/all_stats.csv`.
   - BS is identical to the published value, which confirms that the rows match.
2. **Spatial, same rows.** The spatial out-of-block predictions on **exactly the same 481
   rows**. A paired bootstrap of ΔBS = BS(spatial) − BS(time) gives the significance
   (100 resamples, 95% interval).
3. **Spatial, all years.** The spatial out-of-block predictions on all 1448 common-sample rows
   (2012–2024).

Seasonal and geographical R² are computed as in `07_testmodel.py`:
- monthly and per-station mean predicted probability against observed frequency
- bootstrap medians
- groups with ≥ 9 samples

---

## 2. Results

### 2.1 Overall skill

![SSc](figures/skill_ssc.png)

*SSc with 95% bootstrap intervals. Blue: time split on its 2021–24 test rows. Orange: spatial
model on the same rows. Green: spatial model on all 1448 common-sample rows.*

**Brier score on identical rows** (481 rows, 2021–24). A positive ΔBS means the spatial model is
worse; **bold** marks a significant difference.

| Toxin | Strategy | Lead | BS time | BS spatial | ΔBS [95% CI] |
|---|---|---|---:|---:|---|
| DST | norkyst | 0 | 0.188 | 0.250 | **+0.062** [0.045, 0.076] |
| DST | norkyst | 1 | 0.183 | 0.239 | **+0.056** [0.040, 0.067] |
| DST | norkyst | 2 | 0.181 | 0.238 | **+0.056** [0.043, 0.067] |
| DST | nfsa | 0 | 0.099 | 0.113 | **+0.014** [0.006, 0.021] |
| DST | nfsa | 1 | 0.100 | 0.111 | **+0.012** [0.002, 0.019] |
| DST | nfsa | 2 | 0.100 | 0.119 | **+0.020** [0.011, 0.029] |
| PST | norkyst | 0 | 0.175 | 0.182 | +0.007 [−0.002, 0.018] |
| PST | norkyst | 1 | 0.171 | 0.178 | +0.006 [−0.003, 0.014] |
| PST | norkyst | 2 | 0.169 | 0.178 | +0.009 [−0.001, 0.015] |
| PST | nfsa | 0 | 0.148 | 0.156 | +0.008 [−0.005, 0.018] |
| PST | nfsa | 1 | 0.147 | 0.152 | +0.005 [−0.008, 0.016] |
| PST | nfsa | 2 | 0.151 | 0.161 | +0.010 [−0.001, 0.021] |

**Skill scores and Brier score decomposition**

*Time:* time split, re-scored on its 481 test rows. *Spatial:* all 1448 rows, 2012–24. For
the spatial models on the same 481 rows, see `00_stats/time_vs_spatial.csv`.

| Toxin | Strategy | Lead | SSc time | SSc spatial | SSp time | SSp spatial | RES time | RES spatial | REL time | REL spatial | R² time | R² spatial |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DST | norkyst | 0 | 0.19 | 0.06 | −0.13 | −0.37 | 0.053 | 0.006 | 0.014 | 0.029 | 0.97 | 0.02 |
| DST | norkyst | 1 | 0.21 | 0.10 | −0.10 | −0.31 | 0.057 | 0.008 | 0.014 | 0.019 | 0.95 | 0.24 |
| DST | norkyst | 2 | 0.22 | 0.11 | −0.09 | −0.29 | 0.060 | 0.010 | 0.016 | 0.018 | 0.96 | 0.20 |
| DST | nfsa | 0 | 0.58 | 0.55 | 0.41 | 0.35 | 0.133 | 0.102 | 0.006 | 0.000 | 0.97 | 1.00 |
| DST | nfsa | 1 | 0.57 | 0.54 | 0.40 | 0.32 | 0.133 | 0.097 | 0.006 | 0.002 | 0.96 | 0.99 |
| DST | nfsa | 2 | 0.57 | 0.52 | 0.40 | 0.30 | 0.128 | 0.093 | 0.003 | 0.001 | 0.98 | 0.99 |
| PST | norkyst | 0 | 0.06 | 0.11 | 0.33 | 0.30 | 0.026 | 0.014 | 0.008 | 0.002 | 0.81 | 0.89 |
| PST | norkyst | 1 | 0.08 | 0.13 | 0.34 | 0.31 | 0.025 | 0.018 | 0.005 | 0.002 | 0.89 | 0.91 |
| PST | norkyst | 2 | 0.09 | 0.11 | 0.35 | 0.30 | 0.026 | 0.017 | 0.004 | 0.004 | 0.93 | 0.79 |
| PST | nfsa | 0 | 0.20 | 0.25 | 0.43 | 0.41 | 0.048 | 0.037 | 0.005 | 0.001 | 0.91 | 0.98 |
| PST | nfsa | 1 | 0.21 | 0.25 | 0.43 | 0.41 | 0.048 | 0.037 | 0.002 | 0.002 | 0.98 | 0.96 |
| PST | nfsa | 2 | 0.19 | 0.23 | 0.42 | 0.39 | 0.043 | 0.033 | 0.004 | 0.001 | 0.95 | 0.98 |

Clim and UNC of the evaluated rows:

| | Time split (481 rows) | Spatial (1448 rows) |
|---|---|---|
| DST | Clim 34.7%, UNC 0.227 | Clim 30.6%, UNC 0.212 |
| PST | Clim 25.8%, UNC 0.191 | Clim 23.3%, UNC 0.179 |

SSc measures skill against the climatology each design can build, so SSc values from the two
designs are not measured against the same reference forecast:
- **Time split:** climatology from earlier years at the same stations.
- **Spatial:** climatology from the other regions only, which is a weaker reference.
- **Effect on the same 481 rows:** the climatology BS is 0.232 (time) against 0.285 (spatial)
  for DST, and 0.186 against 0.201 for PST.

This is why the spatial SSc on the same rows (DST `nfsa` 0.58–0.61, PST `nfsa` 0.20–0.24) can be
equal to or higher than the time-split SSc, even though BS on those rows is higher. BS on
identical rows (table above) is the direct comparison of the two models.

### 2.2 Seasonal and geographical validation

| Toxin | Strategy | Lead | Season R² time | Season R² spatial | Geography R² time | Geography R² spatial |
|---|---|---|---:|---:|---:|---:|
| DST | norkyst | 0 | 0.77 | 0.02 | 0.50 | 0.01 |
| DST | norkyst | 1 | 0.53 | 0.06 | 0.49 | 0.01 |
| DST | norkyst | 2 | 0.64 | 0.02 | 0.48 | 0.02 |
| DST | nfsa | 0 | 0.64 | 0.88 | 0.83 | 0.79 |
| DST | nfsa | 1 | 0.58 | 0.90 | 0.84 | 0.77 |
| DST | nfsa | 2 | 0.50 | 0.34 | 0.89 | 0.80 |
| PST | norkyst | 0 | 0.54 | 0.74 | 0.35 | 0.16 |
| PST | norkyst | 1 | 0.61 | 0.64 | 0.32 | 0.32 |
| PST | norkyst | 2 | 0.63 | 0.68 | 0.36 | 0.30 |
| PST | nfsa | 0 | 0.65 | 0.90 | 0.59 | 0.69 |
| PST | nfsa | 1 | 0.76 | 0.83 | 0.64 | 0.65 |
| PST | nfsa | 2 | 0.63 | 0.70 | 0.72 | 0.63 |

*Time: 481 rows, 2021–24. Spatial: all 1448 rows. Values for the spatial models on the same rows
are in `00_stats/time_vs_spatial.csv`.*

- **`nfsa` (both toxins):** geographical R² stays high in unseen regions (DST 0.77–0.80,
  PST 0.63–0.69). Seasonal R² is equal or higher, except DST lead 2 (0.34).
- **DST `norkyst`:** both R² values collapse in unseen regions. The model can no longer place
  risk between stations or across the season.
- **PST `norkyst`:** the seasonal signal transfers (0.64–0.74). The geographical signal is
  weak in both designs (0.16–0.36).

Per-model figures: `00_models/spatial/<toxin>/<strategy>/<lead>/geo_season_val_*.png`.

### 2.3 Regional skill

![Per-block SSc](figures/block_ssc.png)

| SSc, lead 0 | B1 Skagerrak | B2 Southwest | B3 West | B4 Møre-Trøndelag | B5 North |
|---|---:|---:|---:|---:|---:|
| N time / spatial | 163 / 400 | 20 / 170 | 55 / 199 | 130 / 366 | 113 / 313 |
| DST norkyst, time | 0.27 | −0.04 | −0.16 | 0.18 | 0.21 |
| DST norkyst, spatial | 0.10 | −0.18 | −0.10 | 0.16 | 0.07 |
| DST nfsa, time | 0.65 | 0.20 | 0.39 | 0.50 | 0.60 |
| DST nfsa, spatial | 0.62 | 0.30 | 0.35 | 0.59 | 0.59 |
| PST norkyst, time | 0.03 | 0.11 | 0.02 | 0.09 | 0.07 |
| PST norkyst, spatial | 0.24 | 0.05 | −0.09 | 0.07 | 0.15 |
| PST nfsa, time | 0.17 | 0.20 | 0.34 | 0.29 | 0.02 |
| PST nfsa, spatial | 0.35 | 0.03 | 0.16 | 0.29 | 0.24 |

*Time split: the 2021–24 rows of each region. B2 has only 20 rows, so its time-split value is
very uncertain.*

- **DST `nfsa`:** positive SSc in every region (0.30–0.62).
- **DST `norkyst`:** negative SSc in Southwest and West, and well below the time split in
  Skagerrak and the North.
- **PST `nfsa`:**
  - transfers well to Skagerrak, Møre-Trøndelag and the North
  - in the North the spatial SSc (0.24) is far above the time split (0.02)
  - weakest in Southwest (0.03)

### 2.4 Calibration

![Reliability](figures/reliability_time_vs_spatial.png)

- **`nfsa` models:** the spatial versions are as well calibrated as the time-split versions, or
  better (REL 0.000–0.002 against 0.002–0.006).
- **DST `norkyst`:** the spatial reliability curve is flat and non-monotonic (R² 0.02–0.24).
  Its predicted probabilities carry little information about the observed frequency outside the
  training regions.

### 2.5 Predictor importance

![Feature importance](figures/feature_importance_time_vs_spatial.png)

The **last toxin measurement** is by far the most important predictor in both validations:
- **DST:** ΔBS 0.089 (spatial) against 0.140 (time).
- **PST:** ΔBS 0.036 (spatial) against 0.043 (time).

All other predictors are one to two orders of magnitude smaller:
- **Algae counts:** *D. acuminata*, *D. norvegica*, *Alexandrium* spp.
- **Ocean variables:** SST, SSS, N², photoperiod.

Among the ocean-only models, salinity, stratification and photoperiod rank highest in both
designs.

---

## 3. Interpretation

1. **What generalises.** The `nfsa` models describe how toxin risk evolves *given recent
   monitoring at the site*: the last toxin measurement, recent algae counts, and season and ocean
   state. These relations hold across the coast. Trained in other regions, the models lose only
   0.01–0.02 in BS (DST) and a non-significant amount (PST). They stay calibrated, keep their
   seasonal and geographical R², and beat persistence.
2. **What does not generalise.** Without monitoring data, DST risk is set mostly by the
   regional level of toxicity, which differs fourfold between Skagerrak (60% events) and the
   north (16%). NorKyst800 and photoperiod alone cannot reconstruct that from another region.
   The time split hid this: its training and test sets share stations, so the model could learn
   each region's environmental "fingerprint" and its toxin level.
3. **PST ocean-only skill is small but transferable.** It is about the same in both designs,
   with a seasonal signal that holds in unseen regions.
4. **Operational meaning.** The spatial test supports using the `nfsa` models at new or
   sparsely sampled farms *once they have toxin and algae monitoring*. Ocean-only DST maps for
   unmonitored areas (as in `04_usecase`) should not be read as calibrated probabilities outside
   the trained regions.

### Limitations

- **Tuning budget:** 100 hyperopt trials per fold against 500 for the time split. The spatial
  results are therefore a slightly conservative estimate. Raising `spatial → max_evals` and
  re-running `01_hyperopt.py` continues the saved searches.
- **Different test populations:** "spatial, all years" covers all regions and years. The time
  split covers 2021–24 only, with uneven regional coverage (B2: 20 rows). The same-row BS
  comparison is the like-for-like comparison.
- **Year and region are confounded** in the same-row comparison. The spatial models were trained
  on other regions *including* 2021–24.
- **Block layout:** results per region depend on the layout. Skagerrak in particular is unlike
  the rest of the coast for DST.
- **Not yet adapted to the spatial test:** model uncertainty (`10_model_uncertainty.py`),
  training-size impact (11) and regulatory reliability (12).

---

## Reproducibility

```bash
conda activate algae_toxin            # or toxin_risk
python 02_preprocess/07_define_region_blocks.py
PYTHON=python bash 03_model_development/spatial/run_hyperopt_parallel.sh 3   # ~2.5 h on 8 cores
python 03_model_development/spatial/02_train_models.py
python 03_model_development/spatial/03_baselines.py
python 03_model_development/spatial/04_testmodel.py
python 03_model_development/spatial/05_collect_stats.py
python 03_model_development/spatial/06_compare_time_spatial.py
```

| Output | Content |
|---|---|
| `00_data/region_blocks.csv` | station → block |
| `00_models/spatial/<toxin>/<strategy>/<lead>/test_B*/` | `cv_hyperopt.csv`, `model.pkl`, `predictions.csv` per fold |
| `00_models/spatial/<toxin>/<strategy>/<lead>/` | `oob_predictions.csv`, statistics, figures |
| `00_models/spatial/<toxin>/baselines/` | climatology and persistence |
| `00_stats/spatial_all_stats.csv` | spatial statistics, pooled and per block |
| `00_stats/time_vs_spatial.csv` | time vs. spatial (published, re-scored, same rows, all years) |
| `00_stats/time_vs_spatial_blocks.csv` | per-block statistics of both designs |
| `00_stats/time_vs_spatial_feature_importance.csv` | permutation importance of both designs |
