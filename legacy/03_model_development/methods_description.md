toxinscre

### Model Development and Evaluation Methods

To develop probabilistic forecasts for Diarrhetic Shellfish Poisoning (DSP) and Paralytic Shellfish Poisoning (PSP) contamination events, the task was framed as a binary classification problem. The target variable is defined dynamically using predefined toxicity thresholds (e.g., DSP >= 21, PSP >= 121), where positive cases denote a contamination event.

**Data Splitting and Study Period:**
To prevent data leakage and simulate operational forecasting scenarios, dataset partitioning was conducted chronologically. Data spanning the years 2012 to 2020 constituted the **Training Set** used exclusively for model building, parameter tuning, and baseline generation. The subsequent years, 2021 to 2024, formed a temporally independent **Hold-out Test Set** used only for final performance evaluation and uncertainty quantification.

**Predictor Variables and Predictability Strategies:**
Predictor structures were designed leveraging lagged historical dependencies spanning up to 5 weeks back. The variables included:

- *Physical Oceanography ("NorKyst" strategy):* Local environmental conditions extracted from model hindcasts corresponding to the sampled coordinates, encompassing Sea Surface Temperature (SST), Salinity, Stratification proxy (using the Brunt-Väisälä frequency, $N^2$), and ocean current/flow speed.
- *Biological Context ("NFSA" strategy):* Added on top of the physical variables, this scheme incorporated localized counts of taxonomic groups (*Dinophysis acuminata*, *D. acuta*, *D. norvegica*, *Alexandrium spp.*) observed in preceding weeks along with previous concentrations of DSP or PSP toxins.
- *Temporal Context:* Geographic photoperiod was derived to allow the model to recognize seasonal variation at contrasting northern latitudes.

Missing instances within the predictor space were handled leveraging XGBoost's native `NaN`-handling logic, bypassing artificial imputation. Furthermore, the dataset's inherent class imbalances, typical to Harmful Algal Bloom (HAB) events, were managed directly; the algorithm learned empirical prior probabilities implicitly to produce unweighted probabilities minimizing the final Brier Score.

**Forecast Lead Times:**
Experiments were repeated defining discrete temporal lead times denoting forecasting intervals into the operational future. Formally defined as `Lead 0..3`, these specify delays relative to the target sample observation matching conditions offset backward in time:

- **Lead 0:** A "Nowcast", utilizing observations matching up to the exact week of target occurrence.
- **Lead 1 to 3:** A forecast of conditions one to three weeks into the future, exclusively utilizing the predictors matching conditions $T-7$ to $T-21$ days (respectively) prior to the target event.

**Preprocessing and Feature Engineering Pipeline:**
A machine learning pipeline architecture (`scikit-learn`) was used for data preprocessing. The pipeline explored feature engineering steps including conditional logarithmic scaling ($x \rightarrow \log_{10}(x+1)$) targeted at heavily right-skewed biological predictors. Further transformations optionally applied during tuning included principal component analysis (PCA), robust scaling (interquartile ranges), standard scaling (z-score normalization), and zero-to-one transformations (MinMax scaling).

**Machine Learning Algorithm: eXtreme Gradient Boosting (XGBoost):**
Classification and class-probability estimations were driven by the XGBoost algorithm (`XGBClassifier`), an ensemble learning method based on tree gradient boosting. The default objective function for the binary classification task relied on logistic regression (`binary:logistic`), outputting direct probabilities suitable for proper scoring metrics. The model was globally configured to execute concurrently on the CPU utilizing all available cores (`n_jobs=-1`).

**Hyperparameter Optimization and Cross-Validation:**
Model selection and structural complexity tuning were conducted using Sequential Model-Based Optimization (SMBO). Specifically, hyperparameters were efficiently sampled and optimized utilizing the Tree-structured Parzen Estimator (TPE) algorithm provided by the `hyperopt` library. Rather than exhausting grids or randomly searching, TPE dynamically models the hyperparameter space by constructing two non-parametric density distributions: one representing the parameter configurations that yield the lowest ("best") loss scores, and another representing the rest. In each iteration, it samples parameters that maximize the expected improvement (EI) by favoring regions drawing heavily from the "best" underlying distribution.

The optimization was run over 500 stochastic iterations per configuration. To ensure broad structural exploration prior to narrowing the density distributions toward exploitation, the algorithm was specifically configured to mandate 50 entirely random initialization searches (`n_startup_jobs=50`). Optimization minimized the deterministic Brier Score loss computed via structured K-fold cross-validation. The tunable constraints mapped from `ExperimentConfig.json` included:

- **`n_estimators`**: The maximum number of boosting iterations (10 to 1000).
- **`max_depth`**: Reining the node capacity of a tree (3 to 30).
- **`learning_rate`**: The temporal step size shrinkage (log-uniform 0.001 to 0.3).
- **`subsample` & `colsample_bytree`**: The probabilistic subset sampling fraction acting over rows and features (0.6 to 1.0 and 0.3 to 1.0, respectively).
- **`gamma` & `reg_lambda`**: Regularization controls (log-uniform 0.01 to 10.0 and 0.1 to 10.0, respectively).

Optimizations were independently mapped spanning multiple target toxins, prediction strategies, and target forecast lead times.

**Benchmark Models (Baselines):**
Forecasts were evaluated against unlearned reference bounds:

- **Climatology:** Established using the historical mean frequency of contamination events per geographic location grouped directly by week-of-the-year bounded within the initial training window.
- **Persistence:** Generated by deterministically tracking the previous observed temporal contamination state matching the specific forecast lead horizon directly forward.

**Performance Evaluation, Feature Importance, and Uncertainty Quantification:**
Optimal XGBoost parameter sets outputted from cross-validation were rebuilt parsing the training period and evaluated spanning the hold-out test dataset years.

1. **Calibration and Reliability:** We generated reliability diagrams mapping mean predicted probabilities bounded over 10 quantiles matching observed target domain frequencies.
2. **Scoring Metrics:** Primary deterministic evaluation relied on the Brier Score (BS) and subsequent Skill Score metric (SSc) relative to climatology, defined as $SSc = 1 - (BS_{model} / BS_{climatology})$. A positive SSc defines model improvement over historical averages.
3. **Uncertainty Bounds:** Uncertainty surrounding empirical calibration was assessed utilizing a nonparametric stratified bootstrap methodology. Performance metrics were recalculated over 1,000 bootstrap iterations (sampled with replacement from the test set) to construct 95% confidence bounds (2.5th and 97.5th percentiles) for observation frequencies and predicted probabilities.
4. **Feature Importance Estimation:** The structural variable influence was inferred computationally utilizing permutation structures tracking the absolute deviation imposed on objective model Brier scores actively.

Finally, variance profiling plotting algorithmic configurations targeting Brier distributions relative across forecasting horizons was structured using aggregated box-and-whisker graphical plots tracking iteration stability.
