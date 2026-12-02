# Classical ML: training and validation methodology

This document describes what the classical machine-learning laboratory does, why, and where its numbers
should not be trusted. Code: `eval_engine/classical_ml/`. Interfaces: `evalbench ml train`, `/api/v1/ml/*`.
Everything here runs on CPU, offline, on bundled data (see `benchmarks/ml/README.md`).

Contents: [protocol](#1-the-protocol) · [leakage](#2-leakage-prevention) · [splits and CV](#3-splitting-and-cross-validation) ·
[search hygiene](#4-hyperparameter-search-hygiene) · [metrics](#5-metrics) · [diagnostics](#6-diagnostics) ·
[statistics](#7-statistical-comparison) · [reproducibility](#8-reproducibility) · [PyTorch loop](#9-the-pytorch-training-loop) ·
[serialization](#10-model-serialization) · [limitations](#11-limitations-and-what-is-untested)

## 1. The protocol

For supervised tasks (`experiment.py::_train_supervised`):

```
all rows ──seeded, stratified shuffle──► train │ validation │ test
                                          └── development ──┘
 1. (optional) hyperparameter search   scored on CV folds of development, or on validation
 2. k-fold CV of the chosen settings   on development           -> cv.* (mean, std, per fold)
 3. fit on train, score on validation                            -> metrics.validation
 4. fit on development (train+validation), score on test ONCE    -> metrics.test, CIs, diagnostics
 5. serialize the step-4 pipeline                                 -> model.joblib + sidecar
```

`metrics.train` is the step-4 model scored on the development rows it was fitted on. It is optimistic by
construction and is reported only so the train/test gap (overfitting) is visible.

Clustering (k-means) has no labels to generalize to, so there is no split: the pipeline is fitted on all rows
and the result carries internal validity indices plus a sweep over k. The result says so in `notes`.

## 2. Leakage prevention

**The rule:** anything learned from data is learned from training rows only. That includes imputation
values, scaling statistics and category vocabularies, not just model weights.

**How it is enforced structurally.** Every supervised model is a scikit-learn
`Pipeline([("preprocess", ColumnTransformer), ("model", estimator)])` built by `algorithms.build_pipeline`:

| Columns | Steps |
| --- | --- |
| numeric | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| categorical | `SimpleImputer(strategy="constant", fill_value="__missing__")` → `OneHotEncoder(handle_unknown="ignore", max_categories=30)` |

The preprocessor is created unfitted. The only objects that are ever fitted, cloned for a CV fold, or passed
to a search are whole pipelines, so each fit recomputes medians / means / standard deviations / vocabularies
from exactly the rows it is given. There is no code path that transforms the full table before splitting.

Design choices worth knowing:

- Missing categorical values become their own category instead of being replaced by the mode, so "missing"
  stays visible to the model. Categories never seen during fitting encode to all zeros.
- The same preprocessing is used for every algorithm, including trees that do not need scaling. This costs
  nothing in accuracy and keeps "the algorithm" the only thing that differs between group members.
- Dataset *validation* (dropping constant, empty and identifier-like columns; dropping rows without a
  target) happens before the split and looks at all rows. It uses no target information beyond "is it
  present" and removes columns that carry no signal, so it cannot inflate test metrics.
- The exploratory summary (EDA) is descriptive, computed on all rows, and never fed to a model.

**How it is tested** (`tests/unit/classical_ml/test_ml_pipeline_leakage.py`):

1. *Direct:* after fitting on the training split, the imputer's medians and the scaler's `mean_` / `scale_`
   equal statistics computed by hand from the training rows, and differ from whole-table statistics.
2. *End to end (poisoning):* the test rows are overwritten with absurd values (×1000 + 12345) and the whole
   experiment is re-run. The search ranking, every CV fold score, the validation metrics, the training
   metrics, the final scaler statistics and the final model coefficients are bit-for-bit unchanged; only the
   test metrics change. Any leak from test rows into preprocessing, selection or training would break at
   least one of those equalities.

**Leaks this does not protect you from.** Duplicated or near-duplicated rows that land on both sides of the
split; features that are themselves derived from the target; temporal leakage (rows are shuffled, there is no
time-aware or group-aware split). The EDA reports `duplicate_rows` as a hint for the first.

Two internal uses of training data deserve a mention because they look like validation but are not:

- The MLP holds out `validation_fraction` (default 15%) of whatever rows it is *fitted on* for early
  stopping. That inner split is carved inside the estimator, after the outer split, and never touches the
  outer validation or test rows. The pipeline's scaler is fitted on all rows passed to `fit`, including the
  inner hold-out, which makes the early-stopping signal very slightly optimistic. It does not affect the
  reported validation or test metrics.
- The SVM classifier gets its probabilities from Platt scaling fitted on out-of-fold decision values of an
  internal, seeded 5-fold CV of its training rows (`CalibratedClassifierCV(ensemble=False)`).

## 3. Splitting and cross-validation

- `split.test_size` and `split.val_size` are fractions of the **whole** dataset (defaults 0.2 / 0.2, i.e.
  60 / 20 / 20). `val_size: 0` disables the validation split; validation metrics are then `null`, not zero.
- Classification splits are stratified by class (`split.stratify`, default on) so every part keeps the class
  proportions. Regression splits are plain shuffles.
- CV is `StratifiedKFold` (classification) or `KFold` (regression) with `shuffle=True` and the experiment
  seed, run on the development set only. `cv.folds: 0` disables it.
- If the smallest class has fewer development samples than `cv.folds`, the number of folds is reduced and a
  `cv_folds_reduced` warning is attached to the result. Datasets with a class of fewer than 3 samples, or
  fewer than 20 rows in total, are rejected at load time with a clear error.
- Per fold, the full metric set is computed on the held-out part; `cv.metrics_mean` / `metrics_std` (sample
  standard deviation, `ddof=1`) summarize `accuracy, f1_macro, roc_auc, log_loss` or `mae, rmse, r2`. If a
  metric is undefined on any fold the aggregate is `null`.
- **Fingerprints.** `split.test_fingerprint` hashes the dataset content together with the test row indices;
  `cv.fingerprint` hashes content, development indices, fold count and seed. Two experiments are treated as
  "evaluated on the same rows" only when these match (section 7).

What the CV number means: fold standard deviation is *not* a standard error of generalization performance.
Folds share most of their training data, so fold scores are positively correlated and their spread
understates the true uncertainty. Use the bootstrap interval on the test set as the headline uncertainty.

## 4. Hyperparameter search hygiene

- `search.method`: `grid` (exhaustive, at most 200 combinations) or `random` (`n_iter` draws, seeded). In a
  random search a list is sampled uniformly and `{low, high, log?}` becomes a SciPy distribution: `randint`
  (inclusive) for integer hyperparameters, `uniform` or `loguniform` for floats.
- `search.strategy`: `cv` (default) scores each candidate on the same development-set folds used in step 2;
  `validation` fits on train and scores on the validation split.
- **The test split is never an input to the search.** `run_search` receives only the development rows; the
  poisoning test in section 2 demonstrates the consequence.
- Search spaces are validated against each algorithm's hyperparameter specification (names, types, ranges)
  before anything is trained. Candidates that fail to fit are reported with `failed: true` and no score;
  they are never scored as zero. If every candidate fails the experiment fails.
- `scoring` is a scikit-learn scorer name where larger is better (`f1_macro` by default for classification,
  `neg_root_mean_squared_error` for regression).
- After selection the pipeline is refitted from scratch with the winning values (`refit=False` inside the
  search), which keeps steps 2-4 identical whether or not a search ran.

Selection bias, stated honestly:

- With `strategy: cv`, the CV scores of the *winning* configuration are optimistically biased because the
  same folds chose it. The result carries `cv.selection_bias_note`. There is no nested CV.
- With `strategy: validation`, the validation metrics are biased the same way (noted in `notes`).
- The test metrics are unaffected by either, **provided you do not iterate on them**. If you run ten configs,
  look at the ten test scores and keep the best, the test set has become a validation set and its score is
  biased too. The tool cannot stop you from doing that; it only makes the honest path the default one.

## 5. Metrics

All metric code is in `metrics.py`. scikit-learn performs the arithmetic for the standard ones; unit tests pin
each to a fixture whose value is derived by hand in the test comments (`test_ml_metrics.py`), plus textbook
references (e.g. silhouette 0.4599 for k-means, k=3, on standardized iris).

A metric that cannot be computed is `null` and listed in `unavailable` with the reason. It is never 0.

### Classification

| Metric | Definition | Notes |
| --- | --- | --- |
| `accuracy` | fraction of correct predictions | misleading under class imbalance |
| `balanced_accuracy` | mean recall over classes present in the truth | |
| `precision_*`, `recall_*`, `f1_*` | `macro` = unweighted mean over classes; `weighted` = support-weighted mean | zero-division counts as 0; macro runs over classes present in truth or predictions |
| per-class | precision, recall, F1, support, one-vs-rest ROC-AUC and average precision | `per_class[]` |
| `roc_auc` | binary: AUC of the positive class (class index 1); multi-class: macro mean of one-vs-rest AUCs | `null` if a class is absent from the evaluation set |
| `pr_auc` | average precision `Σ (R_n − R_{n−1}) P_n` (step-wise, no interpolation); multi-class: macro one-vs-rest | baseline equals the positive rate, not 0.5 |
| `log_loss` | `−mean log p(true class)` | punishes confident errors without bound |
| `brier_score` | binary: `mean (p₁ − y)²` in [0, 1]; multi-class: `mean Σ_k (p_k − onehot_k)²` in [0, 2] | the binary convention is half of the multi-class form |
| `confusion_matrix` | rows = true class, columns = predicted class, in `labels` order | |

The "positive" class of a binary problem is the second label in sorted order (index 1). Check
`metrics.test.labels` before reading precision/recall as "of the disease class".

### Regression

`mae` (mean absolute error), `mse`, `rmse = sqrt(mse)`, `r2 = 1 − SS_res / SS_tot` (`null` when the evaluation
targets are constant), `median_absolute_error`. R² on a test set can be negative: the model is then worse
than predicting the test mean.

### Clustering

- `silhouette` ∈ [−1, 1]: mean of `(b − a) / max(a, b)` with `a` the mean distance to the own cluster and `b`
  to the nearest other cluster. Computed on the preprocessed (standardized / one-hot) features; estimated
  on a seeded 5000-row subsample above that size.
- `davies_bouldin` ≥ 0, lower is better: mean over clusters of the worst `(s_i + s_j) / d_ij` ratio.
- `inertia`: within-cluster sum of squares (always falls as k grows; not comparable across k on its own).
- `adjusted_rand_index`: agreement with the dataset's reference labels when it has any. The labels are used
  only for this number, never for fitting.

Both indices favour convex, similarly sized clusters and say nothing about whether clusters are meaningful.

## 6. Diagnostics

All series are returned as JSON and bounded (curves are thinned to `diagnostics.max_curve_points`, default
200; areas are always computed from the full curve, not the thinned points).

- **ROC and PR curves** (`diagnostics.roc_curves`, `pr_curves`): `x`/`y`/`thresholds` per curve; one
  positive-class curve for binary problems, one-vs-rest per class otherwise.
- **Calibration** (`diagnostics.calibration`): equal-width bins over [0, 1] with per-bin count, mean
  confidence and observed frequency.
  `ECE = Σ_b (n_b / n) · |observed_b − confidence_b|`, `MCE` = largest gap.
  `top_label` uses the probability of the predicted class versus correctness (always present);
  `positive_class` is added for binary problems. ECE depends on the binning (default 10 bins), is noisy on
  small test sets, and equal-width bins can be nearly empty; read the bin counts.
- **Learning curve** (`diagnostics.learning_curve`): score versus training-set size from k-fold CV on the
  development set (5 sizes × 3 folds by default). A validation curve still rising at the right edge means
  more data would help; a large persistent train/validation gap means variance (overfitting).
- **Residual analysis** (regression): residual = observed − predicted. Returns the residual-vs-predicted
  scatter, a histogram, Q-Q points (Blom plotting positions), summary statistics, skewness and excess
  kurtosis, a normality test (Shapiro-Wilk for n ≤ 5000, D'Agostino-Pearson above) and the Spearman
  correlation between |residual| and the prediction as a heteroscedasticity indicator. With large n the
  normality test rejects for practically irrelevant deviations; with small n it has little power.
- **Error slices** (`diagnostics.error_slices`): mean per-row loss (0/1 error or absolute error) on the test
  set within quantile bins of each numeric feature, each category of each categorical feature, and a
  "(missing)" slice. Slices below `slice_min_support` rows are counted but not reported. `worst` lists the
  slices with the largest positive gap to the overall error, each with a 95% interval (Wilson for error
  rates, normal approximation for MAE). This is exploratory: dozens of slices are examined and the intervals
  are **not** corrected for that, so treat a bad slice as a hypothesis to verify on new data.
- **Feature importance** (`feature_importance`):
  - `native`: tree impurity importances or coefficients (mean |coefficient| over classes; `signed` for
    binary / regression) in the *preprocessed* feature space, with the source column of each one-hot column.
    Coefficients are comparable across features only because inputs are standardized. Impurity importances
    are biased towards high-cardinality features.
  - `permutation`: mean ± std drop in the score (`f1_macro` or negative RMSE) when one *input* column is
    shuffled on the test set, so a categorical feature is permuted as a whole. Correlated features share
    importance (shuffling one leaves its twin intact), and neither kind of importance is causal.
- **Clustering**: `cluster_scan` (inertia, silhouette, Davies-Bouldin for k = 2..10: the elbow chart) and a
  2-D PCA projection of the preprocessed features with cluster assignments.

## 7. Statistical comparison

Implemented in `stats.py` and `compare.py` on top of `eval_engine.stats`.

### Uncertainty of one model

Percentile bootstrap over test rows (`bootstrap.n_resamples`, default 1000; `confidence`, default 0.95):
accuracy, macro-F1 and (binary) ROC-AUC for classification; MAE, RMSE and R² for regression. Resamples on
which a metric is undefined (e.g. one class missing for AUC) are dropped, and no interval is reported if
fewer than half remain.

These intervals reflect *test-set sampling variability for this fitted model*. They do not include the
variability from a different train/test split or a different training seed, so they understate the total
uncertainty of "this algorithm on this kind of data".

### Two models on the same test rows

Only when `split.test_fingerprint` matches (same data content, same split fractions, same seed). The API
never assumes this from names; pairs that do not match get the metric table only, with the reason.

`delta` is always **B − A of the per-row loss** (0/1 error or absolute error), so a negative delta favours B.

| Test | Used for | What it tests |
| --- | --- | --- |
| McNemar's exact test | classification (primary) | among rows where exactly one model is right, is the split 50/50? Exact binomial on the discordant pairs |
| Paired sign-flip permutation test | regression (primary), classification (secondary) | is the mean per-row loss difference zero? |
| Paired bootstrap | both | confidence interval for the mean loss difference, plus a bootstrap p-value |

With m models there are m(m−1)/2 pairs; the primary p-values are **Holm-adjusted** across all pairs
(`p_value_holm`) and `significant` means adjusted p < 0.05.

### Two models on the same CV folds

When `cv.fingerprint` matches, the per-fold scores (macro-F1 or RMSE) are compared with the **corrected
resampled t-test** of Nadeau & Bengio (2003):

```
t = mean(d) / sqrt( (1/k + n_test/n_train) · s² ),   df = k − 1
```

where `d` are the per-fold differences and `s²` their sample variance. The ordinary paired t-test treats
folds as independent and rejects far too often; the `n_test/n_train` term compensates for overlapping
training sets. The unit test checks a hand-computed value and the identity
`t_corrected = t_paired · sqrt((1/k) / (1/k + n_test/n_train))` against `scipy.stats.ttest_rel`.

### Caveats

- A non-significant result is not evidence of equivalence. On a 36-row test set (wine) only very large
  differences are detectable.
- McNemar looks only at discordant rows; two models with the same accuracy but different errors are "not
  different" by this test even though they are different models.
- The corrected t-test has k − 1 degrees of freedom (4 for 5-fold CV) and is itself an approximation.
- Holm controls the family-wise error rate within one comparison call. It does not account for comparisons
  you ran earlier and discarded.
- Statistical significance is not practical significance; read the confidence interval of the difference.

## 8. Reproducibility

- One integer `seed` drives everything: the split, the CV folds, randomized search draws, every stochastic
  estimator (`random_state`), bootstrap resampling, permutation importance, the MLP's weight initialisation,
  mini-batch order, dropout masks and inner validation split. No code path uses unseeded global RNG state.
- Estimators run with `n_jobs=1`, so results do not depend on thread scheduling.
- Tested: the same config and seed produce an identical result (`ExperimentResult.deterministic_view()`,
  everything except wall-clock timings and the model metadata block) for scikit-learn models and the MLP;
  a different seed produces a different split and different metrics.
- Each result stores `config_checksum` (SHA-256 of the canonical config), `dataset.fingerprint` (SHA-256 of
  the feature and target content) and the split fingerprints. The API additionally stores a manifest with
  package versions, hardware and git commit.
- To reproduce a run: same config (checksum), same data (fingerprint), same package versions. Bit-identical
  results across different BLAS builds, CPU architectures or library versions are **not** guaranteed;
  floating-point reductions may differ in the last digits.

```bash
uv run evalbench ml train --config examples/ml.yaml --output-dir runs/ml-demo
uv run evalbench ml train --config examples/ml.yaml --json | jq '.comparison.rows[] | {name, rank, metrics}'
```

## 9. The PyTorch training loop

`torch_mlp.py` is both a usable model and the reference example of a correct loop. `TorchMLPClassifier` /
`TorchMLPRegressor` implement the scikit-learn estimator interface, so the network sits at the end of the
same `Pipeline` and goes through the same split / CV / search / test protocol as every other model.

What `fit` does, in order:

1. **Device selection.** `device: auto` picks CUDA when available, otherwise CPU. Requesting `cuda` on a
   machine without one raises a clear "unavailable" error (HTTP 503 from the API) instead of silently
   falling back.
2. **Inner validation split** (`validation_fraction`, stratified for classification, seeded).
3. **Deterministic seeding.** `torch.manual_seed(seed)` for initialisation and dropout, plus a dedicated
   `torch.Generator` for the `DataLoader` shuffle. Because `manual_seed` is process-global, seeded training
   is serialized behind a lock and the previous global RNG state and thread count are restored afterwards.
4. **Data.** An `ArrayDataset(torch.utils.data.Dataset)` wrapped in `DataLoader(shuffle=True)` for training
   and an unshuffled loader for validation.
5. **Model, loss, optimizer.** `[Linear → activation → dropout]×n → Linear`; cross-entropy for
   classification, MSE on a standardized target for regression (the target mean / std come from the fitting
   data, and predictions are converted back to original units); Adam with optional weight decay;
   `ReduceLROnPlateau` (factor 0.5, patience 3) unless `lr_scheduler: none`.
6. **Epoch loop.**
   - *training:* `model.train()`; per batch `optimizer.zero_grad()` → forward pass → loss →
     `loss.backward()` → `optimizer.step()`; the epoch's training loss is the sample-weighted mean.
   - *validation:* `model.eval()` and `torch.no_grad()` (dropout off, no graph); returns the mean loss and a
     metric (accuracy or R²).
   - *checkpointing:* when the monitored loss improves by more than `min_delta`, the state dict is copied in
     memory and, with `checkpoint_dir`, written to `best.pt`.
   - *early stopping:* after `patience` epochs without improvement the loop stops.
   - *history:* `{epoch, train_loss, val_loss, val_metric, lr, is_best}` per epoch.
7. **Restore the best checkpoint** (not the last epoch) and move the module to CPU so the pickled pipeline
   loads on any machine.

The history is returned as `training_history` and summarized in `training_summary` (device, epochs run, best
epoch, whether it stopped early, parameter count).

Things to keep in mind:

- Regression losses in the history are in standardized-target units; `val_metric` (R²) is scale-free.
- With `validation_fraction: 0` (or too few rows) there is no early stopping; the model trains for
  `max_epochs` and the checkpoint tracks training loss.
- Training a network this small on a few hundred rows is high-variance. Comparing one MLP run against one
  random-forest run tells you about those two fitted models, not about the algorithms in general.
- **The GPU path is untested.** The code selects the device and moves tensors accordingly, but it has only
  been executed on CPU. `training_summary.gpu_path_tested` is `false` for that reason.

## 10. Model serialization

`persistence.py` writes the fitted pipeline with joblib (`model.joblib`) and a JSON sidecar
(`model.joblib.meta.json`) containing: scikit-learn / NumPy / pandas / joblib / Python (and, for the MLP,
torch) versions; input feature names with their numeric / categorical roles; class names in code order; the
final hyperparameters; seed; config checksum; dataset name and fingerprint; SHA-256 and size of the model
file.

- `load_model` verifies the checksum and warns when the installed scikit-learn version differs from the one
  recorded (pickles are not portable across scikit-learn versions).
- `predict_records` builds the input frame from JSON records, requires every feature *column* to be present
  (individual values may be null and are imputed) and maps class codes back to names.
- **A joblib file is a pickle: loading it executes arbitrary code.** The checksum detects corruption, not
  tampering by whoever wrote both files. Only load models you produced. The API only ever unpickles
  artifacts it wrote itself (kind `ml_model`, referenced from the experiment row, checksum verified) and has
  no endpoint for uploading a model.

## 11. Limitations and what is untested

- GPU training: implemented, never executed here (see section 9).
- No nested cross-validation; no repeated CV; no time-series or group-aware splitting; no class re-sampling
  (only `class_weight: balanced` for logistic regression).
- Small data only: CSV uploads are capped at 200 000 rows / 500 columns, estimators are single-threaded, and
  silhouette is O(n²) (sub-sampled above 5000 rows).
- Paired tests need per-row test outcomes, which are stored only for test sets of up to 5000 rows.
- Bootstrap intervals cover test-set sampling only (section 7).
- One-hot encoding groups categories beyond the 30 most frequent per column into an "(infrequent)" bucket.
- Task-type inference for CSV targets is a heuristic (numeric with more than 20 distinct or any non-integer
  values → regression); override it with `task_type` when it guesses wrong.
- The S3 artifact backend and the Celery execution mode are shared platform features; the ML laboratory's
  tests exercise local storage with eager execution (SQLite and PostgreSQL).

## Appendix: API payload bounds

`ml_experiments.results` holds one `ExperimentResult` as JSON: roughly 10-40 kB for the small datasets and
about 160 kB for `digits` (64 features, 10 classes). Curves are capped at `max_curve_points`, search
candidates at 200, per-feature tables at 60-100 entries, and stored test predictions at 5000 rows.
