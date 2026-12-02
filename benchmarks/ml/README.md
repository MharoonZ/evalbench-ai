# Classical ML datasets

The classical ML laboratory (`eval_engine/classical_ml`, `evalbench ml ...`, `/api/v1/ml/...`) runs offline
on CPU with the datasets below. None of them is downloaded at run time.

## Original synthetic data shipped in this directory

| File | Rows | Features | Target | Licence |
| --- | --- | --- | --- | --- |
| `synthetic_churn.csv` | 600 | 5 numeric, 4 categorical | `churned` (`yes` / `no`, 26.8% `yes`) | Apache-2.0 (with the repository) |

`synthetic_churn.csv` is **original and entirely synthetic**. Every row is drawn from fixed distributions by
`eval_engine/classical_ml/synthetic.py` with a hard-coded seed; it describes no real person or company and is
not derived from any third-party dataset. It exists because none of the scikit-learn toy datasets has
categorical columns or missing values, and the preprocessing pipeline (imputation, one-hot encoding) needs
both to be exercised.

How it is generated:

- Features: `tenure_months`, `age`, `monthly_spend`, `support_tickets`, `logins_per_month` (numeric) and
  `plan`, `region`, `contract`, `payment_method` (categorical).
- Label: `churned` is sampled from a logistic model of the complete features (monthly contracts, many support
  tickets, few logins and short tenure raise the churn probability), so the problem is learnable but noisy.
  A well-specified model reaches roughly 0.75-0.8 accuracy; nothing reaches 1.0.
- Missing values: after the label is drawn, 5-10% of the cells of `age`, `monthly_spend`, `logins_per_month`,
  `region` and `payment_method` are blanked **completely at random** (4.1% of all feature cells). Missingness therefore carries no
  information about the label; do not use this table to study informative missingness.

Regenerate or verify it with:

```bash
uv run python benchmarks/ml/generate_synthetic_churn.py           # rewrite the CSV
uv run python benchmarks/ml/generate_synthetic_churn.py --check   # exit 1 if the file is out of date
```

A unit test (`tests/unit/classical_ml/test_ml_data.py`) asserts the checked-in file is byte-identical to the
generator's output. Results on this table say nothing about real churn; in the API and CLI it is always
flagged `is_synthetic: true`.

## Datasets bundled with scikit-learn

These are loaded through `sklearn.datasets.load_*` from the files that ship inside the installed
scikit-learn wheel (scikit-learn itself is BSD-3-Clause). They are small, public, long-established teaching
datasets; they are *not* copied into this repository. Provenance as documented by scikit-learn:

| Name | Task | Rows x features | Original source |
| --- | --- | --- | --- |
| `iris` | classification, 3 classes | 150 x 4 | R. A. Fisher, "The use of multiple measurements in taxonomic problems" (1936); UCI Machine Learning Repository |
| `wine` | classification, 3 classes | 178 x 13 | M. Forina et al., Institute of Pharmaceutical and Food Analysis and Technologies, Genoa; UCI Machine Learning Repository ("Wine") |
| `breast_cancer` | classification, 2 classes | 569 x 30 | W. H. Wolberg, W. N. Street, O. L. Mangasarian (1995); UCI ("Breast Cancer Wisconsin (Diagnostic)") |
| `digits` | classification, 10 classes | 1797 x 64 | E. Alpaydin, C. Kaynak (1998); UCI ("Optical Recognition of Handwritten Digits", test split) |
| `diabetes` | regression | 442 x 10 | B. Efron, T. Hastie, I. Johnstone, R. Tibshirani, "Least Angle Regression", Annals of Statistics (2004) |

Licensing notes:

- The UCI Machine Learning Repository lists the originals of iris, wine, breast cancer and digits under
  CC BY 4.0 at the time of writing; cite the original authors when you publish results.
- The diabetes data accompanies the LARS paper and is redistributed by scikit-learn; no separate licence
  text is attached to it upstream. Treat it as a research/teaching dataset.
- EvalBench does not redistribute any of these files. If your use case needs a specific licence guarantee,
  check the upstream source rather than relying on this summary.

Things worth knowing before reading results on them:

- They are tiny. A 20% test split of iris is 30 rows, so one misclassified flower moves accuracy by 3.3
  points; always read the bootstrap confidence intervals next to the point estimates.
- `digits`: three of the 64 pixel columns are constant and are dropped (with a warning) during validation.
- `diabetes`: the ten features are already mean-centred and scaled by scikit-learn; the pipeline standardizes
  them again on the training rows, which is harmless.
- `breast_cancer`: class index 1 is "benign", so the "positive class" in ROC / PR / calibration output is
  *benign*, following scikit-learn's label order.

## Using your own CSV

```yaml
dataset:
  path: my_data.csv        # relative to the config file
  target: label            # omit only for clustering
  # task_type: regression  # optional override of the inferred task
```

The loader infers numeric versus categorical columns, drops constant / empty / identifier-like columns with
warnings, removes rows without a target, and refuses tables it cannot split safely (fewer than 20 rows, a
class with fewer than 3 samples, a single class). See `docs/ml-training-and-validation.md`.
