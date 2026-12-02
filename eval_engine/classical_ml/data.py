"""Tabular datasets: bundled scikit-learn data, user CSV, validation and exploratory analysis."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from eval_engine.classical_ml.config import DatasetSpec, MLError, TaskType
from eval_engine.classical_ml.synthetic import SYNTHETIC_CHURN_TARGET, generate_synthetic_churn

MIN_ROWS = 20
SMALL_ROWS = 100
MAX_CLASSES = 100
MAX_CLASSIFICATION_UNIQUE = 20
MAX_CSV_ROWS = 200_000
MAX_CSV_COLUMNS = 500
IMBALANCE_WARN_FRACTION = 0.10
HIGH_CARDINALITY = 50
NUMERIC_PARSE_THRESHOLD = 0.95


class DatasetIssue(BaseModel):
    level: Literal["error", "warning"]
    code: str
    message: str
    column: str | None = None


class DatasetError(MLError):
    """The dataset cannot be used. ``issues`` carries every problem that was found."""

    def __init__(self, message: str, issues: list[DatasetIssue] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or [DatasetIssue(level="error", code="invalid_dataset", message=message)]


class DatasetInfo(BaseModel):
    """Catalogue entry for a dataset (no data)."""

    name: str
    display_name: str
    task_type: TaskType
    source: Literal["scikit-learn", "synthetic", "csv"]
    is_synthetic: bool = False
    description: str = ""
    provenance: str = ""
    license: str = ""
    n_rows: int | None = None
    n_features: int | None = None
    target: str | None = None


@dataclass
class TabularDataset:
    """An in-memory dataset ready for modelling.

    ``y`` holds integer class codes (index into ``class_names``) for classification and floats for
    regression. Categorical feature columns are ``object`` dtype with ``np.nan`` for missing values so the
    scikit-learn imputers treat every column the same way.
    """

    name: str
    X: pd.DataFrame
    y: np.ndarray | None
    task_type: TaskType
    target_name: str | None = None
    class_names: list[str] = field(default_factory=list)
    numeric_features: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    source: Literal["scikit-learn", "synthetic", "csv"] = "csv"
    is_synthetic: bool = False
    description: str = ""
    issues: list[DatasetIssue] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def feature_names(self) -> list[str]:
        return [str(c) for c in self.X.columns]

    def fingerprint(self) -> str:
        """SHA-256 of the content (features, target, schema); identical data => identical fingerprint."""
        h = hashlib.sha256()
        h.update("|".join(self.feature_names).encode())
        h.update(pd.util.hash_pandas_object(self.X, index=False).to_numpy().tobytes())
        if self.y is not None:
            h.update(np.ascontiguousarray(self.y, dtype=np.float64).tobytes())
        h.update(("|".join(self.class_names) + self.task_type).encode())
        return h.hexdigest()

    def as_clustering(self) -> TabularDataset:
        """The same features with the target demoted to optional reference labels."""
        return TabularDataset(
            name=self.name, X=self.X, y=self.y if self.task_type == "classification" else None, task_type="clustering",
            target_name=self.target_name, class_names=self.class_names, numeric_features=self.numeric_features,
            categorical_features=self.categorical_features, source=self.source, is_synthetic=self.is_synthetic,
            description=self.description, issues=self.issues,
        )  # fmt: skip


# ------------------------------------------------------------------------------------------- bundled

_SKLEARN_LICENSE = (
    "Distributed with scikit-learn (BSD-3-Clause); see benchmarks/ml/README.md for the original source"
)

_BUNDLED: dict[str, DatasetInfo] = {
    "iris": DatasetInfo(
        name="iris", display_name="Iris", task_type="classification", source="scikit-learn", n_rows=150, n_features=4,
        target="species", description="3 iris species, 4 flower measurements (Fisher, 1936).",
        provenance="R. A. Fisher (1936); UCI Machine Learning Repository", license=_SKLEARN_LICENSE,
    ),
    "wine": DatasetInfo(
        name="wine", display_name="Wine recognition", task_type="classification", source="scikit-learn", n_rows=178,
        n_features=13, target="cultivar", description="3 cultivars, 13 chemical measurements.",
        provenance="Forina et al.; UCI Machine Learning Repository", license=_SKLEARN_LICENSE,
    ),
    "breast_cancer": DatasetInfo(
        name="breast_cancer", display_name="Breast cancer Wisconsin (diagnostic)", task_type="classification",
        source="scikit-learn", n_rows=569, n_features=30, target="diagnosis",
        description="Binary diagnosis from 30 cell-nucleus features.",
        provenance="Wolberg, Street, Mangasarian (1995); UCI Machine Learning Repository", license=_SKLEARN_LICENSE,
    ),
    "digits": DatasetInfo(
        name="digits", display_name="Optical recognition of handwritten digits", task_type="classification",
        source="scikit-learn", n_rows=1797, n_features=64, target="digit",
        description="8x8 grey-scale digit images, 10 classes.",
        provenance="Alpaydin & Kaynak (1998); UCI Machine Learning Repository (test split)", license=_SKLEARN_LICENSE,
    ),
    "diabetes": DatasetInfo(
        name="diabetes", display_name="Diabetes progression", task_type="regression", source="scikit-learn", n_rows=442,
        n_features=10, target="progression",
        description="Disease progression one year after baseline from 10 standardized features.",
        provenance="Efron, Hastie, Johnstone, Tibshirani (2004), 'Least Angle Regression'", license=_SKLEARN_LICENSE,
    ),
    "synthetic_churn": DatasetInfo(
        name="synthetic_churn", display_name="Synthetic customer churn (original, synthetic)", task_type="classification",
        source="synthetic", is_synthetic=True, n_rows=600, n_features=9, target=SYNTHETIC_CHURN_TARGET,
        description="Original synthetic table with categorical features and missing values; no real customers.",
        provenance="Generated by benchmarks/ml/generate_synthetic_churn.py (fixed seed)", license="Apache-2.0",
    ),
}  # fmt: skip


def list_bundled_datasets() -> list[DatasetInfo]:
    return [info.model_copy() for info in _BUNDLED.values()]


def synthetic_churn_path() -> Path | None:
    """Location of the checked-in CSV: the repository checkout, or the wheel's ``evalbench_benchmarks``."""
    candidates = [Path(__file__).resolve().parents[2] / "benchmarks" / "ml" / "synthetic_churn.csv"]
    try:
        import evalbench_benchmarks  # type: ignore[import-not-found]

        candidates.append(Path(next(iter(evalbench_benchmarks.__path__))) / "ml" / "synthetic_churn.csv")
    except ImportError:
        pass
    return next((p for p in candidates if p.exists()), None)


def _load_sklearn(name: str) -> TabularDataset:
    from sklearn import datasets as skd

    loaders: dict[str, Callable[..., Any]] = {
        "iris": skd.load_iris, "wine": skd.load_wine, "breast_cancer": skd.load_breast_cancer,
        "digits": skd.load_digits, "diabetes": skd.load_diabetes,
    }  # fmt: skip
    info = _BUNDLED[name]
    bunch = loaders[name](as_frame=True)
    X = bunch.data.astype(float)
    X.columns = [str(c) for c in X.columns]
    if info.task_type == "classification":
        y = np.asarray(bunch.target, dtype=int)
        class_names = [str(c) for c in bunch.target_names]
    else:
        y = np.asarray(bunch.target, dtype=float)
        class_names = []
    constant = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    issues = [
        DatasetIssue(
            level="warning",
            code="constant_column",
            column=c,
            message=f"column '{c}' is constant and was dropped",
        )
        for c in constant
    ]
    X = X.drop(columns=constant)
    return TabularDataset(
        name=name, X=X.reset_index(drop=True), y=y, task_type=info.task_type, target_name=info.target, class_names=class_names,
        numeric_features=list(X.columns), categorical_features=[], source="scikit-learn", description=info.description,
        issues=issues,
    )  # fmt: skip


def load_bundled_dataset(name: str) -> TabularDataset:
    if name not in _BUNDLED:
        raise DatasetError(f"unknown bundled dataset '{name}'; available: {', '.join(sorted(_BUNDLED))}")
    if name == "synthetic_churn":
        path = synthetic_churn_path()
        frame = pd.read_csv(path) if path is not None else generate_synthetic_churn()
        ds = dataset_from_frame(frame, target=SYNTHETIC_CHURN_TARGET, name=name, task_type="classification")
        ds.source, ds.is_synthetic, ds.description = "synthetic", True, _BUNDLED[name].description
        return ds
    return _load_sklearn(name)


# ----------------------------------------------------------------------------------------------- CSV


def _infer_feature(series: pd.Series, column: str, issues: list[DatasetIssue]) -> tuple[pd.Series, str]:
    """Return the cleaned column and its kind (``numeric`` or ``categorical``)."""
    if pd.api.types.is_bool_dtype(series):
        return series.map({True: "true", False: "false"}).astype(object), "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), "numeric"
    non_null = series.dropna()
    parsed = pd.to_numeric(non_null.astype(str).str.strip(), errors="coerce")
    if len(non_null) and parsed.notna().mean() >= NUMERIC_PARSE_THRESHOLD:
        bad = int(parsed.isna().sum())
        if bad:
            issues.append(
                DatasetIssue(
                    level="warning",
                    code="unparseable_numeric",
                    column=column,
                    message=f"column '{column}' is numeric but {bad} value(s) could not be parsed and are treated as missing",
                )  # fmt: skip
            )
        return pd.to_numeric(series.astype(str).str.strip().where(series.notna()), errors="coerce").astype(
            float
        ), "numeric"
    cleaned = series.astype(str).str.strip().where(series.notna(), np.nan).astype(object)
    return cleaned, "categorical"


def infer_task_type(target: pd.Series) -> TaskType:
    """Numeric targets with many distinct or non-integer values are regression; everything else is
    classification. Ambiguous integer targets can be overridden with ``task_type``."""
    if pd.api.types.is_bool_dtype(target) or not pd.api.types.is_numeric_dtype(target):
        return "classification"
    values = target.dropna().to_numpy(dtype=float)
    if np.all(np.equal(np.mod(values, 1), 0)) and np.unique(values).size <= MAX_CLASSIFICATION_UNIQUE:
        return "classification"
    return "regression"


def dataset_from_frame(
    frame: pd.DataFrame,
    *,
    target: str | None,
    name: str = "dataset",
    task_type: TaskType | None = None,
    drop_columns: Sequence[str] = (),
) -> TabularDataset:
    """Validate a raw table and convert it into a :class:`TabularDataset`.

    Raises :class:`DatasetError` (with every problem found) when the table cannot be modelled; recoverable
    problems (dropped constant columns, rows without a target, class imbalance, ...) become warnings on the
    returned dataset so they can be surfaced next to the results.
    """
    issues: list[DatasetIssue] = []

    def error(code: str, message: str, column: str | None = None) -> DatasetError:
        issues.append(DatasetIssue(level="error", code=code, message=message, column=column))
        return DatasetError(message, issues)

    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        dupes = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise error("duplicate_columns", f"duplicate column names: {dupes}")
    if frame.shape[1] == 0 or frame.shape[0] == 0:
        raise error("empty_dataset", "the table has no rows or no columns")
    unknown = [c for c in drop_columns if c not in frame.columns]
    if unknown:
        raise error("unknown_column", f"drop_columns not found in the table: {unknown}")
    frame = frame.drop(columns=list(drop_columns))

    if task_type == "clustering":
        target_series = None
        if target is not None and target in frame.columns:
            frame = frame.drop(columns=[target])
    elif target is None:
        raise error("missing_target", "a target column is required for supervised learning (set `target`)")
    elif target not in frame.columns:
        raise error(
            "missing_target", f"target column '{target}' not found; columns: {list(frame.columns)[:50]}"
        )
    else:
        missing_target = frame[target].isna() | (frame[target].astype(str).str.strip() == "")
        if missing_target.all():
            raise error("empty_target", f"target column '{target}' has no values", target)
        if missing_target.any():
            issues.append(
                DatasetIssue(
                    level="warning",
                    code="rows_without_target",
                    column=target,
                    message=f"{int(missing_target.sum())} row(s) without a target value were dropped",
                )  # fmt: skip
            )
            frame = frame.loc[~missing_target]
        target_series = frame[target]
        frame = frame.drop(columns=[target])
    frame = frame.reset_index(drop=True)
    n_rows = int(frame.shape[0])

    numeric: list[str] = []
    categorical: list[str] = []
    columns: dict[str, pd.Series] = {}
    for column in frame.columns:
        series = frame[column]
        if series.isna().all():
            issues.append(
                DatasetIssue(
                    level="warning",
                    code="empty_column",
                    column=column,
                    message=f"column '{column}' is entirely missing and was dropped",
                )
            )
            continue
        cleaned, kind = _infer_feature(series, column, issues)
        n_unique = int(cleaned.nunique(dropna=True))
        if n_unique <= 1:
            issues.append(
                DatasetIssue(
                    level="warning",
                    code="constant_column",
                    column=column,
                    message=f"column '{column}' is constant and was dropped",
                )
            )
            continue
        if kind == "categorical":
            if n_unique == int(cleaned.notna().sum()) and n_unique > MIN_ROWS:
                issues.append(
                    DatasetIssue(
                        level="warning",
                        code="identifier_column",
                        column=column,
                        message=f"column '{column}' has a unique value per row (identifier-like) and was dropped",
                    )
                )
                continue
            if n_unique > HIGH_CARDINALITY:
                issues.append(
                    DatasetIssue(
                        level="warning",
                        code="high_cardinality",
                        column=column,
                        message=f"column '{column}' has {n_unique} categories; rare ones are grouped during encoding",
                    )
                )
            categorical.append(column)
        else:
            numeric.append(column)
        columns[column] = cleaned
    if not columns:
        raise error("no_features", "no usable feature columns remain after validation")
    X = pd.DataFrame(columns)

    if n_rows < MIN_ROWS:
        raise error(
            "too_few_rows",
            f"only {n_rows} usable rows; at least {MIN_ROWS} are required for a train/validation/test split",
        )
    if n_rows < SMALL_ROWS:
        issues.append(
            DatasetIssue(
                level="warning",
                code="small_dataset",
                message=f"only {n_rows} rows: metrics will have wide confidence intervals",
            )
        )

    y: np.ndarray | None = None
    class_names: list[str] = []
    resolved: TaskType = "clustering"
    if target_series is not None:
        target_series = target_series.reset_index(drop=True)
        resolved = task_type or infer_task_type(target_series)
        if resolved == "regression":
            numeric_target = pd.to_numeric(target_series, errors="coerce")
            if numeric_target.isna().any():
                raise error("non_numeric_target", f"target '{target}' must be numeric for regression", target)
            y = numeric_target.to_numpy(dtype=float)
            if np.unique(y).size <= 1:
                raise error("constant_target", f"target '{target}' is constant", target)
        else:
            labels = target_series.map(_label_text)
            class_names = sorted(labels.unique(), key=_label_sort_key)
            if len(class_names) < 2:
                raise error(
                    "single_class", f"target '{target}' has a single class ('{class_names[0]}')", target
                )
            if len(class_names) > MAX_CLASSES:
                raise error(
                    "too_many_classes",
                    f"target '{target}' has {len(class_names)} classes (max {MAX_CLASSES}); is this a regression target?",
                    target,
                )
            y = labels.map({c: i for i, c in enumerate(class_names)}).to_numpy(dtype=int)
            counts = np.bincount(y, minlength=len(class_names))
            rare = [class_names[i] for i in np.flatnonzero(counts < 3)]
            if rare:
                raise error(
                    "rare_class",
                    f"classes with fewer than 3 samples cannot be split into train/validation/test: {rare[:10]}",
                    target,
                )
            if counts.min() / counts.sum() < IMBALANCE_WARN_FRACTION:
                issues.append(
                    DatasetIssue(
                        level="warning",
                        code="class_imbalance",
                        column=target,
                        message=f"class '{class_names[int(counts.argmin())]}' is only {counts.min() / counts.sum():.1%} of the data; prefer F1 / PR-AUC over accuracy",
                    )  # fmt: skip
                )
    return TabularDataset(
        name=name, X=X, y=y, task_type=resolved, target_name=target if target_series is not None else None,
        class_names=class_names, numeric_features=numeric, categorical_features=categorical, source="csv", issues=issues,
    )  # fmt: skip


def _label_text(value: Any) -> str:
    if isinstance(value, bool | np.bool_):
        return "true" if value else "false"
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _label_sort_key(label: str) -> tuple[int, float, str]:
    try:
        return (0, float(label), label)
    except ValueError:
        return (1, 0.0, label)


def load_csv_dataset(
    source: str | Path | bytes,
    *,
    target: str | None,
    name: str | None = None,
    task_type: TaskType | None = None,
    drop_columns: Sequence[str] = (),
) -> TabularDataset:
    """Load a CSV from a path or raw bytes. See :func:`dataset_from_frame` for the validation rules."""
    try:
        if isinstance(source, bytes):
            frame = pd.read_csv(io.BytesIO(source), nrows=MAX_CSV_ROWS + 1)
            default_name = "uploaded"
        else:
            path = Path(source)
            if not path.exists():
                raise DatasetError(f"CSV file not found: {path}")
            frame = pd.read_csv(path, nrows=MAX_CSV_ROWS + 1)
            default_name = path.stem
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, DatasetError):
            raise
        raise DatasetError(f"could not parse CSV: {exc}") from exc
    if frame.shape[0] > MAX_CSV_ROWS:
        raise DatasetError(
            f"CSV has more than {MAX_CSV_ROWS} rows; this laboratory targets small tabular data"
        )
    if frame.shape[1] > MAX_CSV_COLUMNS:
        raise DatasetError(f"CSV has {frame.shape[1]} columns (max {MAX_CSV_COLUMNS})")
    return dataset_from_frame(
        frame, target=target, name=name or default_name, task_type=task_type, drop_columns=drop_columns
    )


def load_dataset(spec: DatasetSpec) -> TabularDataset:
    """Resolve a :class:`DatasetSpec` (bundled name or CSV path)."""
    if spec.name:
        ds = load_bundled_dataset(spec.name)
        if spec.drop_columns:
            unknown = [c for c in spec.drop_columns if c not in ds.X.columns]
            if unknown:
                raise DatasetError(f"drop_columns not found in dataset '{spec.name}': {unknown}")
            ds.X = ds.X.drop(columns=spec.drop_columns)
            ds.numeric_features = [c for c in ds.numeric_features if c not in spec.drop_columns]
            ds.categorical_features = [c for c in ds.categorical_features if c not in spec.drop_columns]
            if ds.X.shape[1] == 0:
                raise DatasetError("no feature columns remain after drop_columns")
        if spec.task_type and spec.task_type != ds.task_type:
            if spec.task_type == "clustering":
                return ds.as_clustering()
            raise DatasetError(
                f"bundled dataset '{spec.name}' is a {ds.task_type} dataset, not {spec.task_type}"
            )
        return ds
    if spec.path:
        return load_csv_dataset(
            spec.path, target=spec.target, task_type=spec.task_type, drop_columns=spec.drop_columns
        )
    raise DatasetError("dataset.artifact_id can only be resolved by the API; use `name` or `path` here")


# ----------------------------------------------------------------------------------------------- EDA


class NumericFeatureStats(BaseModel):
    feature: str
    count: int
    missing: int
    n_unique: int
    mean: float | None
    std: float | None
    min: float | None
    q25: float | None
    median: float | None
    q75: float | None
    max: float | None
    skew: float | None


class CategoryCount(BaseModel):
    value: str
    count: int


class CategoricalFeatureStats(BaseModel):
    feature: str
    count: int
    missing: int
    n_unique: int
    top: list[CategoryCount]


class ClassCount(BaseModel):
    label: str
    count: int
    fraction: float


class Correlation(BaseModel):
    feature_a: str
    feature_b: str
    pearson: float


class EDASummary(BaseModel):
    """Exploratory summary computed with pandas/NumPy on the *whole* table.

    It is descriptive only: nothing computed here is fed into a model, so it cannot leak test data.
    """

    dataset: str
    task_type: TaskType
    n_rows: int
    n_features: int
    n_numeric: int
    n_categorical: int
    target: str | None
    dtypes: dict[str, str]
    missing_cells: int
    missing_fraction: float
    missing_by_feature: dict[str, int]
    duplicate_rows: int
    numeric_stats: list[NumericFeatureStats]
    categorical_stats: list[CategoricalFeatureStats]
    class_distribution: list[ClassCount] = Field(default_factory=list)
    imbalance_ratio: float | None = Field(None, description="largest class count / smallest class count")
    target_stats: NumericFeatureStats | None = None
    top_correlations: list[Correlation] = Field(default_factory=list)
    target_correlations: list[Correlation] = Field(default_factory=list)
    truncated_features: int = Field(
        0, description="Features omitted from per-feature tables to bound the payload"
    )
    issues: list[DatasetIssue] = Field(default_factory=list)


def _f(value: Any) -> float | None:
    """JSON-safe float (NaN / inf become ``None``)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _numeric_stats(series: pd.Series, feature: str) -> NumericFeatureStats:
    values = series.dropna().to_numpy(dtype=float)
    if values.size == 0:
        return NumericFeatureStats(
            feature=feature, count=0, missing=int(series.size), n_unique=0, mean=None, std=None, min=None, q25=None,
            median=None, q75=None, max=None, skew=None,
        )  # fmt: skip
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    centred = values - values.mean()
    pop_std = float(values.std())
    skew = float(np.mean(centred**3) / pop_std**3) if pop_std > 0 else None
    return NumericFeatureStats(
        feature=feature, count=int(values.size), missing=int(series.size - values.size), n_unique=int(np.unique(values).size),
        mean=_f(values.mean()), std=_f(std), min=_f(values.min()), q25=_f(q25), median=_f(median), q75=_f(q75),
        max=_f(values.max()), skew=_f(skew),
    )  # fmt: skip


def eda_summary(
    dataset: TabularDataset, *, max_features: int = 100, top_k_correlations: int = 15
) -> EDASummary:
    """Shape, dtypes, missingness, per-feature statistics, class balance and strongest correlations."""
    X = dataset.X
    numeric = dataset.numeric_features[:max_features]
    categorical = dataset.categorical_features[: max(0, max_features - len(numeric))]
    missing = X.isna().sum()
    numeric_stats = [_numeric_stats(X[c], c) for c in numeric]
    categorical_stats = []
    for c in categorical:
        counts = X[c].value_counts(dropna=True)
        categorical_stats.append(
            CategoricalFeatureStats(
                feature=c,
                count=int(X[c].notna().sum()),
                missing=int(X[c].isna().sum()),
                n_unique=int(counts.size),
                top=[CategoryCount(value=str(v), count=int(n)) for v, n in counts.head(10).items()],
            )  # fmt: skip
        )

    class_distribution: list[ClassCount] = []
    imbalance = None
    target_stats = None
    if dataset.y is not None and dataset.class_names:
        counts_arr = np.bincount(dataset.y.astype(int), minlength=len(dataset.class_names))
        class_distribution = [
            ClassCount(label=label, count=int(n), fraction=float(n / counts_arr.sum()))
            for label, n in zip(dataset.class_names, counts_arr, strict=True)
        ]
        imbalance = float(counts_arr.max() / counts_arr.min()) if counts_arr.min() > 0 else None
    elif dataset.y is not None:
        target_stats = _numeric_stats(pd.Series(dataset.y), dataset.target_name or "target")

    top_correlations: list[Correlation] = []
    target_correlations: list[Correlation] = []
    if len(numeric) >= 2:
        corr = X[numeric].corr(method="pearson").to_numpy()
        rows, cols = np.triu_indices(len(numeric), k=1)
        values = corr[rows, cols]
        order = [i for i in np.argsort(-np.abs(np.nan_to_num(values))) if np.isfinite(values[i])][
            :top_k_correlations
        ]
        top_correlations = [
            Correlation(feature_a=numeric[rows[i]], feature_b=numeric[cols[i]], pearson=float(values[i]))
            for i in order
        ]
    # For multi-class targets a Pearson correlation with the class code is meaningless, so the
    # feature/target table is restricted to regression and binary classification.
    linear_target = dataset.task_type == "regression" or (
        dataset.task_type == "classification" and len(dataset.class_names) == 2
    )
    if dataset.y is not None and numeric and linear_target:
        target = pd.Series(dataset.y.astype(float))
        pairs = [(c, _f(X[c].corr(target))) for c in numeric]
        ranked = sorted(((c, v) for c, v in pairs if v is not None), key=lambda p: -abs(p[1]))[
            :top_k_correlations
        ]
        target_correlations = [
            Correlation(feature_a=c, feature_b=dataset.target_name or "target", pearson=v) for c, v in ranked
        ]

    total_cells = int(X.shape[0] * X.shape[1])
    return EDASummary(
        dataset=dataset.name, task_type=dataset.task_type, n_rows=dataset.n_rows, n_features=int(X.shape[1]),
        n_numeric=len(dataset.numeric_features), n_categorical=len(dataset.categorical_features), target=dataset.target_name,
        dtypes={c: ("numeric" if c in set(dataset.numeric_features) else "categorical") for c in (numeric + categorical)},
        missing_cells=int(missing.sum()), missing_fraction=float(missing.sum() / total_cells) if total_cells else 0.0,
        missing_by_feature={str(c): int(n) for c, n in missing.items() if n > 0 and c in set(numeric + categorical)},
        duplicate_rows=int(X.duplicated().sum()), numeric_stats=numeric_stats, categorical_stats=categorical_stats,
        class_distribution=class_distribution, imbalance_ratio=imbalance, target_stats=target_stats,
        top_correlations=top_correlations, target_correlations=target_correlations,
        truncated_features=int(X.shape[1] - len(numeric) - len(categorical)), issues=dataset.issues,
    )  # fmt: skip


class DatasetValidation(BaseModel):
    ok: bool
    issues: list[DatasetIssue]


def validate_csv(
    source: str | Path | bytes, *, target: str | None, task_type: TaskType | None = None
) -> tuple[DatasetValidation, TabularDataset | None]:
    """Non-raising validation: returns the report and the dataset when it is usable."""
    try:
        ds = load_csv_dataset(source, target=target, task_type=task_type)
    except DatasetError as exc:
        return DatasetValidation(ok=False, issues=exc.issues), None
    return DatasetValidation(ok=True, issues=ds.issues), ds
