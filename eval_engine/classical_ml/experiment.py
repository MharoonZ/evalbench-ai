"""The experiment protocol: split -> (search) -> cross-validate -> validate -> final fit -> one test pass.

Protocol (supervised)
---------------------
1. The data is split once into train / validation / test with a seeded, stratified shuffle.
   ``development = train + validation``.
2. Hyperparameter search (optional) scores candidates on CV folds of the development set, or on the
   validation split. The test split is not an argument of that code.
3. k-fold CV of the chosen hyperparameters on the development set gives a variance estimate and the
   per-fold scores used for paired fold comparisons between algorithms.
4. A model fitted on train only is scored on validation (reported as ``validation``).
5. The final model is fitted on the whole development set and scored on the test split exactly once.

Every fit above is a fit of the whole ``Pipeline`` (preprocessing + model) on the training rows of that
particular split or fold, so imputation values, scaling statistics and category vocabularies never see
held-out rows.
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from eval_engine.classical_ml.algorithms import (
    MODEL_STEP,
    PREPROCESS_STEP,
    _coerce,
    build_pipeline,
    get_algorithm,
    resolved_params,
    validate_params,
)
from eval_engine.classical_ml.config import (
    ExperimentCancelled,
    ExperimentConfig,
    ExperimentGroupConfig,
    MLConfigError,
    SearchConfig,
    TaskType,
)
from eval_engine.classical_ml.data import DatasetError, TabularDataset, eda_summary, load_dataset
from eval_engine.classical_ml.diagnostics import (
    LearningCurve,
    calibration_curve,
    downsample_indices,
    error_slice_analysis,
    residual_analysis,
    roc_pr_curves,
)
from eval_engine.classical_ml.importance import (
    FeatureImportance,
    native_importance,
    permutation_feature_importance,
)
from eval_engine.classical_ml.metrics import (
    ALLOWED_SCORING,
    DEFAULT_SCORING,
    PRIMARY_METRIC,
    ClassificationMetrics,
    RegressionMetrics,
    classification_metrics,
    clustering_metrics,
    regression_metrics,
)
from eval_engine.classical_ml.persistence import ModelMetadata, _version, save_model
from eval_engine.classical_ml.results import (
    MAX_STORED_PREDICTIONS,
    ClusterProjection,
    ClusterScanPoint,
    CVResult,
    DatasetSummary,
    Diagnostics,
    EpochRecord,
    ExperimentResult,
    FoldResult,
    PhaseMetrics,
    SearchCandidate,
    SearchResult,
    SplitSummary,
    TestPredictions,
)
from eval_engine.classical_ml.stats import classification_cis, regression_cis

MAX_SEARCH_CANDIDATES = 200
CV_METRICS: dict[str, tuple[str, ...]] = {
    "classification": ("accuracy", "f1_macro", "roc_auc", "log_loss"),
    "regression": ("mae", "rmse", "r2"),
}
SELECTION_BIAS_NOTE = (
    "The hyperparameters were selected on these same folds, so the CV scores are optimistically biased "
    "(no nested CV). Use the test metrics as the unbiased estimate."
)


@dataclass
class DataSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    stratified: bool

    @property
    def development(self) -> np.ndarray:
        return np.concatenate([self.train, self.validation])


@dataclass
class TrainedExperiment:
    """Result plus the fitted pipeline and its metadata (for serialization / prediction)."""

    result: ExperimentResult
    model: Pipeline
    metadata: ModelMetadata


def _hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.tobytes() if isinstance(part, np.ndarray) else str(part).encode())
        h.update(b"|")
    return h.hexdigest()


def make_split(
    n_rows: int, y: np.ndarray | None, *, test_size: float, val_size: float, stratify: bool, seed: int
) -> DataSplit:
    """Seeded shuffle split of row indices into train / validation / test.

    ``test_size`` and ``val_size`` are fractions of the whole dataset. With ``stratify`` the class
    proportions are preserved in every part (classification); ``y`` must then hold class codes.
    """
    indices = np.arange(n_rows)
    labels = y if stratify and y is not None else None
    try:
        dev, test = train_test_split(
            indices, test_size=test_size, random_state=seed, shuffle=True, stratify=labels
        )
        if val_size > 0:
            relative = val_size / (1.0 - test_size)
            train, val = train_test_split(
                dev,
                test_size=relative,
                random_state=seed,
                shuffle=True,
                stratify=None if labels is None else labels[dev],
            )
        else:
            train, val = dev, np.array([], dtype=int)
    except ValueError as exc:
        raise DatasetError(
            f"cannot split the dataset ({n_rows} rows) with test_size={test_size}, val_size={val_size}: {exc}"
        ) from exc
    return DataSplit(
        train=np.sort(train), validation=np.sort(val), test=np.sort(test), stratified=labels is not None
    )


def _predict(
    pipeline: Pipeline, X: pd.DataFrame, task_type: TaskType, n_classes: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predictions and, for classifiers, an ``(n, n_classes)`` probability matrix aligned to class codes
    (a class the model never saw gets probability 0)."""
    pred = np.asarray(pipeline.predict(X))
    if task_type != "classification" or not hasattr(pipeline, "predict_proba"):
        return pred, None
    raw = np.asarray(pipeline.predict_proba(X), dtype=float)
    proba = np.zeros((raw.shape[0], n_classes), dtype=float)
    proba[:, np.asarray(pipeline.classes_, dtype=int)] = raw
    return pred.astype(int), proba


def evaluate_predictions(
    task_type: TaskType,
    y_true: np.ndarray,
    pred: np.ndarray,
    proba: np.ndarray | None,
    class_names: list[str],
) -> ClassificationMetrics | RegressionMetrics:
    if task_type == "classification":
        return classification_metrics(y_true, pred, proba, class_names)
    return regression_metrics(y_true, pred)


def _fit(pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipeline.fit(X, y)
    return pipeline


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


# ---------------------------------------------------------------------------------------------- search


def build_search_space(algorithm: str, search: SearchConfig) -> dict[str, Any]:
    """Validate ``param_grid`` against the algorithm's hyperparameter specs.

    Values are lists of candidates, or (random search only) ``{low, high, log?}`` ranges that become
    SciPy distributions: integers -> ``randint``, floats -> ``uniform`` or ``loguniform``.
    """
    info = get_algorithm(algorithm)
    grid = dict(search.param_grid)
    if not grid and search.use_default_grid:
        grid = dict(info.default_search_grid)
    if not grid:
        raise MLConfigError(
            f"search.method={search.method} needs a non-empty param_grid (or use_default_grid: true) for {algorithm}"
        )
    specs = {h.name: h for h in info.hyperparameters}
    unknown = sorted(set(grid) - set(specs))
    if unknown:
        raise MLConfigError(
            f"search.param_grid has unknown hyperparameter(s) for {algorithm}: {unknown}; tunable: {sorted(specs)}"
        )
    space: dict[str, Any] = {}
    for name, candidates in grid.items():
        spec = specs[name]
        if isinstance(candidates, dict):
            if search.method != "random":
                raise MLConfigError(
                    f"search.param_grid.{name}: ranges ({{low, high}}) are only valid for random search"
                )
            if (
                spec.type not in ("int", "float")
                or set(candidates) - {"low", "high", "log"}
                or not {"low", "high"} <= set(candidates)
            ):
                raise MLConfigError(
                    f"search.param_grid.{name}: a range needs numeric `low` and `high` (optional `log`) on a numeric hyperparameter"
                )
            low, high = (
                _coerce(spec, candidates["low"], algorithm),
                _coerce(spec, candidates["high"], algorithm),
            )
            if not low < high:
                raise MLConfigError(f"search.param_grid.{name}: low must be smaller than high")
            if spec.type == "int":
                space[name] = sps.randint(low, high + 1)
            elif candidates.get("log", spec.log):
                if low <= 0:
                    raise MLConfigError(f"search.param_grid.{name}: a log range needs low > 0")
                space[name] = sps.loguniform(low, high)
            else:
                space[name] = sps.uniform(low, high - low)
        elif isinstance(candidates, list) and candidates:
            space[name] = [_coerce(spec, v, algorithm) for v in candidates]
        else:
            raise MLConfigError(f"search.param_grid.{name} must be a non-empty list of candidate values")
    if search.method == "grid":
        size = len(ParameterGrid(space))
        if size > MAX_SEARCH_CANDIDATES:
            raise MLConfigError(
                f"the grid has {size} combinations (max {MAX_SEARCH_CANDIDATES}); shrink it or use random search"
            )
    return space


def _resolve_scoring(task_type: TaskType, scoring: str | None) -> str:
    if scoring is None:
        return DEFAULT_SCORING[task_type]
    if scoring not in ALLOWED_SCORING[task_type]:
        raise MLConfigError(
            f"scoring '{scoring}' is not supported for {task_type}; use one of {list(ALLOWED_SCORING[task_type])}"
        )
    return scoring


def run_search(
    pipeline: Pipeline,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    *,
    algorithm: str,
    search: SearchConfig,
    scoring: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    strategy: str,
    seed: int,
) -> SearchResult:
    """Grid / randomized search over ``splits`` (positions within the development set).

    The function only receives development data: it is structurally impossible for it to consult the
    test split. ``refit`` is disabled; the caller refits with the winning parameters.
    """
    space = {f"{MODEL_STEP}__{k}": v for k, v in build_search_space(algorithm, search).items()}
    common: dict[str, Any] = {
        "scoring": scoring,
        "cv": splits,
        "refit": False,
        "n_jobs": 1,
        "error_score": np.nan,
    }
    searcher: Any
    if search.method == "grid":
        searcher = GridSearchCV(pipeline, space, **common)
    else:
        searcher = RandomizedSearchCV(pipeline, space, n_iter=search.n_iter, random_state=seed, **common)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # failed candidates are reported through `failed`, not warnings
        searcher.fit(X_dev, y_dev)
    res = searcher.cv_results_
    means = np.asarray(res["mean_test_score"], dtype=float)
    stds = np.asarray(res["std_test_score"], dtype=float)
    ok = np.isfinite(means)
    if not ok.any():
        raise MLConfigError(
            f"every hyperparameter candidate failed to fit or score for {algorithm}; check the search space"
        )
    order = np.argsort(-np.where(ok, means, -np.inf), kind="stable")
    rank_of = {int(idx): rank + 1 for rank, idx in enumerate(order) if ok[idx]}
    candidates = [
        SearchCandidate(
            rank=rank_of.get(int(i)),
            params={k.removeprefix(f"{MODEL_STEP}__"): _jsonable(v) for k, v in res["params"][i].items()},
            mean_score=_finite(means[i]),
            std_score=_finite(stds[i]) if len(splits) > 1 else None,
            failed=not bool(ok[i]),
        )
        for i in order
    ]
    best = candidates[0]
    return SearchResult(
        method=search.method,  # type: ignore[arg-type]
        strategy=strategy,  # type: ignore[arg-type]
        scoring=scoring,
        n_candidates=len(candidates),
        n_failed=int((~ok).sum()),
        best_params=best.params,
        best_score=float(means[order[0]]),
        candidates=candidates[:MAX_SEARCH_CANDIDATES],
    )


# ----------------------------------------------------------------------------------------- cross-validation


def cv_splits(
    y_dev: np.ndarray, task_type: TaskType, folds: int, seed: int, stratify: bool
) -> tuple[list[tuple[np.ndarray, np.ndarray]], bool]:
    """Seeded k-fold assignment over development positions (stratified for classification)."""
    positions = np.arange(y_dev.size)
    if task_type == "classification" and stratify:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in splitter.split(positions, y_dev)], True
    return [
        (tr, te) for tr, te in KFold(n_splits=folds, shuffle=True, random_state=seed).split(positions)
    ], False


def cross_validate_pipeline(
    pipeline: Pipeline,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    task_type: TaskType,
    class_names: list[str],
    stratified: bool,
    fingerprint: str,
    should_cancel: Callable[[], bool] | None = None,
) -> CVResult:
    """Fit a fresh clone of the whole pipeline on each fold's training rows and score its held-out rows."""
    keys = CV_METRICS[task_type]
    fold_results: list[FoldResult] = []
    for i, (train_pos, test_pos) in enumerate(splits):
        if should_cancel is not None and should_cancel():
            raise ExperimentCancelled("cancelled during cross-validation")
        model = _fit(clone(pipeline), X_dev.iloc[train_pos], y_dev[train_pos])
        pred, proba = _predict(model, X_dev.iloc[test_pos], task_type, len(class_names))
        scalars = evaluate_predictions(task_type, y_dev[test_pos], pred, proba, class_names).scalars()
        fold_results.append(
            FoldResult(
                fold=i,
                n_train=int(train_pos.size),
                n_test=int(test_pos.size),
                metrics={k: scalars[k] for k in keys},
            )
        )
    mean: dict[str, float | None] = {}
    std: dict[str, float | None] = {}
    for key in keys:
        values = [f.metrics[key] for f in fold_results]
        if any(v is None for v in values):
            mean[key] = std[key] = None  # a fold where the metric is undefined makes the aggregate undefined
        else:
            arr = np.asarray(values, dtype=float)
            mean[key], std[key] = float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return CVResult(
        folds=len(splits),
        stratified=stratified,
        fingerprint=fingerprint,
        metrics_mean=mean,
        metrics_std=std,
        fold_results=fold_results,
    )


# ------------------------------------------------------------------------------------------- experiment


def _dataset_summary(ds: TabularDataset, fingerprint: str) -> DatasetSummary:
    return DatasetSummary(
        name=ds.name, source=ds.source, is_synthetic=ds.is_synthetic, n_rows=ds.n_rows, n_features=len(ds.feature_names),
        n_numeric=len(ds.numeric_features), n_categorical=len(ds.categorical_features), target=ds.target_name,
        class_names=ds.class_names, fingerprint=fingerprint,
    )  # fmt: skip


def _metadata(
    config: ExperimentConfig,
    ds: TabularDataset,
    task_type: TaskType,
    params: dict[str, Any],
    fingerprint: str,
) -> ModelMetadata:
    return ModelMetadata(
        experiment_name=config.name, algorithm=config.algorithm, task_type=task_type,
        torch_version=_version("torch") if config.algorithm == "mlp" else None, feature_names=ds.feature_names,
        numeric_features=ds.numeric_features, categorical_features=ds.categorical_features, target_name=ds.target_name,
        class_names=ds.class_names if task_type == "classification" else [], params=params, seed=config.seed,
        config_checksum=config.checksum(), dataset_name=ds.name, dataset_fingerprint=fingerprint,
    )  # fmt: skip


def train_experiment(
    config: ExperimentConfig,
    dataset: TabularDataset | None = None,
    *,
    should_cancel: Callable[[], bool] | None = None,
    include_eda: bool = True,
) -> TrainedExperiment:
    """Run one experiment end to end and return the result together with the fitted pipeline.

    ``dataset`` overrides ``config.dataset`` (the API passes uploaded CSVs this way). ``should_cancel`` is
    polled between phases; when it returns true :class:`ExperimentCancelled` is raised.
    """
    info = get_algorithm(config.algorithm)
    ds = dataset if dataset is not None else load_dataset(config.dataset)
    wants_clustering = info.task_types == ["clustering"] or config.dataset.task_type == "clustering"
    if wants_clustering:
        if "clustering" not in info.task_types:
            raise MLConfigError(f"algorithm '{config.algorithm}' cannot be used for clustering")
        return _train_clustering(
            config, ds.as_clustering() if ds.task_type != "clustering" else ds, include_eda=include_eda
        )
    if ds.task_type == "clustering" or ds.y is None:
        raise MLConfigError(
            f"algorithm '{config.algorithm}' is supervised but the dataset has no target column"
        )
    return _train_supervised(config, ds, should_cancel=should_cancel, include_eda=include_eda)


def _check_cancel(should_cancel: Callable[[], bool] | None, phase: str) -> None:
    if should_cancel is not None and should_cancel():
        raise ExperimentCancelled(f"cancelled before {phase}")


def _train_supervised(
    config: ExperimentConfig,
    ds: TabularDataset,
    *,
    should_cancel: Callable[[], bool] | None,
    include_eda: bool,
) -> TrainedExperiment:
    task_type: TaskType = ds.task_type
    assert ds.y is not None
    seed = config.seed
    y = ds.y
    X = ds.X
    k = len(ds.class_names)
    timing: dict[str, float] = {}
    notes: list[str] = []
    warns = [f"{i.code}: {i.message}" for i in ds.issues if i.level == "warning"]
    validate_params(config.algorithm, config.params)
    scoring = _resolve_scoring(task_type, config.search.scoring)
    fingerprint = ds.fingerprint()

    def pipeline_for(params: dict[str, Any]) -> Pipeline:
        return build_pipeline(
            config.algorithm, task_type, ds.numeric_features, ds.categorical_features, params, seed
        )

    pipeline_for(config.params)  # fail fast on bad parameters / unavailable dependencies before any work

    # ---- 1. split
    stratify = config.split.stratify and task_type == "classification"
    split = make_split(
        ds.n_rows,
        y,
        test_size=config.split.test_size,
        val_size=config.split.val_size,
        stratify=stratify,
        seed=seed,
    )
    dev = split.development
    X_dev, y_dev = X.iloc[dev], y[dev]
    X_test, y_test = X.iloc[split.test], y[split.test]
    n_train = int(split.train.size)
    train_pos, val_pos = np.arange(n_train), np.arange(n_train, dev.size)
    class_counts = {}
    if task_type == "classification":
        class_counts = {
            name: [int(v) for v in np.bincount(y[idx], minlength=k)]
            for name, idx in (("train", split.train), ("validation", split.validation), ("test", split.test))
        }
        if np.bincount(y[split.train], minlength=k).min() == 0:
            raise DatasetError(
                "a class has no samples in the training split; the dataset is too small for this split (enable stratify or lower test_size / val_size)"
            )
    split_summary = SplitSummary(
        n_train=n_train, n_validation=int(split.validation.size), n_development=int(dev.size), n_test=int(split.test.size),
        test_size=config.split.test_size, val_size=config.split.val_size, stratified=split.stratified, seed=seed,
        test_fingerprint=_hash(fingerprint, split.test), class_counts=class_counts,
    )  # fmt: skip

    # ---- CV folds (shared by search and evaluation so that every algorithm in a group sees the same folds)
    folds = config.cv.folds
    if folds and task_type == "classification" and stratify:
        smallest = int(np.bincount(y_dev, minlength=k).min())
        if smallest < folds:
            warns.append(
                f"cv_folds_reduced: the smallest class has {smallest} development samples; using {max(smallest, 0)} folds instead of {folds}"
            )
            folds = smallest if smallest >= 2 else 0
    if folds and dev.size < 2 * folds:
        warns.append(f"cv_disabled: {dev.size} development rows are too few for {folds}-fold CV")
        folds = 0
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    cv_stratified = False
    if folds:
        splits, cv_stratified = cv_splits(y_dev, task_type, folds, seed, stratify)
    cv_fingerprint = _hash(fingerprint, dev, folds, seed, cv_stratified)

    # ---- 2. hyperparameter search (development data only)
    params = dict(config.params)
    search_result: SearchResult | None = None
    if config.search.method != "none":
        _check_cancel(should_cancel, "hyperparameter search")
        started = time.perf_counter()
        if config.search.strategy == "cv":
            if not splits:
                raise MLConfigError(
                    "search.strategy=cv needs cross-validation (cv.folds >= 2 and enough data); use strategy: validation instead"
                )
            search_splits = splits
        else:
            if val_pos.size == 0:
                raise MLConfigError(
                    "search.strategy=validation needs a validation split (split.val_size > 0)"
                )
            search_splits = [(train_pos, val_pos)]
        search_result = run_search(
            pipeline_for(config.params), X_dev, y_dev, algorithm=config.algorithm, search=config.search, scoring=scoring,
            splits=search_splits, strategy=config.search.strategy, seed=seed,
        )  # fmt: skip
        params.update(search_result.best_params)
        timing["search"] = time.perf_counter() - started
    final_params = resolved_params(config.algorithm, params)
    pipeline = pipeline_for(params)

    # ---- 3. cross-validation of the selected configuration
    cv_result: CVResult | None = None
    if splits:
        _check_cancel(should_cancel, "cross-validation")
        started = time.perf_counter()
        cv_result = cross_validate_pipeline(
            pipeline, X_dev, y_dev, splits, task_type=task_type, class_names=ds.class_names, stratified=cv_stratified,
            fingerprint=cv_fingerprint, should_cancel=should_cancel,
        )  # fmt: skip
        if search_result is not None and search_result.strategy == "cv":
            cv_result.selection_bias_note = SELECTION_BIAS_NOTE
        timing["cross_validation"] = time.perf_counter() - started

    # ---- 4. validation metrics (fit on train only)
    validation_metrics = None
    if val_pos.size:
        _check_cancel(should_cancel, "validation")
        started = time.perf_counter()
        val_model = _fit(clone(pipeline), X_dev.iloc[train_pos], y_dev[train_pos])
        pred, proba = _predict(val_model, X_dev.iloc[val_pos], task_type, k)
        validation_metrics = evaluate_predictions(task_type, y_dev[val_pos], pred, proba, ds.class_names)
        timing["validation"] = time.perf_counter() - started
        if search_result is not None and search_result.strategy == "validation":
            notes.append(
                "Hyperparameters were selected on the validation split, so the validation metrics are optimistically biased."
            )
    else:
        notes.append("No validation split (split.val_size = 0): validation metrics are not available.")

    # ---- 5. final fit on the development set, then the single test evaluation
    _check_cancel(should_cancel, "the final fit")
    started = time.perf_counter()
    model = _fit(pipeline, X_dev, y_dev)
    timing["final_fit"] = time.perf_counter() - started
    train_pred, train_proba = _predict(model, X_dev, task_type, k)
    train_metrics = evaluate_predictions(task_type, y_dev, train_pred, train_proba, ds.class_names)
    test_pred, test_proba = _predict(model, X_test, task_type, k)
    test_metrics = evaluate_predictions(task_type, y_test, test_pred, test_proba, ds.class_names)

    boot = config.bootstrap
    if task_type == "classification":
        cis = classification_cis(
            y_test,
            test_pred,
            test_proba,
            k,
            confidence=boot.confidence,
            n_resamples=boot.n_resamples,
            seed=seed,
        )
        losses = (test_pred != y_test).astype(float)
        loss_name = "zero_one_error"
    else:
        cis = regression_cis(
            y_test, test_pred, confidence=boot.confidence, n_resamples=boot.n_resamples, seed=seed
        )
        losses = np.abs(test_pred - y_test)
        loss_name = "absolute_error"
    if y_test.size <= MAX_STORED_PREDICTIONS:
        predictions = TestPredictions(
            n=int(y_test.size), loss_name=loss_name, y_true=[float(v) for v in y_test],  # type: ignore[arg-type]
            y_pred=[float(v) for v in test_pred], loss=[float(v) for v in losses],
        )  # fmt: skip
    else:
        predictions = TestPredictions(
            n=int(y_test.size), loss_name=loss_name, y_true=[], y_pred=[], loss=[],  # type: ignore[arg-type]
            omitted_reason=f"test set has more than {MAX_STORED_PREDICTIONS} rows; per-row outcomes are not stored, so paired tests are unavailable",
        )  # fmt: skip

    # ---- diagnostics
    _check_cancel(should_cancel, "diagnostics")
    started = time.perf_counter()
    diag_cfg = config.diagnostics
    diagnostics = Diagnostics()
    if task_type == "classification":
        if test_proba is None:
            reason = "the model does not produce probability estimates"
            diagnostics.unavailable.update({"roc_curves": reason, "pr_curves": reason, "calibration": reason})
        else:
            diagnostics.roc_curves, diagnostics.pr_curves = roc_pr_curves(
                y_test, test_proba, ds.class_names, max_points=diag_cfg.max_curve_points
            )
            diagnostics.calibration.append(
                calibration_curve(
                    test_proba.max(axis=1),
                    test_proba.argmax(axis=1) == y_test,
                    n_bins=diag_cfg.calibration_bins,
                    kind="top_label",
                )
            )
            if k == 2:
                diagnostics.calibration.append(
                    calibration_curve(
                        test_proba[:, 1],
                        y_test == 1,
                        n_bins=diag_cfg.calibration_bins,
                        kind="positive_class",
                        label=ds.class_names[1],
                    )
                )
    else:
        diagnostics.residuals = residual_analysis(y_test, test_pred, max_points=diag_cfg.max_curve_points)
    if diag_cfg.error_slices:
        diagnostics.error_slices = error_slice_analysis(
            X_test, losses, metric="error_rate" if task_type == "classification" else "mae", numeric_features=ds.numeric_features,
            categorical_features=ds.categorical_features, n_bins=diag_cfg.slice_bins, min_support=diag_cfg.slice_min_support,
        )  # fmt: skip
    if diag_cfg.learning_curve:
        _check_cancel(should_cancel, "the learning curve")
        diagnostics.learning_curve = _learning_curve(
            pipeline,
            X_dev,
            y_dev,
            task_type,
            scoring,
            diag_cfg.learning_curve_points,
            diag_cfg.learning_curve_folds,
            seed,
            stratify,
        )
        if diagnostics.learning_curve is None:
            diagnostics.unavailable["learning_curve"] = (
                "the development set is too small for the requested learning-curve folds"
            )
    timing["diagnostics"] = time.perf_counter() - started

    # ---- feature importance
    started = time.perf_counter()
    kind, native, native_reason, truncated = native_importance(model)
    importance = FeatureImportance(
        native_kind=kind, native=native, native_unavailable_reason=native_reason, truncated=truncated
    )  # type: ignore[arg-type]
    if diag_cfg.permutation_importance:
        _check_cancel(should_cancel, "permutation importance")
        importance.permutation_scoring = DEFAULT_SCORING[task_type]
        importance.permutation_repeats = diag_cfg.permutation_repeats
        importance.permutation = permutation_feature_importance(
            model,
            X_test,
            y_test,
            scoring=DEFAULT_SCORING[task_type],
            n_repeats=diag_cfg.permutation_repeats,
            seed=seed,
        )
    else:
        importance.permutation_unavailable_reason = "disabled in the experiment config"
    timing["feature_importance"] = time.perf_counter() - started

    history: list[EpochRecord] = []
    training_summary = None
    estimator = model.named_steps[MODEL_STEP]
    if hasattr(estimator, "history_"):
        history = [EpochRecord(**row) for row in estimator.history_]
        training_summary = estimator.training_summary()
        notes.append(
            "The MLP holds out part of the data it is fitted on for early stopping; that inner split is separate from "
            "(and never overlaps) the validation and test splits reported here."
        )
    if config.algorithm == "svm" and task_type == "classification":
        notes.append(
            "SVM probabilities come from Platt scaling fitted on out-of-fold decision values (internal 5-fold CV of the training rows)."
        )

    metadata = _metadata(config, ds, task_type, final_params, fingerprint)
    result = ExperimentResult(
        name=config.name or f"{config.algorithm} on {ds.name}", algorithm=config.algorithm, task_type=task_type,
        primary_metric=PRIMARY_METRIC[task_type], seed=seed, config=config, config_checksum=config.checksum(),
        params=final_params, dataset=_dataset_summary(ds, fingerprint), split=split_summary,
        metrics=PhaseMetrics(train=train_metrics, validation=validation_metrics, test=test_metrics),
        confidence_intervals=cis, cv=cv_result, search=search_result, diagnostics=diagnostics, feature_importance=importance,
        training_history=history, training_summary=training_summary, test_predictions=predictions,
        eda=eda_summary(ds) if include_eda else None, model=metadata, notes=notes, warnings=warns,
        timing_seconds={key: round(v, 4) for key, v in timing.items()},
    )  # fmt: skip
    return TrainedExperiment(result=result, model=model, metadata=metadata)


def _learning_curve(
    pipeline: Pipeline, X_dev: pd.DataFrame, y_dev: np.ndarray, task_type: TaskType, scoring: str, points: int, folds: int,
    seed: int, stratify: bool,
) -> LearningCurve | None:  # fmt: skip
    """Train / validation score for growing training subsets, via k-fold CV on the development set."""
    if task_type == "classification" and stratify:
        if int(np.bincount(y_dev).min()) < folds:
            return None
        cv: Any = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        if y_dev.size < 2 * folds:
            return None
        cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tiny subsets can fail (e.g. a single class); they become nulls
        sizes, train_scores, val_scores = learning_curve(
            clone(pipeline), X_dev, y_dev, train_sizes=np.linspace(0.2, 1.0, points), cv=cv, scoring=scoring, n_jobs=1,
            shuffle=True, random_state=seed, error_score=np.nan,
        )  # fmt: skip

    def col(values: np.ndarray, fn: Callable[..., Any]) -> list[float | None]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return [_finite(v) for v in fn(values, axis=1)]

    return LearningCurve(
        scoring=scoring, folds=folds, train_sizes=[int(s) for s in sizes], train_mean=col(train_scores, np.nanmean),
        train_std=col(train_scores, np.nanstd), validation_mean=col(val_scores, np.nanmean), validation_std=col(val_scores, np.nanstd),
    )  # fmt: skip


def _train_clustering(
    config: ExperimentConfig, ds: TabularDataset, *, include_eda: bool
) -> TrainedExperiment:
    """Unsupervised path: fit preprocessing + k-means on all rows and report internal validity indices.

    There is no held-out split because there is no label to generalize to; the indices describe the
    geometry of this dataset only. Reference labels, when the dataset has them, are used solely for the
    adjusted Rand index and never during fitting.
    """
    if config.search.method != "none":
        raise MLConfigError(
            "hyperparameter search is not supported for clustering; see diagnostics.cluster_scan for the k sweep"
        )
    seed = config.seed
    fingerprint = ds.fingerprint()
    started = time.perf_counter()
    params = validate_params(config.algorithm, config.params)
    final_params = resolved_params(config.algorithm, params)
    n_clusters = int(final_params["n_clusters"])
    if n_clusters >= ds.n_rows:
        raise MLConfigError(f"n_clusters={n_clusters} must be smaller than the number of rows ({ds.n_rows})")
    pipeline = build_pipeline(
        config.algorithm, "clustering", ds.numeric_features, ds.categorical_features, params, seed
    )
    pipeline.fit(ds.X)
    estimator: KMeans = pipeline.named_steps[MODEL_STEP]
    features = np.asarray(pipeline.named_steps[PREPROCESS_STEP].transform(ds.X), dtype=float)
    assignments = np.asarray(estimator.labels_, dtype=int)
    metrics = clustering_metrics(
        features, assignments, inertia=float(estimator.inertia_), reference_labels=ds.y, seed=seed
    )
    timing = {"final_fit": time.perf_counter() - started}

    started = time.perf_counter()
    diagnostics = Diagnostics()
    n_init = int(final_params["n_init"])
    for k in range(2, min(10, ds.n_rows - 1) + 1):
        if k == n_clusters:
            scan_metrics, inertia = metrics, float(estimator.inertia_)
        else:
            scan = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(features)
            scan_metrics, inertia = (
                clustering_metrics(features, scan.labels_, seed=seed),
                float(scan.inertia_),
            )
        diagnostics.cluster_scan.append(
            ClusterScanPoint(
                n_clusters=k,
                inertia=inertia,
                silhouette=scan_metrics.silhouette,
                davies_bouldin=scan_metrics.davies_bouldin,
            )
        )
    if features.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=seed).fit(features)
        keep = downsample_indices(ds.n_rows, config.diagnostics.max_curve_points * 2)
        projected = pca.transform(features[keep])
        diagnostics.cluster_projection = ClusterProjection(
            x=[float(v) for v in projected[:, 0]], y=[float(v) for v in projected[:, 1]], cluster=[int(c) for c in assignments[keep]],
            explained_variance_ratio=[float(v) for v in pca.explained_variance_ratio_],
        )  # fmt: skip
    else:
        diagnostics.unavailable["cluster_projection"] = "needs at least two preprocessed feature columns"
    timing["diagnostics"] = time.perf_counter() - started

    metadata = _metadata(config, ds, "clustering", final_params, fingerprint)
    result = ExperimentResult(
        name=config.name or f"{config.algorithm} on {ds.name}", algorithm=config.algorithm, task_type="clustering",
        primary_metric=PRIMARY_METRIC["clustering"], seed=seed, config=config, config_checksum=config.checksum(),
        params=final_params, dataset=_dataset_summary(ds, fingerprint), metrics=PhaseMetrics(clustering=metrics),
        diagnostics=diagnostics, eda=eda_summary(ds) if include_eda else None, model=metadata,
        notes=[
            "Clustering is fitted on all rows; there is no train/test split and the indices are internal validity measures, not generalization estimates.",
            *(["adjusted_rand_index compares the clusters with the dataset's reference labels, which were not used for fitting."] if ds.y is not None else []),
        ],
        warnings=[f"{i.code}: {i.message}" for i in ds.issues if i.level == "warning"],
        timing_seconds={key: round(v, 4) for key, v in timing.items()},
    )  # fmt: skip
    return TrainedExperiment(result=result, model=pipeline, metadata=metadata)


def run_experiment(
    config: ExperimentConfig,
    dataset: TabularDataset | None = None,
    *,
    output_dir: str | Path | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> ExperimentResult:
    """Train, evaluate and (with ``output_dir``) write ``model.joblib``, its sidecar and ``result.json``."""
    trained = train_experiment(config, dataset, should_cancel=should_cancel)
    if output_dir is not None:
        save_experiment(trained, output_dir)
    return trained.result


def save_experiment(trained: TrainedExperiment, output_dir: str | Path) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path, sidecar = save_model(trained.model, trained.metadata, out / "model.joblib")
    result_path = out / "result.json"
    result_path.write_text(trained.result.model_dump_json(indent=2), encoding="utf-8")
    return {"model": model_path, "metadata": sidecar, "result": result_path}


def run_group(
    group: ExperimentGroupConfig,
    dataset: TabularDataset | None = None,
    *,
    output_dir: str | Path | None = None,
) -> list[ExperimentResult]:
    """Run every member of a group on one shared dataset object (same rows, split, folds and seed)."""
    configs = group.expand()
    ds = dataset if dataset is not None else load_dataset(group.dataset)
    results = []
    for config in configs:
        target = None
        if output_dir is not None:
            target = Path(output_dir) / config.name.split("/")[-1]
        results.append(run_experiment(config, ds, output_dir=target))
    return results
