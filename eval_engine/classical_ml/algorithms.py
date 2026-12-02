"""Algorithm registry, hyperparameter validation and leakage-safe pipeline construction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from eval_engine.classical_ml.config import MLConfigError, MLUnavailableError, TaskType
from eval_engine.classical_ml.torch_mlp import (
    ACTIVATIONS,
    TorchMLPClassifier,
    TorchMLPRegressor,
    torch_unavailable_reason,
)

MODEL_STEP = "model"
PREPROCESS_STEP = "preprocess"
MISSING_CATEGORY = "__missing__"
MAX_ONE_HOT_CATEGORIES = 30


class HyperparameterSpec(BaseModel):
    """A tunable hyperparameter, described precisely enough to render a form and validate input."""

    name: str
    type: Literal["int", "float", "categorical", "bool", "int_list"]
    default: Any = None
    low: float | None = None
    high: float | None = None
    log: bool = Field(False, description="Search on a log scale")
    choices: list[Any] | None = None
    nullable: bool = False
    description: str = ""


class AlgorithmInfo(BaseModel):
    name: str
    display_name: str
    family: str
    task_types: list[TaskType]
    description: str
    hyperparameters: list[HyperparameterSpec]
    default_search_grid: dict[str, list[Any]] = Field(default_factory=dict)
    supports_probability: bool = False
    native_importance: Literal["feature_importances", "coefficients"] | None = None
    requires: str | None = Field(None, description="Optional dependency this algorithm needs")
    available: bool = True
    unavailable_reason: str | None = None


class CalibratedSVC(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """SVC whose probabilities come from Platt (sigmoid) scaling.

    The calibrator is fitted on out-of-fold decision values from a seeded, stratified 5-fold CV *of the
    data passed to fit*, then the SVC itself is refitted on all of that data
    (``CalibratedClassifierCV(ensemble=False)``). Exposing ``C`` / ``kernel`` / ``gamma`` directly keeps
    the hyperparameter names identical to every other model in the search space.
    """

    def __init__(
        self, C: float = 1.0, kernel: str = "rbf", gamma: str = "scale", random_state: int = 0
    ) -> None:
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> CalibratedSVC:
        y_arr = np.asarray(y)
        _, counts = np.unique(y_arr, return_counts=True)
        folds = int(min(5, counts.min()))
        if folds < 2:
            raise MLConfigError(
                "the SVM needs at least 2 training samples per class to calibrate probabilities"
            )
        base = SVC(C=self.C, kernel=self.kernel, gamma=self.gamma, random_state=self.random_state)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state)
        self.model_ = CalibratedClassifierCV(base, method="sigmoid", cv=cv, ensemble=False).fit(X, y_arr)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = int(np.asarray(X).shape[1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        out: np.ndarray = self.model_.predict_proba(X)
        return out

    def predict(self, X: Any) -> np.ndarray:
        # argmax of the calibrated probabilities, so predictions and probabilities never disagree
        out: np.ndarray = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return out


def _hp(name: str, type_: str, default: Any, description: str, **kw: Any) -> HyperparameterSpec:
    return HyperparameterSpec(name=name, type=type_, default=default, description=description, **kw)  # type: ignore[arg-type]


_TREE_COMMON = [
    _hp("n_estimators", "int", 100, "Number of trees", low=10, high=1000),
    _hp("max_depth", "int", None, "Maximum tree depth (null = unlimited)", low=1, high=50, nullable=True),
    _hp("min_samples_leaf", "int", 1, "Minimum samples per leaf", low=1, high=100),
]

_REGISTRY: dict[str, AlgorithmInfo] = {
    info.name: info
    for info in [
        AlgorithmInfo(
            name="logistic_regression", display_name="Logistic regression", family="linear", task_types=["classification"],
            description="L2-regularized multinomial logistic regression (lbfgs).",
            hyperparameters=[
                _hp("C", "float", 1.0, "Inverse regularization strength", low=1e-4, high=1e4, log=True),
                _hp("max_iter", "int", 1000, "Maximum solver iterations", low=50, high=10000),
                _hp("class_weight", "categorical", None, "Re-weight classes inversely to frequency", choices=[None, "balanced"], nullable=True),
            ],
            default_search_grid={"C": [0.01, 0.1, 1.0, 10.0]}, supports_probability=True, native_importance="coefficients",
        ),
        AlgorithmInfo(
            name="linear_regression", display_name="Linear regression", family="linear", task_types=["regression"],
            description="Ordinary least squares.",
            hyperparameters=[_hp("fit_intercept", "bool", True, "Fit an intercept term")], native_importance="coefficients",
        ),
        AlgorithmInfo(
            name="ridge", display_name="Ridge regression", family="linear", task_types=["regression"],
            description="Least squares with an L2 penalty.",
            hyperparameters=[_hp("alpha", "float", 1.0, "L2 penalty strength", low=1e-6, high=1e4, log=True)],
            default_search_grid={"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}, native_importance="coefficients",
        ),
        AlgorithmInfo(
            name="random_forest", display_name="Random forest", family="tree ensemble", task_types=["classification", "regression"],
            description="Bagged decision trees with feature sub-sampling (max_features defaults to sqrt for both tasks).",
            hyperparameters=[*_TREE_COMMON, _hp("max_features", "categorical", "sqrt", "Features considered per split", choices=["sqrt", "log2", None], nullable=True)],
            default_search_grid={"n_estimators": [100, 200], "max_depth": [None, 5, 10]}, supports_probability=True,
            native_importance="feature_importances",
        ),
        AlgorithmInfo(
            name="gradient_boosting", display_name="Gradient boosting", family="tree ensemble", task_types=["classification", "regression"],
            description="Sequentially fitted shallow trees (scikit-learn GradientBoosting).",
            hyperparameters=[
                _hp("n_estimators", "int", 100, "Number of boosting stages", low=10, high=1000),
                _hp("learning_rate", "float", 0.1, "Shrinkage applied to each tree", low=1e-3, high=1.0, log=True),
                _hp("max_depth", "int", 3, "Depth of each tree", low=1, high=10),
                _hp("subsample", "float", 1.0, "Row fraction per stage (<1 = stochastic boosting)", low=0.1, high=1.0),
            ],
            default_search_grid={"learning_rate": [0.05, 0.1], "max_depth": [2, 3]}, supports_probability=True,
            native_importance="feature_importances",
        ),
        AlgorithmInfo(
            name="knn", display_name="k-nearest neighbours", family="instance based", task_types=["classification", "regression"],
            description="Majority vote / mean of the k closest training points (features are standardized first).",
            hyperparameters=[
                _hp("n_neighbors", "int", 5, "Number of neighbours", low=1, high=200),
                _hp("weights", "categorical", "uniform", "Neighbour weighting", choices=["uniform", "distance"]),
                _hp("p", "int", 2, "Minkowski power (1 = Manhattan, 2 = Euclidean)", low=1, high=2),
            ],
            default_search_grid={"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]}, supports_probability=True,
        ),
        AlgorithmInfo(
            name="svm", display_name="Support vector machine", family="kernel", task_types=["classification", "regression"],
            description="SVC / SVR. Classifier probabilities come from Platt scaling fitted on out-of-fold decision values (internal 5-fold CV of the training data).",
            hyperparameters=[
                _hp("C", "float", 1.0, "Penalty for margin violations", low=1e-3, high=1e3, log=True),
                _hp("kernel", "categorical", "rbf", "Kernel", choices=["rbf", "linear", "poly", "sigmoid"]),
                _hp("gamma", "categorical", "scale", "Kernel coefficient", choices=["scale", "auto"]),
            ],
            default_search_grid={"C": [0.1, 1.0, 10.0], "kernel": ["rbf", "linear"]}, supports_probability=True,
        ),
        AlgorithmInfo(
            name="kmeans", display_name="k-means", family="clustering", task_types=["clustering"],
            description="Lloyd's algorithm with k-means++ initialisation on standardized / one-hot features.",
            hyperparameters=[
                _hp("n_clusters", "int", 3, "Number of clusters", low=2, high=50),
                _hp("n_init", "int", 10, "Random restarts (best inertia wins)", low=1, high=50),
                _hp("max_iter", "int", 300, "Maximum iterations per restart", low=10, high=2000),
            ],
        ),
        AlgorithmInfo(
            name="mlp", display_name="PyTorch MLP", family="neural network", task_types=["classification", "regression"],
            description="Small fully connected network trained with Adam, early stopping and best-checkpoint restore.",
            hyperparameters=[
                _hp("hidden_sizes", "int_list", [64, 32], "Hidden layer widths", low=1, high=1024),
                _hp("activation", "categorical", "relu", "Non-linearity", choices=list(ACTIVATIONS)),
                _hp("dropout", "float", 0.0, "Dropout probability", low=0.0, high=0.9),
                _hp("learning_rate", "float", 1e-3, "Adam step size", low=1e-5, high=1.0, log=True),
                _hp("weight_decay", "float", 0.0, "L2 penalty (Adam weight_decay)", low=0.0, high=1.0),
                _hp("batch_size", "int", 32, "Mini-batch size", low=1, high=4096),
                _hp("max_epochs", "int", 100, "Upper bound on epochs", low=1, high=2000),
                _hp("patience", "int", 10, "Epochs without validation improvement before stopping", low=1, high=500),
                _hp("validation_fraction", "float", 0.15, "Share of the fitting data held out for early stopping", low=0.0, high=0.49),
                _hp("lr_scheduler", "categorical", "plateau", "Learning-rate schedule", choices=["plateau", "none"]),
                _hp("device", "categorical", "auto", "Training device (the GPU path is untested)", choices=["auto", "cpu", "cuda"]),
            ],
            default_search_grid={"learning_rate": [1e-3, 1e-2], "hidden_sizes": [[32], [64, 32]]}, supports_probability=True,
            requires="torch",
        ),
    ]
}  # fmt: skip


def list_algorithms() -> list[AlgorithmInfo]:
    """Every algorithm with its tunable hyperparameters; torch-backed ones report availability honestly."""
    out = []
    reason = torch_unavailable_reason()
    for info in _REGISTRY.values():
        item = info.model_copy(deep=True)
        if item.requires == "torch" and reason:
            item.available, item.unavailable_reason = False, reason
        out.append(item)
    return out


def get_algorithm(name: str) -> AlgorithmInfo:
    if name not in _REGISTRY:
        raise MLConfigError(f"unknown algorithm '{name}'; available: {', '.join(_REGISTRY)}")
    return _REGISTRY[name]


def algorithms_for(task_type: TaskType) -> list[str]:
    return [a.name for a in _REGISTRY.values() if task_type in a.task_types]


def _coerce(spec: HyperparameterSpec, value: Any, algorithm: str) -> Any:
    where = f"{algorithm}.{spec.name}"
    if value is None:
        if spec.nullable:
            return None
        raise MLConfigError(f"{where} must not be null")
    if spec.type == "bool":
        if not isinstance(value, bool):
            raise MLConfigError(f"{where} must be a boolean")
        return value
    if spec.type == "categorical":
        if value not in (spec.choices or []):
            raise MLConfigError(f"{where} must be one of {spec.choices}")
        return value
    if spec.type == "int_list":
        if (
            not isinstance(value, list | tuple)
            or not value
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        ):
            raise MLConfigError(f"{where} must be a non-empty list of integers")
        if any(
            (spec.low is not None and v < spec.low) or (spec.high is not None and v > spec.high)
            for v in value
        ):
            raise MLConfigError(f"{where} entries must be within [{spec.low:g}, {spec.high:g}]")
        return tuple(int(v) for v in value)
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise MLConfigError(f"{where} must be a number")
    if spec.type == "int":
        if float(value) != int(value):
            raise MLConfigError(f"{where} must be an integer")
        value = int(value)
    else:
        value = float(value)
    if (
        not np.isfinite(value)
        or (spec.low is not None and value < spec.low)
        or (spec.high is not None and value > spec.high)
    ):
        raise MLConfigError(f"{where}={value} is outside the allowed range [{spec.low:g}, {spec.high:g}]")
    return value


def validate_params(algorithm: str, params: dict[str, Any]) -> dict[str, Any]:
    """Check names, types and ranges; return the normalized parameter dict (without defaults)."""
    info = get_algorithm(algorithm)
    specs = {h.name: h for h in info.hyperparameters}
    unknown = sorted(set(params) - set(specs))
    if unknown:
        raise MLConfigError(f"unknown hyperparameter(s) for {algorithm}: {unknown}; tunable: {sorted(specs)}")
    return {name: _coerce(specs[name], value, algorithm) for name, value in params.items()}


def resolved_params(algorithm: str, params: dict[str, Any]) -> dict[str, Any]:
    """Defaults merged with validated overrides (JSON-friendly: tuples become lists)."""
    info = get_algorithm(algorithm)
    merged = {h.name: h.default for h in info.hyperparameters}
    merged.update(validate_params(algorithm, params))
    return {k: list(v) if isinstance(v, tuple) else v for k, v in merged.items()}


def build_estimator(
    algorithm: str, task_type: TaskType, params: dict[str, Any] | None = None, seed: int = 0
) -> Any:
    """Instantiate the bare estimator. Every stochastic estimator receives ``seed``; nothing uses global RNG state."""
    info = get_algorithm(algorithm)
    if task_type not in info.task_types:
        raise MLConfigError(
            f"algorithm '{algorithm}' does not support {task_type} (supports {info.task_types}); try one of {algorithms_for(task_type)}"
        )
    # Start from the registry defaults so that what `list_algorithms()` advertises is what actually runs
    # (scikit-learn's own defaults differ in places, e.g. KMeans(n_clusters=8)).
    kw = validate_params(algorithm, {**{h.name: h.default for h in info.hyperparameters}, **(params or {})})
    clf = task_type == "classification"
    if algorithm == "mlp":
        reason = torch_unavailable_reason()
        if reason:
            raise MLUnavailableError(reason)
        return (TorchMLPClassifier if clf else TorchMLPRegressor)(random_state=seed, **kw)
    builders: dict[str, Callable[[], Any]] = {
        "logistic_regression": lambda: LogisticRegression(random_state=seed, **kw),
        "linear_regression": lambda: LinearRegression(**kw),
        "ridge": lambda: Ridge(random_state=seed, **kw),
        "random_forest": lambda: (RandomForestClassifier if clf else RandomForestRegressor)(
            random_state=seed, n_jobs=1, **kw
        ),
        "gradient_boosting": lambda: (GradientBoostingClassifier if clf else GradientBoostingRegressor)(
            random_state=seed, **kw
        ),
        "knn": lambda: (KNeighborsClassifier if clf else KNeighborsRegressor)(**kw),
        "svm": lambda: CalibratedSVC(random_state=seed, **kw) if clf else SVR(**kw),
        "kmeans": lambda: KMeans(random_state=seed, **kw),
    }
    return builders[algorithm]()


def build_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str]
) -> ColumnTransformer:
    """Imputation + scaling for numeric columns, imputation + one-hot encoding for categorical columns.

    The transformer is *unfitted*: it only ever learns its statistics (medians, means, standard
    deviations, category vocabularies) inside ``Pipeline.fit`` on the rows it is given - i.e. the
    training portion of whatever split or fold is being evaluated. That is the leakage guarantee.
    Missing categorical values become their own category rather than being imputed with the mode, so
    "missing" stays visible to the model; categories unseen at fit time encode to all zeros.
    """
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        transformers.append(("num", numeric, list(numeric_features)))
    if categorical_features:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False, max_categories=MAX_ONE_HOT_CATEGORIES
                    ),
                ),
            ]
        )
        transformers.append(("cat", categorical, list(categorical_features)))
    if not transformers:
        raise MLConfigError("the dataset has no feature columns")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def build_pipeline(
    algorithm: str,
    task_type: TaskType,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> Pipeline:
    """``Pipeline([preprocess, model])`` - the only object that is ever fitted or cross-validated."""
    return Pipeline(
        [
            (PREPROCESS_STEP, build_preprocessor(numeric_features, categorical_features)),
            (MODEL_STEP, build_estimator(algorithm, task_type, params, seed)),
        ]
    )


def transformed_feature_names(pipeline: Pipeline) -> list[tuple[str, str]]:
    """``(transformed name, source column)`` for every column the fitted preprocessor emits."""
    pre: ColumnTransformer = pipeline.named_steps[PREPROCESS_STEP]
    out: list[tuple[str, str]] = []
    for name, _, columns in pre.transformers_:
        if name == "num":
            out.extend((str(c), str(c)) for c in columns)
        elif name == "cat":
            encoder: OneHotEncoder = pre.named_transformers_["cat"].named_steps["encode"]
            for column, encoded in zip(columns, _one_hot_names(encoder, list(columns)), strict=True):
                out.extend((label, str(column)) for label in encoded)
    return out


def _one_hot_names(encoder: OneHotEncoder, columns: list[str]) -> list[list[str]]:
    """Per input column, the emitted one-hot column labels (``column=value``), honouring infrequent grouping."""
    names = list(encoder.get_feature_names_out([f"x{i}" for i in range(len(columns))]))
    grouped: list[list[str]] = [[] for _ in columns]
    for raw in names:
        prefix, _, value = str(raw).partition("_")
        index = int(prefix[1:])
        value = "(infrequent)" if value == "infrequent_sklearn" else value
        value = "(missing)" if value == MISSING_CATEGORY else value
        grouped[index].append(f"{columns[index]}={value}")
    return grouped
