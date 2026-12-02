"""Result models of the classical ML laboratory (all JSON-serializable and size-bounded)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from eval_engine.classical_ml.config import ExperimentConfig, TaskType
from eval_engine.classical_ml.data import EDASummary
from eval_engine.classical_ml.diagnostics import (
    CalibrationCurve,
    CurveSeries,
    ErrorSliceAnalysis,
    LearningCurve,
    ResidualAnalysis,
)
from eval_engine.classical_ml.importance import FeatureImportance
from eval_engine.classical_ml.metrics import ClassificationMetrics, ClusteringMetrics, RegressionMetrics
from eval_engine.classical_ml.persistence import ModelMetadata
from eval_engine.stats import BootstrapResult

MAX_STORED_PREDICTIONS = 5000


class DatasetSummary(BaseModel):
    name: str
    source: str
    is_synthetic: bool
    n_rows: int
    n_features: int
    n_numeric: int
    n_categorical: int
    target: str | None
    class_names: list[str] = Field(default_factory=list)
    fingerprint: str


class SplitSummary(BaseModel):
    """Sizes of the partitions. ``development`` = train + validation (what CV, search and the final fit use)."""

    n_train: int
    n_validation: int
    n_development: int
    n_test: int
    test_size: float
    val_size: float
    stratified: bool
    seed: int
    test_fingerprint: str = Field(
        description="Hash of dataset content + test row indices; equal => identical test set"
    )
    class_counts: dict[str, list[int]] = Field(
        default_factory=dict, description="per split, counts in class order"
    )


class FoldResult(BaseModel):
    fold: int
    n_train: int
    n_test: int
    metrics: dict[str, float | None]


class CVResult(BaseModel):
    folds: int
    stratified: bool
    fingerprint: str = Field(
        description="Hash of dataset content + fold assignment; equal => identical folds"
    )
    metrics_mean: dict[str, float | None]
    metrics_std: dict[str, float | None]
    fold_results: list[FoldResult]
    selection_bias_note: str | None = None


class SearchCandidate(BaseModel):
    rank: int | None
    params: dict[str, Any]
    mean_score: float | None
    std_score: float | None
    failed: bool = False


class SearchResult(BaseModel):
    method: Literal["grid", "random"]
    strategy: Literal["cv", "validation"]
    scoring: str = Field(description="scikit-learn scorer name; larger is always better")
    n_candidates: int
    n_failed: int
    best_params: dict[str, Any]
    best_score: float
    candidates: list[SearchCandidate]


class EpochRecord(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float | None
    val_metric: float | None
    lr: float
    is_best: bool = False


class TestPredictions(BaseModel):
    """Per-row test outcomes kept for paired comparisons between experiments."""

    __test__ = False  # not a pytest class despite the name

    n: int
    loss_name: Literal["zero_one_error", "absolute_error"]
    y_true: list[float]
    y_pred: list[float]
    loss: list[float]
    omitted_reason: str | None = None


class ClusterScanPoint(BaseModel):
    n_clusters: int
    inertia: float
    silhouette: float | None
    davies_bouldin: float | None


class ClusterProjection(BaseModel):
    """2-D PCA projection of the preprocessed features (down-sampled) for a scatter chart."""

    x: list[float]
    y: list[float]
    cluster: list[int]
    explained_variance_ratio: list[float]


class Diagnostics(BaseModel):
    roc_curves: list[CurveSeries] = Field(default_factory=list)
    pr_curves: list[CurveSeries] = Field(default_factory=list)
    calibration: list[CalibrationCurve] = Field(default_factory=list)
    residuals: ResidualAnalysis | None = None
    error_slices: ErrorSliceAnalysis | None = None
    learning_curve: LearningCurve | None = None
    cluster_scan: list[ClusterScanPoint] = Field(default_factory=list)
    cluster_projection: ClusterProjection | None = None
    unavailable: dict[str, str] = Field(default_factory=dict)


class PhaseMetrics(BaseModel):
    """``train`` = final model on the development set it was fitted on (optimistic by construction);
    ``validation`` = model fitted on the training split only, scored on the validation split;
    ``test`` = final model (fitted on train + validation) scored once on the untouched test split."""

    train: ClassificationMetrics | RegressionMetrics | None = None
    validation: ClassificationMetrics | RegressionMetrics | None = None
    test: ClassificationMetrics | RegressionMetrics | None = None
    clustering: ClusteringMetrics | None = None


class ExperimentResult(BaseModel):
    name: str
    algorithm: str
    task_type: TaskType
    primary_metric: str
    seed: int
    config: ExperimentConfig
    config_checksum: str
    params: dict[str, Any] = Field(description="Final hyperparameters (defaults + overrides + search winner)")
    dataset: DatasetSummary
    split: SplitSummary | None = None
    metrics: PhaseMetrics
    confidence_intervals: dict[str, BootstrapResult] = Field(
        default_factory=dict, description="Bootstrap CIs of test metrics"
    )
    cv: CVResult | None = None
    search: SearchResult | None = None
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)
    feature_importance: FeatureImportance | None = None
    training_history: list[EpochRecord] = Field(default_factory=list)
    training_summary: dict[str, Any] | None = None
    test_predictions: TestPredictions | None = None
    eda: EDASummary | None = None
    model: ModelMetadata | None = None
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    timing_seconds: dict[str, float] = Field(default_factory=dict)

    def flat_metrics(self) -> dict[str, float | None]:
        """Scalar summary (``test_*``, ``validation_*``, ``train_*``, ``cv_*_mean`` / ``cv_*_std``)."""
        out: dict[str, float | None] = {}
        for phase in ("test", "validation", "train"):
            block = getattr(self.metrics, phase)
            if block is not None:
                out.update({f"{phase}_{k}": v for k, v in block.scalars().items()})
        if self.metrics.clustering is not None:
            out.update(self.metrics.clustering.scalars())
            out["n_clusters"] = float(self.metrics.clustering.n_clusters)
        if self.cv is not None:
            out.update({f"cv_{k}_mean": v for k, v in self.cv.metrics_mean.items()})
            out.update({f"cv_{k}_std": v for k, v in self.cv.metrics_std.items()})
        return out

    def deterministic_view(self) -> dict[str, Any]:
        """Everything that must be identical for identical config + data + seed (drops timestamps,
        timings and the serialized-model checksum, which embeds pickle details)."""
        return self.model_dump(mode="json", exclude={"timing_seconds": True, "model": True})
