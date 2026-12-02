"""Classification, regression and clustering metrics.

scikit-learn does the arithmetic for the standard metrics; the unit tests pin every one of them to
hand-computed fixtures so a silent change in averaging or label handling would be caught. Metrics that
cannot be computed (e.g. ROC-AUC when a class is absent from the evaluation set) are ``None`` with an
entry in ``unavailable`` explaining why - never a zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn import metrics as skm


class PerClassMetrics(BaseModel):
    label: str
    precision: float
    recall: float
    f1: float
    support: int
    roc_auc: float | None = Field(None, description="One-vs-rest ROC-AUC for this class")
    pr_auc: float | None = Field(None, description="One-vs-rest average precision for this class")


class ClassificationMetrics(BaseModel):
    n: int
    accuracy: float
    balanced_accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    roc_auc: float | None = None
    pr_auc: float | None = None
    log_loss: float | None = None
    brier_score: float | None = None
    labels: list[str]
    confusion_matrix: list[list[int]] = Field(description="rows = true class, columns = predicted class")
    per_class: list[PerClassMetrics]
    unavailable: dict[str, str] = Field(default_factory=dict)

    def scalars(self) -> dict[str, float | None]:
        keys = (
            "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
            "recall_weighted", "f1_weighted", "roc_auc", "pr_auc", "log_loss", "brier_score",
        )  # fmt: skip
        return {k: getattr(self, k) for k in keys}


class RegressionMetrics(BaseModel):
    n: int
    mae: float
    mse: float
    rmse: float
    r2: float | None
    median_absolute_error: float
    unavailable: dict[str, str] = Field(default_factory=dict)

    def scalars(self) -> dict[str, float | None]:
        return {k: getattr(self, k) for k in ("mae", "mse", "rmse", "r2", "median_absolute_error")}


class ClusteringMetrics(BaseModel):
    n: int
    n_clusters: int
    silhouette: float | None
    davies_bouldin: float | None
    inertia: float | None = None
    cluster_sizes: list[int]
    adjusted_rand_index: float | None = Field(
        None, description="Agreement with reference labels, when the dataset has them"
    )
    unavailable: dict[str, str] = Field(default_factory=dict)

    def scalars(self) -> dict[str, float | None]:
        return {
            k: getattr(self, k) for k in ("silhouette", "davies_bouldin", "inertia", "adjusted_rand_index")
        }


HIGHER_IS_BETTER: dict[str, bool] = {
    "accuracy": True, "balanced_accuracy": True, "precision_macro": True, "recall_macro": True, "f1_macro": True,
    "precision_weighted": True, "recall_weighted": True, "f1_weighted": True, "roc_auc": True, "pr_auc": True,
    "log_loss": False, "brier_score": False, "mae": False, "mse": False, "rmse": False, "r2": True,
    "median_absolute_error": False, "silhouette": True, "davies_bouldin": False, "inertia": False,
    "adjusted_rand_index": True,
}  # fmt: skip

PRIMARY_METRIC: dict[str, str] = {
    "classification": "f1_macro",
    "regression": "rmse",
    "clustering": "silhouette",
}
DEFAULT_SCORING: dict[str, str] = {"classification": "f1_macro", "regression": "neg_root_mean_squared_error"}
ALLOWED_SCORING: dict[str, tuple[str, ...]] = {
    "classification": (
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "f1_weighted",
        "roc_auc_ovr",
        "neg_log_loss",
    ),
    "regression": ("neg_root_mean_squared_error", "neg_mean_absolute_error", "neg_mean_squared_error", "r2"),
}


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Brier score.

    Binary: mean of ``(p_positive - y)^2`` in [0, 1] (the usual definition, positive = class index 1).
    Multi-class: Brier's original form, mean over samples of ``sum_k (p_k - onehot_k)^2`` in [0, 2].
    For two classes the multi-class form is exactly twice the binary one; the binary convention is kept
    so the number matches what most libraries report.
    """
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    if proba.shape[1] == 2:
        return float(np.mean((proba[:, 1] - (y_true == 1)) ** 2))
    onehot = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def classification_metrics(
    y_true: Any, y_pred: Any, proba: np.ndarray | None, labels: list[str]
) -> ClassificationMetrics:
    """All classification metrics for integer-coded labels ``0..len(labels)-1``.

    ``proba`` has one column per label (or is ``None`` for models without probability estimates).
    Multi-class ROC-AUC is the macro average of one-vs-rest AUCs; PR-AUC is average precision (the
    step-wise integral, not trapezoidal interpolation), macro-averaged one-vs-rest for multi-class.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    k = len(labels)
    codes = list(range(k))
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty evaluation set")
    unavailable: dict[str, str] = {}
    precision, recall, f1, support = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=codes, zero_division=0
    )
    cm = skm.confusion_matrix(y_true, y_pred, labels=codes)
    present = np.bincount(y_true, minlength=k) > 0
    # Macro averages run over the classes that actually occur in y_true or y_pred; a class absent from
    # both contributes nothing rather than a spurious zero.
    active = [c for c in codes if present[c] or np.any(y_pred == c)]

    def avg(kind: str, fn: Any) -> float:
        return float(fn(y_true, y_pred, labels=active, average=kind, zero_division=0))

    roc_auc = pr_auc = ll = brier = None
    per_class_auc: list[float | None] = [None] * k
    per_class_ap: list[float | None] = [None] * k
    if proba is None:
        for key in ("roc_auc", "pr_auc", "log_loss", "brier_score"):
            unavailable[key] = "the model does not produce probability estimates"
    else:
        proba = np.asarray(proba, dtype=float)
        if proba.shape != (y_true.size, k):
            raise ValueError(f"proba must have shape ({y_true.size}, {k}), got {proba.shape}")
        ll = float(skm.log_loss(y_true, proba, labels=codes))
        brier = brier_score(y_true, proba)
        for c in codes:
            positives = int(np.sum(y_true == c))
            if 0 < positives < y_true.size:
                per_class_auc[c] = float(skm.roc_auc_score(y_true == c, proba[:, c]))
                per_class_ap[c] = float(skm.average_precision_score(y_true == c, proba[:, c]))
        if not present.all():
            missing = [labels[c] for c in codes if not present[c]]
            for key in ("roc_auc", "pr_auc"):
                unavailable[key] = f"undefined: class(es) {missing[:5]} do not occur in the evaluation set"
        elif k == 2:
            roc_auc, pr_auc = per_class_auc[1], per_class_ap[1]
        else:
            roc_auc = float(np.mean([v for v in per_class_auc if v is not None]))
            pr_auc = float(np.mean([v for v in per_class_ap if v is not None]))

    return ClassificationMetrics(
        n=int(y_true.size),
        accuracy=float(np.mean(y_true == y_pred)),
        balanced_accuracy=float(np.mean(recall[present])),
        precision_macro=avg("macro", skm.precision_score),
        recall_macro=avg("macro", skm.recall_score),
        f1_macro=avg("macro", skm.f1_score),
        precision_weighted=avg("weighted", skm.precision_score),
        recall_weighted=avg("weighted", skm.recall_score),
        f1_weighted=avg("weighted", skm.f1_score),
        roc_auc=roc_auc, pr_auc=pr_auc, log_loss=ll, brier_score=brier,
        labels=list(labels),
        confusion_matrix=[[int(v) for v in row] for row in cm],
        per_class=[
            PerClassMetrics(
                label=labels[c], precision=float(precision[c]), recall=float(recall[c]), f1=float(f1[c]),
                support=int(support[c]), roc_auc=per_class_auc[c], pr_auc=per_class_ap[c],
            )
            for c in codes
        ],
        unavailable=unavailable,
    )  # fmt: skip


def regression_metrics(y_true: Any, y_pred: Any) -> RegressionMetrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty evaluation set")
    error = y_pred - y_true
    mse = float(np.mean(error**2))
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    unavailable = {}
    r2: float | None
    if y_true.size < 2 or total == 0.0:
        r2 = None
        unavailable["r2"] = "undefined: the evaluation targets have zero variance"
    else:
        r2 = float(1.0 - np.sum(error**2) / total)
    return RegressionMetrics(
        n=int(y_true.size), mae=float(np.mean(np.abs(error))), mse=mse, rmse=float(np.sqrt(mse)), r2=r2,
        median_absolute_error=float(np.median(np.abs(error))), unavailable=unavailable,
    )  # fmt: skip


def clustering_metrics(
    features: np.ndarray,
    assignments: Any,
    *,
    inertia: float | None = None,
    reference_labels: Any = None,
    seed: int = 0,
    silhouette_sample_size: int = 5000,
) -> ClusteringMetrics:
    """Internal validity indices on the (preprocessed) feature matrix.

    Silhouette is O(n^2); above ``silhouette_sample_size`` rows it is estimated on a seeded subsample.
    Both indices need between 2 and n-1 non-empty clusters and are ``None`` otherwise.
    """
    assignments = np.asarray(assignments, dtype=int)
    features = np.asarray(features, dtype=float)
    ids, sizes = np.unique(assignments, return_counts=True)
    unavailable: dict[str, str] = {}
    silhouette = db = None
    if 2 <= ids.size <= features.shape[0] - 1:
        sample = silhouette_sample_size if features.shape[0] > silhouette_sample_size else None
        silhouette = float(skm.silhouette_score(features, assignments, sample_size=sample, random_state=seed))
        db = float(skm.davies_bouldin_score(features, assignments))
    else:
        reason = f"undefined for {ids.size} cluster(s) on {features.shape[0]} samples"
        unavailable = {"silhouette": reason, "davies_bouldin": reason}
    ari = None
    if reference_labels is not None:
        ari = float(skm.adjusted_rand_score(np.asarray(reference_labels), assignments))
    return ClusteringMetrics(
        n=int(features.shape[0]), n_clusters=int(ids.size), silhouette=silhouette, davies_bouldin=db, inertia=inertia,
        cluster_sizes=[int(s) for s in sizes], adjusted_rand_index=ari, unavailable=unavailable,
    )  # fmt: skip
