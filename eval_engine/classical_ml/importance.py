"""Feature importance: native (tree importances / linear coefficients) and permutation importance."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.inspection import permutation_importance as sk_permutation_importance
from sklearn.pipeline import Pipeline

from eval_engine.classical_ml.algorithms import MODEL_STEP, transformed_feature_names


class NativeImportance(BaseModel):
    feature: str = Field(description="Column after preprocessing (one-hot columns are `column=value`)")
    source_feature: str
    importance: float = Field(description="Tree importance, or mean |coefficient| over classes")
    signed: float | None = Field(
        None, description="Signed coefficient (binary classification / regression only)"
    )


class PermutationImportance(BaseModel):
    feature: str
    mean: float
    std: float


class FeatureImportance(BaseModel):
    """``native`` is in the model's own (preprocessed) feature space; ``permutation`` is per *input*
    column, measured as the drop in ``permutation_scoring`` on the test set when the column is shuffled."""

    native_kind: Literal["feature_importances", "coefficients"] | None = None
    native: list[NativeImportance] = Field(default_factory=list)
    native_unavailable_reason: str | None = None
    permutation_scoring: str | None = None
    permutation_repeats: int | None = None
    permutation: list[PermutationImportance] = Field(default_factory=list)
    permutation_unavailable_reason: str | None = None
    truncated: int = 0


def native_importance(
    pipeline: Pipeline, *, top_k: int = 60
) -> tuple[str | None, list[NativeImportance], str | None, int]:
    """Importances the fitted estimator exposes itself.

    Coefficients are comparable across features because every numeric column is standardized and every
    one-hot column is 0/1; they still describe the *model*, not causal effects, and correlated features
    share (and can swap) weight.
    """
    estimator = pipeline.named_steps[MODEL_STEP]
    names = transformed_feature_names(pipeline)
    signed: np.ndarray | None = None
    kind: str
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "feature_importances"
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        if coef.ndim == 1 or coef.shape[0] == 1:
            signed = coef.reshape(-1)
            values = np.abs(signed)
        else:
            values = np.mean(np.abs(coef), axis=0)
        kind = "coefficients"
    else:
        return None, [], f"{type(estimator).__name__} exposes neither feature_importances_ nor coef_", 0
    if values.size != len(names):
        return None, [], "could not align importances with the preprocessed feature names", 0
    order = np.argsort(-values, kind="stable")
    items = [
        NativeImportance(
            feature=names[i][0],
            source_feature=names[i][1],
            importance=float(values[i]),
            signed=float(signed[i]) if signed is not None else None,
        )  # fmt: skip
        for i in order[:top_k]
    ]
    return kind, items, None, max(0, int(values.size) - top_k)


def permutation_feature_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: Any,
    *,
    scoring: str,
    n_repeats: int = 5,
    seed: int = 0,
    top_k: int = 60,
) -> list[PermutationImportance]:
    """Shuffle one *input* column at a time (before preprocessing, so a categorical feature is permuted
    as a whole rather than one dummy at a time) and record the mean drop in ``scoring``."""
    result = sk_permutation_importance(
        pipeline, X, y, scoring=scoring, n_repeats=n_repeats, random_state=seed, n_jobs=1
    )
    order = np.argsort(-result.importances_mean, kind="stable")[:top_k]
    return [
        PermutationImportance(
            feature=str(X.columns[i]),
            mean=float(result.importances_mean[i]),
            std=float(result.importances_std[i]),
        )
        for i in order
    ]
