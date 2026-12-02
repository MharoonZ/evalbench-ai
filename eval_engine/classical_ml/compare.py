"""Comparison of several experiments: a metric table plus paired statistics where they are valid.

Paired tests are only meaningful when both models were scored on the *same rows*. That is checked with
the split fingerprints stored in each result (dataset content hash + row indices), not assumed from
matching names or seeds; pairs that do not share a test set are reported with the reason instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from eval_engine.classical_ml.config import MLError, TaskType
from eval_engine.classical_ml.metrics import HIGHER_IS_BETTER, PRIMARY_METRIC
from eval_engine.classical_ml.results import ExperimentResult
from eval_engine.classical_ml.stats import (
    CorrectedTTest,
    PairedTestSetComparison,
    compare_on_test_set,
    corrected_resampled_ttest,
    holm_adjust,
)

CV_COMPARISON_METRIC: dict[str, str] = {"classification": "f1_macro", "regression": "rmse"}
ALPHA = 0.05


class ComparisonRow(BaseModel):
    key: str
    name: str
    algorithm: str
    params: dict[str, Any]
    metrics: dict[str, float | None] = Field(description="Test metrics (clustering: the clustering indices)")
    confidence_intervals: dict[str, list[float | None]] = Field(
        default_factory=dict, description="metric -> [low, high]"
    )
    cv_mean: dict[str, float | None] = Field(default_factory=dict)
    cv_std: dict[str, float | None] = Field(default_factory=dict)
    validation: dict[str, float | None] = Field(default_factory=dict)
    rank: int | None = Field(None, description="Rank by the primary metric (1 = best)")


class PairwiseComparison(BaseModel):
    """B versus A. Test-set deltas are of the per-sample loss (negative favours B)."""

    a: str
    b: str
    same_test_set: bool
    same_cv_folds: bool
    test_set: PairedTestSetComparison | None = None
    primary_test: str | None = Field(None, description="Which p-value `p_value` / `p_value_holm` refer to")
    p_value: float | None = None
    p_value_holm: float | None = None
    significant: bool | None = Field(
        None, description="Holm-adjusted p < 0.05; null when no paired test was possible"
    )
    better: str | None = Field(
        None, description="Key of the model with the lower test loss, when significant"
    )
    cv_metric: str | None = None
    cv_ttest: CorrectedTTest | None = None
    notes: list[str] = Field(default_factory=list)


class ComparisonResult(BaseModel):
    task_type: TaskType
    primary_metric: str
    higher_is_better: dict[str, bool]
    metric_names: list[str]
    rows: list[ComparisonRow]
    best: dict[str, str | None] = Field(description="metric -> key of the best experiment")
    pairwise: list[PairwiseComparison]
    alpha: float = ALPHA
    notes: list[str] = Field(default_factory=list)


def _fold_scores(result: ExperimentResult, metric: str) -> list[float] | None:
    if result.cv is None:
        return None
    values = [f.metrics.get(metric) for f in result.cv.fold_results]
    return None if any(v is None for v in values) else [float(v) for v in values]  # type: ignore[arg-type]


def compare_experiments(
    results: list[ExperimentResult],
    keys: list[str] | None = None,
    *,
    n_resamples: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ComparisonResult:
    """Build the metric table and all pairwise comparisons for experiments of one task type.

    ``keys`` identify the experiments in the output (default: their names). P-values of the primary
    test (McNemar's exact test for classification, the paired permutation test on absolute errors for
    regression) are Holm-adjusted across all pairs because comparing m models means m(m-1)/2 tests.
    """
    if not results:
        raise MLError("at least one experiment is required for a comparison")
    keys = keys or [r.name for r in results]
    if len(keys) != len(results) or len(set(keys)) != len(keys):
        raise MLError("comparison keys must be unique and match the number of experiments")
    task_types = {r.task_type for r in results}
    if len(task_types) != 1:
        raise MLError(f"cannot compare experiments of different task types: {sorted(task_types)}")
    task_type = results[0].task_type
    primary = PRIMARY_METRIC[task_type]

    rows: list[ComparisonRow] = []
    for key, r in zip(keys, results, strict=True):
        if task_type == "clustering":
            metrics = r.metrics.clustering.scalars() if r.metrics.clustering else {}
        else:
            metrics = r.metrics.test.scalars() if r.metrics.test else {}
        rows.append(
            ComparisonRow(
                key=key,
                name=r.name,
                algorithm=r.algorithm,
                params=r.params,
                metrics=metrics,
                confidence_intervals={m: [ci.ci_low, ci.ci_high] for m, ci in r.confidence_intervals.items()},
                cv_mean=r.cv.metrics_mean if r.cv else {},
                cv_std=r.cv.metrics_std if r.cv else {},
                validation=r.metrics.validation.scalars() if r.metrics.validation else {},
            )  # fmt: skip
        )
    metric_names = list(rows[0].metrics)
    best: dict[str, str | None] = {}
    for metric in metric_names:
        scored = [(float(v), row.key) for row in rows if (v := row.metrics.get(metric)) is not None]
        if not scored:
            best[metric] = None
            continue
        metric_sign = -1.0 if HIGHER_IS_BETTER.get(metric, True) else 1.0
        best[metric] = min(scored, key=lambda p: metric_sign * p[0])[1]
    sign = -1.0 if HIGHER_IS_BETTER.get(primary, True) else 1.0
    with_primary = [(float(v), row) for row in rows if (v := row.metrics.get(primary)) is not None]
    ranked = [row for _, row in sorted(with_primary, key=lambda pair: sign * pair[0])]
    for position, row in enumerate(ranked):
        row.rank = position + 1

    notes: list[str] = []
    pairwise: list[PairwiseComparison] = []
    if task_type != "clustering":
        cv_metric = CV_COMPARISON_METRIC[task_type]
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                pairwise.append(
                    _pair(keys[i], results[i], keys[j], results[j], cv_metric, n_resamples, confidence, seed)
                )
        adjusted = holm_adjust([p.p_value for p in pairwise])
        for pair, p_holm in zip(pairwise, adjusted, strict=True):
            pair.p_value_holm = p_holm
            if p_holm is not None and pair.test_set is not None and pair.test_set.mean_delta is not None:
                pair.significant = bool(p_holm < ALPHA)
                if pair.significant and pair.test_set.mean_delta != 0:
                    pair.better = pair.b if pair.test_set.mean_delta < 0 else pair.a
        if len(pairwise) > 1:
            notes.append(
                f"{len(pairwise)} pairwise tests were run; `p_value_holm` is Holm-adjusted across them and `significant` uses it."
            )
        if any(not p.same_test_set for p in pairwise):
            notes.append(
                "Some experiments were not evaluated on the same test rows; for those pairs only the metric table applies."
            )
        notes.append(
            "A non-significant difference is not evidence that two models are equivalent; small test sets have little power."
        )
    else:
        notes.append("Clustering indices are descriptive; no significance tests are computed.")
    return ComparisonResult(
        task_type=task_type, primary_metric=primary, higher_is_better={m: HIGHER_IS_BETTER.get(m, True) for m in metric_names},
        metric_names=metric_names, rows=rows, best=best, pairwise=pairwise, notes=notes,
    )  # fmt: skip


def _pair(
    key_a: str,
    a: ExperimentResult,
    key_b: str,
    b: ExperimentResult,
    cv_metric: str,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> PairwiseComparison:
    same_test = bool(a.split and b.split and a.split.test_fingerprint == b.split.test_fingerprint)
    same_folds = bool(a.cv and b.cv and a.cv.fingerprint == b.cv.fingerprint)
    out = PairwiseComparison(a=key_a, b=key_b, same_test_set=same_test, same_cv_folds=same_folds)
    pa, pb = a.test_predictions, b.test_predictions
    if not same_test:
        out.notes.append(
            "different test sets (dataset, split fractions or seed differ): no paired test-set comparison"
        )
    elif pa is None or pb is None or pa.omitted_reason or pb.omitted_reason or len(pa.loss) != len(pb.loss):
        out.notes.append(
            "per-row test outcomes were not stored for both experiments: no paired test-set comparison"
        )
    elif not np.array_equal(np.asarray(pa.y_true), np.asarray(pb.y_true)):
        out.notes.append(
            "stored test targets disagree despite matching fingerprints: no paired test-set comparison"
        )
    else:
        classification = a.task_type == "classification"
        out.test_set = compare_on_test_set(
            pa.loss,
            pb.loss,
            loss=pa.loss_name,
            classification=classification,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
        if classification and out.test_set.mcnemar is not None:
            out.primary_test = "mcnemar_exact"
            p = out.test_set.mcnemar["p_value"]
            out.p_value = float(p) if p is not None else None
        else:
            out.primary_test = "paired_permutation"
            out.p_value = out.test_set.p_value_permutation
    if same_folds:
        fa, fb = _fold_scores(a, cv_metric), _fold_scores(b, cv_metric)
        if fa is None or fb is None:
            out.notes.append(f"CV metric '{cv_metric}' is undefined on at least one fold: no fold-level test")
        else:
            assert a.cv is not None
            folds = a.cv.fold_results
            out.cv_metric = cv_metric
            out.cv_ttest = corrected_resampled_ttest(
                fa,
                fb,
                n_train=round(float(np.mean([f.n_train for f in folds]))),
                n_test=round(float(np.mean([f.n_test for f in folds]))),
            )
    elif a.cv and b.cv:
        out.notes.append("different CV folds: no fold-level test")
    return out
