"""Uncertainty and significance for ML experiments, built on :mod:`eval_engine.stats`.

* per-sample means (accuracy, MAE, MSE) use :func:`eval_engine.stats.bootstrap_ci` directly;
* metrics that are not a mean of per-sample values (macro-F1, ROC-AUC, RMSE, R^2) are bootstrapped by
  resampling test rows and recomputing the metric with small NumPy implementations (2-3 orders of
  magnitude faster than calling scikit-learn a thousand times);
* two models on the same test rows are compared with McNemar's exact test (classification), a paired
  bootstrap and a sign-flip permutation test on per-sample losses;
* two models on the same CV folds are compared with the corrected resampled t-test (Nadeau & Bengio).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats as sps

from eval_engine.stats import (
    BootstrapResult,
    bootstrap_ci,
    mcnemar_test,
    paired_bootstrap,
    paired_permutation_test,
)


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro F1 from a bincount confusion matrix, averaged over classes present in y_true or y_pred
    (the same convention as ``sklearn.metrics.f1_score(average="macro")``)."""
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(float)
    predicted, actual = cm.sum(axis=0), cm.sum(axis=1)
    denom = predicted + actual
    active = denom > 0
    if not active.any():
        return float("nan")
    return float(np.mean(2 * tp[active] / denom[active]))


def fast_binary_auc(positive: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic with mid-ranks for ties; NaN when a class is absent."""
    n_pos = int(positive.sum())
    n_neg = int(positive.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = sps.rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_metric_ci(
    statistic: Callable[[np.ndarray], float],
    n: int,
    *,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap for a statistic of *row indices* (``statistic(idx) -> float``).

    Complements :func:`eval_engine.stats.bootstrap_ci` for metrics that need several aligned arrays.
    Resamples on which the statistic is undefined (NaN - e.g. AUC when a resample contains one class)
    are dropped; ``n_resamples`` in the result reports how many were actually used.
    """
    if n == 0:
        return BootstrapResult(estimate=None, ci_low=None, ci_high=None, n=0, confidence=confidence)
    estimate = float(statistic(np.arange(n)))
    if not np.isfinite(estimate):
        return BootstrapResult(estimate=None, ci_low=None, ci_high=None, n=n, confidence=confidence)
    if n == 1 or n_resamples <= 0:
        return BootstrapResult(estimate=estimate, ci_low=None, ci_high=None, n=n, confidence=confidence)
    rng = np.random.default_rng(seed)
    boots = np.array([statistic(row) for row in rng.integers(0, n, size=(n_resamples, n))], dtype=float)
    boots = boots[np.isfinite(boots)]
    if boots.size < max(10, n_resamples // 2):
        return BootstrapResult(
            estimate=estimate,
            ci_low=None,
            ci_high=None,
            n=n,
            confidence=confidence,
            n_resamples=int(boots.size),
        )
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    return BootstrapResult(
        estimate=estimate,
        ci_low=float(low),
        ci_high=float(high),
        n=n,
        confidence=confidence,
        n_resamples=int(boots.size),
    )


def classification_cis(
    y_true: Any,
    y_pred: Any,
    proba: np.ndarray | None,
    n_classes: int,
    *,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, BootstrapResult]:
    """Bootstrap CIs over test rows for accuracy, macro-F1 and (binary problems) ROC-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if n_resamples <= 0:
        return {}
    out = {
        "accuracy": bootstrap_ci((y_true == y_pred).astype(float), confidence=confidence, n_resamples=n_resamples, seed=seed),
        "f1_macro": bootstrap_metric_ci(
            lambda idx: fast_macro_f1(y_true[idx], y_pred[idx], n_classes), y_true.size, confidence=confidence,
            n_resamples=n_resamples, seed=seed,
        ),
    }  # fmt: skip
    if proba is not None and n_classes == 2:
        positive, score = y_true == 1, np.asarray(proba)[:, 1]
        out["roc_auc"] = bootstrap_metric_ci(
            lambda idx: fast_binary_auc(positive[idx], score[idx]),
            y_true.size,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
    return out


def regression_cis(
    y_true: Any, y_pred: Any, *, confidence: float = 0.95, n_resamples: int = 1000, seed: int = 0
) -> dict[str, BootstrapResult]:
    """Bootstrap CIs over test rows for MAE, RMSE and R^2."""
    y_true = np.asarray(y_true, dtype=float)
    error = np.asarray(y_pred, dtype=float) - y_true
    if n_resamples <= 0:
        return {}

    def r2(idx: np.ndarray) -> float:
        total = float(np.sum((y_true[idx] - y_true[idx].mean()) ** 2))
        return float(1 - np.sum(error[idx] ** 2) / total) if total > 0 else float("nan")

    kw: dict[str, Any] = {"confidence": confidence, "n_resamples": n_resamples, "seed": seed}
    return {
        "mae": bootstrap_ci(np.abs(error), **kw),
        "rmse": bootstrap_ci(error**2, statistic=lambda sq: float(np.sqrt(np.mean(sq))), **kw),
        "r2": bootstrap_metric_ci(r2, y_true.size, **kw),
    }


class CorrectedTTest(BaseModel):
    """Corrected resampled t-test on per-fold score differences (delta = B - A)."""

    n_folds: int
    mean_delta: float | None
    t_statistic: float | None
    p_value: float | None
    df: int
    test_train_ratio: float
    reason: str | None = None


def corrected_resampled_ttest(
    scores_a: Sequence[float], scores_b: Sequence[float], *, n_train: int, n_test: int
) -> CorrectedTTest:
    """Nadeau & Bengio (2003) corrected resampled t-test for two models scored on the same CV folds.

    Fold scores are not independent (training sets overlap), so the ordinary paired t-test
    underestimates the variance and rejects too often. The correction inflates the variance of the mean
    difference from ``s^2 / k`` to ``s^2 * (1/k + n_test/n_train)``:

        t = mean(d) / sqrt((1/k + n_test/n_train) * s^2),   df = k - 1

    with ``d`` the per-fold differences and ``s^2`` their sample variance. It remains an approximation
    with few degrees of freedom; treat it as supporting evidence next to the test-set comparison.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("fold score arrays must have the same length")
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train and n_test must be positive")
    k = int(a.size)
    ratio = n_test / n_train
    if k < 2:
        return CorrectedTTest(
            n_folds=k,
            mean_delta=None,
            t_statistic=None,
            p_value=None,
            df=max(k - 1, 0),
            test_train_ratio=ratio,
            reason="needs at least 2 folds",
        )
    delta = b - a
    mean, var = float(delta.mean()), float(delta.var(ddof=1))
    if var == 0.0:
        p = 1.0 if mean == 0.0 else None
        reason = None if mean == 0.0 else "fold differences have zero variance; the t statistic is undefined"
        return CorrectedTTest(
            n_folds=k,
            mean_delta=mean,
            t_statistic=None,
            p_value=p,
            df=k - 1,
            test_train_ratio=ratio,
            reason=reason,
        )
    t = mean / float(np.sqrt((1.0 / k + ratio) * var))
    p = float(2 * sps.t.sf(abs(t), df=k - 1))
    return CorrectedTTest(
        n_folds=k, mean_delta=mean, t_statistic=float(t), p_value=p, df=k - 1, test_train_ratio=ratio
    )


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjustment (controls the family-wise error rate); ``None`` entries are
    passed through and do not count as hypotheses."""
    indexed = [(p, i) for i, p in enumerate(p_values) if p is not None]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    running = 0.0
    for rank, (p, i) in enumerate(sorted(indexed)):
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


class PairedTestSetComparison(BaseModel):
    """Model B versus model A on identical test rows. ``delta = B - A`` of the per-sample *loss*
    (0/1 error for classification, absolute error for regression), so a negative delta favours B."""

    loss: str
    n: int
    mean_loss_a: float | None
    mean_loss_b: float | None
    mean_delta: float | None
    ci_low: float | None
    ci_high: float | None
    confidence: float
    p_value_bootstrap: float | None
    p_value_permutation: float | None
    mcnemar: dict[str, float | int | None] | None = None
    b_better: int = Field(0, description="samples where B has the lower loss")
    a_better: int = 0
    ties: int = 0


def compare_on_test_set(
    loss_a: Sequence[float], loss_b: Sequence[float], *, loss: str, classification: bool, confidence: float = 0.95,
    n_resamples: int = 5000, seed: int = 0,
) -> PairedTestSetComparison:  # fmt: skip
    a, b = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    la, lb = [float(v) for v in a], [float(v) for v in b]
    boot = paired_bootstrap(la, lb, confidence=confidence, n_resamples=n_resamples, seed=seed)
    perm = paired_permutation_test(la, lb, n_resamples=max(n_resamples, 1000), seed=seed)
    mcnemar = mcnemar_test(a == 0, b == 0) if classification else None
    return PairedTestSetComparison(
        loss=loss, n=boot.n_pairs, mean_loss_a=boot.mean_a, mean_loss_b=boot.mean_b, mean_delta=boot.mean_delta,
        ci_low=boot.ci_low, ci_high=boot.ci_high, confidence=confidence, p_value_bootstrap=boot.p_value,
        p_value_permutation=perm, mcnemar=mcnemar,
        # delta = loss_b - loss_a, so "wins_a" (delta < 0) counts samples where B has the LOWER loss
        b_better=boot.wins_a, a_better=boot.wins_b, ties=boot.ties,
    )  # fmt: skip
