"""Diagnostics returned as JSON series for charts: calibration, ROC / PR curves, residuals, error slices,
learning curves. Every series is bounded (down-sampled) so results stay small enough for a JSON column."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats as sps
from sklearn import metrics as skm


def downsample_indices(n: int, max_points: int) -> np.ndarray:
    """Evenly spaced indices that always keep the first and the last point."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def _finite(values: Any) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values, dtype=float)]


# ----------------------------------------------------------------------------------------- calibration


class CalibrationBin(BaseModel):
    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    observed_frequency: float | None


class CalibrationCurve(BaseModel):
    """Reliability diagram data plus expected / maximum calibration error."""

    kind: Literal["top_label", "positive_class"]
    label: str | None = None
    n_bins: int
    ece: float
    mce: float
    bins: list[CalibrationBin]


def calibration_curve(
    confidence: Any, outcome: Any, *, n_bins: int = 10, kind: Literal["top_label", "positive_class"] = "top_label",
    label: str | None = None,
) -> CalibrationCurve:  # fmt: skip
    """Equal-width reliability bins over [0, 1] and the expected calibration error.

    ``ECE = sum_b (n_b / n) * |observed_b - mean_confidence_b|`` and ``MCE`` is the largest gap over
    non-empty bins. Bins are ``(lower, upper]`` with 0 included in the first bin. For
    ``kind="top_label"`` ``confidence`` is the probability of the predicted class and ``outcome`` whether
    the prediction was right (Guo et al., 2017); for ``"positive_class"`` it is the predicted probability
    of the positive class and ``outcome`` whether the sample is positive.
    """
    conf = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    hit = np.asarray(outcome, dtype=float)
    if conf.shape != hit.shape or conf.size == 0:
        raise ValueError("calibration needs equally sized, non-empty confidence and outcome arrays")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.digitize(conf, edges[1:-1], right=True)  # edges[i-1] < conf <= edges[i]
    bins: list[CalibrationBin] = []
    ece, mce = 0.0, 0.0
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            bins.append(
                CalibrationBin(
                    lower=float(edges[b]),
                    upper=float(edges[b + 1]),
                    count=0,
                    mean_confidence=None,
                    observed_frequency=None,
                )
            )
            continue
        mean_conf, observed = float(conf[mask].mean()), float(hit[mask].mean())
        gap = abs(observed - mean_conf)
        ece += count / conf.size * gap
        mce = max(mce, gap)
        bins.append(
            CalibrationBin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=count,
                mean_confidence=mean_conf,
                observed_frequency=observed,
            )
        )
    return CalibrationCurve(kind=kind, label=label, n_bins=n_bins, ece=float(ece), mce=float(mce), bins=bins)


def expected_calibration_error(confidence: Any, outcome: Any, *, n_bins: int = 10) -> float:
    return calibration_curve(confidence, outcome, n_bins=n_bins).ece


# ------------------------------------------------------------------------------------------ ROC and PR


class CurveSeries(BaseModel):
    """One line of a chart. ROC: x = false-positive rate, y = true-positive rate. PR: x = recall, y = precision."""

    label: str
    x: list[float]
    y: list[float]
    thresholds: list[float | None] = Field(default_factory=list)
    area: float | None = None
    n_points_original: int = 0


def roc_pr_curves(
    y_true: Any, proba: np.ndarray, labels: list[str], *, max_points: int = 200, max_classes: int = 12
) -> tuple[list[CurveSeries], list[CurveSeries]]:
    """ROC and precision-recall points: one positive-class curve for binary problems, one-vs-rest per
    class otherwise (classes missing from ``y_true`` are skipped because their curves are undefined)."""
    y_true = np.asarray(y_true, dtype=int)
    classes = [1] if len(labels) == 2 else list(range(min(len(labels), max_classes)))
    roc: list[CurveSeries] = []
    pr: list[CurveSeries] = []
    for c in classes:
        positive = y_true == c
        if positive.all() or not positive.any():
            continue
        score = proba[:, c]
        fpr, tpr, thr = skm.roc_curve(positive, score)
        keep = downsample_indices(fpr.size, max_points)
        roc.append(
            CurveSeries(
                label=labels[c],
                x=[float(v) for v in fpr[keep]],
                y=[float(v) for v in tpr[keep]],
                thresholds=_finite(thr[keep]),
                area=float(skm.roc_auc_score(positive, score)),
                n_points_original=int(fpr.size),
            )  # fmt: skip
        )
        precision, recall, pthr = skm.precision_recall_curve(positive, score)
        pthr = np.append(pthr, np.nan)  # the final (recall=0, precision=1) point has no threshold
        keep = downsample_indices(recall.size, max_points)
        pr.append(
            CurveSeries(
                label=labels[c],
                x=[float(v) for v in recall[keep]],
                y=[float(v) for v in precision[keep]],
                thresholds=_finite(pthr[keep]),
                area=float(skm.average_precision_score(positive, score)),
                n_points_original=int(recall.size),
            )  # fmt: skip
        )
    return roc, pr


# ------------------------------------------------------------------------------------------- residuals


class NormalityTest(BaseModel):
    test: str | None
    statistic: float | None
    p_value: float | None
    normal_at_5pct: bool | None
    reason: str | None = None


class ResidualAnalysis(BaseModel):
    """Residual = observed - predicted."""

    n: int
    mean: float
    std: float
    min: float
    q25: float
    median: float
    q75: float
    max: float
    skewness: float | None
    excess_kurtosis: float | None
    normality: NormalityTest
    heteroscedasticity_spearman: float | None = Field(
        None, description="Spearman correlation of |residual| with the prediction"
    )
    heteroscedasticity_p_value: float | None = None
    predicted: list[float] = Field(description="x of the residual-vs-predicted scatter (down-sampled)")
    residuals: list[float] = Field(description="y of the residual-vs-predicted scatter (down-sampled)")
    histogram_edges: list[float]
    histogram_counts: list[int]
    qq_theoretical: list[float]
    qq_observed: list[float]


def normality_test(residuals: np.ndarray) -> NormalityTest:
    """Shapiro-Wilk for 3 <= n <= 5000 (its validated range), D'Agostino-Pearson above that."""
    n = residuals.size
    if n < 3:
        return NormalityTest(
            test=None, statistic=None, p_value=None, normal_at_5pct=None, reason="fewer than 3 residuals"
        )
    if np.ptp(residuals) == 0:
        return NormalityTest(
            test=None, statistic=None, p_value=None, normal_at_5pct=None, reason="residuals are constant"
        )
    if n <= 5000:
        stat, p = sps.shapiro(residuals)
        name = "shapiro_wilk"
    else:
        stat, p = sps.normaltest(residuals)
        name = "dagostino_pearson"
    return NormalityTest(test=name, statistic=float(stat), p_value=float(p), normal_at_5pct=bool(p >= 0.05))


def residual_analysis(
    y_true: Any, y_pred: Any, *, max_points: int = 300, histogram_bins: int = 20
) -> ResidualAnalysis:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        raise ValueError("residual analysis needs at least one prediction")
    residuals = y_true - y_pred
    n = int(residuals.size)
    constant = bool(np.ptp(residuals) == 0)
    spearman = spearman_p = None
    if n >= 3 and not constant and np.ptp(y_pred) > 0:
        rho = sps.spearmanr(np.abs(residuals), y_pred)
        if np.isfinite(rho.statistic):
            spearman, spearman_p = float(rho.statistic), float(rho.pvalue)
    counts, edges = np.histogram(residuals, bins=histogram_bins)
    order = np.argsort(y_pred, kind="stable")
    keep = order[downsample_indices(n, max_points)]
    sorted_res = np.sort(residuals)
    qq_keep = downsample_indices(n, min(max_points, 100))
    # Blom plotting positions: (i - 3/8) / (n + 1/4)
    theoretical = sps.norm.ppf((qq_keep + 1 - 0.375) / (n + 0.25))
    q25, median, q75 = np.quantile(residuals, [0.25, 0.5, 0.75])
    return ResidualAnalysis(
        n=n, mean=float(residuals.mean()), std=float(residuals.std(ddof=1)) if n > 1 else 0.0, min=float(residuals.min()),
        q25=float(q25), median=float(median), q75=float(q75), max=float(residuals.max()),
        skewness=None if constant else float(sps.skew(residuals)),
        excess_kurtosis=None if constant else float(sps.kurtosis(residuals)),
        normality=normality_test(residuals), heteroscedasticity_spearman=spearman, heteroscedasticity_p_value=spearman_p,
        predicted=[float(v) for v in y_pred[keep]], residuals=[float(v) for v in residuals[keep]],
        histogram_edges=[float(v) for v in edges], histogram_counts=[int(v) for v in counts],
        qq_theoretical=[float(v) for v in theoretical], qq_observed=[float(v) for v in sorted_res[qq_keep]],
    )  # fmt: skip


# ---------------------------------------------------------------------------------------- error slices


class ErrorSlice(BaseModel):
    feature: str
    slice: str
    kind: Literal["numeric_bin", "category", "missing"]
    support: int
    metric: float
    overall: float
    gap: float = Field(
        description="slice metric - overall metric, signed so that positive = worse than overall"
    )
    ci_low: float | None = None
    ci_high: float | None = None


class ErrorSliceAnalysis(BaseModel):
    """Performance broken down by feature bins / categories on the test set.

    Exploratory: dozens of slices are inspected, so some will look bad by chance. ``ci_*`` is a 95%
    interval for the slice metric alone (Wilson for error rates, normal approximation for MAE) and is not
    corrected for the number of slices.
    """

    metric: Literal["error_rate", "mae"]
    overall: float
    min_support: int
    n_slices_evaluated: int
    n_slices_below_support: int
    worst: list[ErrorSlice]
    by_feature: dict[str, list[ErrorSlice]]


def wilson_interval(errors: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = errors / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def error_slice_analysis(
    X: pd.DataFrame,
    losses: Any,
    *,
    metric: Literal["error_rate", "mae"],
    numeric_features: list[str],
    categorical_features: list[str],
    n_bins: int = 4,
    min_support: int = 10,
    top_k: int = 10,
    max_features: int = 40,
    max_categories: int = 12,
) -> ErrorSliceAnalysis:
    """Mean per-sample loss (0/1 error or absolute error) for quantile bins of numeric features and for
    the categories of categorical features; missing values form their own slice. Slices with fewer than
    ``min_support`` samples are counted but not reported, because their estimates are noise."""
    loss = np.asarray(losses, dtype=float)
    if loss.size != X.shape[0] or loss.size == 0:
        raise ValueError("losses must have one entry per row of X")
    overall = float(loss.mean())
    by_feature: dict[str, list[ErrorSlice]] = {}
    below = evaluated = 0

    def add(
        feature: str, name: str, kind: Literal["numeric_bin", "category", "missing"], mask: np.ndarray
    ) -> None:
        nonlocal below, evaluated
        support = int(mask.sum())
        if support == 0:
            return
        evaluated += 1
        if support < min_support:
            below += 1
            return
        value = float(loss[mask].mean())
        if metric == "error_rate":
            low, high = wilson_interval(round(float(loss[mask].sum())), support)
        else:
            half = (
                1.959963984540054 * float(loss[mask].std(ddof=1)) / np.sqrt(support) if support > 1 else 0.0
            )
            low, high = max(0.0, value - half), value + half
        by_feature.setdefault(feature, []).append(
            ErrorSlice(
                feature=feature,
                slice=name,
                kind=kind,
                support=support,
                metric=value,
                overall=overall,
                gap=value - overall,
                ci_low=low,
                ci_high=high,
            )
        )

    for feature in [f for f in numeric_features if f in X.columns][:max_features]:
        values = X[feature].to_numpy(dtype=float)
        missing = np.isnan(values)
        observed = values[~missing]
        if observed.size and np.unique(observed).size > 1:
            edges = np.unique(np.quantile(observed, np.linspace(0, 1, n_bins + 1)))
            for i in range(edges.size - 1):
                last = i == edges.size - 2
                mask = (
                    (~missing)
                    & (values >= edges[i])
                    & ((values <= edges[i + 1]) if last else (values < edges[i + 1]))
                )
                add(
                    feature, f"[{edges[i]:.4g}, {edges[i + 1]:.4g}{']' if last else ')'}", "numeric_bin", mask
                )
        add(feature, "(missing)", "missing", missing)
    remaining = max(0, max_features - len(by_feature))
    for feature in [f for f in categorical_features if f in X.columns][:remaining]:
        column = X[feature]
        missing = column.isna().to_numpy()
        for category in column.value_counts(dropna=True).head(max_categories).index:
            add(feature, str(category), "category", (column == category).to_numpy())
        add(feature, "(missing)", "missing", missing)

    everything = [s for slices in by_feature.values() for s in slices]
    worst = sorted(everything, key=lambda s: (-s.gap, -s.support))[:top_k]
    return ErrorSliceAnalysis(
        metric=metric, overall=overall, min_support=min_support, n_slices_evaluated=evaluated, n_slices_below_support=below,
        worst=[s for s in worst if s.gap > 0], by_feature=by_feature,
    )  # fmt: skip


# -------------------------------------------------------------------------------------- learning curve


class LearningCurve(BaseModel):
    """Score versus training-set size, from k-fold CV on the development set (never the test set)."""

    scoring: str
    folds: int
    train_sizes: list[int]
    train_mean: list[float | None]
    train_std: list[float | None]
    validation_mean: list[float | None]
    validation_std: list[float | None]
