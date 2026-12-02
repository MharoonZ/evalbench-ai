"""Aggregation of sample-level results into model summaries.

Assumptions (documented in docs/evaluation-methodology.md):

* A metric mean is computed over ``OK`` results only. Failed, unsupported and missing-data results are
  *counted* (``n_failed`` ...) but never averaged in as zeros.
* The composite score is a weighted mean of metric means, restricted to metrics that are (a) normalized to
  [0, 1] and (b) higher-is-better. Other metrics are excluded and listed in ``composite_note``.
* Confidence intervals are percentile bootstrap intervals over samples (2,000 resamples, seeded).
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from eval_engine.core.types import (
    EvaluationSample,
    EvaluationTask,
    MetricAggregate,
    MetricStatus,
    ModelSummary,
    RunSpec,
    SampleResult,
    SampleStatus,
)
from eval_engine.scorers.base import create_scorer
from eval_engine.stats.inference import bootstrap_ci, percentile


def aggregate_metric(metric: str, results: list[SampleResult], seed: int = 0) -> MetricAggregate | None:
    found = [m for r in results if (m := r.metric(metric)) is not None]
    if not found:
        return None
    ok = [m for m in found if m.status == MetricStatus.OK and m.value is not None]
    agg = MetricAggregate(
        metric=metric,
        kind=found[0].kind,
        normalized=found[0].normalized,
        higher_is_better=found[0].higher_is_better,
        n_ok=len(ok),
        n_failed=sum(m.status == MetricStatus.FAILED for m in found),
        n_unsupported=sum(m.status == MetricStatus.UNSUPPORTED for m in found),
        n_missing=sum(m.status == MetricStatus.MISSING_DATA for m in found),
    )
    if ok:
        boot = bootstrap_ci([m.value for m in ok if m.value is not None], seed=seed)
        agg.mean, agg.ci_low, agg.ci_high = boot.estimate, boot.ci_low, boot.ci_high
        judged = [m.passed for m in ok if m.passed is not None]
        agg.pass_rate = sum(judged) / len(judged) if judged else None
    return agg


def composite_score(task: EvaluationTask, metrics: dict[str, MetricAggregate]) -> tuple[float | None, str | None]:
    """Weighted mean across *compatible* metrics; returns ``(score, note)``."""
    used: list[tuple[float, float]] = []
    excluded: list[str] = []
    for spec in task.scorers:
        agg = metrics.get(spec.key)
        if agg is None or agg.mean is None:
            excluded.append(f"{spec.key} (no valid results)")
        elif not agg.normalized or not agg.higher_is_better:
            excluded.append(f"{spec.key} (not a normalized higher-is-better metric)")
        elif spec.weight > 0:
            used.append((agg.mean, spec.weight))
    if not used:
        return None, "no compatible metrics to aggregate" + (f"; excluded: {', '.join(excluded)}" if excluded else "")
    total = sum(w for _, w in used)
    score = sum(v * w for v, w in used) / total
    return float(score), (f"excluded: {', '.join(excluded)}" if excluded else None)


def summarize_model(
    model_name: str,
    task: EvaluationTask,
    results: list[SampleResult],
    samples: dict[str, EvaluationSample] | None = None,
    seed: int = 0,
) -> ModelSummary:
    # Sort so bootstrap resampling sees the same sequence regardless of completion order: identical
    # results must always produce identical confidence intervals.
    results = sorted(results, key=lambda r: r.sample_id)
    summary = ModelSummary(model_name=model_name, n_samples=len(results))
    statuses = Counter(r.status for r in results)
    summary.n_completed = statuses[SampleStatus.COMPLETED]
    summary.n_failed = statuses[SampleStatus.FAILED]
    summary.n_cancelled = statuses[SampleStatus.CANCELLED]
    summary.n_skipped = statuses[SampleStatus.SKIPPED]
    completed = [r for r in results if r.status == SampleStatus.COMPLETED]
    judged = [r.passed for r in completed if r.passed is not None]
    summary.pass_rate = sum(judged) / len(judged) if judged else None

    for spec in task.scorers:
        agg = aggregate_metric(spec.key, completed, seed)
        if agg is not None:
            summary.metrics[spec.key] = agg
    summary.composite_score, summary.composite_note = composite_score(task, summary.metrics)

    if samples:
        pairs = [(samples[r.sample_id], r.response.output_text) for r in completed if r.response and r.sample_id in samples]
        for spec in task.scorers:
            try:
                summary.metrics.update(create_scorer(spec).aggregate(pairs))
            except Exception:  # noqa: S112 - aggregate metrics are best-effort extras
                continue

    costs = []
    for r in results:
        if r.response is not None:
            summary.input_tokens += r.response.usage.input_tokens or 0
            summary.output_tokens += r.response.usage.output_tokens or 0
            summary.tokens_estimated = summary.tokens_estimated or r.response.usage.estimated
        if r.cost_usd is not None:
            costs.append(r.cost_usd)
        if r.failure_category is not None:
            summary.failure_categories[r.failure_category.value] = summary.failure_categories.get(r.failure_category.value, 0) + 1
    summary.cost_usd = float(sum(costs)) if costs else None
    latencies = [r.response.timing.latency_ms for r in completed if r.response and r.response.timing.latency_ms is not None]
    if latencies:
        summary.latency_ms_mean = float(np.mean(latencies))
        summary.latency_ms_p50 = percentile(latencies, 50)
        summary.latency_ms_p95 = percentile(latencies, 95)
    return summary


def summarize_run(
    spec: RunSpec, results: list[SampleResult], samples: dict[str, EvaluationSample] | None = None
) -> dict[str, ModelSummary]:
    by_model: dict[str, list[SampleResult]] = defaultdict(list)
    for r in results:
        by_model[r.model_name].append(r)
    return {m.name: summarize_model(m.name, spec.task, by_model.get(m.name, []), samples, spec.seed) for m in spec.models}
