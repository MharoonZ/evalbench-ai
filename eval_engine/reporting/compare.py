"""Model-vs-model and run-vs-baseline comparisons, plus regression gates for CI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from eval_engine.core.types import MetricStatus, RunResult, SampleResult, SampleStatus
from eval_engine.stats.inference import PairedComparison, mcnemar_test, paired_bootstrap


class MetricComparison(BaseModel):
    metric: str
    higher_is_better: bool = True
    comparison: PairedComparison
    mcnemar: dict[str, Any] | None = None
    verdict: str = Field("", description="'b_better', 'a_better' or 'no_significant_difference'")


class SampleDiff(BaseModel):
    sample_id: str
    status_a: str | None = None
    status_b: str | None = None
    output_a: str | None = None
    output_b: str | None = None
    values: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    outcome: str = ""  # both_pass | both_fail | only_a | only_b | incomparable


class ModelComparison(BaseModel):
    label_a: str
    label_b: str
    n_common: int
    n_only_a: int = 0
    n_only_b: int = 0
    metrics: list[MetricComparison] = Field(default_factory=list)
    outcomes: dict[str, int] = Field(default_factory=dict)
    samples: list[SampleDiff] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _ok_value(result: SampleResult, metric: str) -> float | None:
    if result.status != SampleStatus.COMPLETED:
        return None
    m = result.metric(metric)
    if m is None or m.status != MetricStatus.OK:
        return None
    return m.value


def compare_results(
    results_a: list[SampleResult],
    results_b: list[SampleResult],
    metrics: list[str],
    *,
    label_a: str = "A",
    label_b: str = "B",
    seed: int = 0,
    include_samples: bool = True,
) -> ModelComparison:
    """Paired comparison on the samples both sides evaluated. Cells that failed on either side are
    excluded from the paired statistics (and counted), never treated as zero."""
    a = {r.sample_id: r for r in results_a}
    b = {r.sample_id: r for r in results_b}
    common = sorted(set(a) & set(b))
    out = ModelComparison(
        label_a=label_a, label_b=label_b, n_common=len(common), n_only_a=len(set(a) - set(b)), n_only_b=len(set(b) - set(a))
    )
    for metric in metrics:
        pairs = [(va, vb) for sid in common if (va := _ok_value(a[sid], metric)) is not None and (vb := _ok_value(b[sid], metric)) is not None]
        if not pairs:
            out.notes.append(f"{metric}: no samples with valid results on both sides")
            continue
        xa, xb = [p[0] for p in pairs], [p[1] for p in pairs]
        ref = next((m for sid in common if (m := a[sid].metric(metric)) is not None), None)
        hib = ref.higher_is_better if ref else True
        cmp = paired_bootstrap(xa, xb, seed=seed)
        mc = None
        if all(v in (0.0, 1.0) for v in xa + xb):
            mc = mcnemar_test([v == 1.0 for v in xa], [v == 1.0 for v in xb])
        verdict = "no_significant_difference"
        if cmp.significant and cmp.mean_delta is not None:
            b_improved = (cmp.mean_delta > 0) == hib
            verdict = "b_better" if b_improved else "a_better"
        out.metrics.append(MetricComparison(metric=metric, higher_is_better=hib, comparison=cmp, mcnemar=mc, verdict=verdict))
        if len(pairs) < len(common):
            out.notes.append(f"{metric}: {len(common) - len(pairs)} common samples excluded (failed or unscored on one side)")

    for sid in common:
        ra, rb = a[sid], b[sid]
        if ra.passed is None or rb.passed is None:
            outcome = "incomparable"
        elif ra.passed and rb.passed:
            outcome = "both_pass"
        elif not ra.passed and not rb.passed:
            outcome = "both_fail"
        else:
            outcome = "only_a" if ra.passed else "only_b"
        out.outcomes[outcome] = out.outcomes.get(outcome, 0) + 1
        if include_samples:
            out.samples.append(
                SampleDiff(
                    sample_id=sid,
                    status_a=ra.status.value,
                    status_b=rb.status.value,
                    output_a=ra.response.output_text if ra.response else None,
                    output_b=rb.response.output_text if rb.response else None,
                    values={m: (_ok_value(ra, m), _ok_value(rb, m)) for m in metrics},
                    outcome=outcome,
                )
            )
    return out


def compare_models(run: RunResult, model_a: str, model_b: str, **kw: Any) -> ModelComparison:
    names = {m.name for m in run.spec.models}
    for name in (model_a, model_b):
        if name not in names:
            raise KeyError(f"model '{name}' is not part of run {run.spec.run_id}")
    metrics = [s.key for s in run.spec.task.scorers]
    return compare_results(
        [r for r in run.results if r.model_name == model_a],
        [r for r in run.results if r.model_name == model_b],
        metrics,
        label_a=model_a,
        label_b=model_b,
        seed=run.spec.seed,
        **kw,
    )


def compare_runs(baseline: RunResult, candidate: RunResult, model: str | None = None, **kw: Any) -> ModelComparison:
    """Compare the same model (default: each run's first model) between a baseline and a candidate run."""
    model_a = model or baseline.spec.models[0].name
    model_b = model or candidate.spec.models[0].name
    metrics = [s.key for s in candidate.spec.task.scorers if s.key in {x.key for x in baseline.spec.task.scorers}]
    cmp = compare_results(
        [r for r in baseline.results if r.model_name == model_a],
        [r for r in candidate.results if r.model_name == model_b],
        metrics,
        label_a=f"{baseline.spec.run_id[:8]}:{model_a}",
        label_b=f"{candidate.spec.run_id[:8]}:{model_b}",
        seed=candidate.spec.seed,
        **kw,
    )
    if baseline.spec.dataset_fingerprint != candidate.spec.dataset_fingerprint:
        cmp.notes.append("WARNING: the runs used different dataset versions; only overlapping sample ids are compared")
    return cmp


class RegressionThreshold(BaseModel):
    metric: str
    max_drop: float | None = Field(None, ge=0, description="largest tolerated worsening versus the baseline (absolute)")
    min_value: float | None = Field(None, description="absolute floor (ceiling for lower-is-better metrics)")


class RegressionViolation(BaseModel):
    metric: str
    rule: str
    baseline: float | None
    candidate: float | None
    limit: float
    message: str


class RegressionReport(BaseModel):
    passed: bool
    violations: list[RegressionViolation] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


def check_regressions(comparison: ModelComparison, thresholds: list[RegressionThreshold]) -> RegressionReport:
    by_metric = {m.metric: m for m in comparison.metrics}
    report = RegressionReport(passed=True)
    for th in thresholds:
        mc = by_metric.get(th.metric)
        if mc is None or mc.comparison.mean_a is None or mc.comparison.mean_b is None:
            # A gate that cannot be evaluated must fail closed: missing data is not a pass.
            report.passed = False
            report.skipped.append(th.metric)
            report.violations.append(
                RegressionViolation(metric=th.metric, rule="no_data", baseline=None, candidate=None, limit=0.0, message=f"{th.metric}: no comparable results; gate cannot be evaluated")
            )
            continue
        report.checked.append(th.metric)
        base, cand = mc.comparison.mean_a, mc.comparison.mean_b
        worsening = (base - cand) if mc.higher_is_better else (cand - base)
        if th.max_drop is not None and worsening > th.max_drop + 1e-12:
            report.violations.append(
                RegressionViolation(
                    metric=th.metric, rule="max_drop", baseline=base, candidate=cand, limit=th.max_drop,
                    message=f"{th.metric} worsened by {worsening:.4f} (allowed {th.max_drop:.4f}): {base:.4f} -> {cand:.4f}",
                )  # fmt: skip
            )
        if th.min_value is not None:
            bad = cand < th.min_value if mc.higher_is_better else cand > th.min_value
            if bad:
                report.violations.append(
                    RegressionViolation(
                        metric=th.metric, rule="min_value", baseline=base, candidate=cand, limit=th.min_value,
                        message=f"{th.metric} = {cand:.4f} violates the required {'minimum' if mc.higher_is_better else 'maximum'} of {th.min_value:.4f}",
                    )  # fmt: skip
                )
    report.passed = not report.violations
    return report
