"""Asynchronous evaluation runner.

A run is the cross product of models and samples ("cells"). Each cell is executed independently under a
concurrency semaphore; a failing cell never affects another. Completed cells found in the store are
skipped, which implements resume and makes task re-delivery idempotent.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    Dataset,
    EvaluationSample,
    EvaluationTrace,
    FailureCategory,
    GenerationRequest,
    MetricResult,
    MetricStatus,
    ModelConfig,
    RunResult,
    RunSpec,
    RunStatus,
    SampleResult,
    SampleStatus,
    utcnow,
)
from eval_engine.datasets.splits import deterministic_sample
from eval_engine.providers.base import ModelProvider
from eval_engine.providers.redaction import redact
from eval_engine.providers.registry import create_provider
from eval_engine.runners.store import InMemoryRunStore, RunStore, completed_keys
from eval_engine.scorers.aggregation import summarize_run
from eval_engine.scorers.base import ScoreInput, Scorer, ScoringContext, create_scorer
from eval_engine.scorers.judge import JudgeRunner

_NO_RETRY = {
    FailureCategory.AUTH,
    FailureCategory.INVALID_REQUEST,
    FailureCategory.CANCELLED,
    FailureCategory.CONTENT_FILTER,
}

ProviderFactory = Callable[[ModelConfig], ModelProvider]
ProgressCallback = Callable[[int, int, int], None]


class DatasetMismatchError(ValueError):
    """The dataset handed to the runner is not the one the run was configured for."""


class _BudgetTracker:
    def __init__(self, spec: RunSpec) -> None:
        self.max_cost = spec.budget.max_cost_usd
        self.max_tokens = spec.budget.max_total_tokens
        self.cost = 0.0
        self.tokens = 0

    def add(self, result: SampleResult) -> None:
        if result.cost_usd:
            self.cost += result.cost_usd
        if result.response is not None and result.response.usage.total:
            self.tokens += result.response.usage.total

    @property
    def exceeded(self) -> str | None:
        if self.max_cost is not None and self.cost >= self.max_cost:
            return f"cost budget of ${self.max_cost:.4f} reached (spent ${self.cost:.4f})"
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            return f"token budget of {self.max_tokens} reached (used {self.tokens})"
        return None


def select_samples(spec: RunSpec, dataset: Dataset) -> list[EvaluationSample]:
    if spec.sample_limit is not None and spec.sample_limit < len(dataset.samples):
        return deterministic_sample(dataset.samples, spec.sample_limit, seed=spec.seed)
    return list(dataset.samples)


class EvaluationRunner:
    def __init__(
        self,
        *,
        store: RunStore | None = None,
        provider_factory: ProviderFactory | None = None,
        judge: JudgeRunner | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.store: RunStore = store or InMemoryRunStore()
        self._provider_factory = provider_factory or create_provider
        self._judge_override = judge
        self._on_progress = on_progress

    # ------------------------------------------------------------------ public API
    def run_sync(self, spec: RunSpec, dataset: Dataset, cancel: CancellationToken | None = None) -> RunResult:
        return asyncio.run(self.run(spec, dataset, cancel))

    async def run(self, spec: RunSpec, dataset: Dataset, cancel: CancellationToken | None = None) -> RunResult:
        if dataset.fingerprint() != spec.dataset_fingerprint:
            raise DatasetMismatchError(
                "dataset fingerprint does not match the run configuration; refusing to evaluate different data"
            )
        cancel = cancel or CancellationToken()
        started = utcnow()
        self.store.set_status(spec.run_id, RunStatus.RUNNING, started_at=started)

        samples = select_samples(spec, dataset)
        scorers = [create_scorer(s) for s in spec.task.scorers]
        judge = self._judge_override or (JudgeRunner(spec.task.judge) if spec.task.judge else None)
        ctx = ScoringContext(judge=judge, cancel=cancel)

        existing = self.store.load_results(spec.run_id)
        done_keys = completed_keys(existing)
        budget = _BudgetTracker(spec)
        for r in existing:
            if r.status == SampleStatus.COMPLETED:
                budget.add(r)

        providers: dict[str, ModelProvider] = {}
        config_errors: dict[str, str] = {}
        for model in spec.models:
            cfg = model if model.seed is not None else model.model_copy(update={"seed": spec.seed})
            try:
                provider = self._provider_factory(cfg)
                errors = [i for i in provider.validate() if i.level == "error"]
                if errors:
                    config_errors[model.name] = "; ".join(f"{i.field}: {i.message}" for i in errors)
                providers[model.name] = provider
            except Exception as exc:  # unknown provider etc. - isolate to this model
                config_errors[model.name] = f"{type(exc).__name__}: {exc}"

        cells = [(m, s) for m in spec.models for s in samples if (m.name, s.id) not in done_keys]
        total = len(spec.models) * len(samples)
        counters = {"done": len(done_keys), "failed": 0}
        self._progress(spec, counters, total)
        semaphore = asyncio.Semaphore(spec.concurrency)
        lock = asyncio.Lock()

        async def run_cell(model: ModelConfig, sample: EvaluationSample) -> None:
            async with semaphore:
                if cancel.cancelled:
                    result = self._skip(model, sample, SampleStatus.CANCELLED, FailureCategory.CANCELLED, "run cancelled")
                elif (reason := budget.exceeded) is not None:
                    result = self._skip(model, sample, SampleStatus.SKIPPED, FailureCategory.BUDGET_EXCEEDED, reason)
                elif model.name in config_errors:
                    result = self._skip(
                        model, sample, SampleStatus.FAILED, FailureCategory.INVALID_REQUEST, config_errors[model.name]
                    )
                else:
                    try:
                        result = await self._evaluate(spec, model, providers[model.name], sample, scorers, ctx, cancel)
                    except Exception as exc:  # last line of defence: a cell must never take the run down
                        result = self._skip(
                            model, sample, SampleStatus.FAILED, FailureCategory.INTERNAL, f"{type(exc).__name__}: {exc}"
                        )
                async with lock:
                    budget.add(result)
                    await asyncio.to_thread(self.store.save_result, spec.run_id, result)
                    counters["done"] += 1
                    counters["failed"] += result.status == SampleStatus.FAILED
                    self._progress(spec, counters, total)

        try:
            await asyncio.gather(*(run_cell(m, s) for m, s in cells))
        finally:
            for provider in providers.values():
                await provider.aclose()
            if judge is not None and self._judge_override is None:
                await judge.aclose()

        results = self.store.load_results(spec.run_id)
        wanted = {(m.name, s.id) for m in spec.models for s in samples}
        results = [r for r in results if (r.model_name, r.sample_id) in wanted]
        status, reason = self._final_status(results, total, cancel, budget)
        finished = utcnow()
        by_id = {s.id: s for s in samples}
        summaries = summarize_run(spec, results, by_id)
        self.store.set_status(spec.run_id, status, finished_at=finished, status_reason=reason)
        return RunResult(
            spec=spec,
            status=status,
            started_at=started,
            finished_at=finished,
            results=sorted(results, key=lambda r: (r.model_name, r.sample_id)),
            summaries=summaries,
            status_reason=reason,
        )

    # ------------------------------------------------------------------ internals
    def _progress(self, spec: RunSpec, counters: dict[str, int], total: int) -> None:
        self.store.progress(spec.run_id, counters["done"], total, counters["failed"])
        if self._on_progress:
            self._on_progress(counters["done"], total, counters["failed"])

    @staticmethod
    def _skip(
        model: ModelConfig, sample: EvaluationSample, status: SampleStatus, category: FailureCategory, message: str
    ) -> SampleResult:
        trace = EvaluationTrace()
        trace.add("error" if status == SampleStatus.FAILED else "info", category.value, error=message)
        return SampleResult(
            sample_id=sample.id, model_name=model.name, status=status, failure_category=category, error=redact(message), trace=trace
        )

    @staticmethod
    def _final_status(
        results: list[SampleResult], total: int, cancel: CancellationToken, budget: _BudgetTracker
    ) -> tuple[RunStatus, str | None]:
        completed = sum(r.status == SampleStatus.COMPLETED for r in results)
        if cancel.cancelled and completed < total:
            return RunStatus.CANCELLED, f"cancelled after {completed}/{total} cells"
        if total == 0:
            return RunStatus.FAILED, "dataset has no samples"
        if completed == total:
            return RunStatus.COMPLETED, None
        if completed == 0:
            return RunStatus.FAILED, "no cell completed successfully"
        reason = budget.exceeded or f"{total - completed} of {total} cells did not complete"
        return RunStatus.PARTIALLY_COMPLETED, reason

    async def _evaluate(
        self,
        spec: RunSpec,
        model: ModelConfig,
        provider: ModelProvider,
        sample: EvaluationSample,
        scorers: list[Scorer],
        ctx: ScoringContext,
        cancel: CancellationToken,
    ) -> SampleResult:
        trace = EvaluationTrace()
        prompt = spec.task.render_prompt(sample)
        trace.add("prompt", "rendered_prompt", payload={"prompt": prompt[:20_000], "system": model.system_prompt})
        metadata: dict[str, Any] = {}
        if provider.capabilities().is_mock:
            # Mock-only side channel so the offline demo can produce outputs of controlled quality.
            metadata = {
                "reference": sample.expected_output,
                "distractors": sample.metadata.get("distractors"),
                "sample_id": sample.id,
                "sample_metadata": sample.metadata,
            }
        request = GenerationRequest.from_prompt(prompt, **metadata)
        if sample.metadata.get("schema") and model.structured_output:
            request.response_schema = sample.metadata["schema"]

        attempts = 0
        response = None
        while True:
            attempts += 1
            t0 = time.perf_counter()
            response = await provider.generate(request, cancel)
            trace.add(
                "model_call",
                model.model_id,
                duration_ms=(time.perf_counter() - t0) * 1000,
                payload={
                    "attempt": attempts,
                    "provider_attempts": response.attempts,
                    "finish_reason": response.finish_reason,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "tokens_estimated": response.usage.estimated,
                    "request_id": response.request_id,
                    "output": response.output_text[:20_000],
                    "tool_calls": [tc.model_dump() for tc in response.tool_calls],
                },
                error=response.error.message if response.error else None,
            )
            if response.ok or attempts > spec.max_sample_retries:
                break
            assert response.error is not None
            if response.error.category in _NO_RETRY or cancel.cancelled:
                break
            trace.add("retry", "sample_retry", payload={"after_attempt": attempts, "category": response.error.category.value})

        cost = model.pricing.cost(response.usage.input_tokens, response.usage.output_tokens)
        if not response.ok:
            assert response.error is not None
            cancelled = response.error.category == FailureCategory.CANCELLED
            return SampleResult(
                sample_id=sample.id,
                model_name=model.name,
                status=SampleStatus.CANCELLED if cancelled else SampleStatus.FAILED,
                prompt=prompt,
                response=response,
                trace=trace,
                failure_category=response.error.category,
                error=response.error.message,
                attempts=attempts,
            )

        metrics: list[MetricResult] = []
        score_input = ScoreInput(
            sample=sample, output_text=response.output_text, structured_output=response.structured_output, response=response
        )
        for scorer in scorers:
            t0 = time.perf_counter()
            try:
                metric = await scorer.score(score_input, ctx)
            except Exception as exc:  # a broken scorer is a FAILED metric, not a zero
                metric = MetricResult.failed(scorer.key, f"{type(exc).__name__}: {exc}", scorer.kind)
                metric.normalized, metric.higher_is_better = scorer.normalized, scorer.higher_is_better
            metrics.append(metric)
            trace.add(
                "scorer",
                scorer.key,
                duration_ms=(time.perf_counter() - t0) * 1000,
                payload={"status": metric.status.value, "value": metric.value, "kind": metric.kind.value},
                error=metric.details.get("error") if metric.status == MetricStatus.FAILED else None,
            )

        primary = next((m for m in metrics if m.metric == spec.task.primary), None)
        passed: bool | None = None
        if primary is not None and primary.status == MetricStatus.OK and primary.value is not None:
            if primary.passed is not None:
                passed = primary.passed
            elif primary.normalized and primary.higher_is_better:
                passed = primary.value >= spec.task.pass_threshold
        return SampleResult(
            sample_id=sample.id,
            model_name=model.name,
            status=SampleStatus.COMPLETED,
            prompt=prompt,
            response=response,
            metrics=metrics,
            trace=trace,
            cost_usd=cost,
            attempts=attempts,
            passed=passed,
        )
