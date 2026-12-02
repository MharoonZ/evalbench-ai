"""Experiment runner, sweeps and comparison tables."""

from __future__ import annotations

import asyncio
import itertools
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import MetricStatus
from eval_engine.providers.base import ModelProvider
from eval_engine.providers.redaction import redact
from eval_engine.providers.registry import create_provider
from eval_engine.rag.attribution import attribute_failure
from eval_engine.rag.embeddings import Embedder, create_embedder
from eval_engine.rag.generation import assemble_context, generate_answer, is_abstention, parse_citations
from eval_engine.rag.metrics import (
    GENERATION_METRICS,
    JUDGE_METRICS,
    LOWER_IS_BETTER,
    RETRIEVAL_METRICS,
    cited_relevant_documents,
    judge_generation_metrics,
    judge_relevance,
    lexical_generation_metrics,
    retrieval_metrics,
)
from eval_engine.rag.retrieval import InMemoryIndex, Retriever
from eval_engine.rag.types import (
    Document,
    ExperimentConfig,
    ExperimentResult,
    ExperimentSummary,
    MetricSummary,
    QueryResult,
    RagQuestion,
)
from eval_engine.scorers.judge import JudgeRunner
from eval_engine.stats import PairedComparison, bootstrap_ci, paired_bootstrap

MAX_SWEEP_SIZE = 64
ResultCallback = Callable[[QueryResult], Awaitable[None] | None]


async def answer_question(
    question: RagQuestion,
    config: ExperimentConfig,
    retriever: Retriever,
    document_texts: Mapping[str, str],
    *,
    provider: ModelProvider | None = None,
    judge: JudgeRunner | None = None,
    cancel: CancellationToken | None = None,
) -> QueryResult:
    """Run the whole pipeline for one question. Never raises for pipeline failures: they are recorded in
    ``QueryResult.error`` and the affected metrics stay unmeasured."""
    result = QueryResult(
        question_id=question.id,
        question=question.question,
        expected_answer=question.expected_answer,
        answerable=question.answerable,
        relevant_doc_ids=question.relevant_doc_ids,
    )
    try:
        retrieved = await asyncio.to_thread(retriever.retrieve, question.question)
    except Exception as exc:  # embedding API errors, dimension mismatches ... - one question, not the run
        result.error = redact(f"retrieval failed: {type(exc).__name__}: {exc}")[:2000]
        result.diagnosis = "Not classified: retrieval raised an error."
        return result
    judgement = judge_relevance(question, retrieved, document_texts, config.relevance_level)
    if judgement is not None:
        result.relevance_level = judgement.level
        for chunk, units in zip(retrieved, judgement.chunk_units, strict=True):
            chunk.is_relevant = bool(units)
    result.context = assemble_context(retrieved, config.context)
    result.retrieved = retrieved
    result.retrieval_metrics = retrieval_metrics(judgement, config.retrieval.top_k)
    if provider is None:
        result.diagnosis = "Not classified: retrieval-only experiment (no generator configured)."
        return result

    context_chunks = [c for c in retrieved if c.in_context]
    response = await generate_answer(provider, question.question, context_chunks, cancel)
    result.latency_ms = response.timing.latency_ms
    result.input_tokens, result.output_tokens = response.usage.input_tokens, response.usage.output_tokens
    if not response.ok:
        assert response.error is not None
        result.error = f"generation failed: {response.error.category.value}: {response.error.message}"[:2000]
        result.diagnosis = "Not classified: the generator returned an error, so there is no answer to evaluate."
        return result
    answer = response.output_text.strip()
    result.answer = answer
    result.abstained = is_abstention(answer)
    result.citations = parse_citations(answer, context_chunks)
    metrics = lexical_generation_metrics(question, answer, context_chunks, support_threshold=config.support_threshold)
    cited = cited_relevant_documents(result.citations, question.relevant_doc_ids)
    if cited is not None:
        metrics["citation_correctness"].details["cites_relevant_document"] = cited
    if judge is not None:
        metrics.update(await judge_generation_metrics(judge, question, answer, context_chunks, cancel))
    result.generation_metrics = metrics
    attribution = attribute_failure(
        question,
        metrics["answer_correctness"],
        judgement,
        retrieved,
        correctness_threshold=config.correctness_threshold,
        abstained=result.abstained,
        index_chunks=retriever.chunks.values(),
    )
    result.correct, result.failure_stage, result.diagnosis = attribution.correct, attribution.stage, attribution.diagnosis
    if judgement is not None and judgement.note:
        result.diagnosis = f"{result.diagnosis} (Note: {judgement.note}.)"
    return result


async def evaluate_questions(
    config: ExperimentConfig,
    questions: Sequence[RagQuestion],
    retriever: Retriever,
    document_texts: Mapping[str, str],
    *,
    provider: ModelProvider | None = None,
    judge: JudgeRunner | None = None,
    cancel: CancellationToken | None = None,
    on_result: ResultCallback | None = None,
) -> list[QueryResult]:
    """Evaluate questions with bounded concurrency; results come back in question order. Questions not
    started before cancellation are simply absent from the returned list."""
    semaphore = asyncio.Semaphore(config.concurrency)

    async def one(question: RagQuestion) -> QueryResult | None:
        async with semaphore:
            if cancel is not None and cancel.cancelled:
                return None
            result = await answer_question(question, config, retriever, document_texts, provider=provider, judge=judge, cancel=cancel)
            if on_result is not None:
                maybe = on_result(result)
                if maybe is not None:
                    await maybe
            return result

    done = await asyncio.gather(*(one(q) for q in questions))
    return [r for r in done if r is not None]


def _summary(metric: str, values: list[float], n_total: int, seed: int, kind: str = "deterministic") -> MetricSummary:
    boot = bootstrap_ci(values, seed=seed)
    return MetricSummary(
        metric=metric,
        kind=kind,
        higher_is_better=metric not in LOWER_IS_BETTER,
        mean=boot.estimate,
        ci_low=boot.ci_low,
        ci_high=boot.ci_high,
        n=boot.n,
        n_not_measured=n_total - boot.n,
    )


def summarize_results(
    config: ExperimentConfig,
    results: Sequence[QueryResult],
    *,
    n_chunks: int = 0,
    n_documents: int = 0,
    embedder: Embedder | None = None,
) -> ExperimentSummary:
    """Aggregate per-question results: means with 95 % percentile-bootstrap confidence intervals
    (resampling questions, seeded by ``config.seed``).

    Each mean is over the questions where that metric was *measured*; ``n`` and ``n_not_measured`` say how
    many that is. Errored questions never enter a mean as 0.
    """
    total = len(results)
    summary = ExperimentSummary(
        n_questions=total,
        n_answerable=sum(r.answerable for r in results),
        n_errors=sum(r.error is not None for r in results),
        k=config.retrieval.top_k,
        n_chunks=n_chunks,
        n_documents=n_documents,
        embedding_label=config.embedding.label,
        embedding_note=embedder.note if embedder is not None else "",
        is_mock=config.generator is not None and config.generator.provider == "mock",
    )
    for metric in RETRIEVAL_METRICS:
        values = [v for r in results if (v := r.retrieval_metrics.get(metric)) is not None]
        summary.retrieval[metric] = _summary(metric, values, total, config.seed)
    if config.generator is not None:
        keys = [*GENERATION_METRICS, *(JUDGE_METRICS if config.judge is not None else ())]
        for metric in keys:
            values = [
                m.value
                for r in results
                if (m := r.generation_metrics.get(metric)) is not None and m.status == MetricStatus.OK and m.value is not None
            ]
            summary.generation[metric] = _summary(metric, values, total, config.seed, "model_based" if metric in JUDGE_METRICS else "deterministic")
        judged = [r for r in results if r.correct is not None]
        summary.n_correct = sum(bool(r.correct) for r in judged)
        summary.accuracy = summary.n_correct / len(judged) if judged else None
        stages: Counter[str] = Counter()
        for r in results:
            stages["error" if r.error is not None else r.failure_stage or "unclassified"] += 1
        summary.failure_stages = {k: stages.get(k, 0) for k in ("none", "retrieval", "context", "generation", "unclassified", "error")}
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    summary.latency_ms_mean = sum(latencies) / len(latencies) if latencies else None
    return summary


def result_status(results: Sequence[QueryResult], n_expected: int, cancelled: bool = False) -> tuple[str, str | None]:
    """COMPLETED / PARTIALLY_COMPLETED / FAILED / CANCELLED with a human-readable reason."""
    errors = sum(r.error is not None for r in results)
    if cancelled:
        return "CANCELLED", f"cancelled after {len(results)} of {n_expected} questions"
    if results and errors == len(results):
        return "FAILED", f"all {errors} questions failed; first error: {results[0].error}"
    if errors:
        return "PARTIALLY_COMPLETED", f"{errors} of {len(results)} questions failed and are excluded from the metrics"
    return "COMPLETED", None


async def arun_experiment(
    config: ExperimentConfig,
    documents: Sequence[Document],
    questions: Sequence[RagQuestion],
    *,
    index: InMemoryIndex | None = None,
    provider: ModelProvider | None = None,
    cancel: CancellationToken | None = None,
    on_result: ResultCallback | None = None,
) -> ExperimentResult:
    """Run one configuration fully in memory.

    ``index`` lets sweeps reuse an index across configurations that share chunking and embedding;
    ``provider`` lets callers inject a generator (tests). Configuration problems that prevent the whole
    experiment (e.g. an unavailable embedding model) raise; per-question failures do not.
    """
    if index is None:
        index = InMemoryIndex.build(documents, config.chunking, create_embedder(config.embedding))
    retriever = index.retriever(config.retrieval)
    own_provider = provider is None and config.generator is not None
    if own_provider:
        assert config.generator is not None
        provider = create_provider(config.generator)
    judge = JudgeRunner(config.judge) if config.judge is not None and config.generator is not None else None
    texts = {d.doc_key: d.text for d in documents}
    try:
        results = await evaluate_questions(config, questions, retriever, texts, provider=provider, judge=judge, cancel=cancel, on_result=on_result)
    finally:
        if own_provider and provider is not None:
            await provider.aclose()
        if judge is not None:
            await judge.aclose()
    status, reason = result_status(results, len(questions), cancelled=bool(cancel and cancel.cancelled))
    summary = summarize_results(config, results, n_chunks=len(index.chunks), n_documents=len(documents), embedder=index.embedder)
    return ExperimentResult(config=config, config_hash=config.config_hash(), status=status, results=results, summary=summary, status_reason=reason)


def run_experiment(config: ExperimentConfig, documents: Sequence[Document], questions: Sequence[RagQuestion], **kwargs: Any) -> ExperimentResult:
    """Synchronous wrapper around :func:`arun_experiment` (do not call from a running event loop)."""
    return asyncio.run(arun_experiment(config, documents, questions, **kwargs))


# --------------------------------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------------------------------


class SweepError(ValueError):
    pass


def _set_path(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node = target
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            raise SweepError(f"sweep parameter '{path}': '{part}' is not a configuration section")
        node = child
    node[parts[-1]] = value


def _short(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("model") or value.get("model_id") or "…")
    return str(value)


def expand_sweep(base: ExperimentConfig, grid: Mapping[str, Sequence[Any]]) -> list[ExperimentConfig]:
    """Cartesian product of ``grid`` applied to ``base``.

    Keys are dotted paths into the configuration, e.g. ``chunking.chunk_size``, ``chunking.chunk_overlap``,
    ``embedding.model``, ``retrieval.strategy``, ``retrieval.top_k``, ``retrieval.reranker`` or
    ``generator`` (a list of whole model configurations). Every combination is validated; an invalid one
    (say, overlap >= size) fails the whole sweep with a message naming the combination.
    """
    if not grid:
        return [base]
    for key, values in grid.items():
        if not isinstance(values, list | tuple) or len(values) == 0:
            raise SweepError(f"sweep parameter '{key}' needs a non-empty list of values")
    size = 1
    for values in grid.values():
        size *= len(values)
    if size > MAX_SWEEP_SIZE:
        raise SweepError(f"the sweep has {size} configurations; the maximum is {MAX_SWEEP_SIZE}")
    keys = list(grid)
    configs: list[ExperimentConfig] = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        payload = base.model_dump(mode="json")
        for key, value in zip(keys, combo, strict=True):
            _set_path(payload, key, value)
        label = ", ".join(f"{k.split('.')[-1]}={_short(v)}" for k, v in zip(keys, combo, strict=True))
        payload["name"] = f"{base.name} | {label}" if base.name else label
        try:
            configs.append(ExperimentConfig.model_validate(payload))
        except ValidationError as exc:
            first = exc.errors()[0]
            raise SweepError(f"invalid sweep combination ({label}): {'.'.join(map(str, first['loc']))}: {first['msg']}") from exc
    return configs


async def arun_sweep(
    base: ExperimentConfig,
    grid: Mapping[str, Sequence[Any]],
    documents: Sequence[Document],
    questions: Sequence[RagQuestion],
    *,
    cancel: CancellationToken | None = None,
) -> list[ExperimentResult]:
    """Run every configuration of a sweep, building each distinct (chunking, embedding) index once."""
    indexes: dict[tuple[str, str], InMemoryIndex] = {}
    out: list[ExperimentResult] = []
    for config in expand_sweep(base, grid):
        key = (config.chunking.config_hash(), config.embedding.label)
        if key not in indexes:
            indexes[key] = InMemoryIndex.build(documents, config.chunking, create_embedder(config.embedding))
        out.append(await arun_experiment(config, documents, questions, index=indexes[key], cancel=cancel))
    return out


def run_sweep(base: ExperimentConfig, grid: Mapping[str, Sequence[Any]], documents: Sequence[Document], questions: Sequence[RagQuestion]) -> list[ExperimentResult]:
    return asyncio.run(arun_sweep(base, grid, documents, questions))


# --------------------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------------------


class ComparisonInput(BaseModel):
    """What the comparison needs from one experiment (built from engine results or from stored rows)."""

    experiment_id: str
    name: str = ""
    status: str = "COMPLETED"
    config: ExperimentConfig
    summary: ExperimentSummary
    per_question: dict[str, dict[str, float | None]] = Field(default_factory=dict, description="question id -> metric -> value")

    @classmethod
    def from_result(cls, result: ExperimentResult, experiment_id: str | None = None) -> ComparisonInput:
        return cls(
            experiment_id=experiment_id or result.config_hash,
            name=result.config.name,
            status=result.status,
            config=result.config,
            summary=result.summary,
            per_question={r.question_id: question_metric_values(r) for r in result.results},
        )


def question_metric_values(result: QueryResult) -> dict[str, float | None]:
    """Flat ``metric -> value`` view of one question (``None`` = not measured)."""
    if result.error is not None and not result.retrieval_metrics:
        return {}
    values: dict[str, float | None] = dict(result.retrieval_metrics)
    for key, metric in result.generation_metrics.items():
        values[key] = metric.value if metric.status == MetricStatus.OK else None
    return values


class ComparisonRow(BaseModel):
    experiment_id: str
    name: str
    status: str
    config_hash: str
    params: dict[str, Any] = Field(default_factory=dict, description="Values of the parameters that differ between the experiments")
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    accuracy: float | None = None
    n_questions: int = 0
    n_errors: int = 0
    failure_stages: dict[str, int] = Field(default_factory=dict)
    is_mock: bool = False
    vs_baseline: dict[str, PairedComparison] = Field(default_factory=dict, description="Paired bootstrap of (this - baseline) per metric on shared questions")


class SweepComparison(BaseModel):
    varied: list[str] = Field(default_factory=list, description="Dotted config paths that differ between the experiments")
    metrics: list[str] = Field(default_factory=list)
    baseline_id: str | None = None
    rows: list[ComparisonRow] = Field(default_factory=list)
    best: dict[str, str | None] = Field(default_factory=dict, description="metric -> experiment id with the best mean (ties: first)")
    notes: list[str] = Field(default_factory=list)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
        return out
    return {prefix: value if not isinstance(value, list) else repr(value)}


def compare_experiments(inputs: Sequence[ComparisonInput], *, seed: int = 0) -> SweepComparison:
    """Comparison table for a sweep. The first experiment is the baseline for the paired deltas.

    Paired deltas use only questions measured in both experiments; with the ~25 questions of the bundled
    benchmark the intervals are wide, and several configurations are compared without multiple-comparison
    correction - treat "best" as a lead to verify, not a result.
    """
    if not inputs:
        return SweepComparison()
    flats = [_flatten(i.config.model_dump(mode="json", exclude={"name", "concurrency"})) for i in inputs]
    keys = sorted({k for f in flats for k in f})
    varied = [k for k in keys if len({repr(f.get(k)) for f in flats}) > 1]
    metric_names = list(dict.fromkeys(m for i in inputs for m in [*i.summary.retrieval, *i.summary.generation]))
    baseline = inputs[0]
    rows: list[ComparisonRow] = []
    for item, flat in zip(inputs, flats, strict=True):
        row = ComparisonRow(
            experiment_id=item.experiment_id,
            name=item.name,
            status=item.status,
            config_hash=item.config.config_hash(),
            params={k: flat.get(k) for k in varied},
            metrics={**item.summary.retrieval, **item.summary.generation},
            accuracy=item.summary.accuracy,
            n_questions=item.summary.n_questions,
            n_errors=item.summary.n_errors,
            failure_stages=item.summary.failure_stages,
            is_mock=item.summary.is_mock,
        )
        if item is not baseline:
            for metric in metric_names:
                pairs = [
                    (a, b)
                    for qid, base_values in baseline.per_question.items()
                    if (a := base_values.get(metric)) is not None and (b := item.per_question.get(qid, {}).get(metric)) is not None
                ]
                if pairs:
                    row.vs_baseline[metric] = paired_bootstrap([p[0] for p in pairs], [p[1] for p in pairs], seed=seed)
        rows.append(row)
    best: dict[str, str | None] = {}
    for metric in metric_names:
        scored = [(r.metrics[metric].mean, r.experiment_id) for r in rows if metric in r.metrics and r.metrics[metric].mean is not None]
        if not scored:
            best[metric] = None
            continue
        pick = min if metric in LOWER_IS_BETTER else max
        target = pick(s[0] for s in scored)  # type: ignore[type-var]
        best[metric] = next(s[1] for s in scored if s[0] == target)
    notes = [
        "Means are over questions where the metric was measured; see n / n_not_measured per cell.",
        "Confidence intervals are 95% percentile bootstrap intervals over questions.",
        "vs_baseline is a paired bootstrap against the first experiment, without multiple-comparison correction.",
    ]
    if any(r.is_mock for r in rows):
        notes.append("Answers were produced by the deterministic mock generator (synthetic), not by a language model.")
    return SweepComparison(varied=varied, metrics=metric_names, baseline_id=baseline.experiment_id, rows=rows, best=best, notes=notes)
