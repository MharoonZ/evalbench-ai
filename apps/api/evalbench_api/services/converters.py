"""Conversions between ORM rows and engine models."""

from __future__ import annotations

from typing import Any

from eval_engine.core.types import (
    ErrorDetail,
    EvaluationSample,
    FailureCategory,
    MetricKind,
    MetricResult,
    MetricStatus,
    ModelConfig,
    ModelResponse,
    SampleResult,
    SampleStatus,
    Timing,
    TokenUsage,
    ToolCall,
)
from evalbench_api.models import DatasetSample, MetricResultRow, ModelConfigRow, SampleResultRow

PARAM_FIELDS = (
    "temperature", "top_p", "max_output_tokens", "timeout_s", "retry", "seed", "system_prompt",
    "structured_output", "streaming", "context_window", "pricing", "extra",
)  # fmt: skip


def model_row_to_config(row: ModelConfigRow) -> ModelConfig:
    return ModelConfig(
        name=row.name,
        provider=row.provider,
        model_id=row.model_identifier,
        revision=row.revision,
        base_url=row.endpoint_url,
        api_key_env=row.api_key_env,
        **{k: v for k, v in (row.params or {}).items() if k in PARAM_FIELDS},
    )


def config_to_row_fields(cfg: ModelConfig) -> dict[str, Any]:
    dumped = cfg.model_dump(mode="json")
    return {
        "name": cfg.name,
        "provider": cfg.provider,
        "model_identifier": cfg.model_id,
        "revision": cfg.revision,
        "endpoint_url": cfg.base_url,
        "api_key_env": cfg.api_key_env,
        "params": {k: dumped[k] for k in PARAM_FIELDS},
        "config_checksum": cfg.checksum(),
    }


def sample_row_to_engine(row: DatasetSample) -> EvaluationSample:
    return EvaluationSample(
        id=row.sample_key,
        input=row.input,
        expected_output=row.expected_output,
        context_documents=list(row.context_documents or []),
        ground_truth_evidence=list(row.ground_truth_evidence or []),
        category=row.category,
        difficulty=row.difficulty,
        tags=list(row.tags or []),
        metadata=dict(row.meta or {}),
        rubric=row.rubric,
        expected_tool_behavior=row.expected_tool_behavior,
        split=row.split,
    )


def engine_sample_to_row(sample: EvaluationSample, position: int) -> DatasetSample:
    return DatasetSample(
        sample_key=sample.id,
        position=position,
        input=sample.input,
        expected_output=sample.expected_output,
        context_documents=sample.context_documents,
        ground_truth_evidence=sample.ground_truth_evidence,
        category=sample.category,
        difficulty=sample.difficulty,
        tags=sample.tags,
        meta=sample.metadata,
        rubric=sample.rubric,
        expected_tool_behavior=sample.expected_tool_behavior,
        split=sample.split,
        content_hash=sample.content_hash(),
    )


def metric_row_to_engine(row: MetricResultRow) -> MetricResult:
    details = dict(row.details or {})
    return MetricResult(
        metric=row.metric_key,
        status=MetricStatus(row.status),
        value=row.value,
        passed=row.passed,
        kind=MetricKind(details.pop("_kind", "deterministic")),
        normalized=bool(details.pop("_normalized", True)),
        higher_is_better=bool(details.pop("_higher_is_better", True)),
        details=details,
    )


def result_row_to_engine(row: SampleResultRow, label: str, metrics: list[MetricResultRow]) -> SampleResult:
    error = None
    if row.failure_category and row.status != "COMPLETED":
        error = ErrorDetail(category=FailureCategory(row.failure_category), message=row.error or "")
    response = None
    if row.output_text is not None or row.latency_ms is not None or row.input_tokens is not None:
        response = ModelResponse(
            output_text=row.output_text or "",
            structured_output=row.structured_output,
            usage=TokenUsage(input_tokens=row.input_tokens, output_tokens=row.output_tokens, estimated=row.tokens_estimated),
            timing=Timing(started_at=row.created_at, latency_ms=row.latency_ms, ttft_ms=row.ttft_ms),
            finish_reason=row.finish_reason,
            tool_calls=[ToolCall.model_validate(tc) for tc in (row.tool_calls or [])],
            error=error,
            request_id=row.request_id,
        )
    return SampleResult(
        sample_id=row.sample_key,
        model_name=label,
        status=SampleStatus(row.status),
        prompt=row.prompt,
        response=response,
        metrics=[metric_row_to_engine(m) for m in metrics],
        failure_category=FailureCategory(row.failure_category) if row.failure_category else None,
        error=row.error,
        cost_usd=row.cost_usd,
        attempts=row.attempts,
        passed=row.passed,
    )
