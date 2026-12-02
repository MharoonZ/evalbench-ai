"""Core data model of the evaluation engine.

Everything here is plain pydantic so it can be serialized into run snapshots, reports and API payloads
without knowing anything about the database or the web application.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_json(value: Any) -> str:
    """Canonical serialization used for every checksum in the platform.

    Sorted keys, no insignificant whitespace, NFC-normalized unicode, non-ASCII preserved.
    """

    def _norm(v: Any) -> Any:
        if isinstance(v, str):
            return unicodedata.normalize("NFC", v)
        if isinstance(v, dict):
            return {str(k): _norm(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [_norm(x) for x in v]
        if isinstance(v, BaseModel):
            return _norm(v.model_dump(mode="json"))
        if isinstance(v, datetime):
            return v.isoformat()
        if isinstance(v, uuid.UUID):
            return str(v)
        return v

    return json.dumps(_norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


def checksum(value: Any) -> str:
    return sha256_hex(canonical_json(value))


# --------------------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------------------


class RunStatus(StrEnum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def is_terminal(self) -> bool:
        return self in {
            RunStatus.COMPLETED,
            RunStatus.PARTIALLY_COMPLETED,
            RunStatus.FAILED,
            RunStatus.CANCELLED,
        }


ALLOWED_TRANSITIONS: dict[RunStatus, set[RunStatus]] = {
    RunStatus.PENDING: {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.CANCELLED, RunStatus.FAILED},
    RunStatus.QUEUED: {RunStatus.RUNNING, RunStatus.CANCELLED, RunStatus.FAILED},
    RunStatus.RUNNING: {
        RunStatus.COMPLETED,
        RunStatus.PARTIALLY_COMPLETED,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
        RunStatus.QUEUED,  # worker lost / interrupted -> re-queued for resume
    },
    RunStatus.COMPLETED: set(),
    RunStatus.PARTIALLY_COMPLETED: {RunStatus.QUEUED},
    RunStatus.FAILED: {RunStatus.QUEUED},
    RunStatus.CANCELLED: {RunStatus.QUEUED},
}


class InvalidTransition(ValueError):
    pass


def assert_transition(current: RunStatus | str, new: RunStatus | str) -> None:
    cur, nxt = RunStatus(current), RunStatus(new)
    if cur == nxt:
        return
    if nxt not in ALLOWED_TRANSITIONS[cur]:
        raise InvalidTransition(f"illegal run state transition {cur.value} -> {nxt.value}")


class SampleStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SKIPPED = "SKIPPED"  # not attempted (budget exhausted)


class MetricStatus(StrEnum):
    OK = "OK"
    FAILED = "FAILED"
    UNSUPPORTED = "UNSUPPORTED"
    MISSING_DATA = "MISSING_DATA"


class MetricKind(StrEnum):
    DETERMINISTIC = "deterministic"
    MODEL_BASED = "model_based"
    HUMAN = "human"


class FailureCategory(StrEnum):
    """Why a (model, sample) cell failed. Never conflated with a low score."""

    PROVIDER_ERROR = "provider_error"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    AUTH = "auth"
    INVALID_REQUEST = "invalid_request"
    CONTENT_FILTER = "content_filter"
    BUDGET_EXCEEDED = "budget_exceeded"
    CANCELLED = "cancelled"
    SCORER_ERROR = "scorer_error"
    INTERNAL = "internal"


# --------------------------------------------------------------------------------------------------
# Model configuration and responses
# --------------------------------------------------------------------------------------------------


class RetryPolicy(BaseModel):
    max_retries: int = Field(3, ge=0, le=10)
    base_delay_s: float = Field(0.5, ge=0, le=60)
    max_delay_s: float = Field(20.0, ge=0, le=300)
    jitter: bool = True


class Pricing(BaseModel):
    """Price metadata in USD per million tokens. ``None`` means unknown, not free."""

    input_per_mtok: float | None = Field(None, ge=0)
    output_per_mtok: float | None = Field(None, ge=0)
    currency: str = "USD"

    def cost(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        if self.input_per_mtok is None or self.output_per_mtok is None:
            return None
        if input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class ModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(..., min_length=1, max_length=200, description="Display name, unique within a run")
    provider: str
    model_id: str = Field(..., min_length=1)
    revision: str | None = None
    base_url: str | None = None
    api_key_env: str | None = Field(None, description="NAME of the environment variable holding the key")
    temperature: float | None = Field(0.0, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    max_output_tokens: int = Field(512, ge=1, le=200_000)
    timeout_s: float = Field(60.0, gt=0, le=3600)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    seed: int | None = None
    system_prompt: str | None = None
    structured_output: bool = False
    streaming: bool = False
    context_window: int | None = Field(None, ge=1)
    pricing: Pricing = Field(default_factory=Pricing)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("api_key_env")
    @classmethod
    def _env_name(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if not v.replace("_", "").isalnum() or not v[0].isalpha():
            raise ValueError("api_key_env must be an environment variable NAME, not a secret value")
        if len(v) > 100:
            raise ValueError("api_key_env is too long to be an environment variable name")
        return v

    def checksum(self) -> str:
        return checksum(self.model_dump(mode="json"))


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated: bool = Field(False, description="True when counts are heuristics, not provider-reported")

    @property
    def total(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


class Timing(BaseModel):
    started_at: datetime = Field(default_factory=utcnow)
    latency_ms: float | None = None
    ttft_ms: float | None = Field(None, description="Time to first token; only set for streaming calls")


class ToolCall(BaseModel):
    id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ErrorDetail(BaseModel):
    category: FailureCategory
    message: str
    status_code: int | None = None
    retryable: bool = False
    provider_code: str | None = None


class ModelResponse(BaseModel):
    """Provider-independent response."""

    output_text: str = ""
    structured_output: Any | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    timing: Timing = Field(default_factory=Timing)
    finish_reason: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    error: ErrorDetail | None = None
    request_id: str | None = None
    attempts: int = 1
    provider: str | None = None
    model_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class ChatMessage(BaseModel):
    role: str
    content: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolSpec(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class GenerationRequest(BaseModel):
    messages: list[ChatMessage]
    tools: list[ToolSpec] = Field(default_factory=list)
    response_schema: dict[str, Any] | None = None
    # Free-form, never sent to real providers. The mock provider reads `reference` from here so that the
    # offline demo can produce outputs of controlled quality; it is clearly marked as mock behaviour.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_prompt(cls, prompt: str, system: str | None = None, **metadata: Any) -> GenerationRequest:
        msgs = []
        if system:
            msgs.append(ChatMessage(role="system", content=system))
        msgs.append(ChatMessage(role="user", content=prompt))
        return cls(messages=msgs, metadata=metadata)

    @property
    def prompt_text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role != "system")


# --------------------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------------------


class EvaluationSample(BaseModel):
    id: str = Field(..., min_length=1, max_length=200)
    input: str
    expected_output: str | None = None
    context_documents: list[str] = Field(default_factory=list)
    ground_truth_evidence: list[str] = Field(default_factory=list)
    category: str | None = None
    difficulty: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    rubric: dict[str, Any] | None = None
    expected_tool_behavior: dict[str, Any] | None = None
    split: str | None = None

    def content_hash(self) -> str:
        return checksum(self.model_dump(mode="json", exclude={"split"}))


class Dataset(BaseModel):
    name: str
    version: int = 1
    description: str = ""
    samples: list[EvaluationSample] = Field(default_factory=list)
    is_synthetic: bool = False

    def fingerprint(self) -> str:
        from eval_engine.datasets.fingerprint import dataset_fingerprint

        return dataset_fingerprint(self.samples)

    def __len__(self) -> int:
        return len(self.samples)


# --------------------------------------------------------------------------------------------------
# Tasks, scorers and results
# --------------------------------------------------------------------------------------------------


class ScorerSpec(BaseModel):
    name: str = Field(..., description="Registered scorer name")
    params: dict[str, Any] = Field(default_factory=dict)
    weight: float = Field(1.0, ge=0)
    alias: str | None = Field(None, description="Metric key override when a scorer is used twice")

    @property
    def key(self) -> str:
        return self.alias or self.name


class JudgeConfig(BaseModel):
    """Configuration for model-based scorers."""

    model: ModelConfig
    additional_models: list[ModelConfig] = Field(default_factory=list)
    prompt_version: str = "v1"
    max_invalid_retries: int = Field(2, ge=0, le=5)


class EvaluationTask(BaseModel):
    name: str
    description: str = ""
    task_type: str = "generation"
    prompt_template: str = Field(
        "{input}",
        description="Python format template. Available fields: input, context, category, difficulty.",
    )
    scorers: list[ScorerSpec] = Field(default_factory=lambda: [ScorerSpec(name="normalized_exact_match")])
    judge: JudgeConfig | None = None
    pass_threshold: float = Field(0.5, ge=0, le=1)
    primary_metric: str | None = None

    def render_prompt(self, sample: EvaluationSample) -> str:
        context = "\n\n".join(sample.context_documents)
        fields = _SafeDict(
            input=sample.input,
            context=context,
            category=sample.category or "",
            difficulty=sample.difficulty or "",
        )
        return self.prompt_template.format_map(fields)

    @property
    def primary(self) -> str:
        return self.primary_metric or (self.scorers[0].key if self.scorers else "")


class _SafeDict(dict):  # type: ignore[type-arg]
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class MetricResult(BaseModel):
    metric: str
    status: MetricStatus = MetricStatus.OK
    value: float | None = None
    passed: bool | None = None
    kind: MetricKind = MetricKind.DETERMINISTIC
    normalized: bool = Field(True, description="Value lies in [0, 1]")
    higher_is_better: bool = True
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def failed(cls, metric: str, message: str, kind: MetricKind = MetricKind.DETERMINISTIC) -> MetricResult:
        return cls(metric=metric, status=MetricStatus.FAILED, kind=kind, details={"error": message})

    @classmethod
    def missing(cls, metric: str, what: str, kind: MetricKind = MetricKind.DETERMINISTIC) -> MetricResult:
        return cls(metric=metric, status=MetricStatus.MISSING_DATA, kind=kind, details={"missing": what})

    @classmethod
    def unsupported(cls, metric: str, why: str, kind: MetricKind = MetricKind.DETERMINISTIC) -> MetricResult:
        return cls(metric=metric, status=MetricStatus.UNSUPPORTED, kind=kind, details={"reason": why})


class TraceEvent(BaseModel):
    seq: int = 0
    type: str  # prompt | model_call | retry | tool_call | tool_result | scorer | error | info
    name: str = ""
    timestamp: datetime = Field(default_factory=utcnow)
    duration_ms: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class EvaluationTrace(BaseModel):
    events: list[TraceEvent] = Field(default_factory=list)

    def add(self, type: str, name: str = "", **kw: Any) -> TraceEvent:
        ev = TraceEvent(seq=len(self.events), type=type, name=name, **kw)
        self.events.append(ev)
        return ev


class Artifact(BaseModel):
    name: str
    kind: str
    path: str
    sha256: str
    size_bytes: int
    content_type: str = "application/octet-stream"


class SampleResult(BaseModel):
    sample_id: str
    model_name: str
    status: SampleStatus
    prompt: str = ""
    response: ModelResponse | None = None
    metrics: list[MetricResult] = Field(default_factory=list)
    trace: EvaluationTrace = Field(default_factory=EvaluationTrace)
    failure_category: FailureCategory | None = None
    error: str | None = None
    cost_usd: float | None = None
    attempts: int = 1
    passed: bool | None = None

    def metric(self, key: str) -> MetricResult | None:
        return next((m for m in self.metrics if m.metric == key), None)


class Budget(BaseModel):
    max_cost_usd: float | None = Field(None, ge=0)
    max_total_tokens: int | None = Field(None, ge=0)


class RunSpec(BaseModel):
    """Everything needed to (re)produce a run. This is what gets snapshotted and checksummed."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str = ""
    task: EvaluationTask
    models: list[ModelConfig] = Field(..., min_length=1)
    dataset_name: str
    dataset_version: int = 1
    dataset_fingerprint: str
    seed: int = 0
    concurrency: int = Field(4, ge=1, le=256)
    max_sample_retries: int = Field(1, ge=0, le=5)
    budget: Budget = Field(default_factory=Budget)
    sample_limit: int | None = Field(None, ge=1)

    @field_validator("models")
    @classmethod
    def _unique_names(cls, v: list[ModelConfig]) -> list[ModelConfig]:
        names = [m.name for m in v]
        if len(set(names)) != len(names):
            raise ValueError("model names within a run must be unique")
        return v

    def config_checksum(self) -> str:
        return checksum(self.model_dump(mode="json", exclude={"run_id", "name"}))


class MetricAggregate(BaseModel):
    metric: str
    kind: MetricKind = MetricKind.DETERMINISTIC
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_ok: int = 0
    n_failed: int = 0
    n_unsupported: int = 0
    n_missing: int = 0
    pass_rate: float | None = None
    normalized: bool = True
    higher_is_better: bool = True


class ModelSummary(BaseModel):
    model_name: str
    n_samples: int = 0
    n_completed: int = 0
    n_failed: int = 0
    n_cancelled: int = 0
    n_skipped: int = 0
    pass_rate: float | None = None
    metrics: dict[str, MetricAggregate] = Field(default_factory=dict)
    composite_score: float | None = None
    composite_note: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    cost_usd: float | None = None
    latency_ms_mean: float | None = None
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    failure_categories: dict[str, int] = Field(default_factory=dict)


class RunResult(BaseModel):
    spec: RunSpec
    status: RunStatus
    started_at: datetime | None = None
    finished_at: datetime | None = None
    results: list[SampleResult] = Field(default_factory=list)
    summaries: dict[str, ModelSummary] = Field(default_factory=dict)
    manifest: dict[str, Any] = Field(default_factory=dict)
    status_reason: str | None = None
