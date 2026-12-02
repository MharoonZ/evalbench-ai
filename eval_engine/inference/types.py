"""Data model of the inference benchmarking engine.

Everything is plain pydantic so configurations and results serialize unchanged into YAML files, JSON
columns, artifacts and API payloads. Values that could not be measured are ``None`` and are accompanied
by a ``*_reason`` / ``*_source`` field: a missing measurement is never reported as zero.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval_engine.core.types import ModelConfig

#: Providers whose HTTP API is the OpenAI chat-completions protocol (the only protocol this engine speaks).
OPENAI_STYLE_PROVIDERS = ("openai_compatible", "openai", "vllm", "ollama")


class TokenSource(StrEnum):
    """Provenance of a token count. ``ESTIMATED`` counts are heuristics and must be labelled as such."""

    PROVIDER = "provider"
    TOKENIZER = "tokenizer"
    ESTIMATED = "estimated"


class RequestStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


class BenchmarkStatus(StrEnum):
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class MockServerConfig(BaseModel):
    """Behaviour of the deterministic mock LLM server (a synthetic target, never a real model)."""

    model_name: str = "mock-llm"
    ttft_ms: float = Field(20.0, ge=0, le=60_000, description="Delay before the first content token")
    per_token_delay_ms: float = Field(2.0, ge=0, le=10_000, description="Delay between consecutive tokens")
    max_concurrency: int = Field(
        8, ge=1, le=1024, description="Worker pool size; further requests wait in a FIFO queue"
    )
    slowdown_per_active: float = Field(
        0.0,
        ge=0,
        le=10,
        description="Each additional request being generated multiplies delays by (1 + this) (linear)",
    )
    default_output_tokens: int = Field(16, ge=1, le=100_000, description="Tokens generated per request")
    error_rate: float = Field(0.0, ge=0, le=1, description="Probability of an injected HTTP 500")
    timeout_rate: float = Field(0.0, ge=0, le=1, description="Probability that a request hangs")
    hang_s: float = Field(30.0, gt=0, le=3600, description="How long an injected hang lasts")
    report_usage: bool = Field(True, description="Whether responses carry a `usage` object")
    seed: int = 0

    @model_validator(mode="after")
    def _rates(self) -> MockServerConfig:
        if self.error_rate + self.timeout_rate > 1:
            raise ValueError("error_rate + timeout_rate must not exceed 1")
        return self


class LoadConfig(BaseModel):
    """Shape of the load applied to the endpoint."""

    num_requests: int = Field(50, ge=1, le=100_000, description="Measured requests per repetition")
    concurrency: int = Field(4, ge=1, le=2048, description="Maximum requests in flight")
    request_rate: float | None = Field(
        None,
        gt=0,
        le=100_000,
        description="Target arrivals per second. Set = open loop; None = closed loop (max throughput)",
    )
    arrival: Literal["constant", "poisson"] = "constant"
    seed: int = 0
    input_tokens: int = Field(64, ge=1, le=1_000_000, description="Target prompt length in tokens")
    output_tokens: int = Field(32, ge=1, le=200_000, description="Output token limit (max_tokens)")
    warmup_requests: int = Field(0, ge=0, le=10_000, description="Sent first, excluded from statistics")
    timeout_s: float = Field(60.0, gt=0, le=3600, description="Total per-request deadline")
    repetitions: int = Field(1, ge=1, le=50)
    stream: bool = Field(True, description="Use SSE streaming (required for TTFT / inter-token latency)")
    include_usage: bool = Field(True, description="Send stream_options.include_usage when streaming")
    unique_prompts: bool = Field(True, description="Vary the prompt per request to defeat prompt caches")
    tokenizer_path: str | None = Field(
        None, description="LOCAL tokenizer (tokenizer.json or a directory) used when usage is not reported"
    )
    collect_server_metrics: bool = Field(True, description="Poll the server's Prometheus /metrics")
    metrics_url: str | None = Field(None, description="Override for the /metrics URL")
    server_metrics_interval_s: float = Field(0.25, gt=0, le=60)
    depth_sample_interval_s: float = Field(0.05, gt=0, le=60)
    gpu_monitoring: bool = Field(True, description="Sample NVML during the run when available")
    gpu_sample_interval_s: float = Field(0.5, gt=0, le=60)

    @property
    def mode(self) -> Literal["open", "closed"]:
        return "open" if self.request_rate is not None else "closed"


class SweepSpec(BaseModel):
    """One-dimensional comparison experiment: every value is a complete benchmark."""

    parameter: Literal["input_tokens", "concurrency", "request_rate", "output_tokens", "batch_size"]
    values: list[float] = Field(..., min_length=1, max_length=24)

    @model_validator(mode="after")
    def _positive(self) -> SweepSpec:
        if any(v <= 0 for v in self.values):
            raise ValueError("sweep values must be positive")
        if self.parameter != "request_rate" and any(v != int(v) for v in self.values):
            raise ValueError(f"sweep values for '{self.parameter}' must be integers")
        if len(set(self.values)) != len(self.values):
            raise ValueError("sweep values must be unique")
        return self


class BenchmarkConfig(BaseModel):
    """Complete description of a benchmark (the YAML file format)."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    name: str = Field("inference-benchmark", min_length=1, max_length=300)
    target: Literal["mock", "endpoint"] = "mock"
    model: ModelConfig | None = Field(None, description="Required for target=endpoint")
    mock: MockServerConfig = Field(default_factory=MockServerConfig)
    load: LoadConfig = Field(default_factory=LoadConfig)
    sweep: SweepSpec | None = None

    @model_validator(mode="after")
    def _target(self) -> BenchmarkConfig:
        if self.target == "endpoint":
            if self.model is None:
                raise ValueError("target 'endpoint' requires a `model` section")
            if self.model.provider not in OPENAI_STYLE_PROVIDERS:
                raise ValueError(
                    f"provider '{self.model.provider}' does not expose an OpenAI-compatible chat completions "
                    f"endpoint; supported: {', '.join(OPENAI_STYLE_PROVIDERS)}"
                )
        return self


# ------------------------------------------------------------------------------------------- results


class RequestRecord(BaseModel):
    """One HTTP request. All ``*_s`` times are seconds since the start of its repetition."""

    index: int
    repetition: int = 0
    warmup: bool = False
    status: RequestStatus
    http_status: int | None = None
    error: str | None = None
    scheduled_s: float = Field(..., description="Intended send time (the latency origin)")
    sent_s: float | None = Field(None, description="Actual send time")
    finished_s: float | None = None
    latency_ms: float | None = Field(None, description="Finish minus INTENDED send time")
    service_latency_ms: float | None = Field(None, description="Finish minus ACTUAL send time")
    client_queue_ms: float | None = Field(None, description="Actual minus intended send time")
    ttft_ms: float | None = Field(None, description="First content chunk minus intended send time")
    time_per_output_token_ms: float | None = None
    inter_token_ms: list[float] = Field(default_factory=list, description="Gaps between content chunks")
    input_tokens: int | None = None
    output_tokens: int | None = None
    token_source: TokenSource | None = None
    content_chunks: int = 0
    streamed: bool = False
    cost_usd: float | None = None


class Distribution(BaseModel):
    """Summary of a sample. Percentiles use linear interpolation (NumPy's default, "type 7")."""

    n: int
    mean: float
    std: float
    min: float
    p50: float
    p90: float
    p95: float
    p99: float
    max: float


class DepthSample(BaseModel):
    t_s: float
    repetition: int = 0
    in_flight: int = Field(..., description="Requests sent and not yet finished")
    client_queued: int = Field(..., description="Requests past their intended send time, not yet sent")


class ServerQueueSample(BaseModel):
    t_s: float
    repetition: int = 0
    waiting: float
    running: float | None = None


class ServerQueueReport(BaseModel):
    available: bool
    reason: str | None = None
    metric: str | None = Field(None, description="Name of the Prometheus gauge that was read")
    url: str | None = None
    waiting: Distribution | None = None
    running: Distribution | None = None
    samples: list[ServerQueueSample] = Field(default_factory=list)


class GpuDeviceStats(BaseModel):
    index: int
    name: str
    memory_total_mb: float
    utilization_pct: Distribution
    memory_used_mb: Distribution


class GpuSample(BaseModel):
    t_s: float
    index: int
    utilization_pct: float
    memory_used_mb: float


class GpuReport(BaseModel):
    """GPU statistics. ``available=False`` means nothing was measured; ``reason`` says why."""

    available: bool
    reason: str | None = None
    devices: list[GpuDeviceStats] = Field(default_factory=list)
    samples: list[GpuSample] = Field(default_factory=list)


class CostReport(BaseModel):
    available: bool
    reason: str | None = None
    currency: str = "USD"
    mean_per_successful_request: float | None = None
    total: float | None = None
    estimated: bool = Field(
        False, description="True when any underlying token count is not provider-reported"
    )


class RepetitionSummary(BaseModel):
    repetition: int
    duration_s: float
    attempted: int
    successful: int
    requests_per_second: float | None
    output_tokens_per_second: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None


class BenchmarkSummary(BaseModel):
    """Aggregates over measured (non warm-up) requests. See docs/inference-benchmarking.md for definitions."""

    mode: Literal["open", "closed"]
    streaming: bool
    is_mock_target: bool
    duration_s: float = Field(..., description="Sum of the repetitions' measurement windows")
    attempted: int = Field(..., description="Measured requests that finished as ok, error or timeout")
    successful: int
    errors: int = Field(..., description="Failures other than timeouts")
    timeouts: int
    cancelled: int
    warmup_requests: int
    error_rate: float | None = Field(None, description="(errors + timeouts) / attempted")
    timeout_rate: float | None = Field(None, description="timeouts / attempted")
    requests_per_second: float | None = Field(None, description="successful / duration_s")
    target_request_rate: float | None = None
    input_tokens_per_second: float | None = None
    output_tokens_per_second: float | None = None
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    token_count_source: Literal["provider", "tokenizer", "estimated", "mixed"] | None = None
    token_counts_estimated: bool = False
    token_source_counts: dict[str, int] = Field(default_factory=dict)
    latency_ms: Distribution | None = None
    service_latency_ms: Distribution | None = None
    client_queue_ms: Distribution | None = None
    ttft_ms: Distribution | None = None
    ttft_unavailable_reason: str | None = None
    inter_token_ms: Distribution | None = None
    time_per_output_token_ms: Distribution | None = None
    in_flight: Distribution | None = None
    client_queued: Distribution | None = None
    server_queue: ServerQueueReport
    gpu: GpuReport
    cost: CostReport
    error_samples: list[str] = Field(default_factory=list)
    repetitions: list[RepetitionSummary] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class BenchmarkProgress(BaseModel):
    phase: Literal["warmup", "measure"]
    repetition: int
    completed: int
    total: int
    failed: int


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    status: BenchmarkStatus
    status_reason: str | None = None
    is_mock_target: bool
    target_url: str
    model_id: str
    load: LoadConfig
    mock: MockServerConfig | None = None
    summary: BenchmarkSummary
    requests: list[RequestRecord]
    depth_samples: list[DepthSample] = Field(default_factory=list)


class SweepPoint(BaseModel):
    parameter: str
    value: float
    status: Literal["COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED", "NOT_APPLICABLE"]
    reason: str | None = None
    result: BenchmarkResult | None = None


class SweepResult(BaseModel):
    name: str
    parameter: str
    is_mock_target: bool
    points: list[SweepPoint]
    table: list[dict[str, Any]] = Field(default_factory=list, description="One comparison row per point")
    notes: list[str] = Field(default_factory=list)
