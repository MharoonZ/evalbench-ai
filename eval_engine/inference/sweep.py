"""Running configured benchmarks and one-dimensional comparison experiments (sweeps).

A sweep varies exactly one parameter; every point is a complete, independent benchmark (own warm-up,
own mock server instance for the mock target) run sequentially so points do not compete for the client
or the server.

``batch_size`` is a property of the *serving backend* (how many sequences it decodes together). A remote
HTTP endpoint does not let a client set it, so for ``target: endpoint`` the point is reported as
``NOT_APPLICABLE``. For the mock target it maps to the mock's worker-pool size (``max_concurrency``), the
closest analogue the synthetic server has.
"""

from __future__ import annotations

import asyncio
from typing import Any

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import ModelConfig
from eval_engine.inference.loadgen import ProgressCallback, run_benchmark
from eval_engine.inference.mock_server import MockLLMServer
from eval_engine.inference.types import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkSummary,
    MockServerConfig,
    SweepPoint,
    SweepResult,
    SweepSpec,
)

TABLE_COLUMNS = (
    "value", "status", "requests_per_second", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "ttft_p50_ms", "ttft_p95_ms", "inter_token_p50_ms", "output_tokens_per_second", "input_tokens_per_second",
    "error_rate", "timeout_rate", "mean_in_flight", "server_queue_mean", "token_count_source",
)  # fmt: skip


def mock_model_config(base_url: str, mock: MockServerConfig | None = None) -> ModelConfig:
    """Model configuration pointing at a mock server. Temperature is irrelevant to the mock."""
    name = mock.model_name if mock else "mock-llm"
    return ModelConfig(name=name, provider="openai_compatible", model_id=name, base_url=base_url)


async def run_configured(
    config: BenchmarkConfig,
    *,
    mock_url: str | None = None,
    cancel: CancellationToken | None = None,
    progress: ProgressCallback | None = None,
) -> BenchmarkResult:
    """Run ``config`` against its target.

    For ``target: mock`` an in-process mock server is started on an ephemeral loopback port for the
    duration of the run, unless ``mock_url`` names an already running mock (its own configuration then
    applies, not ``config.mock``, which is recorded in the result notes).
    """
    if config.target == "endpoint":
        assert config.model is not None  # guaranteed by BenchmarkConfig validation
        return await run_benchmark(
            config.model, config.load, name=config.name, cancel=cancel, progress=progress
        )
    if mock_url:
        result = await run_benchmark(
            mock_model_config(mock_url, config.mock),
            config.load,
            name=config.name,
            is_mock_target=True,
            cancel=cancel,
            progress=progress,
        )
        result.summary.notes.append(
            f"External mock server at {mock_url}: its own settings apply; the `mock` section of this configuration was not used."
        )
        return result
    server = MockLLMServer(config.mock)
    await asyncio.to_thread(server.start)
    try:
        return await run_benchmark(
            mock_model_config(server.base_url, config.mock),
            config.load,
            name=config.name,
            is_mock_target=True,
            mock=config.mock,
            cancel=cancel,
            progress=progress,
        )
    finally:
        await asyncio.to_thread(server.stop)


def apply_sweep_value(config: BenchmarkConfig, parameter: str, value: float) -> BenchmarkConfig | None:
    """Configuration for one sweep point, or ``None`` when the parameter does not apply to the target."""
    name = f"{config.name} [{parameter}={value:g}]"
    if parameter == "batch_size":
        if config.target != "mock":
            return None
        return config.model_copy(
            update={
                "name": name,
                "sweep": None,
                "mock": config.mock.model_copy(update={"max_concurrency": int(value)}),
            }
        )
    update: dict[str, Any] = {parameter: value if parameter == "request_rate" else int(value)}
    # Re-validate so that an out-of-range sweep value fails exactly like an out-of-range config value.
    load = type(config.load).model_validate({**config.load.model_dump(), **update})
    return config.model_copy(update={"name": name, "sweep": None, "load": load})


BATCH_NOT_APPLICABLE = (
    "batch size is configured inside the serving backend and cannot be set by a client of a remote endpoint; "
    "restart the server with a different batch setting and compare separate benchmarks"
)


def comparison_row(
    parameter: str, value: float, status: str, summary: BenchmarkSummary | None, reason: str | None = None
) -> dict[str, Any]:
    """One row of the sweep comparison table (``None`` = not measured)."""
    row: dict[str, Any] = dict.fromkeys(TABLE_COLUMNS)
    row.update({"parameter": parameter, "value": value, "status": status, "reason": reason})
    if summary is None:
        return row
    s = summary
    row.update(
        {
            "requests_per_second": s.requests_per_second,
            "latency_p50_ms": s.latency_ms.p50 if s.latency_ms else None,
            "latency_p95_ms": s.latency_ms.p95 if s.latency_ms else None,
            "latency_p99_ms": s.latency_ms.p99 if s.latency_ms else None,
            "ttft_p50_ms": s.ttft_ms.p50 if s.ttft_ms else None,
            "ttft_p95_ms": s.ttft_ms.p95 if s.ttft_ms else None,
            "inter_token_p50_ms": s.inter_token_ms.p50 if s.inter_token_ms else None,
            "output_tokens_per_second": s.output_tokens_per_second,
            "input_tokens_per_second": s.input_tokens_per_second,
            "error_rate": s.error_rate,
            "timeout_rate": s.timeout_rate,
            "mean_in_flight": s.in_flight.mean if s.in_flight else None,
            "server_queue_mean": s.server_queue.waiting.mean if s.server_queue.waiting else None,
            "token_count_source": s.token_count_source,
        }
    )
    return row


async def run_sweep(
    config: BenchmarkConfig,
    sweep: SweepSpec | None = None,
    *,
    mock_url: str | None = None,
    cancel: CancellationToken | None = None,
    progress: ProgressCallback | None = None,
) -> SweepResult:
    """Run every point of ``sweep`` (default: ``config.sweep``) and build the comparison table."""
    spec = sweep or config.sweep
    if spec is None:
        raise ValueError("no sweep specification given")
    points: list[SweepPoint] = []
    notes: list[str] = []
    if spec.parameter == "batch_size" and config.target == "mock":
        notes.append(
            "batch_size maps to the mock server's worker-pool size (max_concurrency); it is not a model batch size."
        )
    for value in spec.values:
        if cancel is not None and cancel.cancelled:
            points.append(
                SweepPoint(
                    parameter=spec.parameter,
                    value=value,
                    status="CANCELLED",
                    reason="cancelled before this point started",
                )
            )
            continue
        try:
            point_config = apply_sweep_value(config, spec.parameter, value)
        except ValueError as exc:
            points.append(
                SweepPoint(
                    parameter=spec.parameter, value=value, status="FAILED", reason=f"invalid value: {exc}"
                )
            )
            continue
        if point_config is None or (spec.parameter == "batch_size" and mock_url):
            reason = (
                BATCH_NOT_APPLICABLE
                if point_config is None
                else "the external mock server's worker pool cannot be reconfigured per request"
            )
            points.append(
                SweepPoint(parameter=spec.parameter, value=value, status="NOT_APPLICABLE", reason=reason)
            )
            continue
        try:
            result = await run_configured(point_config, mock_url=mock_url, cancel=cancel, progress=progress)
        except Exception as exc:  # one broken point must not discard the others
            points.append(
                SweepPoint(
                    parameter=spec.parameter,
                    value=value,
                    status="FAILED",
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        points.append(
            SweepPoint(
                parameter=spec.parameter,
                value=value,
                status=result.status.value,
                reason=result.status_reason,
                result=result,
            )
        )
    return SweepResult(
        name=config.name,
        parameter=spec.parameter,
        is_mock_target=config.target == "mock",
        points=points,
        table=[
            comparison_row(p.parameter, p.value, p.status, p.result.summary if p.result else None, p.reason)
            for p in points
        ],
        notes=notes,
    )
