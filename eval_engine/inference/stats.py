"""Statistics for load tests (NumPy).

Kept free of I/O so that every formula can be verified against hand-computed fixtures.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np

from eval_engine.core.types import Pricing
from eval_engine.inference.types import (
    BenchmarkSummary,
    CostReport,
    DepthSample,
    Distribution,
    GpuReport,
    LoadConfig,
    RepetitionSummary,
    RequestRecord,
    RequestStatus,
    ServerQueueReport,
    TokenSource,
)


def percentile(values: Sequence[float], q: float) -> float | None:
    """``q``-th percentile (0-100) with linear interpolation between order statistics; None if empty."""
    if len(values) == 0:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def distribution(values: Iterable[float | None]) -> Distribution | None:
    """Summarise a sample, ignoring ``None``. Returns ``None`` (not zeros) when nothing was measured."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return None
    p50, p90, p95, p99 = (float(x) for x in np.percentile(arr, [50, 90, 95, 99]))
    return Distribution(
        n=int(arr.size),
        mean=float(arr.mean()),
        std=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        min=float(arr.min()),
        p50=p50,
        p90=p90,
        p95=p95,
        p99=p99,
        max=float(arr.max()),
    )


def rate(count: float, duration_s: float) -> float | None:
    """Events per second; None when the window has no duration (a rate over zero time is undefined)."""
    return float(count) / duration_s if duration_s > 0 else None


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def arrival_schedule(
    n: int, request_rate: float, arrival: Literal["constant", "poisson"], seed: int
) -> np.ndarray:
    """Intended send offsets (seconds) for an open-loop run.

    ``constant`` spaces arrivals exactly ``1/rate`` apart. ``poisson`` draws i.i.d. exponential gaps with
    mean ``1/rate`` from a seeded generator (a Poisson process), which is the usual model of independent
    users and produces realistic bursts. The first arrival is at t=0 in both cases.
    """
    if n <= 0:
        return np.zeros(0)
    if request_rate <= 0:
        raise ValueError("request_rate must be positive")
    if arrival == "constant":
        return np.arange(n, dtype=float) / request_rate
    gaps = np.random.default_rng(seed).exponential(1.0 / request_rate, size=n)
    gaps[0] = 0.0
    return np.cumsum(gaps)


def histogram(values: Sequence[float], max_bins: int = 30) -> dict[str, list[float]]:
    """Equal-width histogram as ``{"edges": [b+1 floats], "counts": [b ints]}``."""
    if len(values) == 0:
        return {"edges": [], "counts": []}
    arr = np.asarray(values, dtype=float)
    bins = int(min(max_bins, max(1, np.ceil(np.sqrt(arr.size)))))
    counts, edges = np.histogram(arr, bins=bins)
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def downsample(items: Sequence[Any], max_points: int) -> list[Any]:
    """At most ``max_points`` items at an even stride, always keeping the first and the last."""
    n = len(items)
    if n <= max_points or max_points < 2:
        return list(items) if n <= max_points else list(items[:max_points])
    idx = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    return [items[int(i)] for i in idx]


def _token_source(records: Sequence[RequestRecord]) -> tuple[str | None, dict[str, int]]:
    counts = Counter(r.token_source.value for r in records if r.token_source is not None)
    if not counts:
        return None, {}
    return (next(iter(counts)) if len(counts) == 1 else "mixed"), dict(counts)


def cost_report(records: Sequence[RequestRecord], pricing: Pricing | None) -> CostReport:
    """Estimated cost per *successful* request from list prices. Unknown prices give ``None``, not 0."""
    if pricing is None or pricing.input_per_mtok is None or pricing.output_per_mtok is None:
        return CostReport(
            available=False, reason="no pricing metadata (input_per_mtok / output_per_mtok) configured"
        )
    ok = [r for r in records if r.status == RequestStatus.OK]
    costs = [r.cost_usd for r in ok if r.cost_usd is not None]
    if not costs:
        return CostReport(
            available=False, reason="no successful request with token counts", currency=pricing.currency
        )
    return CostReport(
        available=True,
        currency=pricing.currency,
        mean_per_successful_request=float(np.mean(costs)),
        total=float(np.sum(costs)),
        estimated=any(r.token_source != TokenSource.PROVIDER for r in ok if r.cost_usd is not None),
    )


def summarize(
    records: Sequence[RequestRecord],
    *,
    load: LoadConfig,
    durations_s: Sequence[float],
    is_mock_target: bool,
    depth_samples: Sequence[DepthSample] = (),
    server_queue: ServerQueueReport | None = None,
    gpu: GpuReport | None = None,
    pricing: Pricing | None = None,
    notes: Sequence[str] = (),
) -> BenchmarkSummary:
    """Aggregate request records into a :class:`BenchmarkSummary`.

    * Warm-up and cancelled requests are excluded from every rate and distribution.
    * Latency distributions cover **successful** requests only; failures are counted in ``error_rate`` /
      ``timeout_rate`` (a timed-out request has no latency, only a lower bound equal to the timeout).
    * Rates divide by the measurement window (``durations_s``: per repetition, first intended send to
      last completion), so an idle tail after the last response does not dilute throughput.
    """
    measured = [r for r in records if not r.warmup]
    done = [r for r in measured if r.status != RequestStatus.CANCELLED]
    ok = [r for r in done if r.status == RequestStatus.OK]
    timeouts = sum(r.status == RequestStatus.TIMEOUT for r in done)
    errors = sum(r.status == RequestStatus.ERROR for r in done)
    duration = float(sum(durations_s))

    in_tok = [r.input_tokens for r in ok if r.input_tokens is not None]
    out_tok = [r.output_tokens for r in ok if r.output_tokens is not None]
    source, source_counts = _token_source(ok)
    ttft = distribution(r.ttft_ms for r in ok)
    ttft_reason = None
    if ttft is None:
        if not load.stream:
            ttft_reason = (
                "non-streaming requests: the first token is not observable separately from the full response"
            )
        elif not ok:
            ttft_reason = "no successful request"
        else:
            ttft_reason = "no content chunk was observed in any streamed response"

    reps: list[RepetitionSummary] = []
    for rep, rep_duration in enumerate(durations_s):
        rep_done = [r for r in done if r.repetition == rep]
        rep_ok = [r for r in rep_done if r.status == RequestStatus.OK]
        lat = [r.latency_ms for r in rep_ok if r.latency_ms is not None]
        rep_out = [r.output_tokens for r in rep_ok if r.output_tokens is not None]
        reps.append(
            RepetitionSummary(
                repetition=rep,
                duration_s=float(rep_duration),
                attempted=len(rep_done),
                successful=len(rep_ok),
                requests_per_second=rate(len(rep_ok), rep_duration),
                output_tokens_per_second=rate(sum(rep_out), rep_duration) if rep_out else None,
                latency_p50_ms=percentile(lat, 50),
                latency_p95_ms=percentile(lat, 95),
            )
        )

    errs: list[str] = []
    for r in done:
        if r.error and r.error not in errs:
            errs.append(r.error)
        if len(errs) >= 5:
            break

    return BenchmarkSummary(
        mode=load.mode,
        streaming=load.stream,
        is_mock_target=is_mock_target,
        duration_s=duration,
        attempted=len(done),
        successful=len(ok),
        errors=int(errors),
        timeouts=int(timeouts),
        cancelled=len(measured) - len(done),
        warmup_requests=len(records) - len(measured),
        error_rate=ratio(int(errors + timeouts), len(done)),
        timeout_rate=ratio(int(timeouts), len(done)),
        requests_per_second=rate(len(ok), duration),
        target_request_rate=load.request_rate,
        input_tokens_per_second=rate(sum(in_tok), duration) if in_tok else None,
        output_tokens_per_second=rate(sum(out_tok), duration) if out_tok else None,
        total_input_tokens=int(sum(in_tok)) if in_tok else None,
        total_output_tokens=int(sum(out_tok)) if out_tok else None,
        token_count_source=source,
        token_counts_estimated=source_counts.get(TokenSource.ESTIMATED.value, 0) > 0,
        token_source_counts=source_counts,
        latency_ms=distribution(r.latency_ms for r in ok),
        service_latency_ms=distribution(r.service_latency_ms for r in ok),
        client_queue_ms=distribution(r.client_queue_ms for r in ok),
        ttft_ms=ttft,
        ttft_unavailable_reason=ttft_reason,
        inter_token_ms=distribution(g for r in ok for g in r.inter_token_ms),
        time_per_output_token_ms=distribution(r.time_per_output_token_ms for r in ok),
        in_flight=distribution(float(s.in_flight) for s in depth_samples),
        client_queued=distribution(float(s.client_queued) for s in depth_samples),
        server_queue=server_queue
        or ServerQueueReport(available=False, reason="server metrics were not collected"),
        gpu=gpu or GpuReport(available=False, reason="GPU monitoring was not enabled"),
        cost=cost_report(ok, pricing),
        error_samples=errs,
        repetitions=reps,
        notes=list(notes),
    )
