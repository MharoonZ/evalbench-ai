"""Statistics are checked against hand-computed fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from eval_engine.core.types import Pricing
from eval_engine.inference.stats import (
    arrival_schedule,
    cost_report,
    distribution,
    downsample,
    histogram,
    percentile,
    rate,
    ratio,
    summarize,
)
from eval_engine.inference.types import DepthSample, LoadConfig, RequestRecord, RequestStatus, TokenSource


def rec(
    index: int, latency: float | None, status: RequestStatus = RequestStatus.OK, **kw: object
) -> RequestRecord:
    base: dict[str, object] = {
        "index": index,
        "status": status,
        "scheduled_s": 0.0,
        "latency_ms": latency,
        "service_latency_ms": latency,
        "input_tokens": 10 if status == RequestStatus.OK else None,
        "output_tokens": 5 if status == RequestStatus.OK else None,
        "token_source": TokenSource.PROVIDER if status == RequestStatus.OK else None,
    }
    base.update(kw)
    return RequestRecord(**base)  # type: ignore[arg-type]


def test_percentile_linear_interpolation_hand_computed() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    # rank = q/100 * (n-1): p50 -> 1.5 -> 25 ; p95 -> 2.85 -> 30 + 0.85*10 ; p99 -> 2.97
    assert percentile(values, 50) == pytest.approx(25.0)
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile(values, 99) == pytest.approx(39.7)
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 40.0
    assert percentile([], 50) is None
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_distribution_values() -> None:
    d = distribution([1.0, 2.0, 3.0, 4.0, None, 100.0])
    assert d is not None
    assert d.n == 5
    assert d.mean == pytest.approx(22.0)
    assert d.min == 1.0 and d.max == 100.0
    assert d.p50 == pytest.approx(3.0)
    assert d.p90 == pytest.approx(4 + 0.6 * 96)  # rank 3.6
    assert d.p99 == pytest.approx(4 + 0.96 * 96)  # rank 3.96
    assert d.std == pytest.approx(np.std([1, 2, 3, 4, 100], ddof=1))
    assert distribution([]) is None
    assert distribution([None]) is None
    single = distribution([7.0])
    assert single is not None and single.std == 0.0 and single.p99 == 7.0


def test_rate_and_ratio_undefined_cases() -> None:
    assert rate(10, 4.0) == 2.5
    assert rate(10, 0.0) is None
    assert ratio(1, 4) == 0.25
    assert ratio(0, 0) is None


def test_constant_schedule() -> None:
    assert arrival_schedule(4, 2.0, "constant", 0).tolist() == [0.0, 0.5, 1.0, 1.5]
    assert arrival_schedule(0, 2.0, "constant", 0).size == 0
    with pytest.raises(ValueError):
        arrival_schedule(3, 0.0, "constant", 0)


def test_poisson_schedule_is_seeded_and_has_the_right_rate() -> None:
    a = arrival_schedule(5000, 50.0, "poisson", 3)
    b = arrival_schedule(5000, 50.0, "poisson", 3)
    c = arrival_schedule(5000, 50.0, "poisson", 4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a[0] == 0.0 and np.all(np.diff(a) >= 0)
    gaps = np.diff(a)
    assert gaps.mean() == pytest.approx(1 / 50.0, rel=0.05)
    assert gaps.std() == pytest.approx(1 / 50.0, rel=0.1)  # exponential: std == mean


def test_histogram_and_downsample() -> None:
    h = histogram([1.0, 1.0, 2.0, 9.0], max_bins=30)
    assert len(h["counts"]) == 2 and sum(h["counts"]) == 4  # sqrt(4) bins
    assert h["edges"][0] == 1.0 and h["edges"][-1] == 9.0
    assert h["counts"] == [3, 1]
    assert histogram([]) == {"edges": [], "counts": []}
    items = list(range(1000))
    ds = downsample(items, 50)
    assert len(ds) <= 50 and ds[0] == 0 and ds[-1] == 999
    assert downsample([1, 2, 3], 50) == [1, 2, 3]


def test_summarize_hand_computed_fixture() -> None:
    records = [
        rec(0, 999.0, warmup=True),  # excluded everywhere
        rec(0, 100.0, ttft_ms=20.0, inter_token_ms=[1.0, 3.0]),
        rec(1, 200.0, ttft_ms=40.0, inter_token_ms=[2.0]),
        rec(2, 300.0),
        rec(3, None, RequestStatus.ERROR, error="HTTP 500: boom"),
        rec(4, None, RequestStatus.TIMEOUT, error="no complete response within 1s"),
        rec(5, None, RequestStatus.CANCELLED),
    ]
    depth = [
        DepthSample(t_s=0.0, in_flight=2, client_queued=0),
        DepthSample(t_s=0.1, in_flight=4, client_queued=2),
    ]
    s = summarize(
        records, load=LoadConfig(num_requests=6), durations_s=[2.0], is_mock_target=True, depth_samples=depth
    )
    assert (s.attempted, s.successful, s.errors, s.timeouts, s.cancelled, s.warmup_requests) == (
        5,
        3,
        1,
        1,
        1,
        1,
    )
    assert s.error_rate == pytest.approx(2 / 5)
    assert s.timeout_rate == pytest.approx(1 / 5)
    assert s.requests_per_second == pytest.approx(3 / 2.0)
    assert s.output_tokens_per_second == pytest.approx(15 / 2.0)
    assert s.input_tokens_per_second == pytest.approx(30 / 2.0)
    assert s.total_output_tokens == 15
    assert s.latency_ms is not None and s.latency_ms.p50 == 200.0 and s.latency_ms.mean == 200.0
    assert s.latency_ms.p95 == pytest.approx(290.0) and s.latency_ms.p99 == pytest.approx(298.0)
    assert s.ttft_ms is not None and s.ttft_ms.n == 2 and s.ttft_ms.mean == 30.0
    assert s.inter_token_ms is not None and s.inter_token_ms.n == 3 and s.inter_token_ms.mean == 2.0
    assert s.in_flight is not None and s.in_flight.mean == 3.0 and s.in_flight.max == 4.0
    assert s.token_count_source == "provider" and not s.token_counts_estimated
    assert s.error_samples == ["HTTP 500: boom", "no complete response within 1s"]
    assert not s.gpu.available and s.gpu.reason
    assert not s.server_queue.available and s.server_queue.reason
    assert not s.cost.available and "pricing" in (s.cost.reason or "")
    assert s.repetitions[0].latency_p50_ms == 200.0


def test_summarize_nothing_succeeded_gives_none_not_zero() -> None:
    s = summarize(
        [rec(0, None, RequestStatus.ERROR)],
        load=LoadConfig(num_requests=1),
        durations_s=[0.5],
        is_mock_target=False,
    )
    assert s.latency_ms is None and s.ttft_ms is None
    assert s.ttft_unavailable_reason == "no successful request"
    assert s.requests_per_second == 0.0  # a measured zero: one attempt, no success
    assert s.output_tokens_per_second is None and s.token_count_source is None
    assert s.error_rate == 1.0
    empty = summarize([], load=LoadConfig(num_requests=1), durations_s=[], is_mock_target=False)
    assert empty.error_rate is None and empty.requests_per_second is None


def test_ttft_reason_for_non_streaming() -> None:
    s = summarize(
        [rec(0, 10.0)], load=LoadConfig(num_requests=1, stream=False), durations_s=[1.0], is_mock_target=False
    )
    assert s.ttft_ms is None and "non-streaming" in (s.ttft_unavailable_reason or "")


def test_mixed_token_sources_and_cost() -> None:
    pricing = Pricing(input_per_mtok=2.0, output_per_mtok=10.0)
    a = rec(0, 10.0, input_tokens=1000, output_tokens=100)
    b = rec(1, 10.0, input_tokens=3000, output_tokens=300, token_source=TokenSource.ESTIMATED)
    for r in (a, b):
        r.cost_usd = pricing.cost(r.input_tokens, r.output_tokens)
    s = summarize(
        [a, b], load=LoadConfig(num_requests=2), durations_s=[1.0], is_mock_target=False, pricing=pricing
    )
    assert s.token_count_source == "mixed" and s.token_counts_estimated
    assert s.token_source_counts == {"provider": 1, "estimated": 1}
    # a: (1000*2 + 100*10)/1e6 = 0.003 ; b: (3000*2 + 300*10)/1e6 = 0.009
    assert s.cost.available and s.cost.estimated
    assert s.cost.total == pytest.approx(0.012)
    assert s.cost.mean_per_successful_request == pytest.approx(0.006)
    only_provider = cost_report([a], pricing)
    assert only_provider.available and not only_provider.estimated
    assert not cost_report([a], Pricing(input_per_mtok=1.0)).available
