"""Load generator against the in-process mock server (real sockets, loopback, ephemeral ports).

Timing assertions use generous bounds: they verify the *structure* of the measurement (ordering,
lower bounds implied by configured delays, exclusion rules), not exact milliseconds.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest
from _inference_fakes import FakeNvml

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import Pricing
from eval_engine.inference import (
    BenchmarkConfig,
    BenchmarkProgress,
    BenchmarkStatus,
    LoadConfig,
    MockLLMServer,
    MockServerConfig,
    RequestStatus,
    SweepSpec,
    TokenSource,
    build_series,
    mock_model_config,
    requests_csv,
    requests_jsonl,
    run_benchmark,
    run_configured,
    run_sweep,
)
from eval_engine.inference.gpu import GpuSampler

FAST = {"ttft_ms": 10.0, "per_token_delay_ms": 1.0}


async def bench(mock: MockServerConfig, load: LoadConfig, **kw: object):  # type: ignore[no-untyped-def]
    with MockLLMServer(mock) as srv:
        result = await run_benchmark(
            mock_model_config(srv.base_url, mock), load, is_mock_target=True, mock=mock, **kw
        )  # type: ignore[arg-type]
        return result, srv.app


async def test_streaming_closed_loop_measurements() -> None:
    load = LoadConfig(num_requests=20, concurrency=4, input_tokens=50, output_tokens=8)
    result, app = await bench(MockServerConfig(**FAST, max_concurrency=4), load)
    s = result.summary
    assert result.status == BenchmarkStatus.COMPLETED and result.is_mock_target and s.is_mock_target
    assert (s.attempted, s.successful, s.errors, s.timeouts, s.warmup_requests) == (20, 20, 0, 0, 0)
    assert s.error_rate == 0.0 and s.timeout_rate == 0.0
    assert s.mode == "closed" and s.streaming
    # provider-reported usage: exactly the synthesised prompt length and the output limit
    assert s.token_count_source == "provider" and not s.token_counts_estimated
    assert s.total_input_tokens == 20 * 50 and s.total_output_tokens == 20 * 8
    assert all(r.token_source == TokenSource.PROVIDER and r.content_chunks >= 1 for r in result.requests)
    # timing structure: TTFT >= configured delay, latency >= TTFT + remaining tokens
    assert s.ttft_ms is not None and s.ttft_ms.min >= 10.0
    assert s.latency_ms is not None and s.latency_ms.min >= 10.0 + 7 * 1.0
    for r in result.requests:
        assert r.ttft_ms is not None and r.latency_ms is not None and r.ttft_ms < r.latency_ms
        assert r.sent_s is not None and r.finished_s is not None and r.scheduled_s <= r.sent_s <= r.finished_s
    assert s.inter_token_ms is not None and s.inter_token_ms.n == sum(
        r.content_chunks - 1 for r in result.requests
    )
    assert s.time_per_output_token_ms is not None and s.time_per_output_token_ms.p50 >= 0.9
    # rates are consistent with their definitions
    assert s.requests_per_second == pytest.approx(20 / s.duration_s)
    assert s.output_tokens_per_second == pytest.approx(160 / s.duration_s)
    assert s.in_flight is not None and s.in_flight.max <= 4
    assert not s.gpu.available and s.gpu.reason  # CPU-only host: explicit reason, no numbers
    assert not s.cost.available
    assert app.outcomes["ok"] == 20


async def test_non_streaming_has_no_ttft() -> None:
    result, _ = await bench(
        MockServerConfig(**FAST), LoadConfig(num_requests=6, concurrency=3, stream=False, output_tokens=4)
    )
    s = result.summary
    assert s.successful == 6
    assert s.ttft_ms is None and "non-streaming" in (s.ttft_unavailable_reason or "")
    assert s.inter_token_ms is None and s.time_per_output_token_ms is None
    assert all(r.ttft_ms is None and r.inter_token_ms == [] for r in result.requests)
    assert s.latency_ms is not None and s.token_count_source == "provider"


async def test_estimated_tokens_are_labelled_when_usage_is_missing() -> None:
    mock = MockServerConfig(**FAST, report_usage=False)
    load = LoadConfig(num_requests=5, concurrency=2, input_tokens=30, output_tokens=6)
    result, _ = await bench(mock, load)
    s = result.summary
    assert s.token_count_source == "estimated" and s.token_counts_estimated
    assert s.token_source_counts == {"estimated": 5}
    assert s.total_input_tokens == 150 and s.total_output_tokens == 30  # heuristic == mock's token rule
    assert any("ESTIMATED" in n for n in s.notes)


async def test_cost_from_pricing_metadata() -> None:
    mock = MockServerConfig(**FAST)
    with MockLLMServer(mock) as srv:
        model = mock_model_config(srv.base_url).model_copy(
            update={"pricing": Pricing(input_per_mtok=1.0, output_per_mtok=4.0)}
        )
        result = await run_benchmark(
            model,
            LoadConfig(num_requests=4, concurrency=2, input_tokens=100, output_tokens=10),
            is_mock_target=True,
        )
    cost = result.summary.cost
    assert cost.available and not cost.estimated
    assert cost.mean_per_successful_request == pytest.approx((100 * 1.0 + 10 * 4.0) / 1e6)
    assert cost.total == pytest.approx(4 * 140 / 1e6)


async def test_warmup_requests_are_excluded() -> None:
    progress: list[BenchmarkProgress] = []
    load = LoadConfig(num_requests=10, concurrency=2, warmup_requests=3, output_tokens=2)
    result, app = await bench(MockServerConfig(**FAST), load, progress=progress.append)
    assert app.received == 13
    assert len(result.requests) == 13 and sum(r.warmup for r in result.requests) == 3
    s = result.summary
    assert s.warmup_requests == 3 and s.attempted == 10 and s.successful == 10
    assert s.latency_ms is not None and s.latency_ms.n == 10
    assert s.total_output_tokens == 20
    assert [p.phase for p in progress].count("warmup") == 3
    assert progress[-1].phase == "measure" and progress[-1].completed == 10 and progress[-1].total == 10
    series = build_series(result)
    assert series["requests_total"] == 10 and all(not row["warmup"] for row in series["requests"])
    assert sum(series["latency_histogram"]["counts"]) == 10
    csv_text = requests_csv(result.requests)
    assert csv_text.count("\n") == 14 and csv_text.splitlines()[1].split(",")[2] == "True"
    assert len(requests_jsonl(result.requests).splitlines()) == 13


async def test_error_injection_is_counted_not_hidden() -> None:
    mock = MockServerConfig(**FAST, error_rate=0.3, seed=5)
    result, app = await bench(mock, LoadConfig(num_requests=40, concurrency=4, output_tokens=2))
    s = result.summary
    assert app.outcomes["error"] > 0
    assert s.errors == app.outcomes["error"] and s.successful == app.outcomes["ok"] == 40 - s.errors
    assert s.error_rate == pytest.approx(s.errors / 40) and s.timeout_rate == 0.0
    assert result.status == BenchmarkStatus.PARTIALLY_COMPLETED
    failed = [r for r in result.requests if r.status == RequestStatus.ERROR]
    assert all(
        r.http_status == 500 and r.latency_ms is None and "injected mock failure" in (r.error or "")
        for r in failed
    )
    assert s.latency_ms is not None and s.latency_ms.n == s.successful
    assert any("HTTP 500" in e for e in s.error_samples)


async def test_timeout_injection() -> None:
    mock = MockServerConfig(**FAST, timeout_rate=0.25, hang_s=5, seed=2)
    start = time.perf_counter()
    result, app = await bench(
        mock, LoadConfig(num_requests=24, concurrency=8, output_tokens=2, timeout_s=0.3)
    )
    s = result.summary
    assert app.outcomes["hang"] > 0
    assert s.timeouts == app.outcomes["hang"] and s.errors == 0
    assert s.timeout_rate == pytest.approx(s.timeouts / 24) and s.error_rate == s.timeout_rate
    timed_out = [r for r in result.requests if r.status == RequestStatus.TIMEOUT]
    assert all(
        r.latency_ms is None and r.finished_s is not None and "0.3s" in (r.error or "") for r in timed_out
    )
    assert time.perf_counter() - start < 4.0  # hangs were cut at the client deadline, not after hang_s


async def test_all_requests_failing_is_failed_status() -> None:
    result, _ = await bench(MockServerConfig(error_rate=1.0), LoadConfig(num_requests=5, concurrency=2))
    assert result.status == BenchmarkStatus.FAILED and "no request succeeded" in (result.status_reason or "")
    s = result.summary
    assert s.successful == 0 and s.error_rate == 1.0
    assert s.latency_ms is None and s.ttft_ms is None and s.output_tokens_per_second is None


async def test_unreachable_endpoint_records_errors() -> None:
    model = mock_model_config("http://127.0.0.1:9/v1")  # discard port: connection refused
    result = await run_benchmark(
        model, LoadConfig(num_requests=3, concurrency=1, collect_server_metrics=True, timeout_s=2)
    )
    assert result.status == BenchmarkStatus.FAILED and not result.is_mock_target
    assert result.summary.errors == 3
    assert not result.summary.server_queue.available and "not reachable" in (
        result.summary.server_queue.reason or ""
    )


async def test_concurrency_limit_and_server_queue_are_observable() -> None:
    """8 clients against a 2-worker server: client in-flight is capped at 8, the server never runs more
    than 2, and the surplus is visible as server-side queue depth via /metrics."""
    mock = MockServerConfig(ttft_ms=30, per_token_delay_ms=1, max_concurrency=2)
    load = LoadConfig(
        num_requests=24,
        concurrency=8,
        output_tokens=4,
        server_metrics_interval_s=0.02,
        depth_sample_interval_s=0.01,
    )
    result, app = await bench(mock, load)
    s = result.summary
    assert app.max_running == 2 and app.max_waiting >= 5
    assert s.in_flight is not None and s.in_flight.max == 8
    assert max(d.in_flight for d in result.depth_samples) <= 8
    sq = s.server_queue
    assert sq.available and sq.metric == "vllm:num_requests_waiting"
    assert sq.waiting is not None and 1 <= sq.waiting.max <= 6
    assert sq.running is not None and sq.running.max <= 2
    # queueing shows up in TTFT: most requests wait behind >= 1 full generation (>= 33 ms)
    assert s.ttft_ms is not None and s.ttft_ms.p50 > 60
    assert build_series(result)["server_queue"]


async def test_concurrency_dependent_slowdown() -> None:
    load = LoadConfig(num_requests=12, concurrency=4, output_tokens=10, collect_server_metrics=False)
    base, _ = await bench(MockServerConfig(ttft_ms=10, per_token_delay_ms=3, max_concurrency=4), load)
    slow, _ = await bench(
        MockServerConfig(ttft_ms=10, per_token_delay_ms=3, max_concurrency=4, slowdown_per_active=1.0), load
    )
    assert base.summary.latency_ms is not None and slow.summary.latency_ms is not None
    assert slow.summary.latency_ms.p50 > 2.0 * base.summary.latency_ms.p50  # 4 active => 4x delays


async def test_server_metrics_can_be_disabled() -> None:
    result, _ = await bench(
        MockServerConfig(**FAST),
        LoadConfig(num_requests=2, collect_server_metrics=False, gpu_monitoring=False),
    )
    assert result.summary.server_queue.reason == "collect_server_metrics is disabled"
    assert result.summary.gpu.reason == "gpu_monitoring is disabled"


async def test_open_loop_rate_pacing_constant() -> None:
    load = LoadConfig(num_requests=30, concurrency=32, request_rate=100.0, output_tokens=2)
    result, _ = await bench(MockServerConfig(ttft_ms=2, per_token_delay_ms=0, max_concurrency=32), load)
    s = result.summary
    assert s.mode == "open" and s.target_request_rate == 100.0 and s.successful == 30
    scheduled = sorted(r.scheduled_s for r in result.requests)
    assert scheduled == pytest.approx([i / 100.0 for i in range(30)], abs=1e-9)  # intended times are exact
    sent = sorted(r.sent_s for r in result.requests if r.sent_s is not None)
    assert sent[-1] == pytest.approx(0.29, abs=0.08)  # the client actually paced itself
    assert all(r.sent_s is not None and r.sent_s >= r.scheduled_s for r in result.requests)
    # underloaded server: throughput tracks the arrival rate (30 requests over ~0.29 s + one response)
    assert s.requests_per_second == pytest.approx(100.0, rel=0.25)
    assert any("intended send time" in n for n in s.notes)


async def test_open_loop_poisson_uses_seeded_schedule() -> None:
    from eval_engine.inference import arrival_schedule

    load = LoadConfig(
        num_requests=20, concurrency=32, request_rate=200.0, arrival="poisson", seed=9, output_tokens=1
    )
    result, _ = await bench(MockServerConfig(ttft_ms=1, per_token_delay_ms=0, max_concurrency=32), load)
    expected = arrival_schedule(20, 200.0, "poisson", 9)
    assert [r.scheduled_s for r in sorted(result.requests, key=lambda r: r.index)] == pytest.approx(
        expected.tolist(), abs=1e-9
    )


async def test_open_loop_latency_includes_client_queueing() -> None:
    """Coordinated omission: with 1 slot and arrivals 4x faster than service, later requests wait at the
    client. Latency from the intended send time grows; service latency stays flat."""
    mock = MockServerConfig(ttft_ms=40, per_token_delay_ms=0, max_concurrency=1)
    load = LoadConfig(num_requests=8, concurrency=1, request_rate=100.0, output_tokens=1)
    result, _ = await bench(mock, load)
    s = result.summary
    assert s.latency_ms is not None and s.service_latency_ms is not None and s.client_queue_ms is not None
    assert s.service_latency_ms.max < 120
    assert s.client_queue_ms.max > 150  # the last request waited behind ~7 x 40 ms of service
    assert s.latency_ms.max > s.service_latency_ms.max + 150
    last = max(result.requests, key=lambda r: r.index)
    assert last.latency_ms == pytest.approx(
        (last.client_queue_ms or 0) + (last.service_latency_ms or 0), abs=0.01
    )
    assert last.ttft_ms is not None and last.ttft_ms > (last.client_queue_ms or 0)  # TTFT shares the origin
    assert s.client_queued is not None and s.client_queued.max >= 3


async def test_cancellation_stops_promptly() -> None:
    token = CancellationToken()
    mock = MockServerConfig(ttft_ms=50, per_token_delay_ms=5, max_concurrency=2)
    load = LoadConfig(num_requests=500, concurrency=4, output_tokens=20, depth_sample_interval_s=0.01)

    async def cancel_soon() -> None:
        await asyncio.sleep(0.4)
        token.cancel()

    start = time.perf_counter()
    with MockLLMServer(mock) as srv:
        canceller = asyncio.ensure_future(cancel_soon())
        result = await run_benchmark(mock_model_config(srv.base_url), load, is_mock_target=True, cancel=token)
        await canceller
    assert time.perf_counter() - start < 3.0
    assert result.status == BenchmarkStatus.CANCELLED and "cancelled after" in (result.status_reason or "")
    s = result.summary
    assert 0 < s.attempted < 500 and s.cancelled >= 1
    assert any(r.status == RequestStatus.CANCELLED for r in result.requests)
    assert s.latency_ms is not None and s.latency_ms.n == s.successful  # completed work is kept


async def test_already_cancelled_runs_nothing() -> None:
    token = CancellationToken()
    token.cancel()
    result, app = await bench(
        MockServerConfig(**FAST), LoadConfig(num_requests=5, warmup_requests=2), cancel=token
    )
    assert result.status == BenchmarkStatus.CANCELLED and app.received == 0 and result.requests == []


async def test_repetitions_are_pooled_and_reported() -> None:
    result, app = await bench(
        MockServerConfig(**FAST),
        LoadConfig(num_requests=6, concurrency=3, repetitions=3, warmup_requests=2, output_tokens=2),
    )
    s = result.summary
    assert app.received == 2 + 18 and s.attempted == 18
    assert [r.repetition for r in s.repetitions] == [0, 1, 2] and all(
        r.successful == 6 for r in s.repetitions
    )
    assert s.duration_s == pytest.approx(sum(r.duration_s for r in s.repetitions))
    assert {r.repetition for r in result.requests if not r.warmup} == {0, 1, 2}
    times = [p["t_s"] for p in build_series(result)["latency_over_time"]]
    assert times == sorted(times)  # repetitions are laid out on one continuous time axis


async def test_gpu_sampler_injection_is_reported() -> None:
    """Uses a FAKE NVML module: verifies wiring only, not real GPU behaviour."""
    result, _ = await bench(
        MockServerConfig(**FAST),
        LoadConfig(num_requests=4, gpu_sample_interval_s=0.01),
        gpu_sampler=GpuSampler(0.01, nvml=FakeNvml()),
    )
    gpu = result.summary.gpu
    assert gpu.available and gpu.devices[0].name == "Fake GPU" and gpu.devices[0].utilization_pct.n >= 2


async def test_api_key_is_sent_from_env_and_never_recorded() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(401, json={"error": {"message": "bad key sk-supersecretvalue1234567890"}})

    model = mock_model_config("http://example.invalid/v1").model_copy(update={"api_key_env": "MY_TEST_KEY"})
    load = LoadConfig(num_requests=2, concurrency=1, stream=False, collect_server_metrics=False)
    result = await run_benchmark(
        model,
        load,
        env={"MY_TEST_KEY": "sk-supersecretvalue1234567890"},
        transport=httpx.MockTransport(handler),
    )
    assert seen == ["Bearer sk-supersecretvalue1234567890"] * 2
    dumped = result.model_dump_json()
    assert "supersecret" not in dumped and "HTTP 401" in dumped


async def test_run_configured_and_sweep_with_mock_target() -> None:
    cfg = BenchmarkConfig(
        name="demo",
        mock=MockServerConfig(ttft_ms=20, per_token_delay_ms=1, max_concurrency=2),
        load=LoadConfig(num_requests=12, output_tokens=2),
    )
    single = await run_configured(cfg)
    assert single.is_mock_target and single.mock is not None and single.status == BenchmarkStatus.COMPLETED
    sweep = await run_sweep(cfg, SweepSpec(parameter="concurrency", values=[1, 2, 6]))
    assert sweep.is_mock_target and [p.status for p in sweep.points] == ["COMPLETED"] * 3
    rows = sweep.table
    assert [r["value"] for r in rows] == [1, 2, 6]
    assert rows[1]["requests_per_second"] > 1.5 * rows[0]["requests_per_second"]  # 2 workers used
    assert rows[2]["latency_p50_ms"] > 2 * rows[1]["latency_p50_ms"]  # beyond the pool: queueing
    assert rows[2]["server_queue_mean"] is None or rows[2]["server_queue_mean"] >= 0


async def test_batch_size_sweep_semantics() -> None:
    cfg = BenchmarkConfig(
        mock=MockServerConfig(ttft_ms=15, per_token_delay_ms=0),
        load=LoadConfig(num_requests=8, concurrency=8, output_tokens=1),
    )
    sweep = await run_sweep(cfg, SweepSpec(parameter="batch_size", values=[1, 8]))
    assert [p.status for p in sweep.points] == ["COMPLETED", "COMPLETED"] and "worker-pool" in sweep.notes[0]
    assert sweep.points[0].result is not None and sweep.points[0].result.mock is not None
    assert sweep.points[0].result.mock.max_concurrency == 1
    assert sweep.table[0]["latency_p95_ms"] > sweep.table[1]["latency_p95_ms"]
    endpoint = BenchmarkConfig(target="endpoint", model=mock_model_config("http://127.0.0.1:9/v1"))
    na = await run_sweep(endpoint, SweepSpec(parameter="batch_size", values=[4]))
    assert na.points[0].status == "NOT_APPLICABLE" and "remote endpoint" in (na.points[0].reason or "")
    assert na.table[0]["requests_per_second"] is None
    with pytest.raises(ValueError):
        await run_sweep(cfg)


async def test_external_mock_url_is_labelled() -> None:
    with MockLLMServer(MockServerConfig(**FAST)) as srv:
        result = await run_configured(
            BenchmarkConfig(load=LoadConfig(num_requests=3, output_tokens=1)), mock_url=srv.base_url
        )
        na = await run_sweep(
            BenchmarkConfig(load=LoadConfig(num_requests=2)),
            SweepSpec(parameter="batch_size", values=[2]),
            mock_url=srv.base_url,
        )
    assert result.is_mock_target and result.mock is None
    assert any("External mock server" in n for n in result.summary.notes)
    assert na.points[0].status == "NOT_APPLICABLE"
