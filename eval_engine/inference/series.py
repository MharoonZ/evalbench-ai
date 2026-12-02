"""Bounded chart series and tabular export of a benchmark result.

The full per-request table can be large (it is stored as an artifact); dashboards get a bounded,
evenly-strided subset so payload size does not grow with the number of requests.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from eval_engine.inference.stats import downsample, histogram
from eval_engine.inference.types import BenchmarkResult, RequestRecord, RequestStatus

MAX_SERIES_POINTS = 500
MAX_REQUEST_SAMPLES = 300

REQUEST_COLUMNS = (
    "index", "repetition", "warmup", "status", "http_status", "scheduled_s", "sent_s", "finished_s",
    "latency_ms", "service_latency_ms", "client_queue_ms", "ttft_ms", "time_per_output_token_ms",
    "inter_token_mean_ms", "inter_token_max_ms", "content_chunks", "input_tokens", "output_tokens",
    "token_source", "streamed", "cost_usd", "error",
)  # fmt: skip


def request_row(r: RequestRecord) -> dict[str, Any]:
    """Flat row for one request (inter-token samples are reduced to mean/max)."""
    row = r.model_dump(mode="json", exclude={"inter_token_ms"})
    gaps = r.inter_token_ms
    row["inter_token_mean_ms"] = sum(gaps) / len(gaps) if gaps else None
    row["inter_token_max_ms"] = max(gaps) if gaps else None
    return {k: row.get(k) for k in REQUEST_COLUMNS}


def requests_csv(records: list[RequestRecord]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(REQUEST_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow({k: ("" if v is None else v) for k, v in request_row(r).items()})
    return buf.getvalue()


def requests_jsonl(records: list[RequestRecord]) -> str:
    return "".join(json.dumps(request_row(r)) + "\n" for r in records)


def build_series(
    result: BenchmarkResult, max_points: int = MAX_SERIES_POINTS, max_requests: int = MAX_REQUEST_SAMPLES
) -> dict[str, Any]:
    """Chart data: latency/TTFT histograms, latency over time, depth over time and request samples.

    Times of later repetitions are offset by the preceding repetitions' spans so that all series share
    one continuous x axis (``t_s``).
    """
    measured = [r for r in result.requests if not r.warmup]
    ok = [r for r in measured if r.status == RequestStatus.OK]
    spans: dict[int, float] = {}
    for r in measured:
        spans[r.repetition] = max(spans.get(r.repetition, 0.0), r.finished_s or 0.0)
    for d in result.depth_samples:
        spans[d.repetition] = max(spans.get(d.repetition, 0.0), d.t_s)
    offsets: dict[int, float] = {}
    total = 0.0
    for rep in sorted(spans):
        offsets[rep] = total
        total += spans[rep]

    by_time = sorted(measured, key=lambda r: offsets.get(r.repetition, 0.0) + (r.finished_s or 0.0))
    latency_over_time = [
        {
            "t_s": offsets.get(r.repetition, 0.0) + (r.finished_s or 0.0),
            "latency_ms": r.latency_ms,
            "ttft_ms": r.ttft_ms,
            "status": r.status.value,
        }
        for r in downsample(by_time, max_points)
    ]
    depth = [
        {
            "t_s": offsets.get(d.repetition, 0.0) + d.t_s,
            "in_flight": d.in_flight,
            "client_queued": d.client_queued,
        }
        for d in downsample(result.depth_samples, max_points)
    ]
    server = [
        {"t_s": offsets.get(s.repetition, 0.0) + s.t_s, "waiting": s.waiting, "running": s.running}
        for s in downsample(result.summary.server_queue.samples, max_points)
    ]
    return {
        "latency_histogram": histogram([r.latency_ms for r in ok if r.latency_ms is not None]),
        "ttft_histogram": histogram([r.ttft_ms for r in ok if r.ttft_ms is not None]),
        "latency_over_time": latency_over_time,
        "in_flight": depth,
        "server_queue": server,
        "requests": [request_row(r) for r in downsample(measured, max_requests)],
        "requests_total": len(measured),
        "requests_truncated": len(measured) > max_requests,
    }
