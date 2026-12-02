"""Inference benchmark orchestration: job bodies, persistence and target resolution.

One ``inference_benchmarks`` row is one benchmark. ``config["kind"]`` distinguishes a single benchmark
(``benchmark``), one point of a sweep (``sweep_point``; rows of a sweep share ``group_id``) and the
numerical precision experiment (``precision``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from typing import Any

from sqlalchemy import select

from eval_engine.core.cancel import CancellationToken, CancelledError
from eval_engine.inference import (
    BenchmarkConfig,
    BenchmarkProgress,
    BenchmarkResult,
    BenchmarkSummary,
    build_series,
    comparison_row,
    requests_csv,
    run_configured,
)
from eval_engine.inference.stats import downsample
from eval_engine.providers.redaction import redact
from eval_engine.reporting import build_manifest
from evalbench_api.config import get_settings
from evalbench_api.db import session_scope, utcnow
from evalbench_api.models import Artifact, InferenceBenchmark
from evalbench_api.storage import get_store, save_artifact

log = logging.getLogger("evalbench.inference")

KIND_BENCHMARK, KIND_SWEEP_POINT, KIND_PRECISION = "benchmark", "sweep_point", "precision"
TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}
MOCK_URL_ENV = "EVALBENCH_MOCK_LLM_URL"
WATCH_INTERVAL_S = 0.5


def external_mock_url() -> str | None:
    """Base URL (including ``/v1``) of a shared mock server, when the deployment provides one."""
    url = (os.environ.get(MOCK_URL_ENV) or "").strip().rstrip("/")
    if not url:
        return None
    return url if url.endswith("/v1") else f"{url}/v1"


class _Watcher:
    """Polls ``cancel_requested`` and persists progress from a side thread.

    Doing this from inside the load generator's event loop would block it on database I/O and add
    latency to the very requests being measured, so the loop only reads a flag and writes a variable.
    """

    def __init__(self, row_id: uuid.UUID) -> None:
        self.row_id = row_id
        self.token = CancellationToken()
        self._latest: dict[str, Any] | None = None
        self._written: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="inference-watch", daemon=True)

    def progress(self, p: BenchmarkProgress) -> None:
        self._latest = p.model_dump()

    def _loop(self) -> None:
        while not self._stop.wait(WATCH_INTERVAL_S):
            try:
                with session_scope() as db:
                    row = db.get(InferenceBenchmark, self.row_id)
                    if row is None or row.cancel_requested:
                        self.token.cancel()
                    if row is not None and self._latest is not None and self._latest != self._written:
                        self._written = self._latest
                        row.summary = {"progress": self._latest}
            except Exception:  # monitoring must never take the benchmark down
                log.debug("inference watcher poll failed", exc_info=True)

    def __enter__(self) -> _Watcher:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def _begin(row_id: uuid.UUID) -> dict[str, Any] | None:
    """Move a row to RUNNING and return its config; ``None`` when there is nothing to do."""
    with session_scope() as db:
        row = db.get(InferenceBenchmark, row_id)
        if row is None:
            log.warning("inference benchmark %s vanished before execution", row_id)
            return None
        if row.status in TERMINAL:
            return None  # delivered twice: the first delivery already finished
        if row.cancel_requested:
            row.status, row.finished_at = "CANCELLED", utcnow()
            row.summary = {"status_reason": "cancelled before execution started"}
            return None
        row.status, row.error = "RUNNING", None
        row.started_at = utcnow()
        return dict(row.config)


def _fail(row_id: uuid.UUID, exc: BaseException) -> None:
    with session_scope() as db:
        row = db.get(InferenceBenchmark, row_id)
        if row is not None and row.status not in TERMINAL:
            row.status = "FAILED"
            row.error = redact(f"{type(exc).__name__}: {exc}")[:2000]
            row.finished_at = utcnow()


def _store_result(row_id: uuid.UUID, result: BenchmarkResult) -> None:
    series = build_series(result)
    series["gpu"] = [s.model_dump() for s in downsample(result.summary.gpu.samples, 500)]
    # Bulky sample lists live in `series` (bounded) and in the artifact (complete), not in the summary.
    summary = result.summary.model_dump(
        mode="json", exclude={"server_queue": {"samples"}, "gpu": {"samples"}}
    )
    summary["status_reason"] = result.status_reason
    with session_scope() as db:
        row = db.get(InferenceBenchmark, row_id)
        if row is None:
            return
        if row.requests_artifact_id is not None:  # re-delivered job: replace the earlier table
            old = db.get(Artifact, row.requests_artifact_id)
            row.requests_artifact_id = None
            if old is not None:
                get_store().delete(old.storage_key)
                db.delete(old)
        artifact = save_artifact(
            db,
            data=requests_csv(result.requests).encode(),
            name=f"inference-requests-{row.id}.csv",
            kind="inference_requests",
            content_type="text/csv",
            project_id=row.project_id,
            owner_type="inference_benchmark",
            owner_id=row.id,
        )
        row.requests_artifact_id = artifact.id
        row.summary, row.series = summary, series
        row.manifest = build_manifest(
            inference={
                "target_url": redact(result.target_url),
                "model_id": result.model_id,
                "is_mock_target": result.is_mock_target,
                "mock_server": "external"
                if result.is_mock_target and result.mock is None
                else ("in_process" if result.is_mock_target else None),
                "load": result.load.model_dump(mode="json"),
                "seed": result.load.seed,
            }
        )
        row.status = result.status.value
        row.error = (
            redact(result.status_reason or "no request succeeded")[:2000]
            if result.status.value == "FAILED"
            else None
        )
        row.finished_at = utcnow()


def _run_row(row_id: uuid.UUID) -> None:
    stored = _begin(row_id)
    if stored is None:
        return
    try:
        config = BenchmarkConfig.model_validate(stored["config"])
        if config.target == "endpoint":
            # The policy may have been tightened since the row was created; enforce it at use, too.
            from evalbench_api.routers.model_configs import check_policy

            assert config.model is not None
            check_policy(config.model, get_settings())
        mock_url = external_mock_url() if config.target == "mock" else None
        with _Watcher(row_id) as watcher:
            result = asyncio.run(
                run_configured(config, mock_url=mock_url, cancel=watcher.token, progress=watcher.progress)
            )
        _store_result(row_id, result)
    except Exception as exc:
        log.exception("inference benchmark %s failed", row_id)
        _fail(row_id, exc)


def execute_benchmark(benchmark_id: str) -> None:
    """Job body for a single benchmark. Safe to deliver twice (a finished row is left untouched; an
    interrupted one is measured again from scratch, since partial load tests cannot be resumed)."""
    _run_row(uuid.UUID(str(benchmark_id)))


def execute_sweep(group_id: str) -> None:
    """Job body for a sweep: points run one after another so they never compete for client or server."""
    gid = uuid.UUID(str(group_id))
    with session_scope() as db:
        rows = list(db.scalars(select(InferenceBenchmark).where(InferenceBenchmark.group_id == gid)))
        ordered = sorted(rows, key=lambda r: (r.config.get("sweep") or {}).get("position", 0))
        ids = [r.id for r in ordered if r.config.get("kind") == KIND_SWEEP_POINT]
    for row_id in ids:
        _run_row(row_id)


def execute_precision(benchmark_id: str) -> None:
    """Job body for the numerical precision experiment (CPU tiny-model demo, flagged synthetic)."""
    row_id = uuid.UUID(str(benchmark_id))
    stored = _begin(row_id)
    if stored is None:
        return
    try:
        try:
            from eval_engine.inference.precision import PrecisionConfig, run_precision_experiment
        except ImportError as exc:
            raise RuntimeError(
                "unavailable: the precision experiment needs the optional torch extra (uv sync --extra torch)"
            ) from exc
        with _Watcher(row_id) as watcher:
            report = run_precision_experiment(
                PrecisionConfig.model_validate(stored["config"]), cancel=watcher.token
            )
    except CancelledError:
        with session_scope() as db:
            row = db.get(InferenceBenchmark, row_id)
            if row is not None:
                row.status, row.finished_at = "CANCELLED", utcnow()
                row.summary = {"status_reason": "cancelled between precision variants"}
        return
    except Exception as exc:
        log.exception("precision experiment %s failed", row_id)
        _fail(row_id, exc)
        return
    with session_scope() as db:
        row = db.get(InferenceBenchmark, row_id)
        if row is None:
            return
        row.summary = report.model_dump(mode="json")
        row.series = {}
        row.manifest = build_manifest(
            inference={
                "kind": KIND_PRECISION,
                "seed": report.config.get("seed"),
                "is_synthetic": report.is_synthetic,
            }
        )
        unsupported = [v.name for v in report.variants if v.status != "ok"]
        row.status = "PARTIALLY_COMPLETED" if unsupported else "COMPLETED"
        if unsupported:
            row.summary = {
                **row.summary,
                "status_reason": f"variants not executed on this device: {', '.join(unsupported)}",
            }
        row.finished_at = utcnow()


def stored_summary(row: InferenceBenchmark) -> BenchmarkSummary | None:
    """The row's summary as an engine model, or None while it has not produced one."""
    if row.config.get("kind") == KIND_PRECISION or "mode" not in (row.summary or {}):
        return None
    return BenchmarkSummary.model_validate(
        {k: v for k, v in row.summary.items() if k not in ("status_reason", "progress")}
    )


def sweep_table(rows: list[InferenceBenchmark]) -> list[dict[str, Any]]:
    """Comparison table of a sweep group, ordered by position. Unfinished points have ``None`` metrics."""
    table = []
    for row in sorted(rows, key=lambda r: (r.config.get("sweep") or {}).get("position", 0)):
        sweep = row.config.get("sweep") or {}
        entry = comparison_row(
            str(sweep.get("parameter")),
            float(sweep.get("value", 0)),
            row.status,
            stored_summary(row),
            row.error or (row.summary or {}).get("status_reason"),
        )
        entry["benchmark_id"] = str(row.id)
        entry["name"] = row.name
        table.append(entry)
    return table
