"""Evaluation run persistence and execution."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from collections import defaultdict
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    Dataset,
    RunResult,
    RunSpec,
    RunStatus,
    SampleResult,
    assert_transition,
    utcnow,
)
from eval_engine.providers.redaction import redact
from eval_engine.reporting.manifest import build_manifest
from eval_engine.runners.runner import EvaluationRunner
from eval_engine.scorers.aggregation import summarize_run
from eval_engine.scorers.base import list_scorers
from evalbench_api.db import session_scope
from evalbench_api.models import (
    DatasetSample,
    DatasetVersion,
    EvaluationRun,
    ExecutionTrace,
    MetricDefinition,
    MetricResultRow,
    SampleResultRow,
)
from evalbench_api.services.converters import result_row_to_engine, sample_row_to_engine

log = logging.getLogger("evalbench.runs")
_def_lock = threading.Lock()


def sync_metric_definitions(db: Session) -> None:
    """Register every built-in scorer as a metric definition (idempotent)."""
    existing = {d.key for d in db.scalars(select(MetricDefinition))}
    for info in list_scorers():
        if info.name not in existing:
            db.add(
                MetricDefinition(
                    key=info.name,
                    display_name=info.name.replace("_", " ").title(),
                    kind=info.kind.value,
                    description=info.description,
                    normalized=info.normalized,
                    higher_is_better=info.higher_is_better,
                    scorer=info.name,
                )
            )
    db.flush()


def metric_definition_id(db: Session, key: str, kind: str, normalized: bool, higher_is_better: bool) -> uuid.UUID:
    row = db.scalar(select(MetricDefinition).where(MetricDefinition.key == key))
    if row is not None:
        return row.id
    with _def_lock:
        try:
            with db.begin_nested():
                row = MetricDefinition(
                    key=key, display_name=key.replace("_", " ").title(), kind=kind, normalized=normalized, higher_is_better=higher_is_better
                )
                db.add(row)
                db.flush()
            return row.id
        except IntegrityError:  # created concurrently by another worker
            return db.scalars(select(MetricDefinition.id).where(MetricDefinition.key == key)).one()


def transition(run: EvaluationRun, new: RunStatus, reason: str | None = None) -> None:
    assert_transition(run.status, new)
    run.status = new.value
    if reason is not None or new in (RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.COMPLETED):
        run.status_reason = reason


def load_dataset(db: Session, version: DatasetVersion) -> Dataset:
    rows = db.scalars(select(DatasetSample).where(DatasetSample.dataset_version_id == version.id).order_by(DatasetSample.position))
    return Dataset(
        name=version.dataset.name,
        version=version.version,
        samples=[sample_row_to_engine(r) for r in rows],
        is_synthetic=version.dataset.is_synthetic,
    )


def load_results(db: Session, run: EvaluationRun, labels: list[str] | None = None) -> list[SampleResult]:
    out: list[SampleResult] = []
    for rm in run.run_models:
        if labels and rm.label not in labels:
            continue
        rows = list(db.scalars(select(SampleResultRow).where(SampleResultRow.run_model_id == rm.id)))
        metrics: dict[uuid.UUID, list[MetricResultRow]] = defaultdict(list)
        for m in db.scalars(select(MetricResultRow).where(MetricResultRow.run_model_id == rm.id, MetricResultRow.scope == "sample")):
            if m.sample_result_id is not None:
                metrics[m.sample_result_id].append(m)
        out.extend(result_row_to_engine(r, rm.label, metrics.get(r.id, [])) for r in rows)
    return out


def load_run_result(db: Session, run: EvaluationRun) -> RunResult:
    """Rebuild the engine-level result of a stored run (reports, comparisons)."""
    spec = RunSpec.model_validate(run.config_snapshot)
    results = sorted(load_results(db, run), key=lambda r: (r.model_name, r.sample_id))
    version = db.get(DatasetVersion, run.dataset_version_id)
    samples = {s.id: s for s in load_dataset(db, version).samples} if version else None
    return RunResult(
        spec=spec,
        status=RunStatus(run.status),
        started_at=run.started_at,
        finished_at=run.finished_at,
        results=results,
        summaries=summarize_run(spec, results, samples),
        manifest=run.manifest or {},
        status_reason=run.status_reason,
    )


class SqlRunStore:
    """RunStore backed by the relational schema. Each call uses its own short transaction."""

    def __init__(self, run_id: uuid.UUID) -> None:
        self.run_id = run_id
        with session_scope() as db:
            run = db.get(EvaluationRun, run_id)
            assert run is not None
            self.run_models = {rm.label: rm.id for rm in run.run_models}
            self.samples: dict[str, uuid.UUID] = dict(
                db.execute(select(DatasetSample.sample_key, DatasetSample.id).where(DatasetSample.dataset_version_id == run.dataset_version_id)).all()  # type: ignore[arg-type]
            )
        self._last_progress = 0.0

    def load_results(self, run_id: str) -> list[SampleResult]:
        with session_scope() as db:
            run = db.get(EvaluationRun, self.run_id)
            assert run is not None
            return load_results(db, run)

    def save_result(self, run_id: str, result: SampleResult) -> None:
        rm_id = self.run_models[result.model_name]
        sample_id = self.samples[result.sample_id]
        resp = result.response
        fields: dict[str, Any] = {
            "sample_key": result.sample_id,
            "status": result.status.value,
            "passed": result.passed,
            "prompt": result.prompt,
            "output_text": resp.output_text if resp else None,
            "structured_output": resp.structured_output if resp else None,
            "tool_calls": [tc.model_dump(mode="json") for tc in resp.tool_calls] if resp else [],
            "failure_category": result.failure_category.value if result.failure_category else None,
            "error": redact(result.error) if result.error else None,
            "finish_reason": resp.finish_reason if resp else None,
            "request_id": resp.request_id if resp else None,
            "input_tokens": resp.usage.input_tokens if resp else None,
            "output_tokens": resp.usage.output_tokens if resp else None,
            "tokens_estimated": resp.usage.estimated if resp else False,
            "latency_ms": resp.timing.latency_ms if resp else None,
            "ttft_ms": resp.timing.ttft_ms if resp else None,
            "cost_usd": result.cost_usd,
            "attempts": result.attempts,
        }
        with session_scope() as db:
            row = db.scalar(select(SampleResultRow).where(SampleResultRow.run_model_id == rm_id, SampleResultRow.dataset_sample_id == sample_id))
            if row is None:
                row = SampleResultRow(
                    run_model_id=rm_id,
                    dataset_sample_id=sample_id,
                    idempotency_key=hashlib.sha256(f"{self.run_id}:{rm_id}:{sample_id}".encode()).hexdigest(),
                    **fields,
                )
                db.add(row)
                db.flush()
            else:
                for k, v in fields.items():
                    setattr(row, k, v)
                db.execute(delete(MetricResultRow).where(MetricResultRow.sample_result_id == row.id))
                db.execute(delete(ExecutionTrace).where(ExecutionTrace.sample_result_id == row.id))
                db.flush()
            for m in result.metrics:
                details = dict(m.details)
                details.update({"_kind": m.kind.value, "_normalized": m.normalized, "_higher_is_better": m.higher_is_better})
                db.add(
                    MetricResultRow(
                        metric_definition_id=metric_definition_id(db, m.metric, m.kind.value, m.normalized, m.higher_is_better),
                        run_model_id=rm_id,
                        sample_result_id=row.id,
                        scope="sample",
                        metric_key=m.metric,
                        status=m.status.value,
                        value=m.value,
                        passed=m.passed,
                        details=details,
                    )
                )
            for ev in result.trace.events:
                db.add(
                    ExecutionTrace(
                        sample_result_id=row.id,
                        seq=ev.seq,
                        event_type=ev.type,
                        name=ev.name[:300],
                        payload=ev.payload,
                        error=redact(ev.error) if ev.error else None,
                        duration_ms=ev.duration_ms,
                        occurred_at=ev.timestamp,
                    )
                )

    def set_status(self, run_id: str, status: RunStatus, **info: Any) -> None:
        return None  # run status transitions are owned by execute_run

    def progress(self, run_id: str, done: int, total: int, failed: int) -> None:
        now = time.monotonic()
        if done < total and now - self._last_progress < 0.2:
            return
        self._last_progress = now
        with session_scope() as db:
            db.execute(
                update(EvaluationRun)
                .where(EvaluationRun.id == self.run_id)
                .values(completed_cells=done, total_cells=total, failed_cells=failed, updated_at=utcnow())
            )


def _cancel_probe(run_id: uuid.UUID) -> CancellationToken:
    state = {"checked": 0.0, "value": False}

    def probe() -> bool:
        now = time.monotonic()
        if now - state["checked"] < 0.3:
            return bool(state["value"])
        state["checked"] = now
        with session_scope() as db:
            state["value"] = bool(db.scalar(select(EvaluationRun.cancel_requested).where(EvaluationRun.id == run_id)))
        return bool(state["value"])

    return CancellationToken(probe)


def store_aggregates(db: Session, run: EvaluationRun, result: RunResult) -> None:
    for rm in run.run_models:
        summary = result.summaries.get(rm.label)
        if summary is None:
            continue
        rm.summary = summary.model_dump(mode="json")
        db.execute(delete(MetricResultRow).where(MetricResultRow.run_model_id == rm.id, MetricResultRow.scope == "aggregate"))
        for key, agg in summary.metrics.items():
            db.add(
                MetricResultRow(
                    metric_definition_id=metric_definition_id(db, key, agg.kind.value, agg.normalized, agg.higher_is_better),
                    run_model_id=rm.id,
                    scope="aggregate",
                    metric_key=key,
                    status="OK" if agg.mean is not None else "MISSING_DATA",
                    value=agg.mean,
                    details=agg.model_dump(mode="json"),
                )
            )
    run.summary = {
        "models": {name: s.model_dump(mode="json") for name, s in result.summaries.items()},
        "primary_metric": result.spec.task.primary,
    }


def execute_run(run_id: str) -> None:
    """Job body: execute (or resume) an evaluation run. Safe to deliver more than once."""
    rid = uuid.UUID(str(run_id))
    with session_scope() as db:
        run = db.get(EvaluationRun, rid)
        if run is None:
            log.warning("run %s vanished before execution", rid)
            return
        status = RunStatus(run.status)
        if status.is_terminal:
            return  # only an explicit retry (which re-queues) may restart a finished run
        if run.cancel_requested:
            transition(run, RunStatus.CANCELLED, "cancelled before execution started")
            run.finished_at = utcnow()
            return
        if status != RunStatus.RUNNING:  # RUNNING here means: re-delivered after a worker loss -> resume
            transition(run, RunStatus.RUNNING)
        run.attempt += 1
        run.started_at = run.started_at or utcnow()
        spec = RunSpec.model_validate(run.config_snapshot)
        version = db.get(DatasetVersion, run.dataset_version_id)
        assert version is not None
        dataset = load_dataset(db, version)

    try:
        store = SqlRunStore(rid)
        result = EvaluationRunner(store=store).run_sync(spec, dataset, _cancel_probe(rid))
        result.manifest = build_manifest(spec, dataset_version_id=str(run.dataset_version_id))
    except Exception as exc:
        log.exception("run %s failed", rid)
        with session_scope() as db:
            run = db.get(EvaluationRun, rid)
            if run is not None and not RunStatus(run.status).is_terminal:
                transition(run, RunStatus.FAILED, redact(f"{type(exc).__name__}: {exc}")[:2000])
                run.finished_at = utcnow()
        return

    with session_scope() as db:
        run = db.get(EvaluationRun, rid)
        assert run is not None
        store_aggregates(db, run, result)
        run.manifest = result.manifest
        total = len(spec.models) * len({r.sample_id for r in result.results}) if result.results else run.total_cells
        run.total_cells = max(total, run.total_cells)
        run.completed_cells = len(result.results)
        run.failed_cells = sum(r.status.value == "FAILED" for r in result.results)
        transition(run, result.status, result.status_reason)
        run.finished_at = utcnow()
