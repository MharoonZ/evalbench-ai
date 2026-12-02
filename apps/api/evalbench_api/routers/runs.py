"""Evaluation runs: creation, progress, cancellation, results, comparison and reports."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from eval_engine.core.types import Budget, EvaluationTask, JudgeConfig, RunSpec, RunStatus, utcnow
from eval_engine.reporting import (
    CONTENT_TYPES,
    RegressionThreshold,
    ReportUnavailable,
    check_regressions,
    compare_models,
    compare_runs,
    render_report,
)
from evalbench_api.db import session_scope
from evalbench_api.deps import (
    DB,
    Cfg,
    CurrentUser,
    Editor,
    Page,
    Paging,
    audit,
    get_or_404,
    get_project,
    make_page,
    paginate,
)
from evalbench_api.errors import Conflict, NotFound, Unavailable, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import (
    DatasetRow,
    DatasetSample,
    DatasetVersion,
    EvaluationRun,
    EvaluationTaskRow,
    ExecutionTrace,
    MetricResultRow,
    ModelConfigRow,
    RunModel,
    SampleResultRow,
)
from evalbench_api.routers.model_configs import check_policy
from evalbench_api.schemas.common import ORM
from evalbench_api.services import datasets as dataset_svc
from evalbench_api.services import runs as svc
from evalbench_api.services.converters import model_row_to_config, sample_row_to_engine

router = APIRouter(tags=["evaluation runs"])
STALE_AFTER = timedelta(minutes=5)


class RunIn(BaseModel):
    project_id: uuid.UUID
    name: str = Field("", max_length=300)
    task_id: uuid.UUID
    dataset_id: uuid.UUID
    dataset_version: int | None = Field(None, description="Defaults to the latest version at creation time")
    model_config_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=20)
    seed: int = 0
    concurrency: int | None = Field(None, ge=1)
    max_sample_retries: int = Field(1, ge=0, le=5)
    budget: Budget = Field(default_factory=Budget)
    sample_limit: int | None = Field(None, ge=1)
    baseline_run_id: uuid.UUID | None = None
    regression_thresholds: list[RegressionThreshold] = Field(default_factory=list)


class RunModelOut(ORM):
    id: uuid.UUID
    model_config_id: uuid.UUID | None
    label: str
    position: int
    model_snapshot: dict[str, Any]
    summary: dict[str, Any]


class RunOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    task_id: uuid.UUID | None
    dataset_version_id: uuid.UUID
    baseline_run_id: uuid.UUID | None
    name: str
    status: str
    status_reason: str | None
    seed: int
    concurrency: int
    total_cells: int
    completed_cells: int
    failed_cells: int
    cancel_requested: bool
    attempt: int
    config_checksum: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: dict[str, Any]
    is_mock: bool = False
    dataset: dict[str, Any] = {}


class RunDetail(RunOut):
    config_snapshot: dict[str, Any]
    manifest: dict[str, Any]
    regression_thresholds: list[Any]
    run_models: list[RunModelOut]


def _decorate(db: Any, run: EvaluationRun, cls: type[RunOut] = RunOut) -> RunOut:
    out = cls.model_validate(run)
    out.is_mock = any(m.get("provider") == "mock" for m in (run.config_snapshot or {}).get("models", []))
    version = db.get(DatasetVersion, run.dataset_version_id)
    if version is not None:
        out.dataset = {
            "id": str(version.dataset_id),
            "name": version.dataset.name,
            "version": version.version,
            "fingerprint": version.fingerprint,
            "is_synthetic": version.dataset.is_synthetic,
        }
    return out


def _progress(run: EvaluationRun) -> dict[str, Any]:
    total = run.total_cells or 0
    return {
        "run_id": str(run.id),
        "status": run.status,
        "status_reason": run.status_reason,
        "total_cells": total,
        "completed_cells": run.completed_cells,
        "failed_cells": run.failed_cells,
        "percent": round(100 * run.completed_cells / total, 1) if total else 0.0,
        "cancel_requested": run.cancel_requested,
        "terminal": RunStatus(run.status).is_terminal,
        "updated_at": run.updated_at.isoformat() if run.updated_at else None,
    }


@router.post("/runs", response_model=RunDetail, status_code=201)
def create_run(
    body: RunIn,
    db: DB,
    user: Editor,
    settings: Cfg,
    response: Response,
    idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
) -> Any:
    """Create and queue a run. Repeating a request with the same ``Idempotency-Key`` returns the
    original run instead of executing twice."""
    get_project(db, body.project_id)
    if idempotency_key:
        existing = db.scalar(select(EvaluationRun).where(EvaluationRun.project_id == body.project_id, EvaluationRun.idempotency_key == idempotency_key))
        if existing is not None:
            response.status_code = 200
            response.headers["Idempotent-Replay"] = "true"
            return _decorate(db, existing, RunDetail)

    task_row = get_or_404(db, EvaluationTaskRow, body.task_id, "evaluation task")
    dataset = get_or_404(db, DatasetRow, body.dataset_id, "dataset")
    if task_row.project_id != body.project_id or dataset.project_id != body.project_id:
        raise Unprocessable("task and dataset must belong to the run's project")
    if dataset.latest_version == 0:
        raise Unprocessable("dataset has no versions yet")
    version = dataset_svc.get_version(db, dataset, body.dataset_version)
    if version.sample_count == 0:
        raise Unprocessable("dataset version has no samples")
    if len(set(body.model_config_ids)) != len(body.model_config_ids):
        raise Unprocessable("model_config_ids must be unique")

    model_rows = []
    for mid in body.model_config_ids:
        row = get_or_404(db, ModelConfigRow, mid, "model configuration")
        if row.project_id != body.project_id:
            raise Unprocessable(f"model '{row.name}' belongs to a different project")
        check_policy(model_row_to_config(row), settings)
        model_rows.append(row)

    task = EvaluationTask.model_validate(task_row.definition)
    if task_row.judge_model_config_id:
        judge_row = get_or_404(db, ModelConfigRow, task_row.judge_model_config_id, "judge model configuration")
        check_policy(model_row_to_config(judge_row), settings)
        task.judge = JudgeConfig(model=model_row_to_config(judge_row))
    if body.baseline_run_id:
        baseline = get_or_404(db, EvaluationRun, body.baseline_run_id, "baseline run")
        if baseline.project_id != body.project_id:
            raise Unprocessable("baseline run belongs to a different project")
    metric_keys = {s.key for s in task.scorers}
    unknown = [t.metric for t in body.regression_thresholds if t.metric not in metric_keys]
    if unknown:
        raise Unprocessable(f"regression thresholds reference unknown metrics: {unknown}")

    run_id = uuid.uuid4()
    concurrency = min(body.concurrency or settings.default_concurrency, settings.max_concurrency)
    spec = RunSpec(
        run_id=str(run_id),
        name=body.name,
        task=task,
        models=[model_row_to_config(r) for r in model_rows],
        dataset_name=dataset.name,
        dataset_version=version.version,
        dataset_fingerprint=version.fingerprint,
        seed=body.seed,
        concurrency=concurrency,
        max_sample_retries=body.max_sample_retries,
        budget=body.budget,
        sample_limit=body.sample_limit,
    )
    n_samples = min(version.sample_count, body.sample_limit or version.sample_count)
    run = EvaluationRun(
        id=run_id,
        project_id=body.project_id,
        task_id=task_row.id,
        dataset_version_id=version.id,
        baseline_run_id=body.baseline_run_id,
        name=body.name or f"{task.name} · {dataset.name} v{version.version}",
        status=RunStatus.PENDING.value,
        config_snapshot=spec.model_dump(mode="json"),
        config_checksum=spec.config_checksum(),
        seed=body.seed,
        concurrency=concurrency,
        total_cells=n_samples * len(model_rows),
        idempotency_key=idempotency_key,
        regression_thresholds=[t.model_dump() for t in body.regression_thresholds],
        created_by=user.id,
    )
    db.add(run)
    for position, row in enumerate(model_rows):
        db.add(RunModel(run_id=run_id, model_config_id=row.id, label=row.name, position=position, model_snapshot=spec.models[position].model_dump(mode="json")))
    svc.sync_metric_definitions(db)
    svc.transition(run, RunStatus.QUEUED)
    audit(db, user, "run.create", "evaluation_run", run_id, models=[r.name for r in model_rows], dataset_fingerprint=version.fingerprint)
    db.commit()
    job_id = dispatch("evaluation.execute_run", run_id)
    db.refresh(run)
    run.job_id = job_id
    db.commit()
    db.refresh(run)
    return _decorate(db, run, RunDetail)


@router.get("/runs", response_model=Page[RunOut])
def list_runs(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    status: str | None = None,
    task_id: uuid.UUID | None = None,
) -> Any:
    stmt = select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
    if project_id:
        stmt = stmt.where(EvaluationRun.project_id == project_id)
    if status:
        stmt = stmt.where(EvaluationRun.status == status.upper())
    if task_id:
        stmt = stmt.where(EvaluationRun.task_id == task_id)
    rows, total = paginate(db, stmt, paging)
    return make_page([_decorate(db, r) for r in rows], total, paging)


def _run(db: Any, run_id: uuid.UUID) -> EvaluationRun:
    return get_or_404(db, EvaluationRun, run_id, "evaluation run")


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _decorate(db, _run(db, run_id), RunDetail)


@router.get("/runs/{run_id}/progress")
def run_progress(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Polling alternative to the event stream."""
    return _progress(_run(db, run_id))


@router.get("/runs/{run_id}/events")
async def run_events(run_id: uuid.UUID, db: DB, _: CurrentUser) -> StreamingResponse:
    """Server-Sent Events stream of run progress. Closes when the run reaches a terminal state."""
    _run(db, run_id)

    def snapshot() -> dict[str, Any] | None:
        with session_scope() as s:
            run = s.get(EvaluationRun, run_id)
            return _progress(run) if run else None

    async def stream() -> Any:
        last = None
        idle = 0
        while True:
            state = await asyncio.to_thread(snapshot)
            if state is None:
                yield "event: error\ndata: {\"message\": \"run deleted\"}\n\n"
                return
            encoded = json.dumps(state)
            if encoded != last:
                yield f"event: progress\ndata: {encoded}\n\n"
                last, idle = encoded, 0
            else:
                idle += 1
                if idle % 20 == 0:
                    yield ": keep-alive\n\n"
            if state["terminal"]:
                yield f"event: done\ndata: {encoded}\n\n"
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/runs/{run_id}/cancel", response_model=RunOut)
def cancel_run(run_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cancellation. Finished cells are kept; in-flight cells stop at the next checkpoint."""
    run = _run(db, run_id)
    status = RunStatus(run.status)
    if status.is_terminal:
        raise Conflict(f"run is already {run.status}")
    run.cancel_requested = True
    audit(db, user, "run.cancel", "evaluation_run", run.id)
    db.commit()
    return _decorate(db, run)


@router.post("/runs/{run_id}/retry", response_model=RunOut)
def retry_run(run_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Resume a failed, partially completed, cancelled or interrupted run. Completed cells are kept and
    only missing or failed cells are executed again, with the original configuration snapshot."""
    run = _run(db, run_id)
    status = RunStatus(run.status)
    if status == RunStatus.COMPLETED:
        raise Conflict("run already completed; create a new run to evaluate again")
    if status in (RunStatus.RUNNING, RunStatus.QUEUED, RunStatus.PENDING):
        updated = run.updated_at if run.updated_at.tzinfo else run.updated_at.replace(tzinfo=utcnow().tzinfo)
        if utcnow() - updated < STALE_AFTER:
            raise Conflict(f"run is {run.status} and was active recently; cancel it first or wait {int(STALE_AFTER.total_seconds() // 60)} minutes")
        run.status = RunStatus.QUEUED.value
        run.status_reason = "re-queued after interruption"
    else:
        svc.transition(run, RunStatus.QUEUED, f"retry of {status.value} run")
    run.cancel_requested = False
    run.finished_at = None
    audit(db, user, "run.retry", "evaluation_run", run.id, previous_status=status.value)
    db.commit()
    run.job_id = dispatch("evaluation.execute_run", run.id)
    db.commit()
    db.refresh(run)
    return _decorate(db, run)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: uuid.UUID, db: DB, user: Editor) -> None:
    run = _run(db, run_id)
    if not RunStatus(run.status).is_terminal:
        raise Conflict("cancel the run before deleting it")
    audit(db, user, "run.delete", "evaluation_run", run.id, name=run.name)
    db.delete(run)
    db.commit()


# ------------------------------------------------------------------------------------------ results


class MetricOut(BaseModel):
    metric: str
    status: str
    value: float | None
    passed: bool | None
    kind: str
    normalized: bool
    higher_is_better: bool
    details: dict[str, Any]


class SampleResultOut(BaseModel):
    id: uuid.UUID
    model: str
    sample_key: str
    status: str
    passed: bool | None
    output_text: str | None
    failure_category: str | None
    error: str | None
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    tokens_estimated: bool
    cost_usd: float | None
    attempts: int
    metrics: list[MetricOut]
    input_preview: str = ""
    category: str | None = None


def _metric_out(m: MetricResultRow) -> MetricOut:
    details = dict(m.details or {})
    return MetricOut(
        metric=m.metric_key,
        status=m.status,
        value=m.value,
        passed=m.passed,
        kind=details.pop("_kind", "deterministic"),
        normalized=bool(details.pop("_normalized", True)),
        higher_is_better=bool(details.pop("_higher_is_better", True)),
        details=details,
    )


@router.get("/runs/{run_id}/samples", response_model=Page[SampleResultOut])
def list_sample_results(
    run_id: uuid.UUID,
    db: DB,
    _: CurrentUser,
    paging: Paging,
    model: str | None = None,
    status: str | None = None,
    passed: bool | None = None,
    sample_key: str | None = None,
    q: str | None = None,
) -> Any:
    run = _run(db, run_id)
    labels = {rm.id: rm.label for rm in run.run_models}
    stmt = (
        select(SampleResultRow, DatasetSample)
        .join(DatasetSample, SampleResultRow.dataset_sample_id == DatasetSample.id)
        .where(SampleResultRow.run_model_id.in_(labels.keys()))
        .order_by(DatasetSample.position, SampleResultRow.run_model_id)
    )
    if model:
        ids = [i for i, label in labels.items() if label == model]
        stmt = stmt.where(SampleResultRow.run_model_id.in_(ids))
    if status:
        stmt = stmt.where(SampleResultRow.status == status.upper())
    if passed is not None:
        stmt = stmt.where(SampleResultRow.passed.is_(passed))
    if sample_key:
        stmt = stmt.where(SampleResultRow.sample_key == sample_key)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(SampleResultRow.output_text.ilike(like) | DatasetSample.input.ilike(like) | SampleResultRow.sample_key.ilike(like))
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    rows = db.execute(stmt.limit(paging.limit).offset(paging.offset)).all()
    ids = [r[0].id for r in rows]
    metrics: dict[uuid.UUID, list[MetricOut]] = {}
    if ids:
        for m in db.scalars(select(MetricResultRow).where(MetricResultRow.sample_result_id.in_(ids)).order_by(MetricResultRow.metric_key)):
            metrics.setdefault(m.sample_result_id, []).append(_metric_out(m))  # type: ignore[arg-type]
    items = [
        SampleResultOut(
            id=r.id,
            model=labels[r.run_model_id],
            sample_key=r.sample_key,
            status=r.status,
            passed=r.passed,
            output_text=r.output_text,
            failure_category=r.failure_category,
            error=r.error,
            latency_ms=r.latency_ms,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            tokens_estimated=r.tokens_estimated,
            cost_usd=r.cost_usd,
            attempts=r.attempts,
            metrics=metrics.get(r.id, []),
            input_preview=s.input[:300],
            category=s.category,
        )
        for r, s in rows
    ]
    return make_page(items, int(total), paging)


@router.get("/runs/{run_id}/samples/{sample_result_id}")
def get_sample_result(run_id: uuid.UUID, sample_result_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Everything about one (model, sample) cell: dataset sample, prompt, output, metrics and trace."""
    run = _run(db, run_id)
    labels = {rm.id: rm.label for rm in run.run_models}
    row = db.get(SampleResultRow, sample_result_id)
    if row is None or row.run_model_id not in labels:
        raise NotFound("sample result not found in this run")
    sample = db.get(DatasetSample, row.dataset_sample_id)
    metrics = db.scalars(select(MetricResultRow).where(MetricResultRow.sample_result_id == row.id).order_by(MetricResultRow.metric_key))
    trace = db.scalars(select(ExecutionTrace).where(ExecutionTrace.sample_result_id == row.id).order_by(ExecutionTrace.seq))
    siblings = db.execute(
        select(SampleResultRow.id, SampleResultRow.run_model_id, SampleResultRow.status, SampleResultRow.passed).where(
            SampleResultRow.dataset_sample_id == row.dataset_sample_id, SampleResultRow.run_model_id.in_(labels.keys())
        )
    ).all()
    return {
        "id": str(row.id),
        "run_id": str(run.id),
        "model": labels[row.run_model_id],
        "sample": sample_row_to_engine(sample).model_dump(mode="json") if sample else None,
        "status": row.status,
        "passed": row.passed,
        "prompt": row.prompt,
        "output_text": row.output_text,
        "structured_output": row.structured_output,
        "tool_calls": row.tool_calls,
        "failure_category": row.failure_category,
        "error": row.error,
        "finish_reason": row.finish_reason,
        "request_id": row.request_id,
        "usage": {"input_tokens": row.input_tokens, "output_tokens": row.output_tokens, "estimated": row.tokens_estimated},
        "latency_ms": row.latency_ms,
        "ttft_ms": row.ttft_ms,
        "cost_usd": row.cost_usd,
        "attempts": row.attempts,
        "metrics": [_metric_out(m).model_dump() for m in metrics],
        "trace": [
            {"seq": t.seq, "type": t.event_type, "name": t.name, "payload": t.payload, "error": t.error, "duration_ms": t.duration_ms, "timestamp": t.occurred_at.isoformat()}
            for t in trace
        ],
        "other_models": [{"id": str(i), "model": labels[rm], "status": st, "passed": p} for i, rm, st, p in siblings if i != row.id],
    }


@router.get("/runs/{run_id}/metrics")
def run_metrics(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Aggregate metric results per model, including counts of failed / unsupported / missing results."""
    run = _run(db, run_id)
    out = []
    for rm in run.run_models:
        rows = db.scalars(select(MetricResultRow).where(MetricResultRow.run_model_id == rm.id, MetricResultRow.scope == "aggregate").order_by(MetricResultRow.metric_key))
        out.append({"model": rm.label, "summary": rm.summary, "metrics": [{"metric": m.metric_key, "status": m.status, "value": m.value, **(m.details or {})} for m in rows]})
    return {"run_id": str(run.id), "status": run.status, "models": out}


@router.get("/runs/{run_id}/compare")
def compare_run_models(run_id: uuid.UUID, db: DB, _: CurrentUser, model_a: str, model_b: str, include_samples: bool = True) -> Any:
    """Paired statistical comparison of two models inside one run (delta = B − A)."""
    run = _run(db, run_id)
    result = svc.load_run_result(db, run)
    try:
        cmp = compare_models(result, model_a, model_b, include_samples=include_samples)
    except KeyError as exc:
        raise NotFound(str(exc).strip("'\"")) from exc
    return cmp.model_dump(mode="json")


@router.get("/compare")
def compare_two_runs(db: DB, _: CurrentUser, baseline: uuid.UUID, candidate: uuid.UUID, model: str | None = None, include_samples: bool = False) -> Any:
    """Compare a candidate run against a baseline run on their shared samples."""
    a, b = svc.load_run_result(db, _run(db, baseline)), svc.load_run_result(db, _run(db, candidate))
    return compare_runs(a, b, model, include_samples=include_samples).model_dump(mode="json")


@router.get("/runs/{run_id}/regression")
def regression_gate(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Evaluate this run's regression thresholds against its baseline run (for CI gates)."""
    run = _run(db, run_id)
    if run.baseline_run_id is None:
        raise Unprocessable("this run has no baseline run")
    if not RunStatus(run.status).is_terminal:
        raise Conflict("run has not finished yet")
    cmp = compare_runs(svc.load_run_result(db, _run(db, run.baseline_run_id)), svc.load_run_result(db, run), include_samples=False)
    thresholds = [RegressionThreshold.model_validate(t) for t in run.regression_thresholds]
    return {"baseline_run_id": str(run.baseline_run_id), "comparison": cmp.model_dump(mode="json"), "gate": check_regressions(cmp, thresholds).model_dump()}


@router.get("/runs/{run_id}/report", tags=["reports"])
def run_report(run_id: uuid.UUID, db: DB, _: CurrentUser, format: Annotated[str, Query(pattern="^(json|jsonl|csv|md|html|pdf)$")] = "html", download: bool = True) -> Response:
    """Export a self-contained report in JSON, JSONL, CSV, Markdown, HTML or (optional) PDF."""
    run = _run(db, run_id)
    result = svc.load_run_result(db, run)
    try:
        body = render_report(result, format)
    except ReportUnavailable as exc:
        raise Unavailable(str(exc)) from exc
    headers = {"Content-Disposition": f'attachment; filename="evalbench-run-{run.id}.{format}"'} if download else {}
    return Response(body, media_type=CONTENT_TYPES[format], headers=headers)


@router.get("/runs/{run_id}/logs", tags=["reports"])
def run_logs(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Response:
    """Exportable JSONL execution log (every trace event of every cell)."""
    run = _run(db, run_id)
    labels = {rm.id: rm.label for rm in run.run_models}
    rows = db.execute(
        select(ExecutionTrace, SampleResultRow.sample_key, SampleResultRow.run_model_id)
        .join(SampleResultRow, ExecutionTrace.sample_result_id == SampleResultRow.id)
        .where(SampleResultRow.run_model_id.in_(labels.keys()))
        .order_by(SampleResultRow.sample_key, SampleResultRow.run_model_id, ExecutionTrace.seq)
    ).all()
    lines = [
        json.dumps({"sample": key, "model": labels[rm], "seq": t.seq, "type": t.event_type, "name": t.name, "timestamp": t.occurred_at.isoformat(), "duration_ms": t.duration_ms, "error": t.error, "payload": t.payload}, default=str)
        for t, key, rm in rows
    ]
    return Response("\n".join(lines) + ("\n" if lines else ""), media_type="application/x-ndjson", headers={"Content-Disposition": f'attachment; filename="evalbench-run-{run.id}-log.jsonl"'})
