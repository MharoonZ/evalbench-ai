"""LLM inference performance benchmarks: single runs, sweeps and the numerical precision experiment."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import uuid
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import APIRouter
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from eval_engine.core.types import ModelConfig
from eval_engine.inference import (
    OPENAI_STYLE_PROVIDERS,
    BenchmarkConfig,
    EndpointConfigError,
    LoadConfig,
    MockServerConfig,
    SweepSpec,
    chat_completions_url,
)
from eval_engine.inference.gpu import load_nvml
from eval_engine.inference.sweep import BATCH_NOT_APPLICABLE, TABLE_COLUMNS, apply_sweep_value
from evalbench_api.config import Settings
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
from evalbench_api.models import Artifact, InferenceBenchmark, ModelConfigRow
from evalbench_api.routers.model_configs import check_policy
from evalbench_api.services import inference as svc
from evalbench_api.services.converters import model_row_to_config
from evalbench_api.storage import get_store, read_artifact

router = APIRouter(prefix="/inference", tags=["inference benchmarking"])

MAX_TOTAL_REQUESTS = 20_000
MAX_API_CONCURRENCY = 256
MAX_SWEEP_POINTS = 12


class BenchmarkIn(BaseModel):
    """A benchmark against the built-in mock target or a registered OpenAI-compatible model."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    project_id: uuid.UUID
    name: str = Field("", max_length=300)
    target: Literal["mock", "model"] = "mock"
    model_config_id: uuid.UUID | None = Field(None, description="Required for target='model'")
    load: LoadConfig = Field(default_factory=LoadConfig)
    mock: MockServerConfig = Field(default_factory=MockServerConfig, description="Only used by target='mock'")


class SweepIn(BenchmarkIn):
    sweep: SweepSpec


class PrecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    name: str = Field("", max_length=300)
    config: dict[str, Any] = Field(
        default_factory=dict, description="PrecisionConfig fields (seed, variants, train_steps, ...)"
    )


class BenchmarkOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: uuid.UUID
    project_id: uuid.UUID
    model_config_id: uuid.UUID | None
    name: str
    kind: str
    group_id: uuid.UUID | None
    status: str
    status_reason: str | None
    error: str | None
    cancel_requested: bool
    is_mock_target: bool
    is_synthetic: bool = Field(
        ..., description="True for the mock target and for the tiny-model precision demo"
    )
    target: str | None
    sweep: dict[str, Any] | None
    config: dict[str, Any]
    summary: dict[str, Any]
    progress: dict[str, Any] | None
    requests_artifact_id: uuid.UUID | None
    requests_download_url: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class BenchmarkDetail(BenchmarkOut):
    series: dict[str, Any]
    manifest: dict[str, Any]


class SweepOut(BaseModel):
    group_id: uuid.UUID
    parameter: str
    is_mock_target: bool
    status: str
    columns: list[str]
    table: list[dict[str, Any]]
    items: list[BenchmarkOut]
    notes: list[str]


def _out(row: InferenceBenchmark, cls: type[BenchmarkOut] = BenchmarkOut) -> BenchmarkOut:
    kind = row.config.get("kind", svc.KIND_BENCHMARK)
    summary = dict(row.summary or {})
    progress = summary.pop("progress", None)
    reason = summary.pop("status_reason", None)
    data: dict[str, Any] = {
        "id": row.id,
        "project_id": row.project_id,
        "model_config_id": row.model_config_id,
        "name": row.name,
        "kind": kind,
        "group_id": row.group_id,
        "status": row.status,
        "status_reason": reason,
        "error": row.error,
        "cancel_requested": row.cancel_requested,
        "is_mock_target": row.is_mock_target,
        "is_synthetic": row.is_mock_target or kind == svc.KIND_PRECISION,
        "target": None if kind == svc.KIND_PRECISION else ("mock" if row.is_mock_target else "model"),
        "sweep": row.config.get("sweep"),
        "config": row.config.get("config", {}),
        "summary": summary,
        "progress": progress,
        "requests_artifact_id": row.requests_artifact_id,
        "requests_download_url": f"/api/v1/inference/benchmarks/{row.id}/requests"
        if row.requests_artifact_id
        else None,
        "created_at": row.created_at,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
    }
    if cls is BenchmarkDetail:
        data.update(series=row.series or {}, manifest=row.manifest or {})
    return cls(**data)


def _resolve(body: BenchmarkIn, db: Any, settings: Settings) -> tuple[BenchmarkConfig, ModelConfigRow | None]:
    """Validate the request against deployment policy and build the engine configuration."""
    get_project(db, body.project_id)
    load = body.load
    if load.num_requests * load.repetitions + load.warmup_requests > MAX_TOTAL_REQUESTS:
        raise Unprocessable(
            f"num_requests x repetitions + warmup_requests must not exceed {MAX_TOTAL_REQUESTS}",
            details={"field": "load.num_requests"},
        )
    if load.concurrency > MAX_API_CONCURRENCY:
        raise Unprocessable(
            f"concurrency must not exceed {MAX_API_CONCURRENCY}", details={"field": "load.concurrency"}
        )
    if load.tokenizer_path:
        # A server-side filesystem path chosen by an API client is not something to open.
        raise Unprocessable(
            "tokenizer_path is only supported by the CLI/SDK; API benchmarks use provider usage or labelled estimates",
            details={"field": "load.tokenizer_path"},
        )

    if body.target == "mock":
        if body.model_config_id is not None:
            raise Unprocessable(
                "model_config_id must not be set for target 'mock'", details={"field": "model_config_id"}
            )
        if load.metrics_url:
            raise Unprocessable(
                "metrics_url cannot be overridden for the mock target", details={"field": "load.metrics_url"}
            )
        return BenchmarkConfig(
            name=body.name or "mock benchmark", target="mock", mock=body.mock, load=load
        ), None

    if body.model_config_id is None:
        raise Unprocessable(
            "model_config_id is required for target 'model'", details={"field": "model_config_id"}
        )
    row = get_or_404(db, ModelConfigRow, body.model_config_id, "model configuration")
    if row.project_id != body.project_id:
        raise Unprocessable(f"model '{row.name}' belongs to a different project")
    if row.archived:
        raise Unprocessable(f"model '{row.name}' is archived")
    cfg: ModelConfig = model_row_to_config(row)
    if cfg.provider not in OPENAI_STYLE_PROVIDERS:
        hint = " Use target 'mock' for the offline load-test target." if cfg.provider == "mock" else ""
        raise Unprocessable(
            f"provider '{cfg.provider}' has no OpenAI-compatible chat completions endpoint to load-test; supported providers: {', '.join(OPENAI_STYLE_PROVIDERS)}.{hint}",
            details={"field": "model_config_id"},
        )
    check_policy(cfg, settings)
    try:
        url = chat_completions_url(cfg)
    except EndpointConfigError as exc:
        raise Unprocessable(str(exc), details={"field": "model_config_id"}) from exc
    # Pin the resolved endpoint so the policy check covers provider default URLs as well.
    cfg = cfg.model_copy(update={"base_url": url})
    check_policy(cfg, settings)
    if load.metrics_url:
        metrics = urlparse(load.metrics_url)
        if (
            metrics.scheme not in ("http", "https")
            or metrics.hostname != urlparse(url).hostname
            or metrics.username
            or metrics.password
        ):
            raise Unprocessable(
                "metrics_url must be an http(s) URL on the same host as the model endpoint",
                details={"field": "load.metrics_url"},
            )
    return BenchmarkConfig(
        name=body.name or f"{row.name} benchmark", target="endpoint", model=cfg, load=load
    ), row


def _new_row(
    body: BenchmarkIn, config: BenchmarkConfig, model_row: ModelConfigRow | None, kind: str, **extra: Any
) -> InferenceBenchmark:
    return InferenceBenchmark(
        id=uuid.uuid4(),
        project_id=body.project_id,
        model_config_id=model_row.id if model_row else None,
        name=config.name,
        status="QUEUED",
        is_mock_target=config.target == "mock",
        config={"kind": kind, "config": config.model_dump(mode="json", exclude={"sweep"}), **extra},
        summary={},
        series={},
    )


@router.get("/capabilities")
def capabilities(_: CurrentUser) -> Any:
    """What this deployment can measure (so the UI can explain unavailable metrics up front)."""
    nvml, reason = load_nvml()
    if nvml is not None:
        try:
            count = int(nvml.nvmlDeviceGetCount())
            nvml.nvmlShutdown()
        except Exception as exc:
            count, reason = 0, f"NVML device enumeration failed ({type(exc).__name__})"
        if count == 0:
            reason = reason or "NVML reports no GPU devices"
    else:
        count = 0
    torch_ok = importlib.util.find_spec("torch") is not None
    external = svc.external_mock_url()
    return {
        "mock_target": {
            "available": True,
            "mode": "external" if external else "in_process",
            "url": external,
            "is_synthetic": True,
        },
        "supported_providers": list(OPENAI_STYLE_PROVIDERS),
        "sweep_parameters": ["input_tokens", "concurrency", "request_rate", "output_tokens", "batch_size"],
        "batch_size_note": "batch_size applies only to the in-process mock target (its worker-pool size). "
        + BATCH_NOT_APPLICABLE,
        "gpu": {"available": count > 0, "device_count": count, "reason": None if count > 0 else reason},
        "precision": {
            "available": torch_ok,
            "reason": None if torch_ok else "the optional torch extra is not installed",
            "variants": ["float32", "bfloat16", "float16", "int8_dynamic"],
            "is_synthetic": True,
            "note": "CPU tiny-model demo; GPU paths are untested",
        },
        "limits": {
            "max_total_requests": MAX_TOTAL_REQUESTS,
            "max_concurrency": MAX_API_CONCURRENCY,
            "max_sweep_points": MAX_SWEEP_POINTS,
        },
    }


@router.post("/benchmarks", response_model=BenchmarkDetail, status_code=201)
def create_benchmark(body: BenchmarkIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Queue one benchmark (job ``inference.benchmark``)."""
    config, model_row = _resolve(body, db, settings)
    row = _new_row(body, config, model_row, svc.KIND_BENCHMARK)
    db.add(row)
    audit(
        db,
        user,
        "inference.benchmark.create",
        "inference_benchmark",
        row.id,
        target=body.target,
        mode=config.load.mode,
    )
    db.commit()
    job_id = dispatch("inference.benchmark", row.id)
    db.refresh(row)
    row.job_id = job_id
    db.commit()
    db.refresh(row)
    return _out(row, BenchmarkDetail)


@router.post("/sweeps", response_model=SweepOut, status_code=201)
def create_sweep(body: SweepIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Queue a comparison experiment: one benchmark per value, sharing ``group_id`` (job ``inference.sweep``)."""
    config, model_row = _resolve(body, db, settings)
    spec = body.sweep
    if len(spec.values) > MAX_SWEEP_POINTS:
        raise Unprocessable(
            f"a sweep may have at most {MAX_SWEEP_POINTS} values", details={"field": "sweep.values"}
        )
    if spec.parameter == "batch_size" and (config.target != "mock" or svc.external_mock_url()):
        reason = (
            BATCH_NOT_APPLICABLE
            if config.target != "mock"
            else "the shared mock-llm service cannot be reconfigured per benchmark"
        )
        raise Unprocessable(
            f"batch_size sweep is not applicable: {reason}", details={"field": "sweep.parameter"}
        )
    group_id = uuid.uuid4()
    rows = []
    for position, value in enumerate(spec.values):
        try:
            point = apply_sweep_value(config, spec.parameter, value)
        except ValueError as exc:
            raise Unprocessable(
                f"sweep value {value:g} is not valid for {spec.parameter}: {str(exc).splitlines()[-1].strip()}",
                details={"field": "sweep.values"},
            ) from exc
        assert point is not None
        if point.load.concurrency > MAX_API_CONCURRENCY:
            raise Unprocessable(
                f"concurrency must not exceed {MAX_API_CONCURRENCY}", details={"field": "sweep.values"}
            )
        if point.load.num_requests * point.load.repetitions + point.load.warmup_requests > MAX_TOTAL_REQUESTS:
            raise Unprocessable(
                f"each sweep point is limited to {MAX_TOTAL_REQUESTS} requests",
                details={"field": "sweep.values"},
            )
        row = _new_row(
            body,
            point,
            model_row,
            svc.KIND_SWEEP_POINT,
            sweep={"parameter": spec.parameter, "value": value, "position": position},
        )
        row.group_id = group_id
        db.add(row)
        rows.append(row)
    audit(
        db,
        user,
        "inference.sweep.create",
        "inference_sweep",
        group_id,
        parameter=spec.parameter,
        points=len(rows),
    )
    db.commit()
    job_id = dispatch("inference.sweep", group_id)
    for row in rows:
        db.refresh(row)
        row.job_id = job_id
    db.commit()
    return _sweep_out(db, group_id)


@router.post("/precision", response_model=BenchmarkDetail, status_code=201)
def create_precision(body: PrecisionIn, db: DB, user: Editor) -> Any:
    """Queue the numerical precision experiment on the built-in tiny CPU model (job ``inference.precision``).

    The result (``summary``) is a ``PrecisionReport`` and is flagged synthetic.
    """
    get_project(db, body.project_id)
    if importlib.util.find_spec("torch") is None:
        raise Unavailable("the precision experiment needs the optional torch extra (uv sync --extra torch)")
    from pydantic import ValidationError

    from eval_engine.inference.precision import PrecisionConfig

    try:
        config = PrecisionConfig.model_validate(body.config)
    except ValidationError as exc:
        raise Unprocessable(
            "invalid precision configuration",
            details=[
                {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()
            ],
        ) from exc
    if config.d_model % config.n_heads:
        raise Unprocessable("d_model must be divisible by n_heads", details={"field": "config.d_model"})
    if config.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise Unavailable(
                "device 'cuda' requested but this deployment has no CUDA GPU; the GPU precision path is untested"
            )
    row = InferenceBenchmark(
        id=uuid.uuid4(),
        project_id=body.project_id,
        name=body.name or "numerical precision (tiny synthetic model)",
        status="QUEUED",
        is_mock_target=False,
        config={"kind": svc.KIND_PRECISION, "config": config.model_dump(mode="json"), "is_synthetic": True},
        summary={},
        series={},
    )
    db.add(row)
    audit(db, user, "inference.precision.create", "inference_benchmark", row.id)
    db.commit()
    job_id = dispatch("inference.precision", row.id)
    db.refresh(row)
    row.job_id = job_id
    db.commit()
    db.refresh(row)
    return _out(row, BenchmarkDetail)


@router.get("/benchmarks", response_model=Page[BenchmarkOut])
def list_benchmarks(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    status: str | None = None,
    group_id: uuid.UUID | None = None,
    kind: Literal["benchmark", "sweep_point", "precision"] | None = None,
) -> Any:
    """List benchmarks, newest first (summary without chart series). Sweep points and precision
    experiments are rows of the same collection; filter them with ``kind`` / ``group_id``."""
    stmt = select(InferenceBenchmark).order_by(InferenceBenchmark.created_at.desc(), InferenceBenchmark.id)
    if project_id:
        stmt = stmt.where(InferenceBenchmark.project_id == project_id)
    if status:
        stmt = stmt.where(InferenceBenchmark.status == status.upper())
    if group_id:
        stmt = stmt.where(InferenceBenchmark.group_id == group_id)
    if kind is None:
        rows, total = paginate(db, stmt, paging)
        return make_page([_out(r) for r in rows], total, paging)
    # `kind` lives inside the JSON config; filter in Python so the query stays portable across SQLite/PostgreSQL.
    matching = [r for r in db.scalars(stmt) if r.config.get("kind", svc.KIND_BENCHMARK) == kind]
    return make_page(
        [_out(r) for r in matching[paging.offset : paging.offset + paging.limit]], len(matching), paging
    )


@router.get("/benchmarks/{benchmark_id}", response_model=BenchmarkDetail)
def get_benchmark(benchmark_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _out(get_or_404(db, InferenceBenchmark, benchmark_id, "inference benchmark"), BenchmarkDetail)


@router.post("/benchmarks/{benchmark_id}/cancel", response_model=BenchmarkOut)
def cancel_benchmark(benchmark_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cooperative cancellation. In-flight requests are aborted within about a second."""
    row = get_or_404(db, InferenceBenchmark, benchmark_id, "inference benchmark")
    if row.status in svc.TERMINAL:
        raise Conflict(f"benchmark is already {row.status}")
    row.cancel_requested = True
    audit(db, user, "inference.benchmark.cancel", "inference_benchmark", row.id)
    db.commit()
    db.refresh(row)
    return _out(row)


@router.delete("/benchmarks/{benchmark_id}", status_code=204)
def delete_benchmark(benchmark_id: uuid.UUID, db: DB, user: Editor) -> None:
    """Delete a finished benchmark and its request table."""
    row = get_or_404(db, InferenceBenchmark, benchmark_id, "inference benchmark")
    if row.status not in svc.TERMINAL:
        raise Conflict("cancel the benchmark before deleting it")
    artifact = db.get(Artifact, row.requests_artifact_id) if row.requests_artifact_id else None
    row.requests_artifact_id = None
    db.flush()
    if artifact is not None:
        get_store().delete(artifact.storage_key)
        db.delete(artifact)
    db.delete(row)
    audit(db, user, "inference.benchmark.delete", "inference_benchmark", benchmark_id)
    db.commit()


@router.get("/benchmarks/{benchmark_id}/requests")
def download_requests(
    benchmark_id: uuid.UUID, db: DB, _: CurrentUser, format: Literal["csv", "jsonl"] = "csv"
) -> Response:
    """The complete per-request table (warm-up rows included and flagged) as CSV or JSON Lines."""
    row = get_or_404(db, InferenceBenchmark, benchmark_id, "inference benchmark")
    artifact = db.get(Artifact, row.requests_artifact_id) if row.requests_artifact_id else None
    if artifact is None:
        raise NotFound(
            "this benchmark has no request table (it has not finished, or it is a precision experiment)"
        )
    data = read_artifact(artifact)
    if format == "csv":
        return Response(
            data,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="inference-requests-{row.id}.csv"'},
        )
    lines = [
        json.dumps({k: (None if v == "" else v) for k, v in rec.items()})
        for rec in csv.DictReader(io.StringIO(data.decode()))
    ]
    body = "\n".join(lines) + ("\n" if lines else "")
    return Response(
        body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="inference-requests-{row.id}.jsonl"'},
    )


def _group_status(statuses: list[str]) -> str:
    if all(s in ("QUEUED", "PENDING") for s in statuses):
        return "QUEUED"
    if any(s not in svc.TERMINAL for s in statuses):
        return "RUNNING"
    if all(s == "COMPLETED" for s in statuses):
        return "COMPLETED"
    if all(s == "CANCELLED" for s in statuses):
        return "CANCELLED"
    if all(s == "FAILED" for s in statuses):
        return "FAILED"
    return "PARTIALLY_COMPLETED"


def _sweep_out(db: Any, group_id: uuid.UUID) -> SweepOut:
    rows = [
        r
        for r in db.scalars(select(InferenceBenchmark).where(InferenceBenchmark.group_id == group_id))
        if r.config.get("kind") == svc.KIND_SWEEP_POINT
    ]
    if not rows:
        raise NotFound(f"inference sweep {group_id} not found")
    rows.sort(key=lambda r: (r.config.get("sweep") or {}).get("position", 0))
    parameter = str((rows[0].config.get("sweep") or {}).get("parameter"))
    is_mock = all(r.is_mock_target for r in rows)
    notes = []
    if is_mock:
        notes.append("Mock target: every point measures the synthetic mock LLM server, not a model.")
    if parameter == "batch_size":
        notes.append(
            "batch_size maps to the mock server's worker-pool size (max_concurrency); it is not a model batch size."
        )
    return SweepOut(
        group_id=group_id,
        parameter=parameter,
        is_mock_target=is_mock,
        status=_group_status([r.status for r in rows]),
        columns=["parameter", *TABLE_COLUMNS, "reason", "benchmark_id", "name"],
        table=svc.sweep_table(rows),
        items=[_out(r) for r in rows],
        notes=notes,
    )


@router.get("/sweeps/{group_id}", response_model=SweepOut)
def get_sweep(group_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Comparison table of a sweep: one row per value with throughput, latency percentiles and error rates."""
    return _sweep_out(db, group_id)


@router.post("/sweeps/{group_id}/cancel", response_model=SweepOut)
def cancel_sweep(group_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Cancel every unfinished point of a sweep."""
    out = _sweep_out(db, group_id)
    pending = [
        r
        for r in db.scalars(select(InferenceBenchmark).where(InferenceBenchmark.group_id == group_id))
        if r.status not in svc.TERMINAL
    ]
    if not pending:
        raise Conflict(f"sweep is already {out.status}")
    for row in pending:
        row.cancel_requested = True
    audit(db, user, "inference.sweep.cancel", "inference_sweep", group_id)
    db.commit()
    return _sweep_out(db, group_id)
