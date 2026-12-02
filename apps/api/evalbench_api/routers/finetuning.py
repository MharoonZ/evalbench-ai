"""Fine-tuning laboratory: capabilities, training runs (create / poll / cancel), checkpoints, data checks."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from sqlalchemy import select

from eval_engine.fine_tuning import (
    DataConfig,
    DataContaminationError,
    DataValidationError,
    default_config,
    detect_capabilities,
    parse_chat_records,
    parse_preference_records,
    prepare_splits,
)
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
from evalbench_api.errors import Conflict, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import ModelCheckpoint, TrainingRun
from evalbench_api.schemas.common import ORM
from evalbench_api.services import finetuning as svc

router = APIRouter(prefix="/finetuning", tags=["fine-tuning"])

MethodName = Literal["sft", "lora", "qlora", "dpo"]


class TrainingRunIn(BaseModel):
    project_id: uuid.UUID
    name: str = Field("", max_length=300)
    method: MethodName = "sft"
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Partial FineTuneConfig merged over the tiny synthetic CPU demo defaults (see GET /finetuning/default-config)",
    )
    train_records: list[dict[str, Any]] | None = Field(None, description="Inline training data instead of the bundled synthetic set")
    test_records: list[dict[str, Any]] | None = Field(None, description="Inline held-out data (requires train_records)")


class CheckpointOut(ORM):
    id: uuid.UUID
    training_run_id: uuid.UUID
    step: int
    epoch: float | None
    path: str
    size_bytes: int | None
    sha256: str | None
    metrics: dict[str, Any]
    is_best: bool
    created_at: datetime
    exists: bool = Field(True, description="False when the directory is no longer on this server's disk")


class TrainingRunOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    method: str
    base_model: str
    status: str
    error: str | None
    cancel_requested: bool
    executed_on: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    is_synthetic_demo: bool = False
    disclaimer: str | None = None
    progress: dict[str, Any] = {}
    summary: dict[str, Any] = {}


class TrainingRunDetail(TrainingRunOut):
    config: dict[str, Any]
    history: list[Any]
    metrics: dict[str, Any]
    parameters: dict[str, Any] | None = None
    data_report: dict[str, Any]
    base_eval: dict[str, Any]
    tuned_eval: dict[str, Any]
    comparison: dict[str, Any] | None = None
    hardware: dict[str, Any]
    manifest: dict[str, Any]
    checkpoints: list[CheckpointOut] = []


class DataCheckIn(BaseModel):
    kind: Literal["instruction", "preference"] = "instruction"
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=svc.MAX_INLINE_RECORDS)
    test_records: list[dict[str, Any]] | None = Field(None, max_length=svc.MAX_INLINE_RECORDS)
    split_ratios: dict[str, float] | None = None
    deduplicate: bool = True
    on_contamination: Literal["report", "fail", "drop"] = "report"
    seed: int = 0


def _eval_headline(report: dict[str, Any]) -> dict[str, Any]:
    def estimate(key: str) -> Any:
        value = report.get(key)
        return value.get("estimate") if isinstance(value, dict) else None

    if report.get("kind") == "preference":
        return {"preference_accuracy": estimate("preference_accuracy"), "preference_margin": estimate("preference_margin")}
    return {"loss": report.get("loss"), "perplexity": report.get("perplexity"), "exact_match": estimate("exact_match"), "token_f1": estimate("token_f1")}


def _decorate(run: TrainingRun, cls: type[TrainingRunOut] = TrainingRunOut) -> TrainingRunOut:
    out = cls.model_validate(run)
    metrics, config = run.metrics or {}, run.config or {}
    tiny = (config.get("model") or {}).get("kind", "tiny") == "tiny"
    default_data = (config.get("dpo") or {}).get("preferences_train_path") is None if run.method == "dpo" else (config.get("data") or {}).get("train_path") is None
    out.is_synthetic_demo = bool(metrics.get("is_synthetic_demo", tiny and default_data))
    out.disclaimer = metrics.get("disclaimer") or (svc.DISCLAIMER if tiny else None)
    history = run.history or []
    total = (metrics.get("plan") or {}).get("total_steps") or metrics.get("planned_steps")
    step = int(history[-1]["step"]) if history else 0
    out.progress = {
        "stage": metrics.get("stage", "queued" if run.status == "QUEUED" else None),
        "step": step,
        "total_steps": total,
        "percent": round(100 * step / total, 1) if total else None,
        "history_points": len(history),
        "terminal": run.status in svc.TERMINAL,
    }
    last_train = next((r.get("train_loss") for r in reversed(history) if r.get("train_loss") is not None), None)
    last_eval = next((r.get("eval_loss") for r in reversed(history) if r.get("eval_loss") is not None), None)
    out.summary = {
        "last_train_loss": last_train,
        "last_eval_loss": last_eval,
        "best_eval_loss": metrics.get("best_eval_loss"),
        "train_duration_s": metrics.get("train_duration_s"),
        "trainable_parameters": (metrics.get("parameters") or {}).get("trainable"),
        "total_parameters": (metrics.get("parameters") or {}).get("total"),
        "base": _eval_headline(run.base_eval or {}) if run.base_eval else None,
        "tuned": _eval_headline(run.tuned_eval or {}) if run.tuned_eval else None,
        "comparison_summary": (metrics.get("comparison") or {}).get("summary"),
        "contaminated_prompts": ((run.data_report or {}).get("contamination") or {}).get("total"),
    }
    if isinstance(out, TrainingRunDetail):
        out.parameters = metrics.get("parameters")
        out.comparison = metrics.get("comparison")
        out.checkpoints = [_checkpoint(c) for c in run.checkpoints]
    return out


def _checkpoint(row: ModelCheckpoint) -> CheckpointOut:
    from pathlib import Path

    out = CheckpointOut.model_validate(row)
    out.exists = Path(row.path).is_dir()
    return out


@router.get("/capabilities")
def capabilities(_: CurrentUser) -> dict[str, Any]:
    """What this deployment can actually run: libraries, CUDA, GPU details and per-method availability."""
    return {**detect_capabilities().model_dump(mode="json"), "demo": svc.describe_demo()}


@router.get("/default-config")
def get_default_config(_: CurrentUser, method: Annotated[MethodName, Query()] = "sft") -> dict[str, Any]:
    """The tiny synthetic CPU demo configuration for ``method`` - the base that ``config`` overrides are merged into."""
    cfg = default_config(method).model_dump(mode="json")
    cfg["output_dir"] = "<artifact_dir>/finetuning/<run id>"
    return {"method": method, "is_synthetic_demo": True, "disclaimer": svc.DISCLAIMER, "config": cfg}


@router.post("/data/check")
def check_data(body: DataCheckIn, _: CurrentUser) -> dict[str, Any]:
    """Validate records (roles, duplicates, train/eval contamination, split sizes) without training anything."""
    parser = parse_preference_records if body.kind == "preference" else parse_chat_records
    try:
        train = parser(body.records)
        test = parser(body.test_records) if body.test_records else None
        data_cfg = DataConfig(deduplicate=body.deduplicate, on_contamination=body.on_contamination, **({"split_ratios": body.split_ratios} if body.split_ratios else {}))
    except DataValidationError as exc:
        return {"ok": False, "errors": (exc.errors or [str(exc)])[:100], "report": None}
    except ValueError as exc:
        raise Unprocessable(str(exc)) from exc
    try:
        report = prepare_splits(train, None, test, data_cfg, seed=body.seed, kind=body.kind)[1]
    except DataContaminationError as exc:
        return {"ok": False, "errors": [str(exc)], "report": exc.report}
    except DataValidationError as exc:
        return {"ok": False, "errors": (exc.errors or [str(exc)])[:100], "report": None}
    return {"ok": True, "errors": [], "report": report.model_dump(mode="json")}


@router.post("/runs", response_model=TrainingRunDetail, status_code=201)
def create_training_run(body: TrainingRunIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Queue a training run. With an empty ``config`` this is the tiny synthetic CPU demonstration.

    Returns 503 (``unavailable``) with the list of requirements when the method or device cannot run in
    this deployment (for example QLoRA without bitsandbytes + CUDA).
    """
    get_project(db, body.project_id)
    run_id = uuid.uuid4()
    try:
        cfg = svc.build_config(body.method, body.config, run_id, settings, train_records=body.train_records, test_records=body.test_records)
        svc.check_runnable(cfg)
    except Exception:
        svc.delete_run_files(run_id, settings)
        raise
    if body.name:
        cfg.name = body.name
    run = TrainingRun(
        id=run_id,
        project_id=body.project_id,
        name=cfg.name,
        method=cfg.method,
        base_model=cfg.model.label[:300],
        config=cfg.model_dump(mode="json"),
        status="QUEUED",
        executed_on="cpu" if not detect_capabilities().cuda or cfg.device == "cpu" else "cuda",
    )
    db.add(run)
    audit(db, user, "training_run.create", "training_run", run.id, method=cfg.method, base_model=cfg.model.label)
    db.commit()
    run.job_id = dispatch("finetuning.train", run.id)
    db.commit()
    db.refresh(run)
    return _decorate(run, TrainingRunDetail)


@router.get("/runs", response_model=Page[TrainingRunOut])
def list_training_runs(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    status: str | None = None,
    method: str | None = None,
) -> Any:
    stmt = select(TrainingRun).order_by(TrainingRun.created_at.desc(), TrainingRun.id)
    if project_id:
        stmt = stmt.where(TrainingRun.project_id == project_id)
    if status:
        stmt = stmt.where(TrainingRun.status == status.upper())
    if method:
        stmt = stmt.where(TrainingRun.method == method)
    rows, total = paginate(db, stmt, paging)
    return make_page([_decorate(r) for r in rows], total, paging)


@router.get("/runs/{run_id}", response_model=TrainingRunDetail)
def get_training_run(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _decorate(get_or_404(db, TrainingRun, run_id, "training run"), TrainingRunDetail)


@router.get("/runs/{run_id}/history")
def get_history(run_id: uuid.UUID, db: DB, _: CurrentUser, after_step: Annotated[int, Query(ge=0)] = 0) -> dict[str, Any]:
    """Loss-curve points with ``step > after_step`` - poll this while a run is RUNNING."""
    run = get_or_404(db, TrainingRun, run_id, "training run")
    items = [r for r in (run.history or []) if int(r.get("step", 0)) > after_step]
    decorated = _decorate(run)
    return {
        "run_id": str(run.id),
        "status": run.status,
        "terminal": run.status in svc.TERMINAL,
        "progress": decorated.progress,
        "last_step": int(run.history[-1]["step"]) if run.history else 0,
        "items": items,
        "series": {key: [r.get(key) for r in items] for key in ("step", "epoch", "train_loss", "eval_loss", "learning_rate", "elapsed_s")},
    }


@router.get("/runs/{run_id}/checkpoints", response_model=list[CheckpointOut])
def list_checkpoints(run_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    run = get_or_404(db, TrainingRun, run_id, "training run")
    return [_checkpoint(c) for c in run.checkpoints]


@router.post("/runs/{run_id}/cancel", response_model=TrainingRunOut)
def cancel_training_run(run_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cancellation. A queued run is cancelled immediately; a running one stops after its current step."""
    run = get_or_404(db, TrainingRun, run_id, "training run")
    if run.status in svc.TERMINAL:
        raise Conflict(f"training run is already {run.status}")
    run.cancel_requested = True
    if run.status in ("PENDING", "QUEUED"):
        from eval_engine.core.types import utcnow

        run.status, run.finished_at, run.error = "CANCELLED", utcnow(), "cancelled before execution started"
    audit(db, user, "training_run.cancel", "training_run", run.id)
    db.commit()
    db.refresh(run)
    return _decorate(run)


@router.delete("/runs/{run_id}", status_code=204)
def delete_training_run(run_id: uuid.UUID, db: DB, user: Editor, settings: Cfg) -> None:
    """Delete a finished run, its checkpoint rows and its local artifact directory."""
    run = get_or_404(db, TrainingRun, run_id, "training run")
    if run.status not in svc.TERMINAL:
        raise Conflict("cancel the training run before deleting it")
    audit(db, user, "training_run.delete", "training_run", run.id, name=run.name)
    db.delete(run)
    db.commit()
    svc.delete_run_files(run_id, settings)
