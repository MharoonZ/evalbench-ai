"""Fine-tuning laboratory: request validation, job execution and persistence of training runs.

The engine (``eval_engine.fine_tuning``) knows nothing about the database; this module turns its callbacks
into incremental updates of ``training_runs`` (so loss curves can be polled while a job runs), mirrors
checkpoints into ``model_checkpoints`` and enforces where a request may read data from and write to.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import delete, select

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import utcnow
from eval_engine.fine_tuning import (
    METHODS,
    CheckpointInfo,
    DataContaminationError,
    DataValidationError,
    FineTuneConfig,
    FineTuneResult,
    FineTuningError,
    FineTuningUnavailable,
    StepRecord,
    benchmark_dir,
    default_config,
    detect_capabilities,
    ensure_method_available,
    run_finetune,
)
from eval_engine.fine_tuning.modeling import resolve_device
from eval_engine.fine_tuning.tiny import DISCLAIMER
from eval_engine.providers.redaction import redact
from eval_engine.reporting import build_manifest
from evalbench_api.config import Settings, get_settings
from evalbench_api.db import session_scope
from evalbench_api.errors import Unavailable, Unprocessable
from evalbench_api.models import ModelCheckpoint, TrainingRun

log = logging.getLogger("evalbench.finetuning")

TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}
FLUSH_INTERVAL_S = 0.5  # how often history / cancellation are synchronised with the database
MAX_INLINE_RECORDS = 20_000
_PATH_FIELDS: tuple[tuple[str, ...], ...] = (
    ("data", "train_path"),
    ("data", "validation_path"),
    ("data", "test_path"),
    ("dpo", "preferences_train_path"),
    ("dpo", "preferences_test_path"),
    ("model", "tiny", "corpus_path"),
    ("model", "tiny", "dialogues_path"),
    ("training", "resume_from_checkpoint"),
)


def run_root(settings: Settings | None = None) -> Path:
    return ((settings or get_settings()).artifact_dir / "finetuning").resolve()


def run_dir(run_id: uuid.UUID | str, settings: Settings | None = None) -> Path:
    return run_root(settings) / str(run_id)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _inside(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved == root or root in resolved.parents for root in roots)


def _looks_local(name: str) -> bool:
    return name.startswith(("/", ".", "~")) or Path(name).exists() or name.count("/") > 1


def build_config(
    method: str,
    overrides: dict[str, Any] | None,
    run_id: uuid.UUID,
    settings: Settings,
    *,
    train_records: list[Any] | None = None,
    test_records: list[Any] | None = None,
) -> FineTuneConfig:
    """Merge the request into the tiny-demo defaults and validate it for server-side execution.

    The API is stricter than the CLI: files may only be read from the bundled benchmark directory or the
    artifact directory, and every output goes to ``<artifact_dir>/finetuning/<run id>`` no matter what the
    request says, so a request can neither read arbitrary server files nor write outside the artifact store.
    """
    if method not in METHODS:
        raise Unprocessable(f"unknown fine-tuning method '{method}'", details={"supported": list(METHODS)})
    overrides = dict(overrides or {})
    if overrides.get("method", method) != method:
        raise Unprocessable("config.method contradicts the requested method")
    merged = _deep_merge(default_config(method).model_dump(mode="json"), overrides)
    merged["method"] = method
    target = run_dir(run_id, settings)
    merged["output_dir"] = str(target)
    try:
        cfg = FineTuneConfig.model_validate(merged)
    except ValidationError as exc:
        details = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()]
        raise Unprocessable("invalid fine-tuning configuration", details=details) from exc

    roots = [benchmark_dir().resolve(), settings.artifact_dir.resolve()]
    for field in _PATH_FIELDS:
        node: Any = cfg
        for part in field:
            node = getattr(node, part)
        if node is None or node == "latest":
            continue
        if not _inside(Path(node), roots):
            raise Unprocessable(f"config.{'.'.join(field)} must point inside the bundled benchmark directory or the artifact directory")
        if not Path(node).exists():
            raise Unprocessable(f"config.{'.'.join(field)} does not exist: {node}")
    if cfg.model.kind == "pretrained":
        name = str(cfg.model.name_or_path)
        if _looks_local(name):
            if not _inside(Path(name), roots):
                raise Unprocessable("config.model.name_or_path must be a Hugging Face Hub id or a directory inside the artifact directory")
            if not Path(name).is_dir():
                raise Unprocessable(f"config.model.name_or_path is not an existing model directory: {name}")

    if test_records is not None and train_records is None:
        raise Unprocessable("test_records requires train_records")
    for records, name in ((train_records, "train"), (test_records, "test")):
        if records is None:
            continue
        if len(records) > min(MAX_INLINE_RECORDS, settings.max_upload_samples):
            raise Unprocessable(f"too many inline {name} records (limit {min(MAX_INLINE_RECORDS, settings.max_upload_samples)})")
        path = target / "data" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        if method == "dpo":
            setattr(cfg.dpo, f"preferences_{name}_path", str(path))
        else:
            setattr(cfg.data, f"{name}_path", str(path))
    return cfg


def check_runnable(cfg: FineTuneConfig) -> None:
    """Translate engine unavailability into the API's 503 with the list of requirements."""
    try:
        ensure_method_available(cfg.method)
        if cfg.method == "dpo" and cfg.dpo.use_lora:
            ensure_method_available("lora")
        resolve_device(cfg.device)
    except FineTuningUnavailable as exc:
        raise Unavailable(str(exc), details=exc.details()) from exc


def _file_sha256(path: str | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest(cfg: FineTuneConfig, result: FineTuneResult | None) -> dict[str, Any]:
    sources = result.data_report.sources if result else {}
    caps = detect_capabilities()
    return build_manifest(
        None,
        kind="fine_tuning",
        method=cfg.method,
        seed=cfg.seed,
        config_sha256=hashlib.sha256(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode()).hexdigest(),
        base_model=cfg.model.label,
        is_synthetic_demo=cfg.is_synthetic_demo,
        executed_on=result.executed_on if result else None,
        data_files={name: {"path": path, "sha256": _file_sha256(path)} for name, path in sources.items()},
        fine_tuning_packages=caps.versions,
        cuda_available=caps.cuda,
    )


class _Recorder:
    """Buffers engine callbacks and writes them to the run row at a bounded rate."""

    def __init__(self, run_id: uuid.UUID, history: list[dict[str, Any]]) -> None:
        self.run_id = run_id
        self.records: dict[int, dict[str, Any]] = {int(r["step"]): r for r in history if isinstance(r, dict) and "step" in r}
        self.pending: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.dirty = False
        self.last_flush = 0.0
        self.cancel_requested = False
        self.last_probe = 0.0

    def log(self, record: StepRecord) -> None:
        self.records[record.step] = record.model_dump(mode="json")
        self.dirty = True
        if time.monotonic() - self.last_flush >= FLUSH_INTERVAL_S:
            self.flush()

    def stage(self, name: str, payload: dict[str, Any]) -> None:
        self.metrics["stage"] = name
        for key in ("hardware", "executed_on", "data_report", "base_eval"):
            if key in payload:
                self.pending[key] = payload[key]
        for key in ("plan", "parameters", "dpo_backend", "base_parameters"):
            if key in payload:
                self.metrics[key] = payload[key]
        self.dirty = True
        self.flush()

    def checkpoint(self, info: CheckpointInfo) -> None:
        with session_scope() as db:
            upsert_checkpoint(db, self.run_id, info)

    def flush(self) -> None:
        self.last_flush = self.last_probe = time.monotonic()
        with session_scope() as db:
            run = db.get(TrainingRun, self.run_id)
            if run is None:
                self.cancel_requested = True  # the row was deleted: stop working on it
                return
            self.cancel_requested = bool(run.cancel_requested)
            if not self.dirty:
                return
            run.history = [self.records[s] for s in sorted(self.records)]
            run.metrics = {**(run.metrics or {}), **self.metrics}
            for key, value in self.pending.items():
                setattr(run, key, value)
        self.pending, self.dirty = {}, False

    def probe(self) -> bool:
        if not self.cancel_requested and time.monotonic() - self.last_probe >= FLUSH_INTERVAL_S:
            self.flush()
        return self.cancel_requested


def upsert_checkpoint(db: Any, run_id: uuid.UUID, info: CheckpointInfo) -> None:
    row = db.scalar(select(ModelCheckpoint).where(ModelCheckpoint.training_run_id == run_id, ModelCheckpoint.step == info.step))
    if row is None:
        row = ModelCheckpoint(training_run_id=run_id, step=info.step, path=info.path)
        db.add(row)
    row.epoch, row.path, row.size_bytes, row.sha256 = info.epoch, info.path, info.size_bytes, info.sha256
    row.metrics, row.is_best = dict(info.metrics), info.is_best


def sync_checkpoints(db: Any, run_id: uuid.UUID, checkpoints: list[CheckpointInfo]) -> None:
    """Make ``model_checkpoints`` match what is on disk after retention (pruned checkpoints disappear)."""
    keep = {c.step for c in checkpoints}
    if keep:
        db.execute(delete(ModelCheckpoint).where(ModelCheckpoint.training_run_id == run_id, ModelCheckpoint.step.not_in(keep)))
    else:
        db.execute(delete(ModelCheckpoint).where(ModelCheckpoint.training_run_id == run_id))
    for info in checkpoints:
        upsert_checkpoint(db, run_id, info)


def _finish(run_id: uuid.UUID, status: str, *, error: str | None = None, **fields: Any) -> None:
    with session_scope() as db:
        run = db.get(TrainingRun, run_id)
        if run is None or run.status in TERMINAL:
            return
        run.status, run.error, run.finished_at = status, error, utcnow()
        metrics = fields.pop("metrics", None)
        if metrics is not None:
            run.metrics = {**(run.metrics or {}), **metrics}
        for key, value in fields.items():
            setattr(run, key, value)


def execute_training_run(run_id: str) -> None:
    """Job body. Safe to deliver twice: a finished run is left alone and an interrupted one resumes from
    its newest checkpoint instead of starting over."""
    rid = uuid.UUID(str(run_id))
    with session_scope() as db:
        run = db.get(TrainingRun, rid)
        if run is None:
            log.warning("training run %s vanished before execution", rid)
            return
        if run.status in TERMINAL:
            return
        if run.cancel_requested:
            run.status, run.finished_at, run.error = "CANCELLED", utcnow(), "cancelled before execution started"
            return
        redelivered = run.status == "RUNNING"
        run.status = "RUNNING"
        run.started_at = run.started_at or utcnow()
        cfg = FineTuneConfig.model_validate(run.config)
        history = list(run.history or [])
    if redelivered and cfg.training.resume_from_checkpoint is None:
        cfg.training.resume_from_checkpoint = "latest"

    recorder = _Recorder(rid, history if redelivered else [])
    try:
        result = run_finetune(
            cfg, on_log=recorder.log, on_checkpoint=recorder.checkpoint, on_stage=recorder.stage, cancel=CancellationToken(recorder.probe)
        )
    except DataContaminationError as exc:
        _finish(rid, "FAILED", error=redact(f"data contamination: {exc}")[:2000], data_report=exc.report, manifest=_manifest(cfg, None))
        return
    except FineTuningUnavailable as exc:
        _finish(rid, "FAILED", error=redact(f"unavailable: {exc}")[:2000], metrics={"unavailable": exc.details()}, manifest=_manifest(cfg, None))
        return
    except (DataValidationError, FineTuningError) as exc:
        errors = getattr(exc, "errors", None)
        _finish(rid, "FAILED", error=redact(f"{type(exc).__name__}: {exc}")[:2000], metrics={"errors": errors[:50]} if errors else None, manifest=_manifest(cfg, None))
        return
    except Exception as exc:
        log.exception("training run %s failed", rid)
        _finish(rid, "FAILED", error=redact(f"{type(exc).__name__}: {exc}")[:2000], manifest=_manifest(cfg, None))
        return

    recorder.flush()
    with session_scope() as db:
        sync_checkpoints(db, rid, result.checkpoints)
    _finish(
        rid,
        "CANCELLED" if result.status == "cancelled" else "COMPLETED",
        error="cancelled while training" if result.status == "cancelled" else None,
        history=[r.model_dump(mode="json") for r in result.history],
        metrics={
            **result.metrics,
            "stage": "finished",
            "parameters": result.parameters,
            "comparison": result.comparison.model_dump(mode="json") if result.comparison else None,
            "artifacts": result.artifacts,
            "is_synthetic_demo": result.is_synthetic_demo,
            "disclaimer": result.disclaimer,
        },
        base_eval=result.base_eval,
        tuned_eval=result.tuned_eval,
        data_report=result.data_report.model_dump(mode="json"),
        hardware=result.hardware,
        executed_on=result.executed_on,
        manifest=_manifest(cfg, result),
    )


def delete_run_files(run_id: uuid.UUID, settings: Settings) -> None:
    target = run_dir(run_id, settings)
    if target.is_dir() and _inside(target, [run_root(settings)]):
        shutil.rmtree(target, ignore_errors=True)


def describe_demo() -> dict[str, Any]:
    return {"disclaimer": DISCLAIMER, "benchmark_dir": str(benchmark_dir())}
