"""Classical ML laboratory: dataset catalogue, experiment persistence and execution."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from eval_engine.classical_ml import (
    DatasetError,
    DatasetSpec,
    ExperimentCancelled,
    ExperimentConfig,
    ExperimentGroupConfig,
    ExperimentResult,
    MLConfigError,
    MLError,
    MLUnavailableError,
    ModelMetadata,
    TabularDataset,
    compare_experiments,
    dump_model_bytes,
    eda_summary,
    get_algorithm,
    list_bundled_datasets,
    load_bundled_dataset,
    load_csv_dataset,
    load_model_bytes,
    predict_records,
    train_experiment,
    validate_params,
)
from eval_engine.classical_ml.experiment import build_search_space
from eval_engine.classical_ml.torch_mlp import select_device
from eval_engine.core.types import utcnow
from eval_engine.providers.redaction import bounded, redact
from eval_engine.reporting.manifest import build_manifest
from evalbench_api.db import session_scope
from evalbench_api.errors import Conflict, NotFound, Unavailable, Unprocessable
from evalbench_api.models import Artifact, MLExperiment
from evalbench_api.storage import get_store, read_artifact, save_artifact

log = logging.getLogger("evalbench.ml")

MODEL_KIND = "ml_model"
DATASET_KIND = "ml_dataset"
DATASET_META_KIND = "ml_dataset_meta"
DATASET_OWNER = "ml_dataset"
TERMINAL = ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED")
# A RUNNING row older than this is assumed to belong to a crashed worker and may be re-executed when the
# broker re-delivers the job (Celery acks late). Experiments here take seconds to a few minutes.
STALE_AFTER = timedelta(minutes=30)


# ---------------------------------------------------------------------------------------- datasets


@lru_cache(maxsize=16)
def _bundled_entry_json(name: str) -> str:
    """Bundled data is immutable, so its catalogue entry (with EDA) is computed once per process."""
    info = next(i for i in list_bundled_datasets() if i.name == name)
    ds = load_bundled_dataset(name)
    entry = {
        "id": name,
        "kind": "bundled",
        "name": name,
        "display_name": info.display_name,
        "task_type": info.task_type,
        "source": info.source,
        "is_synthetic": info.is_synthetic,
        "description": info.description,
        "provenance": info.provenance,
        "license": info.license,
        "target": ds.target_name,
        "n_rows": ds.n_rows,
        "n_features": len(ds.feature_names),
        "class_names": ds.class_names,
        "fingerprint": ds.fingerprint(),
        "artifact_id": None,
        "created_at": None,
        "eda": eda_summary(ds).model_dump(mode="json"),
    }
    return json.dumps(entry)


def bundled_entry(name: str, *, include_eda: bool = True) -> dict[str, Any]:
    if name not in {i.name for i in list_bundled_datasets()}:
        raise NotFound(f"bundled dataset '{name}' not found")
    entry: dict[str, Any] = json.loads(_bundled_entry_json(name))
    if not include_eda:
        entry.pop("eda")
    return entry


def _meta_artifact(db: Session, dataset_id: uuid.UUID) -> Artifact:
    meta = db.scalar(
        select(Artifact).where(
            Artifact.kind == DATASET_META_KIND,
            Artifact.owner_type == DATASET_OWNER,
            Artifact.owner_id == dataset_id,
        )
    )
    if meta is None:
        raise NotFound(f"ML dataset {dataset_id} not found")
    return meta


def custom_entry(db: Session, dataset_id: uuid.UUID, *, include_eda: bool = True) -> dict[str, Any]:
    entry: dict[str, Any] = json.loads(read_artifact(_meta_artifact(db, dataset_id)).decode("utf-8"))
    if not include_eda:
        entry.pop("eda", None)
    return entry


def list_custom_entries(db: Session, project_id: uuid.UUID, *, include_eda: bool) -> list[dict[str, Any]]:
    metas = db.scalars(
        select(Artifact)
        .where(Artifact.kind == DATASET_META_KIND, Artifact.project_id == project_id)
        .order_by(Artifact.created_at.desc())
        .limit(200)
    )
    out = []
    for meta in metas:
        try:
            entry = json.loads(read_artifact(meta).decode("utf-8"))
        except (NotFound, ValueError):
            log.warning("ML dataset metadata artifact %s is unreadable; skipping", meta.id)
            continue
        if not include_eda:
            entry.pop("eda", None)
        out.append(entry)
    return out


def register_custom_dataset(
    db: Session,
    *,
    project_id: uuid.UUID,
    name: str,
    target: str | None,
    task_type: str | None,
    data: bytes,
    filename: str,
) -> dict[str, Any]:
    """Validate an uploaded CSV and store it (plus a metadata/EDA sidecar) as artifacts."""
    try:
        ds = load_csv_dataset(data, target=target, name=name, task_type=task_type)  # type: ignore[arg-type]
    except DatasetError as exc:
        raise Unprocessable(str(exc), details=[i.model_dump() for i in exc.issues]) from exc
    csv_artifact = save_artifact(
        db, data=data, name=filename or f"{name}.csv", kind=DATASET_KIND, content_type="text/csv", project_id=project_id,
        owner_type=DATASET_OWNER,
    )  # fmt: skip
    entry = {
        "id": str(csv_artifact.id),
        "kind": "custom",
        "name": name,
        "display_name": name,
        "task_type": ds.task_type,
        "source": "csv",
        "is_synthetic": False,
        "description": f"Uploaded CSV '{filename}'",
        "provenance": "user upload",
        "license": "",
        "target": ds.target_name,
        "n_rows": ds.n_rows,
        "n_features": len(ds.feature_names),
        "class_names": ds.class_names,
        "fingerprint": ds.fingerprint(),
        "artifact_id": str(csv_artifact.id),
        "created_at": utcnow().isoformat(),
        "requested_task_type": task_type,
        "eda": eda_summary(ds).model_dump(mode="json"),
    }
    save_artifact(
        db, data=json.dumps(entry).encode("utf-8"), name=f"{name}.meta.json", kind=DATASET_META_KIND,
        content_type="application/json", project_id=project_id, owner_type=DATASET_OWNER, owner_id=csv_artifact.id,
    )  # fmt: skip
    return entry


def delete_custom_dataset(db: Session, dataset_id: uuid.UUID) -> None:
    meta = _meta_artifact(db, dataset_id)
    csv_artifact = db.get(Artifact, dataset_id)
    store = get_store()
    for artifact in (meta, csv_artifact):
        if artifact is not None:
            store.delete(artifact.storage_key)
            db.delete(artifact)


def load_dataset_for(db: Session, spec: DatasetSpec, project_id: uuid.UUID) -> TabularDataset:
    """Resolve the dataset of an experiment. Server file paths are never accepted from API clients."""
    if spec.path:
        raise Unprocessable(
            "`dataset.path` is not accepted by the API; upload the CSV and reference its artifact_id"
        )
    if spec.name:
        try:
            ds = load_bundled_dataset(spec.name)
        except DatasetError as exc:
            raise Unprocessable(str(exc)) from exc
        if spec.task_type == "clustering":
            return ds.as_clustering()
        if spec.task_type and spec.task_type != ds.task_type:
            raise Unprocessable(
                f"bundled dataset '{spec.name}' is a {ds.task_type} dataset, not {spec.task_type}"
            )
        return ds
    try:
        dataset_id = uuid.UUID(str(spec.artifact_id))
    except ValueError as exc:
        raise Unprocessable("dataset.artifact_id must be a UUID") from exc
    entry = custom_entry(db, dataset_id, include_eda=False)
    artifact = db.get(Artifact, dataset_id)
    if artifact is None or artifact.kind != DATASET_KIND:
        raise NotFound(f"ML dataset {dataset_id} not found")
    if artifact.project_id != project_id:
        raise Unprocessable("the dataset belongs to a different project")
    target = spec.target or entry.get("target")
    task_type = spec.task_type or entry.get("requested_task_type")
    try:
        return load_csv_dataset(
            read_artifact(artifact), target=target, name=entry.get("name") or "uploaded", task_type=task_type,
            drop_columns=spec.drop_columns,
        )  # fmt: skip
    except DatasetError as exc:
        raise Unprocessable(str(exc), details=[i.model_dump() for i in exc.issues]) from exc


# ------------------------------------------------------------------------------------- experiments


def validate_group(group: ExperimentGroupConfig, ds: TabularDataset) -> list[ExperimentConfig]:
    """Reject bad requests synchronously, before anything is queued."""
    configs = group.expand()
    for cfg in configs:
        try:
            info = get_algorithm(cfg.algorithm)
            clustering = info.task_types == ["clustering"] or cfg.dataset.task_type == "clustering"
            task_type = "clustering" if clustering else ds.task_type
            if task_type not in info.task_types:
                raise MLConfigError(
                    f"algorithm '{cfg.algorithm}' does not support {task_type} (dataset '{ds.name}'); it supports {info.task_types}"
                )
            params = validate_params(cfg.algorithm, cfg.params)
            if cfg.search.method != "none":
                if clustering:
                    raise MLConfigError("hyperparameter search is not supported for clustering")
                build_search_space(cfg.algorithm, cfg.search)
            if info.requires == "torch":
                select_device(str(params.get("device", "auto")))
        except MLUnavailableError as exc:
            raise Unavailable(str(exc)) from exc
        except MLError as exc:
            raise Unprocessable(str(exc)) from exc
    return configs


def task_type_for(cfg: ExperimentConfig, ds: TabularDataset) -> str:
    info = get_algorithm(cfg.algorithm)
    if info.task_types == ["clustering"] or cfg.dataset.task_type == "clustering":
        return "clustering"
    return ds.task_type


def _aware(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; they were written in UTC."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _cancel_requested(experiment_id: uuid.UUID) -> bool:
    with session_scope() as db:
        return bool(db.scalar(select(MLExperiment.cancel_requested).where(MLExperiment.id == experiment_id)))


def _finish(experiment_id: uuid.UUID, status: str, error: str | None = None) -> None:
    with session_scope() as db:
        row = db.get(MLExperiment, experiment_id)
        if row is not None:
            row.status, row.error, row.finished_at = status, error, utcnow()


def execute_experiment(experiment_id: str) -> None:
    """Background job body. Safe to deliver twice: only a QUEUED row (or a stale RUNNING one) is run."""
    eid = uuid.UUID(str(experiment_id))
    with session_scope() as db:
        claimed = db.execute(
            update(MLExperiment)
            .where(MLExperiment.id == eid, MLExperiment.status.in_(("QUEUED", "PENDING")))
            .values(status="RUNNING", started_at=utcnow(), error=None)
        ).rowcount  # type: ignore[attr-defined]
        row = db.get(MLExperiment, eid)
        if row is None:
            log.warning("ML experiment %s no longer exists", eid)
            return
        if not claimed:
            started = _aware(row.started_at)
            if row.status != "RUNNING" or (started is not None and utcnow() - started < STALE_AFTER):
                return  # finished already, or another worker is on it
            row.started_at = utcnow()  # take over a run abandoned by a crashed worker
        if row.cancel_requested:
            row.status, row.finished_at = "CANCELLED", utcnow()
            return
        db.refresh(row)
        config = ExperimentConfig.model_validate(row.config)
        project_id = row.project_id
        try:
            ds = load_dataset_for(db, config.dataset, project_id)
        except Exception as exc:
            row.status, row.finished_at = "FAILED", utcnow()
            row.error = bounded(redact(f"dataset could not be loaded: {exc}"), 4000)
            return

    try:
        trained = train_experiment(config, ds, should_cancel=lambda: _cancel_requested(eid))
        model_bytes = dump_model_bytes(trained.model)
    except ExperimentCancelled:
        _finish(eid, "CANCELLED")
        return
    except MLError as exc:
        _finish(eid, "FAILED", bounded(redact(str(exc)), 4000))
        return
    except Exception as exc:
        log.exception("ML experiment %s crashed", eid)
        _finish(eid, "FAILED", bounded(redact(f"unexpected {type(exc).__name__}: {exc}"), 4000))
        return

    result = trained.result
    with session_scope() as db:
        row = db.get(MLExperiment, eid)
        if row is None:
            return
        if row.model_artifact_id is not None:  # re-execution after a crash: replace the old model
            old = db.get(Artifact, row.model_artifact_id)
            if old is not None:
                get_store().delete(old.storage_key)
                db.delete(old)
        artifact = save_artifact(
            db, data=model_bytes, name=f"{row.algorithm}-{str(eid)[:8]}.joblib", kind=MODEL_KIND, project_id=row.project_id,
            owner_type="ml_experiment", owner_id=eid,
        )  # fmt: skip
        assert result.model is not None
        result.model = result.model.model_copy(
            update={"model_sha256": artifact.sha256, "model_size_bytes": artifact.size_bytes}
        )
        row.model_artifact_id = artifact.id
        row.metrics = result.flat_metrics()
        row.results = result.model_dump(mode="json")
        row.manifest = build_manifest(
            experiment_id=str(eid), seed=result.seed, config_sha256=result.config_checksum,
            dataset={"name": result.dataset.name, "sha256": result.dataset.fingerprint, "is_synthetic": result.dataset.is_synthetic},
            split=result.split.model_dump(mode="json", exclude={"class_counts"}) if result.split else None,
            model_sha256=artifact.sha256, executed_on=(result.training_summary or {}).get("device", "cpu"),
        )  # fmt: skip
        row.status, row.error, row.finished_at = "COMPLETED", None, utcnow()


def stored_result(row: MLExperiment) -> ExperimentResult | None:
    if row.status != "COMPLETED" or not row.results:
        return None
    return ExperimentResult.model_validate(row.results)


def compare_rows(rows: list[MLExperiment]) -> dict[str, Any]:
    """Comparison payload for a set of experiments; unfinished ones are listed under ``excluded``."""
    included: list[tuple[MLExperiment, ExperimentResult]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        result = stored_result(row)
        if result is None:
            excluded.append(
                {
                    "id": str(row.id),
                    "name": row.name,
                    "status": row.status,
                    "reason": row.error or f"experiment is {row.status}",
                }
            )
        else:
            included.append((row, result))
    if not included:
        raise Conflict(
            "none of the experiments has completed yet; there is nothing to compare", details=excluded
        )
    try:
        comparison = compare_experiments([r for _, r in included], [str(row.id) for row, _ in included])
    except MLError as exc:
        raise Unprocessable(str(exc)) from exc
    return {
        "experiments": [
            {
                "id": str(row.id),
                "name": row.name,
                "algorithm": row.algorithm,
                "status": row.status,
                "group_id": str(row.group_id) if row.group_id else None,
            }
            for row, _ in included
        ],
        "excluded": excluded,
        "comparison": comparison.model_dump(mode="json"),
    }


def model_artifact(db: Session, row: MLExperiment) -> Artifact:
    if row.status != "COMPLETED" or row.model_artifact_id is None:
        raise Conflict(
            f"experiment is {row.status}; a serialized model exists only for completed experiments"
        )
    artifact = db.get(Artifact, row.model_artifact_id)
    if artifact is None or artifact.kind != MODEL_KIND:
        raise NotFound("the model artifact of this experiment no longer exists")
    return artifact


def model_metadata(row: MLExperiment) -> ModelMetadata:
    meta = (row.results or {}).get("model")
    if not meta:
        raise Conflict("model metadata is not available for this experiment")
    return ModelMetadata.model_validate(meta)


def predict(db: Session, row: MLExperiment, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score records with the stored pipeline.

    Only artifacts this service wrote itself (kind ``ml_model``, linked from the experiment row, SHA-256
    verified against the artifact table) are ever unpickled; there is no endpoint to upload a model.
    """
    artifact = model_artifact(db, row)
    metadata = model_metadata(row)
    try:
        model = load_model_bytes(read_artifact(artifact), metadata)
        predictions = predict_records(model, metadata, records)
    except MLError as exc:
        raise Unprocessable(str(exc)) from exc
    return {
        "experiment_id": str(row.id),
        "task_type": row.task_type,
        "class_names": metadata.class_names,
        "predictions": [p.model_dump() for p in predictions],
    }
