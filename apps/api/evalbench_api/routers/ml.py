"""Classical ML laboratory: datasets, algorithms, experiments, comparisons and model download."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from eval_engine.classical_ml import (
    AlgorithmSpec,
    BootstrapConfig,
    CVConfig,
    DatasetSpec,
    DiagnosticsConfig,
    ExperimentGroupConfig,
    SplitConfig,
    list_algorithms,
    list_bundled_datasets,
)
from eval_engine.classical_ml.metrics import HIGHER_IS_BETTER, PRIMARY_METRIC
from eval_engine.core.types import utcnow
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
from evalbench_api.errors import Conflict, PayloadTooLarge, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import Artifact, MLExperiment
from evalbench_api.schemas.common import ORM
from evalbench_api.services import ml as svc
from evalbench_api.storage import get_store, read_artifact

router = APIRouter(prefix="/ml", tags=["classical ml"])

MAX_PREDICT_RECORDS = 1000
MAX_COMPARE = 20


# ------------------------------------------------------------------------------------------ schemas


class ExperimentsIn(BaseModel):
    """One or several algorithms on the same dataset / split / CV folds / seed."""

    project_id: uuid.UUID
    name: str = Field("ml-experiment", min_length=1, max_length=200)
    dataset: DatasetSpec
    seed: int = Field(0, ge=0, le=2**31 - 1)
    split: SplitConfig = Field(default_factory=SplitConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    experiments: list[AlgorithmSpec] = Field(..., min_length=1, max_length=20)


class ExperimentOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    group_id: uuid.UUID | None
    name: str
    status: str
    error: str | None
    cancel_requested: bool
    task_type: str
    algorithm: str
    dataset_name: str
    dataset_is_synthetic: bool = False
    seed: int
    primary_metric: str = ""
    metrics: dict[str, Any]
    model_artifact_id: uuid.UUID | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ExperimentDetail(ExperimentOut):
    config: dict[str, Any]
    results: dict[str, Any]
    manifest: dict[str, Any]


class ExperimentsCreated(BaseModel):
    group_id: uuid.UUID
    experiments: list[ExperimentOut]


class CompareIn(BaseModel):
    experiment_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=MAX_COMPARE)


class PredictIn(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_PREDICT_RECORDS)


_SYNTHETIC_BUNDLED = {i.name for i in list_bundled_datasets() if i.is_synthetic}


def _out(row: MLExperiment, cls: type[ExperimentOut] = ExperimentOut) -> ExperimentOut:
    out = cls.model_validate(row)
    dataset = (row.config or {}).get("dataset", {})
    out.dataset_is_synthetic = dataset.get("name") in _SYNTHETIC_BUNDLED
    out.primary_metric = PRIMARY_METRIC.get(row.task_type, "")
    return out


def _experiment(db: Any, experiment_id: uuid.UUID) -> MLExperiment:
    return get_or_404(db, MLExperiment, experiment_id, "ML experiment")


# ----------------------------------------------------------------------------------------- datasets


@router.get("/datasets")
def list_datasets(
    db: DB, _: CurrentUser, project_id: uuid.UUID | None = None, include_eda: bool = True
) -> Any:
    """Bundled datasets plus, with ``project_id``, the project's uploaded CSV datasets.

    Each entry carries its exploratory summary under ``eda`` unless ``include_eda=false``.
    """
    items = [svc.bundled_entry(info.name, include_eda=include_eda) for info in list_bundled_datasets()]
    if project_id is not None:
        get_project(db, project_id)
        items.extend(svc.list_custom_entries(db, project_id, include_eda=include_eda))
    return {"items": items, "total": len(items)}


@router.get("/datasets/bundled/{name}")
def get_bundled_dataset(name: str, _: CurrentUser) -> Any:
    return svc.bundled_entry(name)


@router.post("/datasets/upload", status_code=201)
async def upload_dataset(
    db: DB,
    user: Editor,
    settings: Cfg,
    file: Annotated[UploadFile, File()],
    project_id: Annotated[uuid.UUID, Form()],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    target: Annotated[str | None, Form(max_length=300)] = None,
    task_type: Annotated[Literal["classification", "regression", "clustering"] | None, Form()] = None,
) -> Any:
    """Upload a CSV as a custom dataset. ``target`` is the label column (omit it only for clustering).

    The file is validated first (422 with per-issue ``details`` when unusable) and then stored as an
    artifact; the response is the dataset entry including its EDA summary and validation warnings.
    """
    get_project(db, project_id)
    data = await file.read(settings.max_request_bytes + 1)
    if len(data) > settings.max_request_bytes:
        raise PayloadTooLarge(f"upload exceeds {settings.max_request_bytes} bytes")
    if not data.strip():
        raise Unprocessable("the uploaded file is empty")
    if target is None and task_type != "clustering":
        raise Unprocessable("`target` is required unless task_type is 'clustering'")
    entry = svc.register_custom_dataset(
        db, project_id=project_id, name=name.strip(), target=(target or "").strip() or None, task_type=task_type, data=data,
        filename=file.filename or f"{name}.csv",
    )  # fmt: skip
    audit(db, user, "ml.dataset.upload", "ml_dataset", entry["id"], name=name, rows=entry["n_rows"])
    db.commit()
    return entry


@router.get("/datasets/custom/{dataset_id}")
def get_custom_dataset(dataset_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return svc.custom_entry(db, dataset_id)


@router.delete("/datasets/custom/{dataset_id}", status_code=204)
def delete_custom_dataset(dataset_id: uuid.UUID, db: DB, user: Editor) -> None:
    """Remove an uploaded dataset. Finished experiments keep their results; queued ones that still need
    the file will fail with a clear error."""
    svc.delete_custom_dataset(db, dataset_id)
    audit(db, user, "ml.dataset.delete", "ml_dataset", dataset_id)
    db.commit()


# --------------------------------------------------------------------------------------- algorithms


@router.get("/algorithms")
def get_algorithms(
    _: CurrentUser, task_type: Literal["classification", "regression", "clustering"] | None = None
) -> Any:
    """Algorithms with their tunable hyperparameters, default search grids and availability."""
    items = [a.model_dump() for a in list_algorithms() if task_type is None or task_type in a.task_types]
    return {
        "items": items,
        "total": len(items),
        "primary_metric": PRIMARY_METRIC,
        "higher_is_better": HIGHER_IS_BETTER,
        "search_methods": ["none", "grid", "random"],
    }


# -------------------------------------------------------------------------------------- experiments


@router.post("/experiments", response_model=ExperimentsCreated, status_code=201)
def create_experiments(body: ExperimentsIn, db: DB, user: Editor) -> Any:
    """Queue one experiment per entry of ``experiments``; all of them share ``group_id``.

    The request is validated synchronously (dataset exists, algorithm fits the task, hyperparameters and
    search space are valid, optional dependencies are present) so that a queued job is expected to run.
    """
    get_project(db, body.project_id)
    ds = svc.load_dataset_for(db, body.dataset, body.project_id)
    group = ExperimentGroupConfig(
        name=body.name, dataset=body.dataset, seed=body.seed, split=body.split, cv=body.cv, diagnostics=body.diagnostics,
        bootstrap=body.bootstrap, experiments=body.experiments,
    )  # fmt: skip
    configs = svc.validate_group(group, ds)
    group_id = uuid.uuid4()
    rows = []
    for cfg in configs:
        row = MLExperiment(
            id=uuid.uuid4(), project_id=body.project_id, name=cfg.name[:300], group_id=group_id,
            task_type=svc.task_type_for(cfg, ds), algorithm=cfg.algorithm, dataset_name=ds.name[:200], seed=cfg.seed,
            config=cfg.model_dump(mode="json"), metrics={}, results={}, manifest={}, status="QUEUED",
        )  # fmt: skip
        db.add(row)
        rows.append(row)
    audit(
        db,
        user,
        "ml.experiment.create",
        "ml_experiment_group",
        group_id,
        algorithms=[c.algorithm for c in configs],
        dataset=ds.name,
    )
    db.commit()
    for row in rows:
        job_id = dispatch("ml.run_experiment", row.id)
        db.refresh(row)
        row.job_id = job_id
        db.commit()
    for row in rows:
        db.refresh(row)
    return {"group_id": group_id, "experiments": [_out(r) for r in rows]}


@router.get("/experiments", response_model=Page[ExperimentOut])
def list_experiments(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    group_id: uuid.UUID | None = None,
    status: str | None = None,
    algorithm: str | None = None,
    task_type: str | None = None,
    dataset_name: str | None = None,
) -> Any:
    stmt = select(MLExperiment).order_by(MLExperiment.created_at.desc(), MLExperiment.name)
    if project_id:
        stmt = stmt.where(MLExperiment.project_id == project_id)
    if group_id:
        stmt = stmt.where(MLExperiment.group_id == group_id)
    if status:
        stmt = stmt.where(MLExperiment.status == status.upper())
    if algorithm:
        stmt = stmt.where(MLExperiment.algorithm == algorithm)
    if task_type:
        stmt = stmt.where(MLExperiment.task_type == task_type)
    if dataset_name:
        stmt = stmt.where(MLExperiment.dataset_name == dataset_name)
    rows, total = paginate(db, stmt, paging)
    return make_page([_out(r) for r in rows], total, paging)


@router.get("/experiments/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Full detail. ``results`` is the engine's ``ExperimentResult`` (empty until the job completes)."""
    return _out(_experiment(db, experiment_id), ExperimentDetail)


@router.post("/experiments/{experiment_id}/cancel", response_model=ExperimentOut)
def cancel_experiment(experiment_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Cancel a queued experiment immediately, or ask a running one to stop at its next phase boundary."""
    row = _experiment(db, experiment_id)
    if row.status in svc.TERMINAL:
        raise Conflict(f"experiment is already {row.status}")
    row.cancel_requested = True
    if row.status in ("QUEUED", "PENDING"):
        row.status, row.finished_at = "CANCELLED", utcnow()
    audit(db, user, "ml.experiment.cancel", "ml_experiment", row.id)
    db.commit()
    db.refresh(row)
    return _out(row)


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: uuid.UUID, db: DB, user: Editor) -> None:
    row = _experiment(db, experiment_id)
    if row.status == "RUNNING":
        raise Conflict("experiment is running; cancel it first")
    if row.model_artifact_id is not None:
        artifact = db.get(Artifact, row.model_artifact_id)
        if artifact is not None:
            get_store().delete(artifact.storage_key)
            db.delete(artifact)
    db.delete(row)
    audit(db, user, "ml.experiment.delete", "ml_experiment", experiment_id)
    db.commit()


@router.get("/experiments/{experiment_id}/model")
def download_model(experiment_id: uuid.UUID, db: DB, _: CurrentUser) -> Response:
    """The serialized scikit-learn pipeline (joblib). A joblib file is a pickle: load it only if you
    trust this server. Its metadata sidecar is at ``.../model/metadata``."""
    row = _experiment(db, experiment_id)
    artifact = svc.model_artifact(db, row)
    return Response(
        read_artifact(artifact),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{row.algorithm}-{str(row.id)[:8]}.joblib"',
            "X-Content-SHA256": artifact.sha256,
        },
    )


@router.get("/experiments/{experiment_id}/model/metadata")
def model_metadata(experiment_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Sidecar of the serialized model: library versions, feature names, class names, checksums."""
    row = _experiment(db, experiment_id)
    svc.model_artifact(db, row)
    return svc.model_metadata(row).model_dump(mode="json")


@router.post("/experiments/{experiment_id}/predict")
def predict(experiment_id: uuid.UUID, body: PredictIn, db: DB, _: Editor) -> Any:
    """Score up to 1000 records (objects keyed by feature name; null = missing value) with the stored model."""
    return svc.predict(db, _experiment(db, experiment_id), body.records)


# --------------------------------------------------------------------------------------- comparison


@router.get("/groups")
def list_groups(
    db: DB, _: CurrentUser, project_id: uuid.UUID, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> Any:
    """Experiment groups of a project, newest first, with status counts and the current leader."""
    get_project(db, project_id)
    rows = list(
        db.scalars(
            select(MLExperiment)
            .where(MLExperiment.project_id == project_id)
            .order_by(MLExperiment.created_at.desc())
            .limit(2000)
        )
    )
    groups: dict[uuid.UUID, dict[str, Any]] = {}
    # oldest first, so that ties for "best" resolve to the earliest experiment - the same rule the
    # comparison endpoint applies
    for row in reversed(rows):
        if row.group_id is None:
            continue
        g = groups.setdefault(
            row.group_id,
            {
                "group_id": str(row.group_id), "name": row.name.rsplit("/", 1)[0], "dataset_name": row.dataset_name,
                "task_type": row.task_type, "seed": row.seed, "created_at": row.created_at, "n_experiments": 0,
                "status_counts": {}, "algorithms": [], "primary_metric": PRIMARY_METRIC.get(row.task_type, ""), "best": None,
            },
        )  # fmt: skip
        g["n_experiments"] += 1
        g["status_counts"][row.status] = g["status_counts"].get(row.status, 0) + 1
        g["algorithms"].append(row.algorithm)
        g["created_at"] = min(g["created_at"], row.created_at)
        metric = g["primary_metric"]
        key = metric if row.task_type == "clustering" else f"test_{metric}"
        value = (row.metrics or {}).get(key)
        if row.status == "COMPLETED" and value is not None:
            better = HIGHER_IS_BETTER.get(metric, True)
            best = g["best"]
            if best is None or (value > best["value"] if better else value < best["value"]):
                g["best"] = {
                    "experiment_id": str(row.id),
                    "algorithm": row.algorithm,
                    "metric": metric,
                    "value": value,
                }
    items = sorted(groups.values(), key=lambda g: g["created_at"], reverse=True)[:limit]
    return {"items": items, "total": len(groups)}


@router.get("/groups/{group_id}/comparison")
def compare_group(group_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Metric table and paired statistics for every completed experiment of a group."""
    rows = list(
        db.scalars(
            select(MLExperiment)
            .where(MLExperiment.group_id == group_id)
            .order_by(MLExperiment.created_at, MLExperiment.name)
        )
    )
    if not rows:
        get_or_404(db, MLExperiment, group_id, "ML experiment group")
    return {"group_id": str(group_id), **svc.compare_rows(rows)}


@router.post("/comparisons")
def compare_selected(body: CompareIn, db: DB, _: CurrentUser) -> Any:
    """Compare an arbitrary set of experiments. Paired tests appear only for pairs evaluated on an
    identical test split (and identical CV folds for the fold-level test)."""
    if len(set(body.experiment_ids)) != len(body.experiment_ids):
        raise Unprocessable("experiment_ids must be unique")
    rows = [_experiment(db, eid) for eid in body.experiment_ids]
    return {"group_id": None, **svc.compare_rows(rows)}
