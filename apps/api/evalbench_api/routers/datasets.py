"""Dataset management: import, validation, immutable versions, export."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import or_, select

from eval_engine.core.types import EvaluationSample
from eval_engine.datasets import (
    SUPPORTED_FORMATS,
    DatasetParseError,
    assign_splits,
    dataset_fingerprint,
    detect_format,
    export_samples,
    parse_samples,
    validate_samples,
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
from evalbench_api.errors import Conflict, PayloadTooLarge, Unprocessable
from evalbench_api.models import DatasetRow, DatasetSample, DatasetVersion, EvaluationRun
from evalbench_api.schemas.common import ORM
from evalbench_api.services import datasets as svc
from evalbench_api.services.converters import sample_row_to_engine

router = APIRouter(prefix="/datasets", tags=["datasets"])
EXPORT_TYPES = {"csv": "text/csv", "json": "application/json", "jsonl": "application/x-ndjson"}


class VersionOut(ORM):
    id: uuid.UUID
    version: int
    fingerprint: str
    sample_count: int
    changelog: str
    stats: dict[str, Any]
    source_filename: str | None
    created_at: datetime


class DatasetOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str
    task_type: str
    is_synthetic: bool
    latest_version: int
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetOut):
    versions: list[VersionOut]


class DatasetIn(BaseModel):
    project_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    task_type: str = "generation"
    is_synthetic: bool = False
    samples: list[EvaluationSample] = Field(default_factory=list)
    changelog: str = "initial version"


class VersionIn(BaseModel):
    """Create the next version. Either send the full ``samples`` list, or edit a base version with
    ``upsert`` / ``delete``."""

    samples: list[EvaluationSample] | None = None
    base_version: int | None = None
    upsert: list[EvaluationSample] = Field(default_factory=list)
    delete: list[str] = Field(default_factory=list)
    changelog: str = ""


class SplitIn(BaseModel):
    ratios: dict[str, float] = Field(default_factory=lambda: {"train": 0.7, "validation": 0.15, "test": 0.15})
    seed: int = 0
    stratify_by_category: bool = False
    changelog: str = ""


class SampleOut(BaseModel):
    row_id: uuid.UUID
    position: int
    content_hash: str
    sample: EvaluationSample


async def _read_upload(file: UploadFile, limit: int) -> tuple[str, str]:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"upload exceeds {limit} bytes")
    try:
        fmt = detect_format(file.filename or "")
    except DatasetParseError as exc:
        raise Unprocessable(str(exc)) from exc
    try:
        return data.decode("utf-8"), fmt
    except UnicodeDecodeError as exc:
        raise Unprocessable("file is not valid UTF-8") from exc


def _parse(text: str, fmt: str) -> list[EvaluationSample]:
    try:
        return parse_samples(text, fmt)
    except DatasetParseError as exc:
        raise Unprocessable(str(exc), details=exc.errors[:100]) from exc


@router.get("", response_model=Page[DatasetOut])
def list_datasets(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID | None = None) -> Any:
    stmt = select(DatasetRow).order_by(DatasetRow.created_at.desc())
    if project_id:
        stmt = stmt.where(DatasetRow.project_id == project_id)
    rows, total = paginate(db, stmt, paging)
    return make_page(rows, total, paging)


@router.post("", response_model=DatasetDetail, status_code=201)
def create_dataset(body: DatasetIn, db: DB, user: Editor) -> Any:
    get_project(db, body.project_id)
    if db.scalar(select(DatasetRow).where(DatasetRow.project_id == body.project_id, DatasetRow.name == body.name)):
        raise Conflict(f"a dataset named '{body.name}' already exists in this project")
    dataset = DatasetRow(project_id=body.project_id, name=body.name, description=body.description, task_type=body.task_type, is_synthetic=body.is_synthetic)
    db.add(dataset)
    db.flush()
    if body.samples:
        svc.create_version(db, dataset, body.samples, changelog=body.changelog, user=user)
    audit(db, user, "dataset.create", "dataset", dataset.id, samples=len(body.samples))
    db.commit()
    db.refresh(dataset)
    return dataset


@router.post("/validate")
async def validate_upload(file: Annotated[UploadFile, File()], _: CurrentUser, settings: Cfg) -> Any:
    """Parse and validate a file without storing anything."""
    text, fmt = await _read_upload(file, settings.max_request_bytes)
    try:
        samples = parse_samples(text, fmt)
    except DatasetParseError as exc:
        return {"valid": False, "format": fmt, "parse_errors": exc.errors[:100], "message": str(exc)}
    report = validate_samples(samples)
    return {
        "valid": report.ok,
        "format": fmt,
        "fingerprint": dataset_fingerprint(samples),
        "report": report.model_dump(),
        "preview": [s.model_dump(mode="json") for s in samples[:5]],
    }


@router.post("/import", response_model=DatasetDetail, status_code=201)
async def import_dataset(
    db: DB,
    user: Editor,
    settings: Cfg,
    file: Annotated[UploadFile, File()],
    project_id: Annotated[uuid.UUID, Form()],
    name: Annotated[str | None, Form(max_length=200)] = None,
    description: Annotated[str, Form()] = "",
    is_synthetic: Annotated[bool, Form()] = False,
    changelog: Annotated[str, Form()] = "",
    dataset_id: Annotated[uuid.UUID | None, Form()] = None,
) -> Any:
    """Import CSV / JSON / JSONL. With ``dataset_id`` the file becomes the next version of that dataset."""
    get_project(db, project_id)
    text, fmt = await _read_upload(file, settings.max_request_bytes)
    samples = _parse(text, fmt)
    if dataset_id:
        dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    else:
        dataset_name = name or (file.filename or "dataset").rsplit(".", 1)[0]
        if db.scalar(select(DatasetRow).where(DatasetRow.project_id == project_id, DatasetRow.name == dataset_name)):
            raise Conflict(f"a dataset named '{dataset_name}' already exists; pass dataset_id to add a version")
        dataset = DatasetRow(project_id=project_id, name=dataset_name, description=description, is_synthetic=is_synthetic)
        db.add(dataset)
        db.flush()
    version, _report = svc.create_version(db, dataset, samples, changelog=changelog or f"imported from {file.filename}", user=user, source_filename=file.filename)
    audit(db, user, "dataset.import", "dataset", dataset.id, version=version.version, fingerprint=version.fingerprint, format=fmt)
    db.commit()
    db.refresh(dataset)
    return dataset


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return get_or_404(db, DatasetRow, dataset_id, "dataset")


@router.patch("/{dataset_id}", response_model=DatasetOut)
def update_dataset(dataset_id: uuid.UUID, db: DB, user: Editor, description: str | None = None, name: str | None = None) -> Any:
    """Edit descriptive metadata only. Content changes always create a new version."""
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    if name:
        dataset.name = name
    if description is not None:
        dataset.description = description
    audit(db, user, "dataset.update", "dataset", dataset.id)
    db.commit()
    return dataset


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: uuid.UUID, db: DB, user: Editor) -> None:
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    used = db.scalar(
        select(EvaluationRun.id).join(DatasetVersion, EvaluationRun.dataset_version_id == DatasetVersion.id).where(DatasetVersion.dataset_id == dataset.id).limit(1)
    )
    if used:
        raise Conflict("dataset is referenced by evaluation runs and cannot be deleted")
    audit(db, user, "dataset.delete", "dataset", dataset.id, name=dataset.name)
    db.delete(dataset)
    db.commit()


@router.post("/{dataset_id}/versions", response_model=VersionOut, status_code=201)
def create_version(dataset_id: uuid.UUID, body: VersionIn, db: DB, user: Editor) -> Any:
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    if body.samples is not None:
        samples = body.samples
    else:
        if dataset.latest_version == 0:
            raise Unprocessable("dataset has no version yet; send the full 'samples' list")
        base = svc.version_samples(db, svc.get_version(db, dataset, body.base_version))
        deleted = set(body.delete)
        unknown = deleted - {s.id for s in base}
        if unknown:
            raise Unprocessable(f"cannot delete unknown sample ids: {sorted(unknown)[:10]}")
        upserts = {s.id: s for s in body.upsert}
        samples = [upserts.pop(s.id, s) for s in base if s.id not in deleted] + list(upserts.values())
    version, _ = svc.create_version(db, dataset, samples, changelog=body.changelog, user=user)
    audit(db, user, "dataset.version", "dataset", dataset.id, version=version.version, fingerprint=version.fingerprint)
    db.commit()
    return version


@router.post("/{dataset_id}/versions/{version}/split", response_model=VersionOut, status_code=201)
def split_version(dataset_id: uuid.UUID, version: int, body: SplitIn, db: DB, user: Editor) -> Any:
    """Deterministically assign train/validation/test splits; stored as a new version with the same content fingerprint."""
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    base = svc.version_samples(db, svc.get_version(db, dataset, version))
    try:
        samples = assign_splits(base, body.ratios, seed=body.seed, stratify_by_category=body.stratify_by_category)
    except ValueError as exc:
        raise Unprocessable(str(exc)) from exc
    new, _ = svc.create_version(db, dataset, samples, changelog=body.changelog or f"split of v{version} (seed={body.seed}, ratios={body.ratios})", user=user)
    audit(db, user, "dataset.split", "dataset", dataset.id, version=new.version)
    db.commit()
    return new


@router.get("/{dataset_id}/versions/{version}", response_model=VersionOut)
def get_version(dataset_id: uuid.UUID, version: int, db: DB, _: CurrentUser) -> Any:
    return svc.get_version(db, get_or_404(db, DatasetRow, dataset_id, "dataset"), version)


@router.get("/{dataset_id}/versions/{version}/samples", response_model=Page[SampleOut])
def list_samples(
    dataset_id: uuid.UUID,
    version: int,
    db: DB,
    _: CurrentUser,
    paging: Paging,
    q: str | None = None,
    category: str | None = None,
    split: str | None = None,
) -> Any:
    v = svc.get_version(db, get_or_404(db, DatasetRow, dataset_id, "dataset"), version)
    stmt = select(DatasetSample).where(DatasetSample.dataset_version_id == v.id).order_by(DatasetSample.position)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(DatasetSample.input.ilike(like), DatasetSample.sample_key.ilike(like), DatasetSample.expected_output.ilike(like)))
    if category:
        stmt = stmt.where(DatasetSample.category == category)
    if split:
        stmt = stmt.where(DatasetSample.split == split)
    rows, total = paginate(db, stmt, paging)
    items = [SampleOut(row_id=r.id, position=r.position, content_hash=r.content_hash, sample=sample_row_to_engine(r)) for r in rows]
    return make_page(items, total, paging)


@router.get("/{dataset_id}/versions/{version}/export")
def export_version(dataset_id: uuid.UUID, version: int, db: DB, _: CurrentUser, format: Annotated[str, Query(pattern="^(csv|json|jsonl)$")] = "jsonl") -> Response:
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    v = svc.get_version(db, dataset, version)
    body = export_samples(svc.version_samples(db, v), format)
    filename = f"{dataset.name}-v{v.version}.{format}".replace('"', "")
    return Response(
        body,
        media_type=EXPORT_TYPES[format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "X-Dataset-Fingerprint": v.fingerprint},
    )


@router.get("/{dataset_id}/diff")
def diff(dataset_id: uuid.UUID, db: DB, _: CurrentUser, from_version: int, to_version: int) -> Any:
    dataset = get_or_404(db, DatasetRow, dataset_id, "dataset")
    a = svc.get_version(db, dataset, from_version)
    b = svc.get_version(db, dataset, to_version)
    out = svc.diff_versions(svc.version_samples(db, a), svc.version_samples(db, b))
    out.update({"from": {"version": a.version, "fingerprint": a.fingerprint}, "to": {"version": b.version, "fingerprint": b.fingerprint}})
    return out


@router.get("/meta/formats", include_in_schema=False)
def formats() -> Any:
    return list(SUPPORTED_FORMATS)
