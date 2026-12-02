"""Dataset versioning service."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from eval_engine.core.types import EvaluationSample
from eval_engine.datasets import dataset_fingerprint, validate_samples
from eval_engine.datasets.validation import ValidationReport
from evalbench_api.config import get_settings
from evalbench_api.errors import Conflict, Unprocessable
from evalbench_api.models import DatasetRow, DatasetSample, DatasetVersion, User
from evalbench_api.services.converters import engine_sample_to_row, sample_row_to_engine


def version_samples(db: Session, version: DatasetVersion) -> list[EvaluationSample]:
    rows = db.scalars(select(DatasetSample).where(DatasetSample.dataset_version_id == version.id).order_by(DatasetSample.position))
    return [sample_row_to_engine(r) for r in rows]


def get_version(db: Session, dataset: DatasetRow, version: int | None = None) -> DatasetVersion:
    number = version if version is not None else dataset.latest_version
    row = db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id, DatasetVersion.version == number))
    if row is None:
        from evalbench_api.errors import NotFound

        raise NotFound(f"dataset '{dataset.name}' has no version {number}")
    return row


def create_version(
    db: Session,
    dataset: DatasetRow,
    samples: list[EvaluationSample],
    *,
    changelog: str = "",
    user: User | None = None,
    source_filename: str | None = None,
    allow_duplicate_content: bool = False,
) -> tuple[DatasetVersion, ValidationReport]:
    """Validate and store ``samples`` as the next immutable version of ``dataset``."""
    limit = get_settings().max_upload_samples
    if len(samples) > limit:
        raise Unprocessable(f"dataset has {len(samples)} samples; the limit is {limit}")
    report = validate_samples(samples)
    if not report.ok:
        raise Unprocessable("dataset validation failed", details=[i.model_dump() for i in report.errors])
    fingerprint = dataset_fingerprint(samples)
    # lock the dataset row so concurrent uploads cannot allocate the same version number
    db.execute(select(DatasetRow.id).where(DatasetRow.id == dataset.id).with_for_update())
    latest_number = db.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == dataset.id)) or 0
    parent = None
    if latest_number:
        parent = get_version(db, dataset, latest_number)
        if parent.fingerprint == fingerprint and not allow_duplicate_content:
            old_splits: dict[str, str | None] = dict(db.execute(select(DatasetSample.sample_key, DatasetSample.split).where(DatasetSample.dataset_version_id == parent.id)).all())  # type: ignore[arg-type]
            if old_splits == {s.id: s.split for s in samples}:
                raise Conflict(
                    f"no changes: content is identical to version {parent.version} (sha256 {fingerprint[:12]}…)",
                    details={"version": parent.version, "fingerprint": fingerprint},
                )
    stats: dict[str, Any] = {
        "field_coverage": report.field_coverage,
        "categories": report.categories,
        "difficulties": report.difficulties,
        "splits": _split_counts(samples),
        "warnings": [i.model_dump() for i in report.issues if i.level == "warning"],
    }
    version = DatasetVersion(
        id=uuid.uuid4(),
        dataset_id=dataset.id,
        version=latest_number + 1,
        fingerprint=fingerprint,
        sample_count=len(samples),
        changelog=changelog,
        stats=stats,
        source_filename=source_filename,
        parent_version_id=parent.id if parent else None,
        created_by=user.id if user else None,
    )
    db.add(version)
    db.flush()
    for position, sample in enumerate(samples):
        row = engine_sample_to_row(sample, position)
        row.dataset_version_id = version.id
        db.add(row)
    dataset.latest_version = version.version
    db.flush()
    return version, report


def _split_counts(samples: list[EvaluationSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in samples:
        if s.split:
            counts[s.split] = counts.get(s.split, 0) + 1
    return counts


def diff_versions(a: list[EvaluationSample], b: list[EvaluationSample]) -> dict[str, Any]:
    ha = {s.id: s.content_hash() for s in a}
    hb = {s.id: s.content_hash() for s in b}
    added = sorted(set(hb) - set(ha))
    removed = sorted(set(ha) - set(hb))
    changed = sorted(k for k in set(ha) & set(hb) if ha[k] != hb[k])
    return {"added": added, "removed": removed, "changed": changed, "unchanged": len(set(ha) & set(hb)) - len(changed)}
