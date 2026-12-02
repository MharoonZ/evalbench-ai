"""Artifact metadata and downloads."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter
from fastapi.responses import Response
from sqlalchemy import select

from evalbench_api.deps import DB, CurrentUser, Paging, get_or_404, make_page, paginate
from evalbench_api.models import Artifact
from evalbench_api.storage import read_artifact

router = APIRouter(prefix="/artifacts", tags=["artifacts"])


def artifact_out(a: Artifact) -> dict[str, Any]:
    return {
        "id": str(a.id),
        "project_id": str(a.project_id) if a.project_id else None,
        "kind": a.kind,
        "name": a.name,
        "sha256": a.sha256,
        "size_bytes": a.size_bytes,
        "content_type": a.content_type,
        "owner_type": a.owner_type,
        "owner_id": str(a.owner_id) if a.owner_id else None,
        "storage_backend": a.storage_backend,
        "created_at": a.created_at.isoformat(),
        "download_url": f"/api/v1/artifacts/{a.id}/download",
    }


@router.get("")
def list_artifacts(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID | None = None, kind: str | None = None, owner_id: uuid.UUID | None = None) -> Any:
    stmt = select(Artifact).order_by(Artifact.created_at.desc())
    if project_id:
        stmt = stmt.where(Artifact.project_id == project_id)
    if kind:
        stmt = stmt.where(Artifact.kind == kind)
    if owner_id:
        stmt = stmt.where(Artifact.owner_id == owner_id)
    rows, total = paginate(db, stmt, paging)
    return make_page([artifact_out(a) for a in rows], total, paging)


@router.get("/{artifact_id}")
def get_artifact(artifact_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return artifact_out(get_or_404(db, Artifact, artifact_id, "artifact"))


@router.get("/{artifact_id}/download")
def download_artifact(artifact_id: uuid.UUID, db: DB, _: CurrentUser) -> Response:
    """Download the stored bytes. The SHA-256 is verified before sending."""
    artifact = get_or_404(db, Artifact, artifact_id, "artifact")
    data = read_artifact(artifact)
    name = artifact.name.replace('"', "").replace("\n", "")
    return Response(
        data,
        # always served as an attachment so stored HTML can never execute in the dashboard origin
        media_type=artifact.content_type if not artifact.content_type.startswith("text/html") else "application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Content-SHA256": artifact.sha256},
    )
