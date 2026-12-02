"""Artifact storage: local filesystem by default, optional S3-compatible adapter."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Protocol

from sqlalchemy.orm import Session

from evalbench_api.config import get_settings
from evalbench_api.errors import NotFound, Unavailable
from evalbench_api.models import Artifact

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class ArtifactStore(Protocol):
    backend: str

    def put(self, key: str, data: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def delete(self, key: str) -> None: ...


class LocalArtifactStore:
    backend = "local"

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("artifact key escapes the storage root")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, key: str) -> bytes:
        path = self._path(key)
        if not path.exists():
            raise NotFound("artifact content is missing from storage")
        return path.read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3ArtifactStore:
    """S3-compatible storage (AWS S3, MinIO, R2). Requires the optional ``s3`` extra."""

    backend = "s3"

    def __init__(self, bucket: str, prefix: str = "", endpoint_url: str | None = None) -> None:
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise Unavailable("S3 artifact storage needs the optional `s3` extra (uv sync --extra s3)") from exc
        self._client = boto3.client("s3", endpoint_url=endpoint_url)
        self.bucket, self.prefix = bucket, prefix

    def put(self, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data)

    def get(self, key: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()  # type: ignore[no-any-return]

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=self.prefix + key)


def get_store() -> ArtifactStore:
    settings = get_settings()
    if settings.artifact_backend == "s3":
        if not settings.s3_bucket:
            raise Unavailable("EVALBENCH_S3_BUCKET is not configured")
        return S3ArtifactStore(settings.s3_bucket, settings.s3_prefix, settings.s3_endpoint_url)
    return LocalArtifactStore(settings.artifact_dir)


def save_artifact(
    db: Session,
    *,
    data: bytes,
    name: str,
    kind: str,
    content_type: str = "application/octet-stream",
    project_id: uuid.UUID | None = None,
    owner_type: str | None = None,
    owner_id: uuid.UUID | None = None,
) -> Artifact:
    store = get_store()
    artifact_id = uuid.uuid4()
    safe_name = _SAFE.sub("_", name)[:120] or "artifact"
    key = f"{kind}/{artifact_id.hex[:2]}/{artifact_id.hex}/{safe_name}"
    store.put(key, data)
    row = Artifact(
        id=artifact_id,
        project_id=project_id,
        kind=kind,
        name=name[:300],
        storage_backend=store.backend,
        storage_key=key,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        content_type=content_type,
        owner_type=owner_type,
        owner_id=owner_id,
    )
    db.add(row)
    db.flush()
    return row


def read_artifact(artifact: Artifact) -> bytes:
    data = get_store().get(artifact.storage_key)
    if hashlib.sha256(data).hexdigest() != artifact.sha256:
        raise NotFound("artifact failed its integrity check (sha256 mismatch)")
    return data
