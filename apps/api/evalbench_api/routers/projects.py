"""Projects, users, settings and platform metadata."""

from __future__ import annotations

import re
import uuid
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from eval_engine.providers import list_providers
from eval_engine.reporting.manifest import hardware_info, package_versions
from eval_engine.scorers import list_scorers
from evalbench_api.config import KEY_ENV_PREFIX
from evalbench_api.deps import (
    DB,
    Admin,
    Cfg,
    CurrentUser,
    Editor,
    Page,
    Paging,
    audit,
    generate_api_key,
    get_or_404,
    hash_api_key,
    make_page,
    paginate,
)
from evalbench_api.errors import Conflict
from evalbench_api.models import AuditLog, MetricDefinition, Project, User
from evalbench_api.schemas.common import ORM, ProjectOut, UserOut

router = APIRouter()


class ProjectIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "project"


@router.get("/projects", response_model=Page[ProjectOut], tags=["projects"])
def list_projects(db: DB, _: CurrentUser, paging: Paging) -> Any:
    rows, total = paginate(db, select(Project).order_by(Project.created_at), paging)
    return make_page(rows, total, paging)


@router.post("/projects", response_model=ProjectOut, status_code=201, tags=["projects"])
def create_project(body: ProjectIn, db: DB, user: Editor) -> Any:
    slug = slugify(body.name)
    if db.scalar(select(Project).where(Project.slug == slug)):
        raise Conflict(f"a project with slug '{slug}' already exists")
    project = Project(name=body.name, slug=slug, description=body.description, owner_id=user.id)
    db.add(project)
    audit(db, user, "project.create", "project", project.id, name=body.name)
    db.commit()
    return project


@router.get("/projects/{project_id}", response_model=ProjectOut, tags=["projects"])
def get_project(project_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return get_or_404(db, Project, project_id, "project")


@router.patch("/projects/{project_id}", response_model=ProjectOut, tags=["projects"])
def update_project(project_id: uuid.UUID, body: ProjectIn, db: DB, user: Editor) -> Any:
    project = get_or_404(db, Project, project_id, "project")
    project.name, project.description = body.name, body.description
    audit(db, user, "project.update", "project", project.id)
    db.commit()
    return project


@router.delete("/projects/{project_id}", status_code=204, tags=["projects"])
def delete_project(project_id: uuid.UUID, db: DB, user: Admin) -> None:
    project = get_or_404(db, Project, project_id, "project")
    audit(db, user, "project.delete", "project", project.id, name=project.name)
    db.delete(project)
    db.commit()


# ------------------------------------------------------------------------------------------- users


class UserIn(BaseModel):
    email: str = Field(..., min_length=3, max_length=320, pattern=r"^[^@\s]+@[^@\s]+$")
    display_name: str = Field(..., min_length=1, max_length=200)
    role: str = Field("reviewer", pattern="^(admin|editor|reviewer|viewer)$")


class UserCreated(UserOut):
    api_key: str = Field(..., description="Shown exactly once. Only a SHA-256 hash is stored.")


@router.get("/me", response_model=UserOut, tags=["users"])
def me(user: CurrentUser) -> Any:
    return user


@router.get("/users", response_model=Page[UserOut], tags=["users"])
def list_users(db: DB, _: CurrentUser, paging: Paging) -> Any:
    rows, total = paginate(db, select(User).order_by(User.created_at), paging)
    return make_page(rows, total, paging)


@router.post("/users", response_model=UserCreated, status_code=201, tags=["users"])
def create_user(body: UserIn, db: DB, admin: Admin) -> Any:
    if db.scalar(select(User).where(User.email == str(body.email))):
        raise Conflict("a user with this email already exists")
    key = generate_api_key()
    user = User(email=str(body.email), display_name=body.display_name, role=body.role, api_key_hash=hash_api_key(key), api_key_prefix=key[:8])
    db.add(user)
    audit(db, admin, "user.create", "user", user.id, role=body.role)
    db.commit()
    return UserCreated(**UserOut.model_validate(user).model_dump(), api_key=key)


@router.post("/users/{user_id}/rotate-key", response_model=UserCreated, tags=["users"])
def rotate_key(user_id: uuid.UUID, db: DB, admin: Admin) -> Any:
    user = get_or_404(db, User, user_id, "user")
    key = generate_api_key()
    user.api_key_hash, user.api_key_prefix = hash_api_key(key), key[:8]
    audit(db, admin, "user.rotate_key", "user", user.id)
    db.commit()
    return UserCreated(**UserOut.model_validate(user).model_dump(), api_key=key)


# -------------------------------------------------------------------------------------------- meta


class MetricDefinitionOut(ORM):
    id: uuid.UUID
    key: str
    display_name: str
    kind: str
    description: str
    normalized: bool
    higher_is_better: bool
    scorer: str | None


@router.get("/meta/scorers", tags=["meta"])
def scorers(_: CurrentUser) -> Any:
    """Registered scorers with their parameters and requirements."""
    return [s.model_dump(mode="json") for s in list_scorers()]


@router.get("/meta/providers", tags=["meta"])
def providers(_: CurrentUser, settings: Cfg) -> Any:
    """Provider adapters and their capabilities."""
    return {
        "providers": {name: caps.model_dump() for name, caps in list_providers().items()},
        "api_key_env_allowlist": settings.provider_key_env_allowlist,
        "api_key_env_prefix": KEY_ENV_PREFIX,
        "allowed_endpoint_hosts": settings.allowed_endpoint_hosts,
    }


@router.get("/meta/metric-definitions", response_model=list[MetricDefinitionOut], tags=["meta"])
def metric_definitions(db: DB, _: CurrentUser) -> Any:
    return list(db.scalars(select(MetricDefinition).order_by(MetricDefinition.key)))


@router.get("/meta/system", tags=["meta"])
def system(_: CurrentUser, settings: Cfg) -> Any:
    """Deployment facts shown on the Settings page. No secrets."""
    import os

    from evalbench_api.services.capabilities import optional_capabilities

    return {
        "execution_mode": settings.execution_mode,
        "auth_mode": settings.auth_mode,
        "artifact_backend": settings.artifact_backend,
        "sandbox": {"configured": bool(settings.sandbox_url or settings.sandbox_local), "mode": "service" if settings.sandbox_url else "local" if settings.sandbox_local else "unavailable"},
        "provider_keys_present": {name: bool(os.environ.get(name)) for name in settings.provider_key_env_allowlist},
        "hardware": hardware_info(),
        "packages": package_versions(),
        "capabilities": optional_capabilities(),
    }


@router.get("/audit-logs", tags=["meta"])
def audit_logs(db: DB, _: Admin, paging: Paging, entity_type: str | None = None) -> Any:
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc())
    if entity_type:
        stmt = stmt.where(AuditLog.entity_type == entity_type)
    rows, total = paginate(db, stmt, paging)
    items = [
        {"id": str(r.id), "actor_id": str(r.actor_id) if r.actor_id else None, "action": r.action, "entity_type": r.entity_type, "entity_id": r.entity_id, "details": r.details, "created_at": r.created_at.isoformat()}
        for r in rows
    ]
    return make_page(items, total, paging)


@router.get("/meta/counts", tags=["meta"])
def counts(db: DB, _: CurrentUser) -> Any:
    return {"projects": db.scalar(select(func.count()).select_from(Project)), "users": db.scalar(select(func.count()).select_from(User))}
