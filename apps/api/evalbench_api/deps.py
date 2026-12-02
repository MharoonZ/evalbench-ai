"""Shared dependencies: authentication, roles, pagination, lookups."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from typing import Annotated, Any, Generic, TypeVar

from fastapi import Depends, Header, Query
from pydantic import BaseModel
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from evalbench_api.config import Settings, get_settings
from evalbench_api.db import Base, get_db
from evalbench_api.errors import Forbidden, NotFound, Unauthorized
from evalbench_api.models import AuditLog, Project, User

T = TypeVar("T")
ROLE_RANK = {"viewer": 0, "reviewer": 1, "editor": 2, "admin": 3}
LOCAL_ADMIN_EMAIL = "local-admin@evalbench.local"

DB = Annotated[Session, Depends(get_db)]
Cfg = Annotated[Settings, Depends(get_settings)]


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def generate_api_key() -> str:
    return "eb_" + secrets.token_urlsafe(32)


def ensure_local_admin(db: Session) -> User:
    user = db.scalar(select(User).where(User.email == LOCAL_ADMIN_EMAIL))
    if user is None:
        user = User(email=LOCAL_ADMIN_EMAIL, display_name="Local Admin", role="admin")
        db.add(user)
        db.commit()
    return user


def current_user(
    db: DB,
    settings: Cfg,
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_evalbench_user: Annotated[str | None, Header()] = None,
) -> User:
    if settings.auth_mode == "disabled":
        # Local single-user demo mode. An optional header selects an existing user so that several
        # reviewers can be simulated on one machine. Never enable this on a network.
        if x_evalbench_user:
            user = db.scalar(select(User).where(User.email == x_evalbench_user, User.is_active.is_(True)))
            if user is not None:
                return user
        return ensure_local_admin(db)
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key:
        raise Unauthorized("missing API key (send X-API-Key or Authorization: Bearer)")
    user = db.scalar(select(User).where(User.api_key_hash == hash_api_key(key), User.is_active.is_(True)))
    if user is None:
        raise Unauthorized("invalid API key")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def require_role(minimum: str) -> Any:
    def dep(user: CurrentUser) -> User:
        if ROLE_RANK[user.role] < ROLE_RANK[minimum]:
            raise Forbidden(f"this action requires the '{minimum}' role")
        return user

    return Depends(dep)


Editor = Annotated[User, require_role("editor")]
Reviewer = Annotated[User, require_role("reviewer")]
Admin = Annotated[User, require_role("admin")]


class PageParams(BaseModel):
    limit: int = 50
    offset: int = 0


def page_params(limit: Annotated[int, Query(ge=1, le=500)] = 50, offset: Annotated[int, Query(ge=0)] = 0) -> PageParams:
    return PageParams(limit=limit, offset=offset)


Paging = Annotated[PageParams, Depends(page_params)]


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


def paginate(db: Session, stmt: Select[Any], paging: PageParams) -> tuple[list[Any], int]:
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    rows = list(db.scalars(stmt.limit(paging.limit).offset(paging.offset)))
    return rows, int(total)


def make_page(items: list[Any], total: int, paging: PageParams) -> dict[str, Any]:
    return {"items": items, "total": total, "limit": paging.limit, "offset": paging.offset}


M = TypeVar("M", bound=Base)


def get_or_404(db: Session, model: type[M], obj_id: uuid.UUID, what: str | None = None) -> M:
    obj = db.get(model, obj_id)
    if obj is None:
        raise NotFound(f"{what or model.__name__} {obj_id} not found")
    return obj


def get_project(db: Session, project_id: uuid.UUID) -> Project:
    return get_or_404(db, Project, project_id, "project")


def audit(db: Session, user: User | None, action: str, entity_type: str, entity_id: Any = None, **details: Any) -> None:
    db.add(AuditLog(actor_id=user.id if user else None, action=action, entity_type=entity_type, entity_id=str(entity_id) if entity_id else None, details=details))
