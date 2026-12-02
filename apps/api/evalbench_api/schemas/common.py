from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class ProjectOut(ORM):
    id: uuid.UUID
    name: str
    slug: str
    description: str
    is_demo: bool
    created_at: datetime


class UserOut(ORM):
    id: uuid.UUID
    email: str
    display_name: str
    role: str
    is_active: bool
    api_key_prefix: str | None = None
    created_at: datetime


class JobOut(ORM):
    """Common shape of asynchronous laboratory jobs."""

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    status: str
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    config: dict[str, Any] = {}
