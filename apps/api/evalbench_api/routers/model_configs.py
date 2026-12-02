"""Model registry."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from eval_engine.core.types import GenerationRequest, ModelConfig, Pricing, RetryPolicy
from eval_engine.providers import UnknownProviderError, create_provider, get_provider_class
from evalbench_api.config import Settings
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
from evalbench_api.errors import Conflict, Unprocessable
from evalbench_api.models import ModelConfigRow
from evalbench_api.services.converters import config_to_row_fields, model_row_to_config

router = APIRouter(prefix="/models", tags=["models"])


class ModelIn(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    project_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=200)
    provider: str
    model_id: str = Field(..., min_length=1, max_length=300)
    revision: str | None = None
    base_url: str | None = Field(None, max_length=1000)
    api_key_env: str | None = Field(None, description="Name of an allowlisted environment variable. Never the key itself.")
    temperature: float | None = Field(0.0, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    max_output_tokens: int = Field(512, ge=1, le=200_000)
    timeout_s: float = Field(60.0, gt=0, le=3600)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    seed: int | None = None
    system_prompt: str | None = None
    structured_output: bool = False
    streaming: bool = False
    context_window: int | None = Field(None, ge=1)
    pricing: Pricing = Field(default_factory=Pricing)
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    provider: str
    model_id: str
    revision: str | None
    base_url: str | None
    api_key_env: str | None
    api_key_present: bool | None = Field(None, description="Whether the named variable is set in the API process. The value is never returned.")
    params: dict[str, Any]
    config_checksum: str
    is_mock: bool
    archived: bool
    capabilities: dict[str, Any]
    issues: list[dict[str, Any]]
    created_at: datetime
    updated_at: datetime


def _to_engine(body: ModelIn) -> ModelConfig:
    return ModelConfig(**body.model_dump(exclude={"project_id"}))


def check_policy(cfg: ModelConfig, settings: Settings) -> None:
    """Deployment policy checks that must hold before a config is stored or used."""
    try:
        get_provider_class(cfg.provider)
    except UnknownProviderError as exc:
        raise Unprocessable(str(exc).strip("'\"")) from exc
    if cfg.api_key_env and not settings.key_env_allowed(cfg.api_key_env):
        raise Unprocessable(
            f"api_key_env '{cfg.api_key_env}' is not allowlisted. Allowed: {', '.join(settings.provider_key_env_allowlist)} "
            "or any name starting with EVALBENCH_PROVIDER_KEY_",
            details={"field": "api_key_env"},
        )
    if cfg.base_url:
        parsed = urlparse(cfg.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise Unprocessable("base_url must be an http(s) URL", details={"field": "base_url"})
        if parsed.username or parsed.password:
            raise Unprocessable("base_url must not embed credentials", details={"field": "base_url"})
        if settings.allowed_endpoint_hosts and parsed.hostname not in settings.allowed_endpoint_hosts:
            raise Unprocessable(f"endpoint host '{parsed.hostname}' is not in EVALBENCH_ALLOWED_ENDPOINT_HOSTS", details={"field": "base_url"})


def to_out(row: ModelConfigRow) -> ModelOut:
    import os

    cfg = model_row_to_config(row)
    provider = create_provider(cfg)
    caps = provider.capabilities()
    env_name = cfg.api_key_env or caps.default_api_key_env
    return ModelOut(
        id=row.id,
        project_id=row.project_id,
        name=row.name,
        provider=row.provider,
        model_id=row.model_identifier,
        revision=row.revision,
        base_url=row.endpoint_url,
        api_key_env=row.api_key_env,
        api_key_present=bool(os.environ.get(env_name)) if env_name else None,
        params=row.params,
        config_checksum=row.config_checksum,
        is_mock=row.is_mock,
        archived=row.archived,
        capabilities=caps.model_dump(),
        issues=[i.model_dump() for i in provider.validate()],
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("", response_model=Page[ModelOut])
def list_models(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID | None = None, include_archived: bool = False) -> Any:
    stmt = select(ModelConfigRow).order_by(ModelConfigRow.created_at)
    if project_id:
        stmt = stmt.where(ModelConfigRow.project_id == project_id)
    if not include_archived:
        stmt = stmt.where(ModelConfigRow.archived.is_(False))
    rows, total = paginate(db, stmt, paging)
    return make_page([to_out(r) for r in rows], total, paging)


@router.post("", response_model=ModelOut, status_code=201)
def create_model(body: ModelIn, db: DB, user: Editor, settings: Cfg) -> Any:
    get_project(db, body.project_id)
    cfg = _to_engine(body)
    check_policy(cfg, settings)
    if db.scalar(select(ModelConfigRow).where(ModelConfigRow.project_id == body.project_id, ModelConfigRow.name == body.name)):
        raise Conflict(f"a model configuration named '{body.name}' already exists in this project")
    caps = create_provider(cfg).capabilities()
    row = ModelConfigRow(project_id=body.project_id, is_mock=caps.is_mock, **config_to_row_fields(cfg))
    db.add(row)
    audit(db, user, "model.create", "model_config", row.id, provider=cfg.provider, model_id=cfg.model_id)
    db.commit()
    return to_out(row)


@router.post("/validate")
def validate_model(body: ModelIn, _: CurrentUser, settings: Cfg) -> Any:
    """Validate a configuration against provider capabilities without saving it."""
    cfg = _to_engine(body)
    check_policy(cfg, settings)
    provider = create_provider(cfg)
    issues = provider.validate()
    return {"valid": not any(i.level == "error" for i in issues), "issues": [i.model_dump() for i in issues], "capabilities": provider.capabilities().model_dump()}


@router.get("/{model_id}", response_model=ModelOut)
def get_model(model_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return to_out(get_or_404(db, ModelConfigRow, model_id, "model configuration"))


@router.put("/{model_id}", response_model=ModelOut)
def update_model(model_id: uuid.UUID, body: ModelIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Replace a configuration. Runs keep the snapshot they were created with."""
    row = get_or_404(db, ModelConfigRow, model_id, "model configuration")
    cfg = _to_engine(body)
    check_policy(cfg, settings)
    clash = db.scalar(select(ModelConfigRow).where(ModelConfigRow.project_id == row.project_id, ModelConfigRow.name == body.name, ModelConfigRow.id != row.id))
    if clash:
        raise Conflict(f"a model configuration named '{body.name}' already exists in this project")
    for key, value in config_to_row_fields(cfg).items():
        setattr(row, key, value)
    row.is_mock = create_provider(cfg).capabilities().is_mock
    audit(db, user, "model.update", "model_config", row.id)
    db.commit()
    return to_out(row)


@router.delete("/{model_id}", status_code=204)
def archive_model(model_id: uuid.UUID, db: DB, user: Editor) -> None:
    """Archive (soft delete) so historical runs keep their reference."""
    row = get_or_404(db, ModelConfigRow, model_id, "model configuration")
    row.archived = True
    audit(db, user, "model.archive", "model_config", row.id)
    db.commit()


class TestRequest(BaseModel):
    prompt: str = Field("Reply with the single word: pong", max_length=2000)


@router.post("/{model_id}/test")
async def test_model(model_id: uuid.UUID, body: TestRequest, db: DB, _: Editor, settings: Cfg) -> Any:
    """Send one small request to check connectivity and credentials."""
    row = get_or_404(db, ModelConfigRow, model_id, "model configuration")
    cfg = model_row_to_config(row)
    check_policy(cfg, settings)
    cfg = cfg.model_copy(update={"max_output_tokens": min(cfg.max_output_tokens, 64), "retry": RetryPolicy(max_retries=0)})
    provider = create_provider(cfg)
    errors = [i for i in provider.validate() if i.level == "error"]
    if errors:
        return {"ok": False, "issues": [i.model_dump() for i in errors]}
    try:
        response = await provider.generate(GenerationRequest.from_prompt(body.prompt))
    finally:
        await provider.aclose()
    return {
        "ok": response.ok,
        "is_mock": row.is_mock,
        "output_text": response.output_text,
        "error": response.error.model_dump(mode="json") if response.error else None,
        "latency_ms": response.timing.latency_ms,
        "usage": response.usage.model_dump(),
        "finish_reason": response.finish_reason,
    }
