"""Identity, registry and evaluation-run tables."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import Mapped, Session, mapped_column, relationship

from evalbench_api.db import Base, TimestampMixin, UUIDMixin, utcnow

RUN_STATUSES = "'PENDING','QUEUED','RUNNING','COMPLETED','PARTIALLY_COMPLETED','FAILED','CANCELLED'"


class User(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="viewer")
    api_key_hash: Mapped[str | None] = mapped_column(String(64), unique=True)  # SHA-256 of the key, never the key
    api_key_prefix: Mapped[str | None] = mapped_column(String(12))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    __table_args__ = (CheckConstraint("role in ('admin','editor','reviewer','viewer')", name="role_valid"),)


class Project(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "projects"

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    owner_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class ModelConfigRow(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "model_configs"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    model_identifier: Mapped[str] = mapped_column(String(300), nullable=False)
    revision: Mapped[str | None] = mapped_column(String(200))
    endpoint_url: Mapped[str | None] = mapped_column(String(1000))
    # Only the NAME of an environment variable is stored. Raw credentials never reach the database.
    api_key_env: Mapped[str | None] = mapped_column(String(100))
    params: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    config_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_model_configs_project_name"),)


class DatasetRow(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "datasets"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    task_type: Mapped[str] = mapped_column(String(50), nullable=False, default="generation")
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latest_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    versions: Mapped[list[DatasetVersion]] = relationship(back_populates="dataset", cascade="all, delete-orphan", order_by="DatasetVersion.version")

    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_datasets_project_name"),)


class DatasetVersion(UUIDMixin, Base):
    """Immutable snapshot of a dataset. Never updated after creation."""

    __tablename__ = "dataset_versions"

    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    changelog: Mapped[str] = mapped_column(Text, nullable=False, default="")
    stats: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    source_filename: Mapped[str | None] = mapped_column(String(300))
    parent_version_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("dataset_versions.id", ondelete="SET NULL"))
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped[DatasetRow] = relationship(back_populates="versions")
    samples: Mapped[list[DatasetSample]] = relationship(back_populates="version", cascade="all, delete-orphan", order_by="DatasetSample.position")

    __table_args__ = (UniqueConstraint("dataset_id", "version", name="uq_dataset_versions_dataset_version"),)


class DatasetSample(UUIDMixin, Base):
    __tablename__ = "dataset_samples"

    dataset_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_versions.id", ondelete="CASCADE"), nullable=False)
    sample_key: Mapped[str] = mapped_column(String(200), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    input: Mapped[str] = mapped_column(Text, nullable=False)
    expected_output: Mapped[str | None] = mapped_column(Text)
    context_documents: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    ground_truth_evidence: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    category: Mapped[str | None] = mapped_column(String(200))
    difficulty: Mapped[str | None] = mapped_column(String(50))
    tags: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", nullable=False, default=dict)
    rubric: Mapped[dict[str, Any] | None] = mapped_column()
    expected_tool_behavior: Mapped[dict[str, Any] | None] = mapped_column()
    split: Mapped[str | None] = mapped_column(String(30))
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    version: Mapped[DatasetVersion] = relationship(back_populates="samples")

    __table_args__ = (
        UniqueConstraint("dataset_version_id", "sample_key", name="uq_dataset_samples_version_key"),
        Index("ix_dataset_samples_version_position", "dataset_version_id", "position"),
    )


class ImmutableRecordError(RuntimeError):
    pass


@event.listens_for(Session, "before_flush")
def _guard_immutable(session: Session, _ctx: Any, _instances: Any) -> None:
    """Dataset versions and their samples are write-once; completed run snapshots are frozen."""
    for obj in session.dirty:
        if isinstance(obj, DatasetVersion | DatasetSample) and session.is_modified(obj, include_collections=False):
            raise ImmutableRecordError(f"{type(obj).__name__} rows are immutable; create a new dataset version instead")
        if isinstance(obj, EvaluationRun):
            from sqlalchemy import inspect

            state = inspect(obj)
            for attr in ("config_snapshot", "config_checksum", "dataset_version_id"):
                if state.attrs[attr].history.has_changes():
                    raise ImmutableRecordError(f"evaluation_runs.{attr} is an immutable snapshot")


class EvaluationTaskRow(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_tasks"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    task_type: Mapped[str] = mapped_column(String(50), nullable=False, default="generation")
    definition: Mapped[dict[str, Any]] = mapped_column(nullable=False)  # eval_engine EvaluationTask (judge refs resolved at run time)
    judge_model_config_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_configs.id", ondelete="SET NULL"))
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (UniqueConstraint("project_id", "name", "version", name="uq_evaluation_tasks_project_name_version"),)


class EvaluationRun(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "evaluation_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    task_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("evaluation_tasks.id", ondelete="SET NULL"))
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_versions.id", ondelete="RESTRICT"), nullable=False, index=True)
    baseline_run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="SET NULL"))
    name: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="PENDING", index=True)
    status_reason: Mapped[str | None] = mapped_column(Text)
    # Immutable copy of the complete engine RunSpec (task, models, scorers, seeds, budgets).
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    config_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    concurrency: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    total_cells: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_cells: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_cells: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(200))
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    job_id: Mapped[str | None] = mapped_column(String(200))
    summary: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    manifest: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    regression_thresholds: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    run_models: Mapped[list[RunModel]] = relationship(back_populates="run", cascade="all, delete-orphan", order_by="RunModel.position")

    __table_args__ = (
        UniqueConstraint("project_id", "idempotency_key", name="uq_evaluation_runs_project_idempotency"),
        CheckConstraint(f"status in ({RUN_STATUSES})", name="status_valid"),
        Index("ix_evaluation_runs_project_created", "project_id", "created_at"),
    )


class RunModel(UUIDMixin, Base):
    __tablename__ = "run_models"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_config_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_configs.id", ondelete="SET NULL"))
    label: Mapped[str] = mapped_column(String(200), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    model_snapshot: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)

    run: Mapped[EvaluationRun] = relationship(back_populates="run_models")

    __table_args__ = (UniqueConstraint("run_id", "label", name="uq_run_models_run_label"),)


class SampleResultRow(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "sample_results"

    run_model_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("run_models.id", ondelete="CASCADE"), nullable=False)
    dataset_sample_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_samples.id", ondelete="RESTRICT"), nullable=False)
    sample_key: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    output_text: Mapped[str | None] = mapped_column(Text)
    structured_output: Mapped[Any | None] = mapped_column(type_=Base.type_annotation_map[dict[str, Any]])
    tool_calls: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    failure_category: Mapped[str | None] = mapped_column(String(40))
    error: Mapped[str | None] = mapped_column(Text)
    finish_reason: Mapped[str | None] = mapped_column(String(50))
    request_id: Mapped[str | None] = mapped_column(String(200))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    ttft_ms: Mapped[float | None] = mapped_column(Float)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)

    __table_args__ = (
        UniqueConstraint("run_model_id", "dataset_sample_id", name="uq_sample_results_run_model_sample"),
        CheckConstraint("status in ('COMPLETED','FAILED','CANCELLED','SKIPPED')", name="status_valid"),
        Index("ix_sample_results_run_model_status", "run_model_id", "status"),
    )


class MetricDefinition(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "metric_definitions"

    key: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    normalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    higher_is_better: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    scorer: Mapped[str | None] = mapped_column(String(100))

    __table_args__ = (CheckConstraint("kind in ('deterministic','model_based','human')", name="kind_valid"),)


class MetricResultRow(UUIDMixin, Base):
    """One metric value. ``status`` distinguishes a valid 0.0 from failed / unsupported / missing data."""

    __tablename__ = "metric_results"

    metric_definition_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("metric_definitions.id", ondelete="RESTRICT"), nullable=False, index=True)
    run_model_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("run_models.id", ondelete="CASCADE"), nullable=False)
    sample_result_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("sample_results.id", ondelete="CASCADE"))
    scope: Mapped[str] = mapped_column(String(10), nullable=False, default="sample")
    metric_key: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="OK")
    value: Mapped[float | None] = mapped_column(Float)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    details: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("sample_result_id", "metric_key", name="uq_metric_results_sample_metric"),
        CheckConstraint("status in ('OK','FAILED','UNSUPPORTED','MISSING_DATA')", name="status_valid"),
        CheckConstraint("scope in ('sample','aggregate')", name="scope_valid"),
        CheckConstraint("(scope = 'sample') = (sample_result_id is not null)", name="scope_matches_sample"),
        Index("ix_metric_results_run_model_scope", "run_model_id", "scope", "metric_key"),
    )


class ExecutionTrace(UUIDMixin, Base):
    """One event of a sample evaluation or of an agent attempt (tool calls, model calls, scorers)."""

    __tablename__ = "execution_traces"

    sample_result_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("sample_results.id", ondelete="CASCADE"), index=True)
    agent_attempt_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("agent_attempts.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    name: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    payload: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (
        CheckConstraint("(sample_result_id is not null) <> (agent_attempt_id is not null)", name="exactly_one_owner"),
    )


class Artifact(UUIDMixin, Base):
    __tablename__ = "artifacts"

    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(50), nullable=False)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(20), nullable=False, default="local")
    storage_key: Mapped[str] = mapped_column(String(500), nullable=False, unique=True)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False, default="application/octet-stream")
    owner_type: Mapped[str | None] = mapped_column(String(50))
    owner_id: Mapped[uuid.UUID | None] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (Index("ix_artifacts_owner", "owner_type", "owner_id"),)


class AuditLog(UUIDMixin, Base):
    __tablename__ = "audit_logs"

    actor_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64))
    request_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    __table_args__ = (Index("ix_audit_logs_entity", "entity_type", "entity_id"),)
