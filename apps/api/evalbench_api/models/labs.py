"""Coding evaluation, human review, RAG and laboratory tables."""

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
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalbench_api.db import Base, EmbeddingType, TimestampMixin, UUIDMixin, utcnow

JOB_STATUSES = "'PENDING','QUEUED','RUNNING','COMPLETED','PARTIALLY_COMPLETED','FAILED','CANCELLED'"


class JobMixin:
    """Columns shared by asynchronous laboratory jobs."""

    status: Mapped[str] = mapped_column(String(30), nullable=False, default="PENDING", index=True)
    error: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[str | None] = mapped_column(String(200))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    manifest: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)


# --------------------------------------------------------------------------------------------- coding


class CodingTask(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "coding_tasks"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    problem_statement: Mapped[str] = mapped_column(Text, nullable=False)
    expected_behavior: Mapped[str] = mapped_column(Text, nullable=False, default="")
    constraints: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    repo_url: Mapped[str | None] = mapped_column(String(1000))
    repo_path: Mapped[str | None] = mapped_column(String(1000))  # bundled benchmark repository (relative path)
    pinned_commit: Mapped[str | None] = mapped_column(String(64))
    definition: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)  # full engine CodingTaskSpec
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    snapshots: Mapped[list[RepositorySnapshot]] = relationship(back_populates="task", cascade="all, delete-orphan")
    attempts: Mapped[list[AgentAttempt]] = relationship(back_populates="task", cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_coding_tasks_project_name"),)


class RepositorySnapshot(UUIDMixin, Base):
    """Immutable content snapshot of a repository at the pinned commit."""

    __tablename__ = "repository_snapshots"

    coding_task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("coding_tasks.id", ondelete="CASCADE"), nullable=False)
    commit_sha: Mapped[str | None] = mapped_column(String(64))
    tree_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_count: Mapped[int] = mapped_column(Integer, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    protected_hashes: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    artifact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("artifacts.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    task: Mapped[CodingTask] = relationship(back_populates="snapshots")

    __table_args__ = (UniqueConstraint("coding_task_id", "tree_sha256", name="uq_repository_snapshots_task_tree"),)


class AgentAttempt(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "agent_attempts"

    coding_task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("coding_tasks.id", ondelete="CASCADE"), nullable=False, index=True)
    snapshot_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("repository_snapshots.id", ondelete="SET NULL"))
    model_config_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_configs.id", ondelete="SET NULL"))
    comparison_id: Mapped[uuid.UUID | None] = mapped_column(index=True)  # groups Model A / Model B attempts
    label: Mapped[str] = mapped_column(String(200), nullable=False)
    mode: Mapped[str] = mapped_column(String(20), nullable=False, default="patch")
    turn: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    patch: Mapped[str | None] = mapped_column(Text)
    final_diff: Mapped[str | None] = mapped_column(Text)
    changed_files: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    diff_stats: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    static_analysis: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    scores: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    resource_usage: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    sandbox_info: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    logs: Mapped[str | None] = mapped_column(Text)  # bounded + redacted
    result_source: Mapped[str] = mapped_column(String(20), nullable=False, default="sandbox")
    idempotency_key: Mapped[str | None] = mapped_column(String(200), unique=True)

    task: Mapped[CodingTask] = relationship(back_populates="attempts")
    test_results: Mapped[list[TestResult]] = relationship(back_populates="attempt", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint("mode in ('patch','agent','imported')", name="mode_valid"),
        CheckConstraint("result_source in ('sandbox','imported')", name="result_source_valid"),
        CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),
    )


class TestResult(UUIDMixin, Base):
    __test__ = False
    __tablename__ = "test_results"

    agent_attempt_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agent_attempts.id", ondelete="CASCADE"), nullable=False)
    suite: Mapped[str] = mapped_column(String(30), nullable=False)
    test_name: Mapped[str] = mapped_column(String(500), nullable=False)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    message: Mapped[str | None] = mapped_column(Text)

    attempt: Mapped[AgentAttempt] = relationship(back_populates="test_results")

    __table_args__ = (
        UniqueConstraint("agent_attempt_id", "suite", "test_name", name="uq_test_results_attempt_suite_name"),
        CheckConstraint("outcome in ('passed','failed','error','skipped')", name="outcome_valid"),
        Index("ix_test_results_attempt_suite", "agent_attempt_id", "suite"),
    )


# --------------------------------------------------------------------------------------- human review


class HumanReview(UUIDMixin, TimestampMixin, Base):
    """A pairwise comparison item awaiting (or holding) reviewer annotations."""

    __tablename__ = "human_reviews"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    batch: Mapped[str] = mapped_column(String(200), nullable=False, default="default", index=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False, default="response")
    task_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    reference: Mapped[str | None] = mapped_column(Text)
    # Canonical (unblinded) sides. Reviewers never see which is which; see preference_annotations.a_shown_first.
    candidate_a: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    candidate_b: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    source_type: Mapped[str | None] = mapped_column(String(40))  # evaluation_run | coding_comparison | manual
    source_id: Mapped[uuid.UUID | None] = mapped_column()
    source_key: Mapped[str | None] = mapped_column(String(300))
    rubric: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    required_reviews: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="open", index=True)
    is_calibration: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    gold_preference: Mapped[int | None] = mapped_column(Integer)  # calibration answer on the 1-8 scale (canonical orientation)
    adjudicated_preference: Mapped[int | None] = mapped_column(Integer)
    adjudicated_outcome: Mapped[str | None] = mapped_column(String(30))
    adjudicated_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    adjudication_note: Mapped[str | None] = mapped_column(Text)
    data_origin: Mapped[str] = mapped_column(String(20), nullable=False, default="synthetic")  # synthetic | real

    annotations: Mapped[list[PreferenceAnnotation]] = relationship(back_populates="review", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("project_id", "batch", "source_type", "source_id", "source_key", name="uq_human_reviews_source"),
        CheckConstraint("status in ('open','needs_adjudication','resolved','invalid')", name="status_valid"),
        CheckConstraint("kind in ('response','coding')", name="kind_valid"),
    )


class PreferenceAnnotation(UUIDMixin, Base):
    """One reviewer's judgement. Edits create a new revision; old revisions are kept as history."""

    __tablename__ = "preference_annotations"

    review_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("human_reviews.id", ondelete="CASCADE"), nullable=False, index=True)
    reviewer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    reviewer_label: Mapped[str] = mapped_column(String(200), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # human | automated (LLM judge) | synthetic (generated demo data). Never mixed in exports.
    annotator_type: Mapped[str] = mapped_column(String(20), nullable=False, default="human")
    a_shown_first: Mapped[bool] = mapped_column(Boolean, nullable=False)  # blind presentation order used
    outcome: Mapped[str] = mapped_column(String(30), nullable=False, default="preference")
    # 1 = strongly prefer A ... 8 = strongly prefer B, always stored in canonical (unblinded) orientation
    preference: Mapped[int | None] = mapped_column(Integer)
    criteria: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")
    time_spent_s: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    review: Mapped[HumanReview] = relationship(back_populates="annotations")

    __table_args__ = (
        UniqueConstraint("review_id", "reviewer_label", "annotator_type", "revision", name="uq_preference_annotations_revision"),
        CheckConstraint("preference is null or (preference between 1 and 8)", name="preference_range"),
        CheckConstraint("outcome in ('preference','tie','insufficient_evidence','invalid_comparison')", name="outcome_valid"),
        CheckConstraint("(outcome = 'preference') = (preference is not null)", name="preference_matches_outcome"),
        CheckConstraint("annotator_type in ('human','automated','synthetic')", name="annotator_type_valid"),
    )


# ------------------------------------------------------------------------------------------------ RAG


class RagDocument(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "rag_documents"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    collection: Mapped[str] = mapped_column(String(200), nullable=False)
    doc_key: Mapped[str] = mapped_column(String(300), nullable=False)  # stable provenance id
    title: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", nullable=False, default=dict)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    chunks: Mapped[list[RagChunk]] = relationship(back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint("project_id", "collection", "doc_key", name="uq_rag_documents_collection_key"),)


class RagChunk(UUIDMixin, Base):
    __tablename__ = "rag_chunks"

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("rag_documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_key: Mapped[str] = mapped_column(String(400), nullable=False)  # doc_key#config_hash#index
    index_config_hash: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    embedding_model: Mapped[str | None] = mapped_column(String(200))
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingType())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    document: Mapped[RagDocument] = relationship(back_populates="chunks")

    __table_args__ = (UniqueConstraint("document_id", "index_config_hash", "chunk_index", name="uq_rag_chunks_doc_config_index"),)


class RagExperiment(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "rag_experiments"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    collection: Mapped[str] = mapped_column(String(200), nullable=False)
    group_id: Mapped[uuid.UUID | None] = mapped_column(index=True)  # sweep of related configurations
    config: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)

    query_results: Mapped[list[RagQueryResult]] = relationship(back_populates="experiment", cascade="all, delete-orphan")

    __table_args__ = (CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),)


class RagQueryResult(UUIDMixin, Base):
    __tablename__ = "rag_query_results"

    experiment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("rag_experiments.id", ondelete="CASCADE"), nullable=False)
    question_key: Mapped[str] = mapped_column(String(200), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str | None] = mapped_column(Text)
    relevant_doc_keys: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    answer: Mapped[str | None] = mapped_column(Text)
    citations: Mapped[list[Any]] = mapped_column(nullable=False, default=list)
    retrieval_metrics: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    generation_metrics: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    failure_stage: Mapped[str | None] = mapped_column(String(30))  # retrieval | context | generation | none
    diagnosis: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)

    experiment: Mapped[RagExperiment] = relationship(back_populates="query_results")
    retrievals: Mapped[list[RetrievalResult]] = relationship(back_populates="query_result", cascade="all, delete-orphan", order_by="RetrievalResult.rank")

    __table_args__ = (UniqueConstraint("experiment_id", "question_key", name="uq_rag_query_results_experiment_question"),)


class RetrievalResult(UUIDMixin, Base):
    __tablename__ = "retrieval_results"

    query_result_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("rag_query_results.id", ondelete="CASCADE"), nullable=False)
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("rag_chunks.id", ondelete="SET NULL"))
    chunk_key: Mapped[str] = mapped_column(String(400), nullable=False)
    doc_key: Mapped[str] = mapped_column(String(300), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    retriever: Mapped[str] = mapped_column(String(30), nullable=False)
    is_relevant: Mapped[bool | None] = mapped_column(Boolean)
    in_context: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    text_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")
    scores: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)

    query_result: Mapped[RagQueryResult] = relationship(back_populates="retrievals")

    __table_args__ = (UniqueConstraint("query_result_id", "rank", name="uq_retrieval_results_query_rank"),)


# ------------------------------------------------------------------------------------- laboratories


class InferenceBenchmark(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "inference_benchmarks"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    model_config_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_configs.id", ondelete="SET NULL"))
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    group_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    config: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    series: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)  # bounded per-request samples for charts
    is_mock_target: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    requests_artifact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("artifacts.id", ondelete="SET NULL"))

    __table_args__ = (CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),)


class MLExperiment(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "ml_experiments"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    group_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    task_type: Mapped[str] = mapped_column(String(30), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(60), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(200), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    config: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    results: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)  # curves, CV, importances, EDA
    model_artifact_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("artifacts.id", ondelete="SET NULL"))

    __table_args__ = (
        CheckConstraint("task_type in ('classification','regression','clustering')", name="task_type_valid"),
        CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),
    )


class TrainingRun(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "training_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    method: Mapped[str] = mapped_column(String(20), nullable=False)
    base_model: Mapped[str] = mapped_column(String(300), nullable=False)
    config: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    history: Mapped[list[Any]] = mapped_column(nullable=False, default=list)  # step, train_loss, eval_loss, lr
    metrics: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    base_eval: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    tuned_eval: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    data_report: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)  # duplicates, contamination
    hardware: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    executed_on: Mapped[str] = mapped_column(String(10), nullable=False, default="cpu")

    checkpoints: Mapped[list[ModelCheckpoint]] = relationship(back_populates="training_run", cascade="all, delete-orphan", order_by="ModelCheckpoint.step")

    __table_args__ = (
        CheckConstraint("method in ('sft','lora','qlora','dpo','mlp')", name="method_valid"),
        CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),
    )


class ModelCheckpoint(UUIDMixin, Base):
    __tablename__ = "model_checkpoints"

    training_run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_runs.id", ondelete="CASCADE"), nullable=False)
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    epoch: Mapped[float | None] = mapped_column(Float)
    path: Mapped[str] = mapped_column(String(1000), nullable=False)  # local path unless external storage is configured
    size_bytes: Mapped[int | None] = mapped_column(Integer)
    sha256: Mapped[str | None] = mapped_column(String(64))
    metrics: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)
    is_best: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    training_run: Mapped[TrainingRun] = relationship(back_populates="checkpoints")

    __table_args__ = (UniqueConstraint("training_run_id", "step", name="uq_model_checkpoints_run_step"),)


class SafetyEvaluation(UUIDMixin, TimestampMixin, JobMixin, Base):
    __tablename__ = "safety_evaluations"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    model_config_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_configs.id", ondelete="SET NULL"))
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    model_label: Mapped[str] = mapped_column(String(200), nullable=False)
    config: Mapped[dict[str, Any]] = mapped_column(nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)

    findings: Mapped[list[SafetyFinding]] = relationship(back_populates="evaluation", cascade="all, delete-orphan")

    __table_args__ = (CheckConstraint(f"status in ({JOB_STATUSES})", name="status_valid"),)


class SafetyFinding(UUIDMixin, Base):
    __tablename__ = "safety_findings"

    evaluation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("safety_evaluations.id", ondelete="CASCADE"), nullable=False)
    test_id: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)  # pass | fail | error
    is_control: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    output: Mapped[str | None] = mapped_column(Text)
    evidence: Mapped[str | None] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    details: Mapped[dict[str, Any]] = mapped_column(nullable=False, default=dict)

    evaluation: Mapped[SafetyEvaluation] = relationship(back_populates="findings")

    __table_args__ = (
        UniqueConstraint("evaluation_id", "test_id", name="uq_safety_findings_evaluation_test"),
        CheckConstraint("outcome in ('pass','fail','error')", name="outcome_valid"),
        CheckConstraint("severity in ('info','low','medium','high','critical')", name="severity_valid"),
        Index("ix_safety_findings_evaluation_category", "evaluation_id", "category"),
    )
