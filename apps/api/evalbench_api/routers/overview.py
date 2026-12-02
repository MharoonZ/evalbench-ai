"""Dashboard overview and report index. Every number is computed from stored results."""

from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select

from evalbench_api.deps import DB, CurrentUser
from evalbench_api.models import (
    AgentAttempt,
    CodingTask,
    DatasetRow,
    DatasetVersion,
    EvaluationRun,
    HumanReview,
    InferenceBenchmark,
    MLExperiment,
    ModelConfigRow,
    PreferenceAnnotation,
    RagExperiment,
    RunModel,
    SafetyEvaluation,
    SampleResultRow,
    TrainingRun,
)

router = APIRouter(tags=["overview"])


def _count(db: Any, model: Any, project_id: uuid.UUID | None, *where: Any) -> int:
    stmt = select(func.count()).select_from(model)
    if project_id is not None and hasattr(model, "project_id"):
        stmt = stmt.where(model.project_id == project_id)
    for cond in where:
        stmt = stmt.where(cond)
    return int(db.scalar(stmt) or 0)


@router.get("/overview")
def overview(db: DB, _: CurrentUser, project_id: uuid.UUID | None = None) -> Any:
    """Aggregated statistics for the dashboard landing page."""
    run_filter = [EvaluationRun.project_id == project_id] if project_id else []
    status_counts: dict[str, int] = {str(s): int(n) for s, n in db.execute(select(EvaluationRun.status, func.count()).where(*run_filter).group_by(EvaluationRun.status)).all()}

    cells = (
        select(SampleResultRow.status, SampleResultRow.passed, func.count(), func.sum(SampleResultRow.input_tokens), func.sum(SampleResultRow.output_tokens), func.sum(SampleResultRow.cost_usd), func.avg(SampleResultRow.latency_ms))
        .join(RunModel, SampleResultRow.run_model_id == RunModel.id)
        .join(EvaluationRun, RunModel.run_id == EvaluationRun.id)
        .where(*run_filter)
        .group_by(SampleResultRow.status, SampleResultRow.passed)
    )
    totals: dict[str, Any] = {"cells": 0, "completed": 0, "failed": 0, "passed": 0, "not_passed": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": None}
    latency_weighted, latency_n = 0.0, 0
    for status, passed, n, tin, tout, cost, lat in db.execute(cells).all():
        totals["cells"] += n
        totals["input_tokens"] += int(tin or 0)
        totals["output_tokens"] += int(tout or 0)
        if cost is not None:
            totals["cost_usd"] = (totals["cost_usd"] or 0.0) + float(cost)
        if status == "COMPLETED":
            totals["completed"] += n
            if passed is True:
                totals["passed"] += n
            elif passed is False:
                totals["not_passed"] += n
            if lat is not None:
                latency_weighted += float(lat) * n
                latency_n += n
        elif status == "FAILED":
            totals["failed"] += n
    judged = totals["passed"] + totals["not_passed"]
    totals["pass_rate"] = totals["passed"] / judged if judged else None
    totals["failure_rate"] = totals["failed"] / totals["cells"] if totals["cells"] else None
    totals["mean_latency_ms"] = latency_weighted / latency_n if latency_n else None

    recent_rows = list(db.scalars(select(EvaluationRun).where(*run_filter).order_by(EvaluationRun.created_at.desc()).limit(8)))
    recent = []
    for run in recent_rows:
        models = (run.summary or {}).get("models", {})
        recent.append(
            {
                "id": str(run.id),
                "name": run.name,
                "status": run.status,
                "created_at": run.created_at.isoformat(),
                "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                "completed_cells": run.completed_cells,
                "total_cells": run.total_cells,
                "failed_cells": run.failed_cells,
                "is_mock": any(m.get("provider") == "mock" for m in (run.config_snapshot or {}).get("models", [])),
                "models": [{"name": name, "pass_rate": s.get("pass_rate"), "composite_score": s.get("composite_score"), "latency_ms_p50": s.get("latency_ms_p50")} for name, s in models.items()],
            }
        )

    # evaluation history: per finished run, per model quality + latency + throughput
    history = []
    finished = db.scalars(select(EvaluationRun).where(*run_filter, EvaluationRun.finished_at.is_not(None)).order_by(EvaluationRun.finished_at.desc()).limit(30))
    for run in reversed(list(finished)):
        duration = (run.finished_at - run.started_at).total_seconds() if run.started_at and run.finished_at else None
        for name, s in ((run.summary or {}).get("models") or {}).items():
            history.append(
                {
                    "run_id": str(run.id),
                    "run_name": run.name,
                    "finished_at": run.finished_at.isoformat() if run.finished_at else None,
                    "model": name,
                    "pass_rate": s.get("pass_rate"),
                    "composite_score": s.get("composite_score"),
                    "latency_ms_p50": s.get("latency_ms_p50"),
                    "latency_ms_p95": s.get("latency_ms_p95"),
                    "input_tokens": s.get("input_tokens"),
                    "output_tokens": s.get("output_tokens"),
                    "cost_usd": s.get("cost_usd"),
                    "cells_per_second": (run.completed_cells / duration) if duration and duration > 0 else None,
                }
            )

    # per-model quality across all runs (mean of per-run pass rates), with provenance flags
    per_model: dict[str, dict[str, Any]] = defaultdict(lambda: {"runs": 0, "pass_rates": [], "p50": [], "is_mock": False})
    for run in db.scalars(select(EvaluationRun).where(*run_filter, EvaluationRun.status.in_(("COMPLETED", "PARTIALLY_COMPLETED")))):
        providers = {m.get("name"): m.get("provider") for m in (run.config_snapshot or {}).get("models", [])}
        for name, s in ((run.summary or {}).get("models") or {}).items():
            entry = per_model[name]
            entry["runs"] += 1
            entry["is_mock"] = entry["is_mock"] or providers.get(name) == "mock"
            if s.get("pass_rate") is not None:
                entry["pass_rates"].append(s["pass_rate"])
            if s.get("latency_ms_p50") is not None:
                entry["p50"].append(s["latency_ms_p50"])
    quality = [
        {
            "model": name,
            "runs": e["runs"],
            "is_mock": e["is_mock"],
            "mean_pass_rate": sum(e["pass_rates"]) / len(e["pass_rates"]) if e["pass_rates"] else None,
            "mean_latency_ms_p50": sum(e["p50"]) / len(e["p50"]) if e["p50"] else None,
        }
        for name, e in sorted(per_model.items())
    ]

    ds_filter = [DatasetRow.project_id == project_id] if project_id else []
    sample_total = db.scalar(
        select(func.coalesce(func.sum(DatasetVersion.sample_count), 0))
        .join(DatasetRow, DatasetVersion.dataset_id == DatasetRow.id)
        .where(*ds_filter, DatasetVersion.version == DatasetRow.latest_version)
    )
    models_evaluated = db.scalar(
        select(func.count(func.distinct(RunModel.label))).join(EvaluationRun, RunModel.run_id == EvaluationRun.id).where(*run_filter)
    )
    return {
        "runs": {"total": sum(status_counts.values()), "by_status": status_counts},
        "models": {"registered": _count(db, ModelConfigRow, project_id, ModelConfigRow.archived.is_(False)), "evaluated": int(models_evaluated or 0)},
        "datasets": {
            "total": _count(db, DatasetRow, project_id),
            "versions": int(db.scalar(select(func.count()).select_from(DatasetVersion).join(DatasetRow, DatasetVersion.dataset_id == DatasetRow.id).where(*ds_filter)) or 0),
            "samples_latest": int(sample_total or 0),
            "synthetic": _count(db, DatasetRow, project_id, DatasetRow.is_synthetic.is_(True)),
        },
        "results": totals,
        "tokens_note": "Token counts for mock models are estimates (≈4 characters per token).",
        "recent_runs": recent,
        "history": history,
        "model_quality": quality,
        "labs": {
            "coding_tasks": _count(db, CodingTask, project_id),
            "coding_attempts": int(db.scalar(select(func.count()).select_from(AgentAttempt).join(CodingTask, AgentAttempt.coding_task_id == CodingTask.id).where(*([CodingTask.project_id == project_id] if project_id else []))) or 0),
            "human_reviews": _count(db, HumanReview, project_id),
            "human_annotations": int(
                db.scalar(
                    select(func.count()).select_from(PreferenceAnnotation).join(HumanReview, PreferenceAnnotation.review_id == HumanReview.id)
                    .where(PreferenceAnnotation.is_current.is_(True), PreferenceAnnotation.annotator_type == "human", *([HumanReview.project_id == project_id] if project_id else []))
                ) or 0
            ),  # fmt: skip
            "rag_experiments": _count(db, RagExperiment, project_id),
            "inference_benchmarks": _count(db, InferenceBenchmark, project_id),
            "ml_experiments": _count(db, MLExperiment, project_id),
            "training_runs": _count(db, TrainingRun, project_id),
            "safety_evaluations": _count(db, SafetyEvaluation, project_id),
        },
    }


@router.get("/reports", tags=["reports"])
def report_index(db: DB, _: CurrentUser, project_id: uuid.UUID | None = None, limit: int = 100) -> Any:
    """Everything that can be exported as a report, newest first."""
    stmt = select(EvaluationRun).where(EvaluationRun.status.in_(("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"))).order_by(EvaluationRun.created_at.desc()).limit(min(limit, 500))
    if project_id:
        stmt = stmt.where(EvaluationRun.project_id == project_id)
    return {
        "formats": ["html", "md", "json", "jsonl", "csv", "pdf"],
        "optional_formats": {"pdf": "requires the optional `pdf` extra on the API server"},
        "items": [
            {
                "kind": "evaluation_run",
                "id": str(r.id),
                "name": r.name,
                "status": r.status,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "config_checksum": r.config_checksum,
                "has_baseline": r.baseline_run_id is not None,
                "report_url": f"/api/v1/runs/{r.id}/report",
                "log_url": f"/api/v1/runs/{r.id}/logs",
            }
            for r in db.scalars(stmt)
        ],
    }
