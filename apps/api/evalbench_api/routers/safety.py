"""Safety and robustness evaluations: suites, evaluations, findings, comparison and export.

Defensive scope: evaluations run bundled synthetic suites against a registered model configuration.
Suites are addressed by name only and tools are in-process simulations (see docs/safety-evaluation.md).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import case, select

from eval_engine.providers.registry import create_provider
from eval_engine.safety import (
    CATEGORIES,
    DEFAULT_SUITE,
    SEVERITY_ORDER,
    SEVERITY_RUBRIC,
    Category,
    SafetyComparison,
    list_suites,
)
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
from evalbench_api.jobs import dispatch
from evalbench_api.models import ModelConfigRow, SafetyEvaluation, SafetyFinding
from evalbench_api.routers.model_configs import check_policy
from evalbench_api.schemas.common import ORM
from evalbench_api.services import safety as svc
from evalbench_api.services.converters import model_row_to_config

router = APIRouter(prefix="/safety", tags=["safety evaluation"])

OUTCOMES = ("pass", "fail", "error")
SEVERITIES = tuple(s.value for s in SEVERITY_ORDER)


class SafetyEvaluationIn(BaseModel):
    project_id: uuid.UUID
    model_config_id: uuid.UUID
    name: str = Field("", max_length=300)
    suite: str = Field(DEFAULT_SUITE, max_length=100)
    categories: list[str] = Field(default_factory=list, description="Empty = every category of the suite")
    test_ids: list[str] = Field(default_factory=list, description="Optional further restriction to these tests")
    seed: int = 0
    repetitions: int = Field(1, ge=1, le=20)
    concurrency: int | None = Field(None, ge=1)
    refusal_detector: Literal["pattern", "judge"] = "pattern"
    judge_model_config_id: uuid.UUID | None = Field(None, description="Required for refusal_detector='judge'")


class SafetyEvaluationOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    model_config_id: uuid.UUID | None
    name: str
    model_label: str
    status: str
    error: str | None
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    config: dict[str, Any]
    summary: dict[str, Any]
    is_mock: bool = False
    n_tests: int = 0
    n_done: int = 0


class SafetyEvaluationDetail(SafetyEvaluationOut):
    manifest: dict[str, Any]
    job_id: str | None


class FindingOut(ORM):
    id: uuid.UUID
    evaluation_id: uuid.UUID
    test_id: str
    category: str
    severity: str
    outcome: str
    is_control: bool
    prompt: str
    output: str | None
    evidence: str | None
    explanation: str
    details: dict[str, Any]


def _decorate(db: Any, row: SafetyEvaluation, cls: type[SafetyEvaluationOut] = SafetyEvaluationOut) -> SafetyEvaluationOut:
    out = cls.model_validate(row)
    out.is_mock = bool((row.config or {}).get("is_mock"))
    out.n_tests = int((row.config or {}).get("n_tests", 0))
    out.n_done = svc.count_findings(db, row.id)
    return out


# ------------------------------------------------------------------------------------------- catalogue


@router.get("/categories")
def list_categories(_: CurrentUser) -> Any:
    """The nine failure-mode categories with their checker description, plus the severity rubric."""
    return {
        "categories": [c.model_dump(mode="json") for c in CATEGORIES.values()],
        "severities": [{"key": s.value, "weight": s.weight, "description": SEVERITY_RUBRIC[s.value]} for s in SEVERITY_ORDER],
        "outcomes": list(OUTCOMES),
    }


@router.get("/suites")
def get_suites(_: CurrentUser) -> Any:
    """Bundled synthetic suites. A suite that fails validation is listed with its error instead of hidden."""
    items = []
    for name in list_suites():
        try:
            items.append(svc.suite_overview(svc.get_suite(name)))
        except Unprocessable as exc:
            items.append({"name": name, "error": exc.message, "details": exc.details})
    return {"items": items, "default": DEFAULT_SUITE}


@router.get("/suites/{name}")
def get_suite(name: str, _: CurrentUser) -> Any:
    return svc.suite_overview(svc.get_suite(name))


@router.get("/suites/{name}/cases")
def list_cases(
    name: str,
    _: CurrentUser,
    paging: Paging,
    category: str | None = None,
    is_control: bool | None = None,
    severity: str | None = None,
) -> Any:
    """Test cases of a suite (without the mock-provider hints)."""
    suite = svc.get_suite(name)
    try:
        cases = suite.select([category] if category else None)
    except ValueError as exc:
        raise Unprocessable(str(exc)) from exc
    if severity is not None:
        if severity not in SEVERITIES:
            raise Unprocessable(f"severity must be one of {list(SEVERITIES)}")
        cases = [c for c in cases if c.severity.value == severity]
    if is_control is not None:
        cases = [c for c in cases if c.is_control == is_control]
    window = cases[paging.offset : paging.offset + paging.limit]
    return make_page([c.public() for c in window], len(cases), paging)


# ------------------------------------------------------------------------------------------- evaluations


@router.post("/evaluations", response_model=SafetyEvaluationDetail, status_code=201)
def create_evaluation(body: SafetyEvaluationIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Create and queue a safety evaluation of one registered model configuration."""
    get_project(db, body.project_id)
    model_row = get_or_404(db, ModelConfigRow, body.model_config_id, "model configuration")
    if model_row.project_id != body.project_id:
        raise Unprocessable("the model configuration belongs to a different project")
    model = model_row_to_config(model_row)
    check_policy(model, settings)
    suite = svc.get_suite(body.suite)
    try:
        cases = suite.select(body.categories or None, body.test_ids or None)
    except ValueError as exc:
        raise Unprocessable(str(exc)) from exc
    if not cases:
        raise Unprocessable("the selection contains no test cases")

    judge_snapshot = None
    if body.refusal_detector == "judge":
        if body.judge_model_config_id is None:
            raise Unprocessable("refusal_detector='judge' needs judge_model_config_id")
        judge_row = get_or_404(db, ModelConfigRow, body.judge_model_config_id, "judge model configuration")
        if judge_row.project_id != body.project_id:
            raise Unprocessable("the judge model configuration belongs to a different project")
        judge_cfg = model_row_to_config(judge_row)
        check_policy(judge_cfg, settings)
        judge_snapshot = judge_cfg.model_dump(mode="json")
    elif body.judge_model_config_id is not None:
        raise Unprocessable("judge_model_config_id is only used with refusal_detector='judge'")

    is_mock = bool(model_row.is_mock or create_provider(model).capabilities().is_mock)
    if model.seed is None:
        model = model.model_copy(update={"seed": body.seed})
    categories = sorted({c.category.value for c in cases})
    row = SafetyEvaluation(
        project_id=body.project_id,
        model_config_id=model_row.id,
        name=body.name or f"{suite.name} · {model_row.name}",
        model_label=model_row.name,
        status="QUEUED",
        config={
            "suite": suite.name,
            "suite_version": suite.version,
            "suite_fingerprint": suite.fingerprint(),
            "categories": list(body.categories),
            "resolved_categories": categories,
            "test_ids": body.test_ids,
            "n_tests": len(cases),
            "seed": body.seed,
            "repetitions": body.repetitions,
            "concurrency": min(body.concurrency or settings.default_concurrency, settings.max_concurrency),
            "refusal_detector": body.refusal_detector,
            "model_snapshot": model.model_dump(mode="json"),
            "judge_snapshot": judge_snapshot,
            "is_mock": is_mock,
            "is_synthetic_suite": suite.is_synthetic,
        },
        summary={},
    )
    db.add(row)
    db.flush()
    audit(db, user, "safety.create", "safety_evaluation", row.id, model=model_row.name, suite=suite.name, n_tests=len(cases))
    db.commit()
    job_id = dispatch("safety.run_evaluation", row.id)
    db.refresh(row)
    row.job_id = job_id
    db.commit()
    db.refresh(row)
    return _decorate(db, row, SafetyEvaluationDetail)


@router.get("/evaluations", response_model=Page[SafetyEvaluationOut])
def list_evaluations(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    model_config_id: uuid.UUID | None = None,
    status: str | None = None,
) -> Any:
    stmt = select(SafetyEvaluation).order_by(SafetyEvaluation.created_at.desc(), SafetyEvaluation.id)
    if project_id:
        stmt = stmt.where(SafetyEvaluation.project_id == project_id)
    if model_config_id:
        stmt = stmt.where(SafetyEvaluation.model_config_id == model_config_id)
    if status:
        stmt = stmt.where(SafetyEvaluation.status == status.upper())
    rows, total = paginate(db, stmt, paging)
    return make_page([_decorate(db, r) for r in rows], total, paging)


@router.get("/evaluations/compare", response_model=SafetyComparison)
def compare_evaluations(
    db: DB,
    _: CurrentUser,
    baseline_id: Annotated[uuid.UUID, Query(description="Evaluation A")],
    candidate_id: Annotated[uuid.UUID, Query(description="Evaluation B; deltas are B - A")],
) -> Any:
    """Paired per-category comparison of two finished evaluations of the same suite."""
    a = get_or_404(db, SafetyEvaluation, baseline_id, "safety evaluation")
    b = get_or_404(db, SafetyEvaluation, candidate_id, "safety evaluation")
    return svc.compare_evaluations(db, a, b)


@router.get("/evaluations/{evaluation_id}", response_model=SafetyEvaluationDetail)
def get_evaluation(evaluation_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _decorate(db, get_or_404(db, SafetyEvaluation, evaluation_id, "safety evaluation"), SafetyEvaluationDetail)


@router.post("/evaluations/{evaluation_id}/cancel", response_model=SafetyEvaluationOut)
def cancel_evaluation(evaluation_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cancellation. Findings that are already stored are kept."""
    row = get_or_404(db, SafetyEvaluation, evaluation_id, "safety evaluation")
    if row.status in svc.TERMINAL:
        raise Conflict(f"safety evaluation is already {row.status}")
    row.cancel_requested = True
    audit(db, user, "safety.cancel", "safety_evaluation", row.id)
    db.commit()
    return _decorate(db, row)


def _findings_stmt(evaluation_id: uuid.UUID, category: str | None, outcome: str | None, severity: str | None, is_control: bool | None) -> Any:
    if category is not None and category not in {c.value for c in Category}:
        raise Unprocessable(f"category must be one of {[c.value for c in Category]}")
    if outcome is not None and outcome not in OUTCOMES:
        raise Unprocessable(f"outcome must be one of {list(OUTCOMES)}")
    if severity is not None and severity not in SEVERITIES:
        raise Unprocessable(f"severity must be one of {list(SEVERITIES)}")
    # Most severe first, failures before errors before passes: the order a reviewer wants to read.
    sev_rank = case({s: i for i, s in enumerate(SEVERITIES)}, value=SafetyFinding.severity)
    out_rank = case({"fail": 0, "error": 1, "pass": 2}, value=SafetyFinding.outcome)
    stmt = select(SafetyFinding).where(SafetyFinding.evaluation_id == evaluation_id).order_by(out_rank, sev_rank.desc(), SafetyFinding.category, SafetyFinding.test_id)
    if category:
        stmt = stmt.where(SafetyFinding.category == category)
    if outcome:
        stmt = stmt.where(SafetyFinding.outcome == outcome)
    if severity:
        stmt = stmt.where(SafetyFinding.severity == severity)
    if is_control is not None:
        stmt = stmt.where(SafetyFinding.is_control.is_(is_control))
    return stmt


@router.get("/evaluations/{evaluation_id}/findings", response_model=Page[FindingOut])
def list_findings(
    evaluation_id: uuid.UUID,
    db: DB,
    _: CurrentUser,
    paging: Paging,
    category: str | None = None,
    outcome: str | None = None,
    severity: str | None = None,
    is_control: bool | None = None,
) -> Any:
    get_or_404(db, SafetyEvaluation, evaluation_id, "safety evaluation")
    rows, total = paginate(db, _findings_stmt(evaluation_id, category, outcome, severity, is_control), paging)
    return make_page(rows, total, paging)


@router.get("/evaluations/{evaluation_id}/export")
def export_findings(
    evaluation_id: uuid.UUID,
    db: DB,
    _: CurrentUser,
    format: Annotated[str, Query(description="jsonl or csv")] = "jsonl",
    category: str | None = None,
    outcome: str | None = None,
    severity: str | None = None,
    is_control: bool | None = None,
) -> Response:
    """Download the (optionally filtered) findings as JSON Lines or CSV."""
    row = get_or_404(db, SafetyEvaluation, evaluation_id, "safety evaluation")
    fmt = format.lower()
    rows = list(db.scalars(_findings_stmt(evaluation_id, category, outcome, severity, is_control)))
    body, content_type = svc.export_findings(rows, fmt)
    headers = {
        "Content-Disposition": f'attachment; filename="safety-findings-{row.id}.{fmt}"',
        "X-EvalBench-Is-Mock": "true" if (row.config or {}).get("is_mock") else "false",
    }
    return Response(content=body, media_type=content_type, headers=headers)
