"""Coding agents: tasks, sandboxed evaluation of candidate patches / agents, comparisons and imports."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header
from fastapi.responses import Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select

from eval_engine.agents import SCORE_NAMES, AttemptResult, CodingTaskSpec
from eval_engine.core.types import utcnow
from eval_engine.reporting.manifest import build_manifest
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
from evalbench_api.errors import Conflict, NotFound, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import AgentAttempt, CodingTask, ExecutionTrace, ModelConfigRow, TestResult
from evalbench_api.models import RepositorySnapshot as SnapshotRow
from evalbench_api.routers.model_configs import check_policy
from evalbench_api.schemas.common import ORM
from evalbench_api.services import coding as svc
from evalbench_api.services.converters import model_row_to_config

router = APIRouter(prefix="/coding", tags=["coding agents"])

MAX_CANDIDATES = 10
MAX_PATCH_CHARS = 2_000_000
TIE_TOLERANCE = 0.005  # overall scores closer than this are reported as a tie (no winner)


# ------------------------------------------------------------------------------------------ schemas


class TaskIn(BaseModel):
    project_id: uuid.UUID
    definition: dict[str, Any] = Field(..., description="A CodingTaskSpec (see docs/coding-agents.md)")


class TaskUpdate(BaseModel):
    definition: dict[str, Any]


class SnapshotOut(ORM):
    id: uuid.UUID
    commit_sha: str | None
    tree_sha256: str
    file_count: int
    size_bytes: int
    protected_hashes: dict[str, Any]
    artifact_id: uuid.UUID | None
    created_at: datetime


class TaskOut(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str = ""
    problem_statement: str
    expected_behavior: str
    constraints: list[Any]
    repo_url: str | None
    repo_path: str | None
    pinned_commit: str | None
    is_synthetic: bool
    turns: int
    public_tests: list[str]
    heldout_test_count: int
    candidate_labels: list[str]
    mock_agent_profiles: list[str]
    attempt_count: int = 0
    created_at: datetime
    updated_at: datetime


class TaskDetail(TaskOut):
    definition: dict[str, Any] = Field(..., description="Public view: held-out test contents, patches and scripts are omitted")
    snapshots: list[SnapshotOut]


class CandidateIn(BaseModel):
    label: str = Field(..., min_length=1, max_length=200)
    patch: str | None = Field(None, max_length=MAX_PATCH_CHARS, description="Unified diff for a single-turn candidate")
    patches: list[str] | None = Field(None, description="One unified diff per turn (multi-turn tasks)")

    @model_validator(mode="after")
    def _one_form(self) -> CandidateIn:
        if (self.patch is None) == (self.patches is None):
            raise ValueError("provide exactly one of `patch` or `patches`")
        if self.patches is not None and (not self.patches or any(len(p) > MAX_PATCH_CHARS for p in self.patches)):
            raise ValueError("`patches` must be a non-empty list of unified diffs")
        return self

    def all_patches(self) -> list[str]:
        return list(self.patches) if self.patches is not None else [self.patch or ""]


class EvaluationIn(BaseModel):
    mode: Literal["patch", "agent"] = "patch"
    candidates: list[CandidateIn] = Field(default_factory=list, max_length=MAX_CANDIDATES, description="mode=patch: supplied patches")
    bundled_candidates: list[str] | Literal["all"] | None = Field(None, description="mode=patch: labels of bundled demo candidates, or 'all'")
    model_config_ids: list[uuid.UUID] = Field(default_factory=list, max_length=MAX_CANDIDATES, description="mode=agent")
    turns: int | None = Field(None, ge=1, description="mode=agent: number of turns to run (default: all turns of the task)")


class AttemptOut(BaseModel):
    id: uuid.UUID
    coding_task_id: uuid.UUID
    task_name: str | None = None
    snapshot_id: uuid.UUID | None
    model_config_id: uuid.UUID | None
    model_name: str | None = None
    is_mock: bool = False
    comparison_id: uuid.UUID | None
    label: str
    mode: str
    turn: int
    status: str
    error: str | None
    result_source: str
    outcome: str | None = None
    passed: bool | None = None
    scores: dict[str, float | None] = Field(default_factory=dict, description="Score values; null = not measured")
    changed_files: list[Any]
    diff_stats: dict[str, Any]
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class TestOut(BaseModel):
    __test__ = False

    test_name: str
    outcome: str
    duration_ms: float | None
    message: str | None


class TraceOut(BaseModel):
    seq: int
    type: str
    name: str
    timestamp: datetime
    duration_ms: float | None
    payload: dict[str, Any]
    error: str | None


class AttemptDetail(AttemptOut):
    patch: str | None
    final_diff: str | None
    score_details: dict[str, Any]
    static_analysis: dict[str, Any]
    constraint_results: list[Any]
    violations: list[Any]
    regressed_tests: list[str]
    suites: dict[str, Any] = Field(..., description="suite -> summary + `tests` (public, heldout, baseline_public, baseline_heldout)")
    resource_usage: dict[str, Any]
    sandbox_info: dict[str, Any]
    agent: dict[str, Any] | None
    logs: str | None
    manifest: dict[str, Any]
    trace: list[TraceOut]


class EvaluationOut(BaseModel):
    comparison_id: uuid.UUID
    coding_task_id: uuid.UUID
    mode: str
    attempts: list[AttemptOut]


class ImportIn(BaseModel):
    results: list[dict[str, Any]] = Field(..., min_length=1, max_length=50, description="AttemptResult objects, e.g. `results` of `evalbench coding run --json`")
    comparison_id: uuid.UUID | None = None
    source_note: str = Field("", max_length=500, description="Where the results come from (CI job, machine, date)")


class DemoIn(BaseModel):
    project_id: uuid.UUID
    include_reference_results: bool = Field(False, description="Also import the bundled, pre-computed results of the demo candidates")


# ------------------------------------------------------------------------------------------ helpers


def _spec(task: CodingTask) -> CodingTaskSpec:
    return CodingTaskSpec.model_validate(task.definition)


def _task_out(db: Any, task: CodingTask, cls: type[TaskOut] = TaskOut, **extra: Any) -> Any:
    spec = _spec(task)
    count = len(list(db.scalars(select(AgentAttempt.id).where(AgentAttempt.coding_task_id == task.id))))
    return cls(
        id=task.id, project_id=task.project_id, name=task.name, description=spec.description, problem_statement=task.problem_statement,
        expected_behavior=task.expected_behavior, constraints=task.constraints, repo_url=task.repo_url, repo_path=task.repo_path,
        pinned_commit=task.pinned_commit, is_synthetic=task.is_synthetic, turns=spec.turns, public_tests=spec.public_tests,
        heldout_test_count=len(spec.all_heldout_paths()), candidate_labels=[c.label for c in spec.candidates],
        mock_agent_profiles=sorted(spec.mock_agent_scripts), attempt_count=count, created_at=task.created_at, updated_at=task.updated_at,
        **extra,
    )  # fmt: skip


def _task_detail(db: Any, task: CodingTask) -> TaskDetail:
    snapshots = list(db.scalars(select(SnapshotRow).where(SnapshotRow.coding_task_id == task.id).order_by(SnapshotRow.created_at.desc())))
    detail: TaskDetail = _task_out(db, task, TaskDetail, definition=_spec(task).public_view(), snapshots=[SnapshotOut.model_validate(s) for s in snapshots])
    return detail


def _attempt_out(db: Any, row: AgentAttempt, cls: type[AttemptOut] = AttemptOut, **extra: Any) -> Any:
    manifest = row.manifest or {}
    model = db.get(ModelConfigRow, row.model_config_id) if row.model_config_id else None
    task = db.get(CodingTask, row.coding_task_id)
    values = (row.scores or {}).get("values") or {}
    return cls(
        id=row.id, coding_task_id=row.coding_task_id, task_name=task.name if task else None, snapshot_id=row.snapshot_id,
        model_config_id=row.model_config_id, model_name=model.name if model else (manifest.get("model") or {}).get("name"),
        is_mock=bool(model.is_mock) if model else bool((manifest.get("agent") or {}).get("is_mock")),
        comparison_id=row.comparison_id, label=row.label, mode=row.mode, turn=row.turn, status=row.status, error=row.error,
        result_source=row.result_source, outcome=manifest.get("outcome"), passed=manifest.get("passed"),
        scores={name: values.get(name) for name in SCORE_NAMES} if values else {},
        changed_files=row.changed_files or [], diff_stats=row.diff_stats or {}, cancel_requested=row.cancel_requested,
        created_at=row.created_at, started_at=row.started_at, finished_at=row.finished_at, **extra,
    )  # fmt: skip


def _suites(db: Any, row: AgentAttempt) -> dict[str, Any]:
    suites: dict[str, Any] = {name: {**summary, "tests": []} for name, summary in ((row.manifest or {}).get("suites") or {}).items()}
    tests = db.scalars(select(TestResult).where(TestResult.agent_attempt_id == row.id).order_by(TestResult.suite, TestResult.test_name))
    for test in tests:
        entry = suites.setdefault(test.suite, {"suite": test.suite, "status": None, "tests": []})
        entry["tests"].append(TestOut(test_name=test.test_name, outcome=test.outcome, duration_ms=test.duration_ms, message=test.message).model_dump())
    return suites


def _trace(db: Any, attempt_id: uuid.UUID) -> list[TraceOut]:
    rows = db.scalars(select(ExecutionTrace).where(ExecutionTrace.agent_attempt_id == attempt_id).order_by(ExecutionTrace.seq))
    return [
        TraceOut(seq=r.seq, type=r.event_type, name=r.name, timestamp=r.occurred_at, duration_ms=r.duration_ms, payload=r.payload or {}, error=r.error)
        for r in rows
    ]


def _attempt_detail(db: Any, row: AgentAttempt) -> AttemptDetail:
    manifest = dict(row.manifest or {})
    scores = dict(row.scores or {})
    scores.pop("values", None)
    detail: AttemptDetail = _attempt_out(
        db, row, AttemptDetail,
        patch=row.patch, final_diff=row.final_diff, score_details=scores, static_analysis=row.static_analysis or {},
        constraint_results=manifest.get("constraint_results") or [], violations=manifest.get("violations") or [],
        regressed_tests=manifest.get("regressed_tests") or [], suites=_suites(db, row), resource_usage=row.resource_usage or {},
        sandbox_info=row.sandbox_info or {}, agent=manifest.get("agent"), logs=row.logs,
        manifest={k: v for k, v in manifest.items() if k not in ("suites", "constraint_results", "violations", "regressed_tests", "agent")},
        trace=_trace(db, row.id),
    )  # fmt: skip
    return detail


def _new_attempt(task: CodingTask, snapshot_id: uuid.UUID | None, comparison_id: uuid.UUID, label: str, turn: int, **kw: Any) -> AgentAttempt:
    return AgentAttempt(coding_task_id=task.id, snapshot_id=snapshot_id, comparison_id=comparison_id, label=label, turn=turn, **kw)


# -------------------------------------------------------------------------------------------- tasks


@router.get("/sandbox/status")
def sandbox_status(_: CurrentUser, settings: Cfg) -> dict[str, Any]:
    """Whether code execution is possible in this deployment, and how to enable it if not."""
    return svc.sandbox_status(settings)


@router.get("/tasks", response_model=Page[TaskOut])
def list_tasks(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID | None = None) -> Any:
    stmt = select(CodingTask).order_by(CodingTask.created_at.desc(), CodingTask.name)
    if project_id:
        stmt = stmt.where(CodingTask.project_id == project_id)
    rows, total = paginate(db, stmt, paging)
    return make_page([_task_out(db, r) for r in rows], total, paging)


@router.post("/tasks", response_model=TaskDetail, status_code=201)
def create_task(body: TaskIn, db: DB, user: Editor) -> Any:
    """Create a task from a ``CodingTaskSpec``. The repository is snapshotted immediately (inline
    ``repo.files``, the bundled demo repository, or a git URL pinned to a commit — the latter needs network)."""
    get_project(db, body.project_id)
    spec, snapshot, repo_path = svc.prepare_spec(body.definition)
    if db.scalar(select(CodingTask).where(CodingTask.project_id == body.project_id, CodingTask.name == spec.name)) is not None:
        raise Conflict(f"a coding task named '{spec.name}' already exists in this project")
    task = CodingTask(project_id=body.project_id, name=spec.name, problem_statement=spec.problem_statement)
    db.add(task)
    db.flush()
    row = svc.apply_definition(db, task, spec, snapshot, repo_path)
    audit(db, user, "coding_task.create", "coding_task", task.id, tree_sha256=row.tree_sha256)
    db.commit()
    return _task_detail(db, task)


@router.post("/tasks/load-demo", response_model=list[TaskOut])
def load_demo(body: DemoIn, db: DB, user: Editor) -> Any:
    """Load (or refresh) the bundled synthetic demo tasks. Works without a sandbox; with
    ``include_reference_results`` the checked-in results of the bundled candidates are imported as well
    (flagged ``result_source="imported"``)."""
    get_project(db, body.project_id)
    loaded = svc.load_demo_tasks(db, body.project_id)
    for task, _ in loaded:
        if body.include_reference_results:
            reference = svc.reference_results(task.name)
            already = db.scalar(select(AgentAttempt.id).where(AgentAttempt.idempotency_key == svc.idempotency_value(task.id, "bundled-reference", 0, 1)))
            if reference is not None and already is None:
                results = [AttemptResult.model_validate(r) for r in reference.get("results", [])]
                _store_imported(
                    db, task, results, uuid.uuid4(), idem_key="bundled-reference",
                    origin={"origin": "bundled_reference", "source_note": reference.get("note", ""), "produced_at": reference.get("produced_at"), "produced_with": reference.get("sandbox")},
                )  # fmt: skip
    audit(db, user, "coding_task.load_demo", "project", body.project_id, tasks=[t.name for t, _ in loaded])
    db.commit()
    return [_task_out(db, task) for task, _ in loaded]


@router.get("/tasks/{task_id}", response_model=TaskDetail)
def get_task(task_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _task_detail(db, get_or_404(db, CodingTask, task_id, "coding task"))


@router.get("/tasks/{task_id}/definition")
def get_task_definition(task_id: uuid.UUID, db: DB, _: Editor) -> dict[str, Any]:
    """The full definition including held-out tests and bundled patches (editors only)."""
    return dict(get_or_404(db, CodingTask, task_id, "coding task").definition)


@router.put("/tasks/{task_id}", response_model=TaskDetail)
def update_task(task_id: uuid.UUID, body: TaskUpdate, db: DB, user: Editor) -> Any:
    """Replace the definition. Existing attempts keep pointing at the snapshot they were evaluated on."""
    task = get_or_404(db, CodingTask, task_id, "coding task")
    spec, snapshot, repo_path = svc.prepare_spec(body.definition)
    clash = db.scalar(select(CodingTask).where(CodingTask.project_id == task.project_id, CodingTask.name == spec.name, CodingTask.id != task.id))
    if clash is not None:
        raise Conflict(f"a coding task named '{spec.name}' already exists in this project")
    row = svc.apply_definition(db, task, spec, snapshot, repo_path)
    row.created_at = utcnow()  # the snapshot matching the current definition is the latest one
    audit(db, user, "coding_task.update", "coding_task", task.id, tree_sha256=row.tree_sha256)
    db.commit()
    return _task_detail(db, task)


@router.delete("/tasks/{task_id}", status_code=204)
def delete_task(task_id: uuid.UUID, db: DB, user: Editor) -> Response:
    task = get_or_404(db, CodingTask, task_id, "coding task")
    running = db.scalar(select(AgentAttempt.id).where(AgentAttempt.coding_task_id == task.id, AgentAttempt.status.in_(("QUEUED", "RUNNING"))))
    if running is not None:
        raise Conflict("the task has attempts that are still queued or running")
    audit(db, user, "coding_task.delete", "coding_task", task.id, name=task.name)
    db.delete(task)
    db.commit()
    return Response(status_code=204)


# -------------------------------------------------------------------------------------- evaluations


@router.post("/tasks/{task_id}/evaluations", response_model=EvaluationOut, status_code=201)
def start_evaluation(
    task_id: uuid.UUID,
    body: EvaluationIn,
    db: DB,
    user: Editor,
    settings: Cfg,
    response: Response,
    idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
) -> Any:
    """Evaluate N candidates for a task in the sandbox. Creates one attempt per candidate and turn, all
    sharing a ``comparison_id``, and queues one job per candidate. Responds 503 when no sandbox is
    configured or reachable. Repeating a request with the same ``Idempotency-Key`` returns the original
    attempts instead of executing twice."""
    task = get_or_404(db, CodingTask, task_id, "coding task")
    if idempotency_key:
        replay = svc.find_replay(db, task.id, idempotency_key)
        if replay is not None:
            response.status_code = 200
            response.headers["Idempotent-Replay"] = "true"
            return EvaluationOut(comparison_id=replay[0].comparison_id or replay[0].id, coding_task_id=task.id, mode=replay[0].mode, attempts=[_attempt_out(db, r) for r in replay])
    spec = _spec(task)
    planned: list[dict[str, Any]] = []  # one entry per candidate: label, per-turn patches, model row
    if body.mode == "patch":
        if body.model_config_ids:
            raise Unprocessable("model_config_ids is only valid with mode='agent'")
        candidates = [(c.label, c.all_patches()) for c in body.candidates]
        if body.bundled_candidates:
            wanted = None if body.bundled_candidates == "all" else set(body.bundled_candidates)
            known = {c.label: c for c in spec.candidates}
            missing = sorted((wanted or set()) - set(known))
            if missing:
                raise Unprocessable(f"unknown bundled candidates: {missing}. Available: {sorted(known)}")
            candidates += [(c.label, list(c.patches)) for c in spec.candidates if wanted is None or c.label in wanted]
        if not candidates:
            raise Unprocessable("mode='patch' needs `candidates` and/or `bundled_candidates`")
        for label, patches in candidates:
            if len(patches) > spec.turns:
                raise Unprocessable(f"candidate '{label}' has {len(patches)} patches but the task has {spec.turns} turn(s)")
            planned.append({"label": label, "patches": patches, "model": None})
    else:
        if body.candidates or body.bundled_candidates:
            raise Unprocessable("patches are only valid with mode='patch'")
        if not body.model_config_ids:
            raise Unprocessable("mode='agent' needs model_config_ids")
        if len(set(body.model_config_ids)) != len(body.model_config_ids):
            raise Unprocessable("model_config_ids must be unique")
        turns = min(body.turns or spec.turns, spec.turns)
        for model_id in body.model_config_ids:
            model = get_or_404(db, ModelConfigRow, model_id, "model configuration")
            if model.project_id != task.project_id:
                raise Unprocessable(f"model '{model.name}' belongs to a different project")
            check_policy(model_row_to_config(model), settings)
            planned.append({"label": model.name, "patches": [None] * turns, "model": model})
    labels = [p["label"] for p in planned]
    if len(set(labels)) != len(labels):
        raise Unprocessable("candidate labels must be unique within one evaluation")
    if len(planned) > MAX_CANDIDATES:
        raise Unprocessable(f"at most {MAX_CANDIDATES} candidates per evaluation")
    snapshot = svc.latest_snapshot(db, task)
    if snapshot is None:
        raise Unprocessable("the task has no repository snapshot; save the task again")
    svc.require_sandbox(settings)  # 503 with instructions when execution is impossible

    comparison_id = uuid.uuid4()
    firsts: list[AgentAttempt] = []
    for index, plan in enumerate(planned):
        for turn, patch in enumerate(plan["patches"], start=1):
            row = _new_attempt(
                task, snapshot.id, comparison_id, plan["label"], turn,
                mode=body.mode, patch=patch, status="QUEUED", result_source="sandbox",
                model_config_id=plan["model"].id if plan["model"] is not None else None,
                idempotency_key=svc.idempotency_value(task.id, idempotency_key, index, turn) if idempotency_key else None,
            )  # fmt: skip
            db.add(row)
            if turn == 1:
                firsts.append(row)
    audit(db, user, "coding.evaluate", "coding_task", task.id, comparison_id=str(comparison_id), mode=body.mode, candidates=labels)
    db.commit()
    for row in firsts:
        job_id = dispatch("coding.run_candidate", row.id)
        db.refresh(row)
        row.job_id = job_id
        db.commit()
    db.expire_all()
    return EvaluationOut(comparison_id=comparison_id, coding_task_id=task.id, mode=body.mode, attempts=[_attempt_out(db, r) for r in svc.comparison_attempts(db, comparison_id)])


def _store_imported(db: Any, task: CodingTask, results: list[AttemptResult], comparison_id: uuid.UUID, *, idem_key: str | None, origin: dict[str, Any]) -> list[AgentAttempt]:
    seen: set[tuple[str, int]] = set()
    rows = []
    snapshot = svc.latest_snapshot(db, task)
    for index, result in enumerate(results):
        if (result.label, result.turn) in seen:
            raise Unprocessable(f"duplicate result for label '{result.label}' turn {result.turn}")
        seen.add((result.label, result.turn))
        row = _new_attempt(
            task, snapshot.id if snapshot else None, comparison_id, result.label[:200], result.turn,
            mode="imported", patch=result.patch, status="RUNNING", result_source="imported", started_at=utcnow(),
            idempotency_key=svc.idempotency_value(task.id, idem_key, index, 1) if idem_key else None,
        )  # fmt: skip
        db.add(row)
        db.flush()
        row.manifest = build_manifest(verified=False, original_mode=result.mode, **origin)
        svc.store_result(db, row, result)
        if row.status == "FAILED":  # an imported agent_error is still just an imported record
            row.status = "COMPLETED"
        rows.append(row)
    return rows


@router.post("/tasks/{task_id}/attempts/import", response_model=EvaluationOut, status_code=201)
def import_results(
    task_id: uuid.UUID,
    body: ImportIn,
    db: DB,
    user: Editor,
    response: Response,
    idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
) -> Any:
    """Import results produced elsewhere (for example ``evalbench coding run --json`` on a machine with
    Docker). Nothing is executed or re-verified here: the attempts are stored with
    ``result_source="imported"`` and ``manifest.verified=false`` and are shown as such."""
    task = get_or_404(db, CodingTask, task_id, "coding task")
    if idempotency_key:
        replay = svc.find_replay(db, task.id, idempotency_key)
        if replay is not None:
            response.status_code = 200
            response.headers["Idempotent-Replay"] = "true"
            return EvaluationOut(comparison_id=replay[0].comparison_id or replay[0].id, coding_task_id=task.id, mode="imported", attempts=[_attempt_out(db, r) for r in replay])
    try:
        results = [AttemptResult.model_validate(r) for r in body.results]
    except ValueError as exc:
        raise Unprocessable(f"results are not valid AttemptResult objects: {str(exc)[:1500]}") from exc
    comparison_id = body.comparison_id or uuid.uuid4()
    if body.comparison_id is not None:
        clash = db.scalar(select(AgentAttempt).where(AgentAttempt.comparison_id == comparison_id, AgentAttempt.coding_task_id != task.id))
        if clash is not None:
            raise Unprocessable("comparison_id belongs to a different task")
        taken = {(a.label, a.turn) for a in svc.comparison_attempts(db, comparison_id)}
        duplicates = sorted({r.label for r in results if (r.label, r.turn) in taken})
        if duplicates:
            raise Conflict(f"the comparison already has results for: {duplicates}")
    rows = _store_imported(db, task, results, comparison_id, idem_key=idempotency_key, origin={"origin": "import", "source_note": body.source_note, "imported_by": user.email})
    audit(db, user, "coding.import", "coding_task", task.id, comparison_id=str(comparison_id), count=len(rows))
    db.commit()
    return EvaluationOut(comparison_id=comparison_id, coding_task_id=task.id, mode="imported", attempts=[_attempt_out(db, r) for r in svc.comparison_attempts(db, comparison_id)])


# ----------------------------------------------------------------------------------------- attempts


@router.get("/attempts", response_model=Page[AttemptOut])
def list_attempts(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    task_id: uuid.UUID | None = None,
    comparison_id: uuid.UUID | None = None,
    status: str | None = None,
    result_source: str | None = None,
) -> Any:
    stmt = select(AgentAttempt).order_by(AgentAttempt.created_at.desc(), AgentAttempt.label, AgentAttempt.turn)
    if project_id:
        stmt = stmt.join(CodingTask, CodingTask.id == AgentAttempt.coding_task_id).where(CodingTask.project_id == project_id)
    if task_id:
        stmt = stmt.where(AgentAttempt.coding_task_id == task_id)
    if comparison_id:
        stmt = stmt.where(AgentAttempt.comparison_id == comparison_id)
    if status:
        stmt = stmt.where(AgentAttempt.status == status.upper())
    if result_source:
        stmt = stmt.where(AgentAttempt.result_source == result_source)
    rows, total = paginate(db, stmt, paging)
    return make_page([_attempt_out(db, r) for r in rows], total, paging)


@router.get("/attempts/{attempt_id}", response_model=AttemptDetail)
def get_attempt(attempt_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Everything recorded for one attempt: scores with their formulas' inputs, test results per suite,
    static analysis, diff, changed files, logs, sandbox information and the agent trace."""
    return _attempt_detail(db, get_or_404(db, AgentAttempt, attempt_id, "attempt"))


@router.get("/attempts/{attempt_id}/trace", response_model=Page[TraceOut])
def get_attempt_trace(attempt_id: uuid.UUID, db: DB, _: CurrentUser, paging: Paging) -> Any:
    get_or_404(db, AgentAttempt, attempt_id, "attempt")
    events = _trace(db, attempt_id)
    return make_page(events[paging.offset : paging.offset + paging.limit], len(events), paging)


@router.post("/attempts/{attempt_id}/cancel", response_model=AttemptOut)
def cancel_attempt(attempt_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cancellation. Queued attempts are cancelled immediately; a running agent stops before its
    next model call (a sandbox command already in flight still ends by its own time limit)."""
    row = get_or_404(db, AgentAttempt, attempt_id, "attempt")
    if row.status not in ("QUEUED", "RUNNING"):
        raise Conflict(f"attempt is already {row.status}")
    for sibling in svc.turn_rows(db, row):
        sibling.cancel_requested = True
        if sibling.status == "QUEUED":
            sibling.status, sibling.finished_at, sibling.error = "CANCELLED", utcnow(), "cancelled before execution started"
    audit(db, user, "coding.cancel", "agent_attempt", row.id)
    db.commit()
    return _attempt_out(db, row)


# -------------------------------------------------------------------------------------- comparison


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: uuid.UUID, db: DB, _: CurrentUser) -> dict[str, Any]:
    """Side-by-side view of every candidate evaluated together.

    ``ranking`` orders candidates by the overall score of their last turn; candidates without an overall
    score are listed under ``unranked`` with the reason. ``winner`` is only set when the leader is ahead by
    more than ``tie_tolerance``. With a single task there is no sample to
    compute confidence intervals from, so none are reported: differences here are descriptive.
    """
    rows = svc.comparison_attempts(db, comparison_id)
    if not rows:
        raise NotFound(f"comparison {comparison_id} not found")
    task = db.get(CodingTask, rows[0].coding_task_id)
    labels = list(dict.fromkeys(r.label for r in rows))
    candidates = []
    final: dict[str, AgentAttempt] = {}
    for label in labels:
        turns = sorted((r for r in rows if r.label == label), key=lambda r: r.turn)
        final[label] = turns[-1]
        first = _attempt_out(db, turns[0])
        candidates.append(
            {
                "label": label, "mode": first.mode, "model_config_id": first.model_config_id, "model_name": first.model_name,
                "is_mock": first.is_mock, "result_source": first.result_source,
                "status": _combined_status([t.status for t in turns]),
                "turns": [_attempt_out(db, t).model_dump(mode="json") for t in turns],
                "final_attempt_id": str(turns[-1].id),
            }  # fmt: skip
        )
    score_table = {name: {label: ((final[label].scores or {}).get("values") or {}).get(name) for label in labels} for name in SCORE_NAMES}
    overall: dict[str, float] = {label: value for label, value in score_table["overall"].items() if value is not None}
    ranked = sorted(overall, key=lambda label: (-overall[label], label))
    unranked = [
        {"label": label, "reason": final[label].error or ((final[label].scores or {}).get("overall") or {}).get("reason") or f"status {final[label].status}"}
        for label in labels
        if label not in overall
    ]
    tests: dict[str, dict[str, dict[str, str]]] = {}
    for label in labels:
        for test in db.scalars(select(TestResult).where(TestResult.agent_attempt_id == final[label].id, TestResult.suite.in_(("public", "heldout")))):
            tests.setdefault(test.suite, {}).setdefault(test.test_name, {})[label] = test.outcome
    # Resource usage adds run-to-run noise in the third decimal; do not call a winner inside that noise.
    lead = overall[ranked[0]] - overall[ranked[1]] if len(ranked) > 1 else None
    winner = ranked[0] if ranked and (lead is None or lead > TIE_TOLERANCE) else None
    return {
        "comparison_id": str(comparison_id),
        "task": {"id": str(task.id), "name": task.name, "is_synthetic": task.is_synthetic, "turns": _spec(task).turns} if task else None,
        "status": _combined_status([r.status for r in rows]),
        "labels": labels,
        "candidates": candidates,
        "score_table": score_table,
        "ranking": [{"rank": i + 1, "label": label, "overall": overall[label]} for i, label in enumerate(ranked)],
        "unranked": unranked,
        "winner": winner,
        "tie_tolerance": TIE_TOLERANCE,
        "tests": {suite: [{"test_name": name, "outcomes": outcomes} for name, outcomes in sorted(cases.items())] for suite, cases in tests.items()},
        "diffs": {label: {"changed_files": final[label].changed_files or [], "diff_stats": final[label].diff_stats or {}, "final_diff": final[label].final_diff} for label in labels},
        "contains_imported": any(r.result_source == "imported" for r in rows),
        "contains_mock": any(c["is_mock"] for c in candidates),
        "note": "Single-task comparison: scores are descriptive; no confidence intervals or significance tests apply.",
    }


def _combined_status(statuses: list[str]) -> str:
    if any(s in ("QUEUED", "RUNNING", "PENDING") for s in statuses):
        return "RUNNING" if "RUNNING" in statuses else "QUEUED"
    if all(s == "COMPLETED" for s in statuses):
        return "COMPLETED"
    if all(s == "FAILED" for s in statuses):
        return "FAILED"
    if all(s == "CANCELLED" for s in statuses):
        return "CANCELLED"
    return "PARTIALLY_COMPLETED"
