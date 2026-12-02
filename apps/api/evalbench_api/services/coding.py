"""Coding evaluation: persistence, sandbox access and job bodies.

The API process never executes candidate code. It reaches the sandbox either over HTTP
(``EVALBENCH_SANDBOX_URL`` + ``EVALBENCH_SANDBOX_TOKEN``) or — development and tests only, when
``EVALBENCH_SANDBOX_LOCAL=true`` — through the in-process Docker library. With neither configured,
evaluation requests are refused with 503 while imports of externally produced results keep working.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from eval_engine.agents import (
    AttemptOutcome,
    AttemptResult,
    BaselineResult,
    CodingEvaluator,
    CodingTaskSpec,
    RepositorySnapshot,
    SandboxExecutor,
    SandboxStatus,
    SandboxUnavailable,
    SuiteResult,
    TaskConfigError,
    bundled_tasks_dir,
    files_to_tar,
    load_bundled_tasks,
    load_snapshot,
    run_agent_attempt_sync,
    tar_to_files,
)
from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import utcnow
from eval_engine.providers import create_provider
from eval_engine.providers.redaction import bounded, redact
from eval_engine.reporting.manifest import build_manifest
from evalbench_api.config import Settings, get_settings
from evalbench_api.db import session_scope
from evalbench_api.errors import NotFound, Unavailable, Unprocessable
from evalbench_api.models import (
    AgentAttempt,
    Artifact,
    CodingTask,
    ExecutionTrace,
    ModelConfigRow,
    TestResult,
)
from evalbench_api.models import RepositorySnapshot as SnapshotRow
from evalbench_api.services.converters import model_row_to_config
from evalbench_api.storage import read_artifact, save_artifact

if TYPE_CHECKING:
    from sqlalchemy.engine import CursorResult

log = logging.getLogger("evalbench.coding")

HOW_TO_ENABLE = (
    "Code execution is not available in this deployment: no sandbox is configured. Start the sandbox runner "
    "(`python -m sandbox_runner.service`, needs Docker) and set EVALBENCH_SANDBOX_URL and EVALBENCH_SANDBOX_TOKEN "
    "for the API and its workers, or, for local development only, set EVALBENCH_SANDBOX_LOCAL=true to use Docker "
    "in-process. Without a sandbox you can still import externally produced results "
    "(POST /api/v1/coding/tasks/{id}/attempts/import) and load the bundled reference results of the demo tasks."
)
MAX_LOG_CHARS = 60_000
MAX_DIFF_CHARS = 400_000
REFERENCE_RESULTS_DIR = "reference_results"
_BASELINE_TTL_S = 900.0
# (sandbox identity, tree sha, task checksum, turn) -> (monotonic time, baseline). Lets the candidates of
# one comparison share the unpatched-baseline run instead of repeating it per job.
BASELINE_CACHE: dict[tuple[str, str, str, int], tuple[float, BaselineResult]] = {}


# ----------------------------------------------------------------------------------------- sandbox


def get_sandbox(settings: Settings | None = None) -> SandboxExecutor:
    """Return the configured sandbox executor or raise ``Unavailable`` (503) explaining how to enable one."""
    settings = settings or get_settings()
    if settings.sandbox_url:
        from sandbox_runner.client import SandboxClient

        return SandboxClient(settings.sandbox_url, settings.sandbox_token)
    if settings.sandbox_local:
        from sandbox_runner.runner import DockerSandbox

        return DockerSandbox()
    raise Unavailable(HOW_TO_ENABLE)


def sandbox_status(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    try:
        sandbox = get_sandbox(settings)
    except Unavailable as exc:
        status = SandboxStatus(available=False, reason=exc.message, mode="disabled")
        return {**status.model_dump(mode="json"), "configured": False, "how_to_enable": HOW_TO_ENABLE}
    status = sandbox.status()
    return {**status.model_dump(mode="json"), "configured": True, "how_to_enable": None if status.available else HOW_TO_ENABLE}


def require_sandbox(settings: Settings) -> SandboxExecutor:
    """Fail fast (503) at request time when evaluation cannot possibly run."""
    sandbox = get_sandbox(settings)
    status = sandbox.status()
    if not status.available:
        raise Unavailable(f"The sandbox is configured but not usable: {status.reason}", details={"mode": status.mode})
    return sandbox


def _sandbox_identity(sandbox: SandboxExecutor, settings: Settings) -> str:
    return f"{type(sandbox).__module__}.{type(sandbox).__qualname__}|{settings.sandbox_url or 'local'}"


# ------------------------------------------------------------------------------------------- tasks


def _bundled_relative(path: str) -> str | None:
    root = bundled_tasks_dir()
    if root is None:
        return None
    resolved = Path(path).resolve()
    return resolved.relative_to(root.resolve()).as_posix() if resolved.is_relative_to(root.resolve()) else None


def prepare_spec(definition: dict[str, Any], *, trusted_paths: bool = False) -> tuple[CodingTaskSpec, RepositorySnapshot, str | None]:
    """Validate a task definition and materialize its repository.

    API clients may use inline ``repo.files`` or a pinned git URL. ``repo.path`` would let a client read
    arbitrary server directories, so it is only accepted for the bundled benchmark repository.
    """
    try:
        spec = CodingTaskSpec.model_validate(definition)
    except ValueError as exc:
        raise Unprocessable(f"invalid coding task definition: {str(exc)[:2000]}") from exc
    repo_path: str | None = None
    if spec.repo.path:
        root = bundled_tasks_dir()
        candidate = Path(spec.repo.path)
        if not candidate.is_absolute() and root is not None:
            candidate = root / candidate
        repo_path = _bundled_relative(str(candidate))
        if repo_path is None and not trusted_paths:
            raise Unprocessable("repo.path is only allowed for the bundled benchmark repository; use repo.files or repo.url + repo.commit")
        spec.repo.path = str(candidate)
    try:
        snapshot = load_snapshot(spec)
    except TaskConfigError as exc:
        if spec.repo.url:
            raise Unavailable(f"{exc} (cloning needs git and network access from the API host)") from exc
        raise Unprocessable(str(exc)) from exc
    if repo_path is not None:
        spec.repo.path = repo_path  # store the portable, bundle-relative path; execution uses the snapshot artifact
    return spec, snapshot, repo_path


def store_snapshot(db: Session, task: CodingTask, spec: CodingTaskSpec, snapshot: RepositorySnapshot) -> SnapshotRow:
    """Persist the snapshot (tarball artifact + fingerprint). Idempotent per (task, tree)."""
    info = snapshot.info()
    existing = db.scalar(select(SnapshotRow).where(SnapshotRow.coding_task_id == task.id, SnapshotRow.tree_sha256 == info.tree_sha256))
    hashes = snapshot.protected_hashes(spec.effective_protected_paths())
    if existing is not None:
        existing.protected_hashes = hashes
        return existing
    artifact = save_artifact(
        db, data=files_to_tar(snapshot.files), name=f"{task.name}-{info.tree_sha256[:12]}.tar", kind="repository_snapshot",
        content_type="application/x-tar", project_id=task.project_id, owner_type="coding_task", owner_id=task.id,
    )  # fmt: skip
    row = SnapshotRow(
        coding_task_id=task.id, commit_sha=info.commit_sha, tree_sha256=info.tree_sha256, file_count=info.file_count,
        size_bytes=info.size_bytes, protected_hashes=hashes, artifact_id=artifact.id,
    )  # fmt: skip
    db.add(row)
    db.flush()
    return row


def apply_definition(db: Session, task: CodingTask, spec: CodingTaskSpec, snapshot: RepositorySnapshot, repo_path: str | None) -> SnapshotRow:
    task.name = spec.name
    task.problem_statement = spec.problem_statement
    task.expected_behavior = spec.expected_behavior
    task.constraints = [c.model_dump(mode="json") for c in spec.constraints]
    task.repo_url = spec.repo.url
    task.repo_path = repo_path
    task.pinned_commit = spec.repo.commit
    task.definition = spec.model_dump(mode="json")
    task.is_synthetic = spec.is_synthetic
    db.flush()
    return store_snapshot(db, task, spec, snapshot)


def latest_snapshot(db: Session, task: CodingTask) -> SnapshotRow | None:
    return db.scalar(select(SnapshotRow).where(SnapshotRow.coding_task_id == task.id).order_by(SnapshotRow.created_at.desc(), SnapshotRow.id))


def load_snapshot_files(db: Session, row: SnapshotRow) -> RepositorySnapshot:
    artifact = db.get(Artifact, row.artifact_id) if row.artifact_id else None
    if artifact is None:
        raise NotFound("the repository snapshot archive is no longer stored; re-save the task to recreate it")
    files = tar_to_files(read_artifact(artifact))
    snapshot = RepositorySnapshot(files=files, commit_sha=row.commit_sha, source="artifact")
    if snapshot.tree_sha256 != row.tree_sha256:
        raise NotFound("the stored repository snapshot does not match its fingerprint")
    return snapshot


def load_demo_tasks(db: Session, project_id: uuid.UUID) -> list[tuple[CodingTask, CodingTaskSpec]]:
    """Create or refresh the bundled synthetic tasks in a project (idempotent by task name)."""
    specs = load_bundled_tasks()
    if not specs:
        raise Unavailable("the bundled coding benchmark (benchmarks/coding) is not installed in this deployment")
    out = []
    for loaded in specs:
        spec, snapshot, repo_path = prepare_spec(loaded.model_dump(mode="json"), trusted_paths=True)
        task = db.scalar(select(CodingTask).where(CodingTask.project_id == project_id, CodingTask.name == spec.name))
        if task is None:
            task = CodingTask(project_id=project_id, name=spec.name, problem_statement=spec.problem_statement)
            db.add(task)
            db.flush()
        apply_definition(db, task, spec, snapshot, repo_path)
        out.append((task, spec))
    return out


def reference_results(task_name: str) -> dict[str, Any] | None:
    """Bundled results of the demo candidates, produced by a real sandbox run and checked in."""
    root = bundled_tasks_dir()
    path = root / REFERENCE_RESULTS_DIR / f"{task_name}.json" if root else None
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------------------- attempts


def idempotency_value(task_id: uuid.UUID, key: str, index: int, turn: int) -> str:
    return f"{task_id.hex[:12]}:{hashlib.sha256(key.encode()).hexdigest()[:40]}:{index}:{turn}"


def find_replay(db: Session, task_id: uuid.UUID, key: str) -> list[AgentAttempt] | None:
    first = db.scalar(select(AgentAttempt).where(AgentAttempt.idempotency_key == idempotency_value(task_id, key, 0, 1)))
    if first is None:
        return None
    return comparison_attempts(db, first.comparison_id) if first.comparison_id else [first]


def comparison_attempts(db: Session, comparison_id: uuid.UUID | None) -> list[AgentAttempt]:
    return list(
        db.scalars(select(AgentAttempt).where(AgentAttempt.comparison_id == comparison_id).order_by(AgentAttempt.created_at, AgentAttempt.label, AgentAttempt.turn))
    )


def _suite_summary(suite: SuiteResult) -> dict[str, Any]:
    return suite.model_dump(mode="json", exclude={"tests"})


def store_result(db: Session, row: AgentAttempt, result: AttemptResult, *, extra_manifest: dict[str, Any] | None = None) -> None:
    """Write an engine result into its attempt row (idempotent: replaces earlier children)."""
    db.execute(delete(TestResult).where(TestResult.agent_attempt_id == row.id))
    db.execute(delete(ExecutionTrace).where(ExecutionTrace.agent_attempt_id == row.id))
    row.final_diff = bounded(result.final_diff, MAX_DIFF_CHARS)
    row.changed_files = list(result.changed_files)
    row.diff_stats = result.diff_stats.model_dump(mode="json")
    row.static_analysis = result.static_analysis.model_dump(mode="json")
    row.scores = {**result.scores.model_dump(mode="json"), "values": result.scores.values()}
    row.resource_usage = result.resource_usage.model_dump(mode="json")
    row.sandbox_info = result.sandbox.model_dump(mode="json") if result.sandbox else {}
    row.logs = bounded(redact(result.logs), MAX_LOG_CHARS) if result.logs else None
    row.manifest = {
        **(row.manifest or {}),
        "outcome": result.outcome.value,
        "passed": result.passed,
        "violations": [v.model_dump() for v in result.violations],
        "constraint_results": result.constraint_results,
        "regressed_tests": result.regressed_tests,
        "suites": {name: _suite_summary(suite) for name, suite in result.suites.items()},
        "agent": result.agent.model_dump(mode="json") if result.agent else None,
        "timings": result.timings,
        **(extra_manifest or {}),
    }
    seen: set[tuple[str, str]] = set()
    for suite_name, suite in result.suites.items():
        for case in suite.tests:
            key = (suite_name, case.name)
            if key in seen:
                continue
            seen.add(key)
            db.add(
                TestResult(
                    agent_attempt_id=row.id, suite=suite_name[:30], test_name=case.name[:500], outcome=case.outcome,
                    duration_ms=case.duration_ms, message=redact(case.message) if case.message else None,
                )  # fmt: skip
            )
    for event in result.trace.events:
        db.add(
            ExecutionTrace(
                agent_attempt_id=row.id, seq=event.seq, event_type=event.type[:40], name=event.name[:300], payload=event.payload,
                error=event.error, duration_ms=event.duration_ms, occurred_at=event.timestamp,
            )  # fmt: skip
        )
    row.error = redact(result.error)[:4000] if result.error else None
    # A provider failure means the candidate was never produced: FAILED, not a scored result. Everything
    # else (including rejected patches and integrity violations) is a completed, recorded outcome.
    row.status = "FAILED" if result.outcome == AttemptOutcome.AGENT_ERROR else "COMPLETED"
    row.finished_at = utcnow()


def _fail(rows: list[AgentAttempt], message: str) -> None:
    for row in rows:
        if row.status in ("QUEUED", "RUNNING"):
            row.status = "FAILED"
            row.error = redact(message)[:4000]
            row.finished_at = utcnow()


def _evaluator(sandbox: SandboxExecutor, settings: Settings) -> tuple[CodingEvaluator, str]:
    identity = _sandbox_identity(sandbox, settings)
    evaluator = CodingEvaluator(sandbox)
    now = time.monotonic()
    for key in [k for k, (stamp, _) in BASELINE_CACHE.items() if now - stamp > _BASELINE_TTL_S]:
        BASELINE_CACHE.pop(key, None)
    for (ident, tree, checksum, turn), (_, baseline) in BASELINE_CACHE.items():
        if ident == identity:
            evaluator.baselines[(tree, checksum, turn)] = baseline
    return evaluator, identity


def _remember_baselines(evaluator: CodingEvaluator, identity: str) -> None:
    for (tree, checksum, turn), baseline in evaluator.baselines.items():
        BASELINE_CACHE.setdefault((identity, tree, checksum, turn), (time.monotonic(), baseline))


def run_candidate(first_attempt_id: str) -> None:
    """Job body: evaluate one candidate (all of its turns). Safe to deliver more than once: only the
    delivery that wins the QUEUED → RUNNING transition does any work."""
    attempt_id = uuid.UUID(str(first_attempt_id))
    settings = get_settings()
    with session_scope() as db:
        claim = update(AgentAttempt).where(AgentAttempt.id == attempt_id, AgentAttempt.status == "QUEUED").values(status="RUNNING", started_at=utcnow())
        if cast("CursorResult[Any]", db.execute(claim)).rowcount != 1:
            return
        first = db.get(AgentAttempt, attempt_id)
        assert first is not None
        siblings = turn_rows(db, first)
        for row in siblings[1:]:
            row.status, row.started_at = "RUNNING", utcnow()
        task = db.get(CodingTask, first.coding_task_id)
        assert task is not None
        definition, mode, label = dict(task.definition), first.mode, first.label
        patches = [row.patch or "" for row in siblings]
        snapshot_row = db.get(SnapshotRow, first.snapshot_id) if first.snapshot_id else None
        model_row = db.get(ModelConfigRow, first.model_config_id) if first.model_config_id else None
        model_config = model_row_to_config(model_row) if model_row is not None else None
        cancelled = first.cancel_requested
        try:
            snapshot = load_snapshot_files(db, snapshot_row) if snapshot_row is not None else None
        except NotFound as exc:
            _fail(siblings, exc.message)
            return
        if cancelled:
            for row in siblings:
                row.status, row.finished_at, row.error = "CANCELLED", utcnow(), "cancelled before execution started"
            return
        if snapshot is None:
            _fail(siblings, "the attempt has no repository snapshot")
            return

    results: list[AttemptResult] = []
    failure: str | None = None
    manifest_extra: dict[str, Any] = {}
    try:
        spec = CodingTaskSpec.model_validate(definition)
        sandbox = get_sandbox(settings)
        evaluator, identity = _evaluator(sandbox, settings)
        manifest_extra = {"task_checksum": spec.checksum(), "snapshot": snapshot.info().model_dump(mode="json")}
        if mode == "agent":
            if model_config is None:
                raise Unprocessable("the model configuration of this attempt no longer exists")
            provider = create_provider(model_config)
            manifest_extra["model"] = {"name": model_config.name, "provider": model_config.provider, "model_id": model_config.model_id, "config_sha256": model_config.checksum()}
            try:
                results = run_agent_attempt_sync(
                    spec, snapshot, provider, sandbox, label=label, evaluator=evaluator, turns=len(patches), cancel=CancellationToken(_cancel_probe(attempt_id))
                )
            finally:
                _close_provider(provider)
        else:
            results = evaluator.evaluate_patches(spec, snapshot, patches, label)
        _remember_baselines(evaluator, identity)
    except SandboxUnavailable as exc:
        failure = f"sandbox unavailable: {exc}"
    except Unavailable as exc:
        failure = exc.message
    except Exception as exc:  # recorded on the attempt; the job itself must not crash the worker
        log.exception("coding attempt %s failed", attempt_id)
        failure = f"{type(exc).__name__}: {exc}"

    with session_scope() as db:
        first = db.get(AgentAttempt, attempt_id)
        if first is None:
            return
        siblings = turn_rows(db, first)
        if failure is not None:
            _fail(siblings, failure)
            return
        manifest = build_manifest(**manifest_extra)
        by_turn = {r.turn: r for r in results}
        for row in siblings:
            result = by_turn.get(row.turn)
            if result is None:
                _fail([row], "no result was produced for this turn")
                continue
            row.manifest = dict(manifest)
            store_result(db, row, result)


def turn_rows(db: Session, first: AgentAttempt) -> list[AgentAttempt]:
    if first.comparison_id is None:
        return [first]
    return list(
        db.scalars(
            select(AgentAttempt)
            .where(AgentAttempt.comparison_id == first.comparison_id, AgentAttempt.label == first.label, AgentAttempt.coding_task_id == first.coding_task_id)
            .order_by(AgentAttempt.turn)
        )
    )


def _cancel_probe(attempt_id: uuid.UUID) -> Any:
    def probe() -> bool:
        with session_scope() as db:
            return bool(db.scalar(select(AgentAttempt.cancel_requested).where(AgentAttempt.id == attempt_id)))

    return probe


def _close_provider(provider: Any) -> None:
    import asyncio

    try:
        asyncio.run(provider.aclose())
    except Exception:  # best effort: closing network clients must never fail an attempt
        log.debug("provider close failed", exc_info=True)
