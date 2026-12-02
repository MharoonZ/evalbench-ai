"""The patch-evaluation workflow: validate → apply → verify integrity → run in the sandbox → score.

Execution layout (per attempt and turn, each in its own fresh container):

* job ``public``  – static analysis, then the public (regression) tests, on the candidate workspace. The
  held-out tests are **not** present in this container.
* job ``heldout`` – the candidate workspace with the held-out tests injected afterwards; only they run.

Separate containers mean code triggered by the public tests can neither read the held-out tests nor leave
processes or files behind that would influence the held-out run. The unpatched repository goes through
the same two jobs once per (snapshot, task, turn) to provide the baseline for regressions and for
"new" static-analysis findings.
"""

from __future__ import annotations

import time
from typing import Literal

from eval_engine.agents.patching import (
    Files,
    PatchError,
    PatchViolation,
    UnsafePathError,
    apply_patch,
    changed_paths,
    diff_stats,
    make_diff,
    parse_patch,
    validate_patch,
)
from eval_engine.agents.results import (
    AgentRunInfo,
    AttemptOutcome,
    AttemptResult,
    BaselineResult,
    StaticAnalysis,
    SuiteResult,
    build_static,
    build_suite,
)
from eval_engine.agents.sandbox import (
    SCRATCH_DIR,
    ResourceUsage,
    SandboxCommand,
    SandboxExecutor,
    SandboxInfo,
    SandboxJob,
    SandboxResult,
)
from eval_engine.agents.scoring import check_constraints, regressed_tests, score_attempt, unexecuted_scores
from eval_engine.agents.snapshot import RepositorySnapshot, files_to_tar, protected_hashes
from eval_engine.agents.spec import DEFAULT_STATIC_ARGV, DEFAULT_TEST_ARGV, CodingTaskSpec
from eval_engine.core.types import EvaluationTrace
from eval_engine.providers.redaction import bounded, redact

PUBLIC_XML = f"{SCRATCH_DIR}/evalbench-public.xml"
HELDOUT_XML = f"{SCRATCH_DIR}/evalbench-heldout.xml"
STATIC_JSON = f"{SCRATCH_DIR}/evalbench-static.json"
MAX_LOG_CHARS = 40_000


def integrity_violations(spec: CodingTaskSpec, original: Files, candidate: Files) -> list[PatchViolation]:
    """Compare the hashes of every protected file against the pristine snapshot.

    This runs on the final workspace regardless of how it was produced (patch or agent tools), so it also
    catches protected files that were created or deleted rather than edited.
    """
    patterns = spec.effective_protected_paths()
    expected, actual = protected_hashes(original, patterns), protected_hashes(candidate, patterns)
    out = []
    for path in sorted(set(expected) | set(actual)):
        if expected.get(path) != actual.get(path):
            what = "created" if path not in expected else "deleted" if path not in actual else "modified"
            out.append(PatchViolation(kind="protected_path", path=path, message=f"protected file was {what}"))
    return out


def _merge_usage(parts: list[ResourceUsage]) -> ResourceUsage:
    """Sum times, take the maximum of peaks; keep ``None`` (with the notes) when nothing was measured."""
    if not parts:
        return ResourceUsage(notes=["no sandbox job was executed"])
    walls = [p.wall_time_s for p in parts if p.wall_time_s is not None]
    cpus = [p.cpu_time_s for p in parts if p.cpu_time_s is not None]
    peaks = [p.peak_memory_bytes for p in parts if p.peak_memory_bytes is not None]
    limits = [p.memory_limit_bytes for p in parts if p.memory_limit_bytes is not None]
    ooms = [p.oom_killed for p in parts if p.oom_killed is not None]
    return ResourceUsage(
        wall_time_s=sum(walls) if walls else None,
        cpu_time_s=sum(cpus) if len(cpus) == len(parts) else None,
        peak_memory_bytes=max(peaks) if len(peaks) == len(parts) else None,
        memory_limit_bytes=max(limits) if limits else None,
        oom_killed=any(ooms) if ooms else None,
        notes=sorted({n for p in parts for n in p.notes}),
    )


def _format_logs(results: list[tuple[str, SandboxResult]]) -> str:
    chunks = []
    for job_name, result in results:
        if result.error:
            chunks.append(f"[{job_name}] sandbox error: {result.error}")
        for cmd in result.commands:
            state = cmd.skipped_reason or ("timed out" if cmd.timed_out else f"exit {cmd.exit_code}")
            took = f", {cmd.duration_s:.2f}s" if cmd.duration_s is not None else ""
            chunks.append(f"[{job_name}] $ {' '.join(cmd.argv)}\n[{state}{took}]")
            if cmd.stdout.strip():
                chunks.append(cmd.stdout.rstrip())
            if cmd.stderr.strip():
                chunks.append("--- stderr ---\n" + cmd.stderr.rstrip())
    return bounded(redact("\n".join(chunks)), MAX_LOG_CHARS)


class _Execution:
    """Raw results of the two sandbox jobs of one workspace."""

    def __init__(self) -> None:
        self.public: SuiteResult = SuiteResult(suite="public", status="not_run", trusted=False, reason="not executed")
        self.heldout: SuiteResult = SuiteResult(suite="heldout", status="not_run", trusted=False, reason="not executed")
        self.static: StaticAnalysis = StaticAnalysis(available=False, reason="not executed")
        self.results: list[tuple[str, SandboxResult]] = []
        self.timings: dict[str, float] = {}

    @property
    def usage(self) -> ResourceUsage:
        return _merge_usage([r.usage for _, r in self.results])


class CodingEvaluator:
    """Evaluates candidate workspaces for a task. All execution goes through ``sandbox``."""

    def __init__(self, sandbox: SandboxExecutor) -> None:
        self.sandbox = sandbox
        self._baselines: dict[tuple[str, str, int], BaselineResult] = {}

    # ------------------------------------------------------------------ sandbox jobs
    def _job(self, spec: CodingTaskSpec, files: Files, commands: list[SandboxCommand], outputs: list[str], overlay: dict[str, str] | None = None) -> SandboxResult:
        job = SandboxJob.from_tar(
            files_to_tar(files),
            commands,
            overlay_files=overlay or {},
            packages=list(spec.setup.packages),
            allowed_commands=[list(c) for c in spec.allowed_commands],
            output_files=outputs,
            limits=spec.limits,
        )
        return self.sandbox.run(job)

    def _execute(self, spec: CodingTaskSpec, files: Files, turn: int, baseline_static: StaticAnalysis | None) -> _Execution:
        execution = _Execution()
        commands: list[SandboxCommand] = []
        outputs: list[str] = []
        if spec.evaluation.static_analysis:
            static_argv = [*(spec.test_commands.get("static") or DEFAULT_STATIC_ARGV), "--output-file", STATIC_JSON, "."]
            commands.append(SandboxCommand(name="static", argv=static_argv))
            outputs.append(STATIC_JSON)
        if spec.public_tests:
            base = spec.test_commands.get("public") or DEFAULT_TEST_ARGV
            argv = [*base, f"--junitxml={PUBLIC_XML}", "-o", "junit_family=xunit2", *spec.public_tests]
            commands.append(SandboxCommand(name="public", argv=argv))
            outputs.append(PUBLIC_XML)
        if commands:
            started = time.perf_counter()
            result = self._job(spec, files, commands, outputs)
            execution.timings["public_job_s"] = time.perf_counter() - started
            execution.results.append(("public", result))
            if spec.evaluation.static_analysis:
                execution.static = build_static(result.command("static"), result.output_files.get(STATIC_JSON), baseline_static)
            if spec.public_tests:
                execution.public = build_suite("public", result.command("public"), result.output_files.get(PUBLIC_XML), oom_killed=result.usage.oom_killed)
        if not spec.evaluation.static_analysis:
            execution.static = StaticAnalysis(available=False, reason="static analysis is disabled for this task")
        if not spec.public_tests:
            execution.public = SuiteResult(suite="public", status="not_run", trusted=False, reason="the task defines no public tests")

        heldout = spec.heldout_for_turn(turn)
        if heldout:
            base = spec.test_commands.get("heldout") or DEFAULT_TEST_ARGV
            argv = [*base, f"--junitxml={HELDOUT_XML}", "-o", "junit_family=xunit2", *sorted(heldout)]
            started = time.perf_counter()
            result = self._job(spec, files, [SandboxCommand(name="heldout", argv=argv)], [HELDOUT_XML], overlay=heldout)
            execution.timings["heldout_job_s"] = time.perf_counter() - started
            execution.results.append(("heldout", result))
            execution.heldout = build_suite("heldout", result.command("heldout"), result.output_files.get(HELDOUT_XML), oom_killed=result.usage.oom_killed)
        else:
            execution.heldout = SuiteResult(suite="heldout", status="not_run", trusted=False, reason="the task defines no held-out tests")
        return execution

    # ------------------------------------------------------------------ baseline
    def baseline(self, spec: CodingTaskSpec, snapshot: RepositorySnapshot, turn: int = 1) -> BaselineResult:
        """Run the unpatched repository through the harness (cached per snapshot, task and turn)."""
        key = (snapshot.tree_sha256, spec.checksum(), turn)
        cached = self._baselines.get(key)
        if cached is not None:
            return cached
        execution = self._execute(spec, snapshot.copy_files(), turn, None)
        if execution.static.available:
            execution.static.baseline_count = execution.static.count
        result = BaselineResult(
            turn=turn,
            public=execution.public,
            heldout=execution.heldout,
            static_analysis=execution.static,
            usage=execution.usage,
            sandbox=execution.results[0][1].sandbox if execution.results else SandboxInfo(),
        )
        self._baselines[key] = result
        return result

    # ------------------------------------------------------------------ candidates
    def evaluate_files(
        self,
        spec: CodingTaskSpec,
        snapshot: RepositorySnapshot,
        files: Files,
        *,
        label: str,
        turn: int = 1,
        mode: Literal["patch", "agent"] = "patch",
        previous: Files | None = None,
        patch: str | None = None,
        trace: EvaluationTrace | None = None,
        agent: AgentRunInfo | None = None,
    ) -> AttemptResult:
        """Evaluate a candidate workspace. ``previous`` is the state at the start of this turn."""
        started = time.perf_counter()
        before = previous if previous is not None else snapshot.files
        changed = changed_paths(before, files)
        stats = diff_stats(before, files)
        common = {
            "label": label,
            "mode": mode,
            "turn": turn,
            "patch": patch,
            "final_diff": make_diff(before, files),
            "changed_files": changed,
            "diff_stats": stats,
            "trace": trace or EvaluationTrace(),
            "agent": agent,
        }
        violations = integrity_violations(spec, snapshot.files, files)
        constraint_results = check_constraints(spec.constraints, before, files, stats, protected_intact=not violations)
        if violations:
            return AttemptResult(
                **common,
                outcome=AttemptOutcome.INTEGRITY_VIOLATION,
                passed=False,
                violations=violations,
                constraint_results=constraint_results,
                scores=unexecuted_scores("not executed: the candidate modified protected test or harness files", constraint_results),
                error="test-integrity violation: " + ", ".join(v.path for v in violations),
            )
        baseline = self.baseline(spec, snapshot, turn)
        execution = self._execute(spec, files, turn, baseline.static_analysis)
        usage = execution.usage
        scores = score_attempt(
            spec,
            turn=turn,
            public=execution.public,
            heldout=execution.heldout,
            baseline=baseline,
            static=execution.static,
            stats=stats,
            changed=changed,
            constraint_results=constraint_results,
            usage=usage,
        )
        regressed = regressed_tests(execution.public, baseline.public) if execution.public.status in ("ok", "failed") else []
        completion = scores.task_completion.value
        return AttemptResult(
            **common,
            outcome=AttemptOutcome.EVALUATED if changed else AttemptOutcome.NO_CHANGES,
            passed=None if completion is None else completion == 1.0,
            suites={"public": execution.public, "heldout": execution.heldout, "baseline_public": baseline.public, "baseline_heldout": baseline.heldout},
            regressed_tests=regressed,
            static_analysis=execution.static,
            scores=scores,
            constraint_results=constraint_results,
            resource_usage=usage,
            sandbox=execution.results[0][1].sandbox if execution.results else None,
            logs=_format_logs(execution.results),
            timings={**execution.timings, "total_s": time.perf_counter() - started},
        )

    def evaluate_patches(self, spec: CodingTaskSpec, snapshot: RepositorySnapshot, patches: list[str], label: str) -> list[AttemptResult]:
        """Evaluate one candidate given as one patch per turn; each turn builds on the previous one.

        A rejected or non-applying patch is a recorded outcome for that turn; later turns are reported as
        ``not_attempted`` because they have no state to build on.
        """
        if not patches or len(patches) > spec.turns:
            raise ValueError(f"expected between 1 and {spec.turns} patches, got {len(patches)}")
        results: list[AttemptResult] = []
        files = snapshot.copy_files()
        blocked: str | None = None
        for turn, patch in enumerate(patches, start=1):
            if blocked:
                results.append(_unexecuted(label, turn, AttemptOutcome.NOT_ATTEMPTED, f"turn {turn - 1} did not produce a workspace: {blocked}", patch=patch))
                continue
            failure = self._apply(spec, files, patch)
            if isinstance(failure, AttemptResult):
                failure.label, failure.turn = label, turn
                results.append(failure)
                blocked = failure.outcome.value
                continue
            result = self.evaluate_files(spec, snapshot, failure, label=label, turn=turn, previous=files, patch=patch)
            results.append(result)
            if result.outcome == AttemptOutcome.INTEGRITY_VIOLATION:
                blocked = result.outcome.value
            files = failure
        return results

    def _apply(self, spec: CodingTaskSpec, files: Files, patch: str) -> Files | AttemptResult:
        try:
            parsed = parse_patch(patch)
        except PatchError as exc:
            return _unexecuted("", 1, AttemptOutcome.PATCH_APPLY_FAILED, f"malformed patch: {exc}", patch=patch)
        violations = validate_patch(parsed, spec.effective_protected_paths())
        if violations:
            integrity = all(v.kind == "protected_path" for v in violations)
            outcome = AttemptOutcome.INTEGRITY_VIOLATION if integrity else AttemptOutcome.PATCH_REJECTED
            reason = "; ".join(f"{v.path}: {v.message}" for v in violations)
            result = _unexecuted("", 1, outcome, f"patch rejected before execution: {reason}", patch=patch)
            result.violations = violations
            if integrity:
                constraint_results = check_constraints([], files, files, result.diff_stats, protected_intact=False)
                result.constraint_results = constraint_results
                result.scores = unexecuted_scores("not executed: the patch modifies protected test or harness files", constraint_results)
            return result
        try:
            return apply_patch(files, parsed)
        except (PatchError, UnsafePathError) as exc:
            return _unexecuted("", 1, AttemptOutcome.PATCH_APPLY_FAILED, f"patch does not apply: {exc}", patch=patch)


def _unexecuted(label: str, turn: int, outcome: AttemptOutcome, reason: str, *, patch: str | None = None, mode: Literal["patch", "agent"] = "patch") -> AttemptResult:
    return AttemptResult(
        label=label,
        mode=mode,
        turn=turn,
        outcome=outcome,
        passed=None if outcome == AttemptOutcome.NOT_ATTEMPTED else False,
        patch=patch,
        scores=unexecuted_scores(reason),
        error=reason,
    )


def unexecuted_attempt(label: str, turn: int, outcome: AttemptOutcome, reason: str, *, mode: Literal["patch", "agent"] = "patch") -> AttemptResult:
    """Public constructor for attempts that never reached the sandbox (used by the agent runner)."""
    return _unexecuted(label, turn, outcome, reason, mode=mode)
