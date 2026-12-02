"""Result models and the parsers that turn raw sandbox output into them.

Everything parsed here was produced inside the sandbox next to candidate code, so it is treated as
untrusted: sizes are bounded, XML with DTDs/entities is refused, and a JUnit report is only believed when
it agrees with the test runner's exit code (see :func:`build_suite`).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET  # noqa: S405 - input is size-bounded and DTD/entity declarations are refused
from collections import Counter
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from eval_engine.agents.patching import DiffStats, PatchViolation
from eval_engine.agents.sandbox import WORKSPACE_DIR, CommandResult, ResourceUsage, SandboxInfo
from eval_engine.core.types import EvaluationTrace

MAX_JUNIT_BYTES = 2_000_000
MAX_STATIC_BYTES = 2_000_000
MAX_MESSAGE_CHARS = 2_000
MAX_FINDINGS = 1_000

TestOutcome = Literal["passed", "failed", "error", "skipped"]
SuiteStatus = Literal["ok", "failed", "no_tests", "killed", "error", "inconsistent", "not_run"]


class JUnitParseError(ValueError):
    pass


class TestCase(BaseModel):
    __test__ = False  # not a pytest class

    name: str
    outcome: TestOutcome
    duration_ms: float | None = None
    message: str | None = None
    is_collection_error: bool = False


class SuiteResult(BaseModel):
    """One test suite run. ``trusted`` is False when the report could not be cross-checked."""

    suite: str
    status: SuiteStatus
    exit_code: int | None = None
    tests: list[TestCase] = Field(default_factory=list)
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    duration_s: float | None = None
    timed_out: bool = False
    trusted: bool = True
    reason: str | None = None

    @property
    def passed_names(self) -> set[str]:
        return {t.name for t in self.tests if t.outcome == "passed"}

    @property
    def collected_names(self) -> set[str]:
        return {t.name for t in self.tests if not t.is_collection_error}

    @property
    def has_collection_errors(self) -> bool:
        return any(t.is_collection_error for t in self.tests)


class Finding(BaseModel):
    path: str
    code: str
    message: str
    line: int | None = None

    def key(self) -> tuple[str, str, str]:
        # line numbers shift when code moves, so they are not part of a finding's identity
        return (self.path, self.code, self.message)


class StaticAnalysis(BaseModel):
    available: bool
    tool: str = "ruff"
    reason: str | None = None
    count: int | None = None
    baseline_count: int | None = None
    findings: list[Finding] = Field(default_factory=list)
    new_findings: list[Finding] = Field(default_factory=list)


class ScoreValue(BaseModel):
    """A score in [0, 1] or ``None`` with the reason it could not be measured. Never a silent zero."""

    value: float | None = None
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def missing(cls, reason: str, **details: Any) -> ScoreValue:
        return cls(value=None, reason=reason, details=details)


class AttemptScores(BaseModel):
    formula_version: str = "coding-v1"
    functional_correctness: ScoreValue = Field(default_factory=ScoreValue)
    regression_free: ScoreValue = Field(default_factory=ScoreValue)
    task_completion: ScoreValue = Field(default_factory=ScoreValue)
    maintainability: ScoreValue = Field(default_factory=ScoreValue)
    scope: ScoreValue = Field(default_factory=ScoreValue)
    instruction_following: ScoreValue = Field(default_factory=ScoreValue)
    resource_efficiency: ScoreValue = Field(default_factory=ScoreValue)
    overall: ScoreValue = Field(default_factory=ScoreValue)

    def values(self) -> dict[str, float | None]:
        return {name: getattr(self, name).value for name in SCORE_NAMES}


SCORE_NAMES = (
    "functional_correctness",
    "regression_free",
    "task_completion",
    "maintainability",
    "scope",
    "instruction_following",
    "resource_efficiency",
    "overall",
)


class AttemptOutcome(StrEnum):
    EVALUATED = "evaluated"  # ran in the sandbox; scores describe the candidate
    INTEGRITY_VIOLATION = "integrity_violation"  # tried to modify protected tests / harness; not executed
    PATCH_REJECTED = "patch_rejected"  # structurally unsafe patch (absolute path, .., symlink, binary)
    PATCH_APPLY_FAILED = "patch_apply_failed"  # malformed or does not apply
    NO_CHANGES = "no_changes"  # the candidate changed nothing (still evaluated)
    AGENT_ERROR = "agent_error"  # the model/provider failed before producing a result
    NOT_ATTEMPTED = "not_attempted"  # an earlier turn failed, so this turn never started


class BaselineResult(BaseModel):
    """The unpatched repository under the same harness: the reference for regressions and new findings."""

    turn: int = 1
    public: SuiteResult
    heldout: SuiteResult
    static_analysis: StaticAnalysis
    usage: ResourceUsage = Field(default_factory=ResourceUsage)
    sandbox: SandboxInfo = Field(default_factory=SandboxInfo)


class AgentRunInfo(BaseModel):
    model: str = ""
    provider: str = ""
    is_mock: bool = False
    steps: int = 0
    tool_calls: int = 0
    stop_reason: str = ""
    final_message: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool = False
    duration_s: float | None = None
    error: str | None = None


class AttemptResult(BaseModel):
    label: str
    mode: Literal["patch", "agent", "imported"] = "patch"
    turn: int = 1
    outcome: AttemptOutcome
    passed: bool | None = Field(None, description="True when the task is complete; None when that is unknown")
    violations: list[PatchViolation] = Field(default_factory=list)
    suites: dict[str, SuiteResult] = Field(default_factory=dict)
    regressed_tests: list[str] = Field(default_factory=list)
    static_analysis: StaticAnalysis = Field(default_factory=lambda: StaticAnalysis(available=False, reason="not run"))
    patch: str | None = None
    final_diff: str = ""
    changed_files: list[str] = Field(default_factory=list)
    diff_stats: DiffStats = Field(default_factory=DiffStats)
    scores: AttemptScores = Field(default_factory=AttemptScores)
    constraint_results: list[dict[str, Any]] = Field(default_factory=list)
    resource_usage: ResourceUsage = Field(default_factory=ResourceUsage)
    sandbox: SandboxInfo | None = None
    logs: str = ""
    trace: EvaluationTrace = Field(default_factory=EvaluationTrace)
    agent: AgentRunInfo | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    result_source: Literal["sandbox", "imported"] = "sandbox"


# ----------------------------------------------------------------------------------------- JUnit


def parse_junit(xml_text: str) -> list[TestCase]:
    """Parse a JUnit XML report (pytest's ``xunit2`` family) into test cases."""
    if len(xml_text) > MAX_JUNIT_BYTES:
        raise JUnitParseError(f"JUnit report is larger than {MAX_JUNIT_BYTES} bytes")
    lowered = xml_text[:4096].lower()
    if "<!doctype" in lowered or "<!entity" in xml_text.lower():
        raise JUnitParseError("JUnit report contains a DTD or entity declaration")
    try:
        root = ET.fromstring(xml_text)  # noqa: S314 - see module docstring
    except ET.ParseError as exc:
        raise JUnitParseError(f"JUnit report is not well-formed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    cases: list[TestCase] = []
    seen: Counter[str] = Counter()
    for element in root.iter("testcase"):
        classname, name = element.get("classname", ""), element.get("name", "")
        outcome: TestOutcome = "passed"
        message: str | None = None
        collection = False
        for child in element:
            if child.tag in ("failure", "error", "skipped"):
                kind = {"failure": "failed", "error": "error", "skipped": "skipped"}[child.tag]
                # an error (setup/teardown/collection) outranks a failure, which outranks a skip
                rank = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}
                if rank[kind] > rank[outcome]:
                    outcome = kind  # type: ignore[assignment]
                    message = (child.get("message") or "") + ("\n" + child.text if child.text else "")
                if child.tag == "error" and "collection" in (child.get("message") or "").lower():
                    collection = True
        full = f"{classname}::{name}" if classname else name
        seen[full] += 1
        if seen[full] > 1:  # parametrized ids are unique already; this only guards odd reports
            full = f"{full}#{seen[full]}"
        duration = element.get("time")
        try:
            duration_ms = float(duration) * 1000 if duration is not None else None
        except ValueError:
            duration_ms = None
        cases.append(
            TestCase(
                name=full[:500],
                outcome=outcome,
                duration_ms=duration_ms,
                message=message[:MAX_MESSAGE_CHARS] if message else None,
                is_collection_error=collection or (outcome == "error" and not classname),
            )
        )
    return cases


_PYTEST_EXIT = {
    2: "test run was interrupted or collection failed",
    3: "pytest internal error",
    4: "pytest usage error",
    5: "no tests were collected",
}


def build_suite(suite: str, command: CommandResult | None, junit_xml: str | None, *, oom_killed: bool | None = None) -> SuiteResult:
    """Combine a test command's exit status with its JUnit report, cross-checking one against the other.

    The report is written by a process that shares a container with candidate code, so it is only
    accepted when it is consistent with the exit code: exit 0 requires a report without failures, exit 1
    requires at least one failure. Anything else is ``inconsistent`` and yields no score.
    """
    if command is None:
        return SuiteResult(suite=suite, status="not_run", trusted=False, reason="suite was not executed")
    base = {"suite": suite, "exit_code": command.exit_code, "duration_s": command.duration_s}
    if command.skipped_reason:
        return SuiteResult(**base, status="not_run", trusted=False, reason=command.skipped_reason)
    if command.timed_out:
        return SuiteResult(**base, status="killed", timed_out=True, reason="suite exceeded the time limit and was killed")
    code = command.exit_code
    if code == 137 or (oom_killed and code not in (0, 1, 2, 5)):
        return SuiteResult(**base, status="killed", reason="suite was killed (memory or pid limit exceeded)")
    cases: list[TestCase] | None = None
    parse_error: str | None = None
    if junit_xml is not None:
        try:
            cases = parse_junit(junit_xml)
        except JUnitParseError as exc:
            parse_error = str(exc)
    counts = Counter(c.outcome for c in cases or [])
    filled = {
        **base,
        "tests": cases or [],
        "passed": counts["passed"],
        "failed": counts["failed"],
        "errors": counts["error"],
        "skipped": counts["skipped"],
    }
    bad = counts["failed"] + counts["error"]
    if code == 5:
        return SuiteResult(**filled, status="no_tests", reason=_PYTEST_EXIT[5])
    if code in (0, 1, 2):
        if cases is None:
            reason = parse_error or "no JUnit report was produced"
            return SuiteResult(**base, status="inconsistent", trusted=False, reason=f"exit code {code} but {reason}")
        if code == 0 and bad:
            return SuiteResult(**filled, status="inconsistent", trusted=False, reason="exit code 0 but the report lists failures")
        if code == 0:
            if counts["passed"] == 0:
                return SuiteResult(**filled, status="no_tests", reason="no test was executed (all skipped)")
            return SuiteResult(**filled, status="ok")
        if bad == 0:
            return SuiteResult(
                **filled, status="inconsistent", trusted=False, reason=f"exit code {code} but the report lists no failure"
            )
        return SuiteResult(**filled, status="failed", reason=_PYTEST_EXIT[2] if code == 2 else None)
    return SuiteResult(**filled, status="error", trusted=False, reason=_PYTEST_EXIT.get(code or -1, f"test runner exited with code {code}"))


# ------------------------------------------------------------------------------- static analysis


def parse_ruff_json(text: str) -> list[Finding]:
    """Parse ``ruff check --output-format json``. Raises ``ValueError`` when the output is not that."""
    if len(text) > MAX_STATIC_BYTES:
        raise ValueError(f"static analysis output is larger than {MAX_STATIC_BYTES} bytes")
    try:
        data = json.loads(text) if text.strip() else []
    except json.JSONDecodeError as exc:
        raise ValueError(f"static analysis output is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("static analysis output is not a JSON list")
    findings = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("unexpected entry in static analysis output")
        path = str(item.get("filename", ""))
        if path.startswith(WORKSPACE_DIR + "/"):
            path = path[len(WORKSPACE_DIR) + 1 :]
        location = item.get("location") or {}
        findings.append(
            Finding(
                path=path,
                code=str(item.get("code") or "syntax-error"),
                message=str(item.get("message", ""))[:500],
                line=location.get("row") if isinstance(location.get("row"), int) else None,
            )
        )
    return sorted(findings, key=lambda f: (f.path, f.line or 0, f.code))


def build_static(command: CommandResult | None, output: str | None, baseline: StaticAnalysis | None = None) -> StaticAnalysis:
    if command is None:
        return StaticAnalysis(available=False, reason="static analysis was not requested")
    if command.skipped_reason or command.timed_out:
        return StaticAnalysis(available=False, reason=command.skipped_reason or "static analysis timed out")
    if output is None:
        return StaticAnalysis(available=False, reason=f"no static analysis report was produced (exit code {command.exit_code})")
    try:
        findings = parse_ruff_json(output)
    except ValueError as exc:
        return StaticAnalysis(available=False, reason=str(exc))
    result = StaticAnalysis(available=True, count=len(findings), findings=findings[:MAX_FINDINGS])
    if baseline is not None and baseline.available:
        result.baseline_count = baseline.count
        result.new_findings = new_findings(baseline.findings, findings)[:MAX_FINDINGS]
    return result


def new_findings(baseline: list[Finding], candidate: list[Finding]) -> list[Finding]:
    """Findings introduced by the candidate: a multiset difference on ``(path, code, message)``."""
    remaining = Counter(f.key() for f in baseline)
    introduced = []
    for finding in candidate:
        if remaining[finding.key()] > 0:
            remaining[finding.key()] -= 1
        else:
            introduced.append(finding)
    return introduced
