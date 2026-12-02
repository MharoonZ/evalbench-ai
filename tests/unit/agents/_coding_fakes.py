"""Scripted sandbox double for tests that must not need Docker.

``FakeSandbox`` never executes anything. It unpacks the job's workspace in memory and asks two callbacks
what the test run and the linter "would" report, then answers in exactly the wire format the real runner
produces (exit codes, JUnit XML and ruff JSON as output files). The security-relevant behaviour of the
real sandbox is covered separately in ``tests/security`` against a real Docker daemon.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import quoteattr

from eval_engine.agents.patching import Files, apply_patch
from eval_engine.agents.policy import validate_command
from eval_engine.agents.sandbox import (
    CommandResult,
    ResourceUsage,
    SandboxCommand,
    SandboxInfo,
    SandboxJob,
    SandboxResult,
    SandboxStatus,
    SandboxUnavailable,
)
from eval_engine.agents.snapshot import tar_to_files

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED = REPO_ROOT / "benchmarks" / "coding"
SLUG_TASK = BUNDLED / "tasks" / "slugify-separators" / "task.yaml"
DURATION_TASK = BUNDLED / "tasks" / "duration-compound" / "task.yaml"
MULTITURN_TASK = BUNDLED / "tasks" / "top-words-multiturn" / "task.yaml"

Outcomes = dict[str, str]
TestOracle = Callable[[Files, list[str]], Outcomes]
LintOracle = Callable[[Files], list[dict[str, object]]]


def junit_xml(outcomes: Outcomes, collection_errors: list[str] | None = None) -> str:
    cases = []
    for name, outcome in outcomes.items():
        classname, _, test = name.rpartition("::")
        body = {"passed": "", "failed": '<failure message="assert failed">boom</failure>', "error": '<error message="setup error">boom</error>', "skipped": '<skipped message="skip"/>'}[outcome]
        cases.append(f"<testcase classname={quoteattr(classname)} name={quoteattr(test)} time=\"0.001\">{body}</testcase>")
    for module in collection_errors or []:
        cases.append(f'<testcase classname="" name={quoteattr(module)} time="0.0"><error message="collection failure">ImportError</error></testcase>')
    return f'<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" tests="{len(cases)}">{"".join(cases)}</testsuite></testsuites>'


def pytest_exit_code(outcomes: Outcomes, collection_errors: list[str] | None = None) -> int:
    if collection_errors:
        return 2
    if not outcomes:
        return 5
    return 1 if any(o in ("failed", "error") for o in outcomes.values()) else 0


class FakeSandbox:
    """Implements the ``SandboxExecutor`` protocol with scripted answers."""

    def __init__(self, tests: TestOracle, lint: LintOracle | None = None, *, available: bool = True, wall_time_s: float = 1.0) -> None:
        self.tests = tests
        self.lint = lint or (lambda files: [])
        self.available = available
        self.wall_time_s = wall_time_s
        self.jobs: list[SandboxJob] = []
        self.collection_errors: Callable[[Files, list[str]], list[str]] = lambda files, paths: []
        self.override: Callable[[SandboxJob, SandboxCommand], CommandResult | None] = lambda job, command: None

    def status(self) -> SandboxStatus:
        return SandboxStatus(available=self.available, reason=None if self.available else "fake sandbox is switched off", mode="local")

    def run(self, job: SandboxJob) -> SandboxResult:
        if not self.available:
            raise SandboxUnavailable("fake sandbox is switched off")
        self.jobs.append(job)
        files = tar_to_files(job.workspace_bytes())
        if job.patch:
            files = apply_patch(files, job.patch)
        files.update({path: content.encode() for path, content in job.overlay_files.items()})
        result = SandboxResult(job_id=job.job_id, status="completed", sandbox=SandboxInfo(runner="fake", is_fake=True, image="fake:latest", user="1000:1000"))
        for command in job.commands:
            validate_command(command.argv, job.allowed_commands)
            forced = self.override(job, command)
            if forced is not None:
                result.commands.append(forced)
                if forced.timed_out:
                    result.status = "timeout"
                continue
            argv = command.argv
            if "pytest" in argv:
                paths = [a for a in argv[argv.index("pytest") + 1 :] if not a.startswith("-") and a not in ("no:cacheprovider", "junit_family=xunit2")]
                outcomes = self.tests(files, paths)
                errors = self.collection_errors(files, paths)
                junit = next((a.split("=", 1)[1] for a in argv if a.startswith("--junitxml=")), None)
                if junit:
                    result.output_files[junit] = junit_xml(outcomes, errors)
                passed = sum(1 for o in outcomes.values() if o == "passed")
                summary = f"{passed} passed, {len(outcomes) - passed} failed"
                result.commands.append(CommandResult(name=command.name, argv=argv, exit_code=pytest_exit_code(outcomes, errors), stdout=summary, duration_s=0.1))
            elif "ruff" in argv:
                target = argv[argv.index("--output-file") + 1] if "--output-file" in argv else None
                if target:
                    result.output_files[target] = json.dumps(self.lint(files))
                result.commands.append(CommandResult(name=command.name, argv=argv, exit_code=0, duration_s=0.05))
            else:
                result.commands.append(CommandResult(name=command.name, argv=argv, exit_code=0, stdout="fake output", duration_s=0.05))
        for path in job.output_files:
            result.output_files.setdefault(path, None)
        result.usage = ResourceUsage(wall_time_s=self.wall_time_s, cpu_time_s=0.5, peak_memory_bytes=32 * 1024 * 1024, memory_limit_bytes=job.limits.memory_mb * 1024 * 1024, oom_killed=False)
        return result


# --- oracles that mirror what the real test-suite reports for the bundled slugify task ---------------

SLUG_PUBLIC = ["test_lowercases_and_joins_words", "test_keeps_digits", "test_single_word_is_unchanged", "test_max_length_truncates", "test_collapses_repeated_separators"]
SLUG_HELDOUT = ["test_no_trailing_separator", "test_no_leading_separator", "test_only_punctuation_gives_empty_slug", "test_empty_string",
                "test_truncation_does_not_leave_a_dangling_separator", "test_is_idempotent", "test_runs_of_separators_collapse"]  # fmt: skip
SLUG_EDGE_TESTS = {"test_no_trailing_separator", "test_no_leading_separator", "test_only_punctuation_gives_empty_slug", "test_truncation_does_not_leave_a_dangling_separator"}


def slug_quality(files: Files) -> str:
    source = files.get("textkit/slug.py", b"").decode()
    if "raise SyntaxError" in source or "def slugify" not in source:
        return "broken"
    if ".strip(SEPARATOR)" in source:
        return "correct"
    if '"--"' in source or "SEPARATOR * 2" in source:
        return "collapse"
    return "baseline"


def slug_tests(files: Files, paths: list[str]) -> Outcomes:
    quality = slug_quality(files)
    out: Outcomes = {}
    if quality == "broken":
        return out
    if any(p.startswith("tests/test_slug.py") or p == "tests" for p in paths):
        for name in SLUG_PUBLIC:
            failing = name == "test_collapses_repeated_separators" and quality == "baseline"
            out[f"tests.test_slug::{name}"] = "failed" if failing else "passed"
    if any("heldout" in p for p in paths) and "tests/test_heldout_slug.py" in files:
        for name in SLUG_HELDOUT:
            if quality == "correct":
                outcome = "passed"
            elif quality == "collapse":
                outcome = "failed" if name in SLUG_EDGE_TESTS else "passed"
            else:
                outcome = "passed" if name in ("test_empty_string", "test_is_idempotent") else "failed"
            out[f"tests.test_heldout_slug::{name}"] = outcome
    return out


def slug_collection_errors(files: Files, paths: list[str]) -> list[str]:
    if slug_quality(files) != "broken":
        return []
    return [p.removesuffix(".py").replace("/", ".") for p in paths]


def slug_lint(files: Files) -> list[dict[str, object]]:
    source = files.get("textkit/slug.py", b"").decode()
    findings: list[dict[str, object]] = []
    if "\nimport re\n" in source and "re." not in source:
        findings.append({"code": "F401", "filename": "/workspace/textkit/slug.py", "message": "`re` imported but unused", "location": {"row": 5, "column": 8}})
    return findings


def slug_sandbox(**kw: object) -> FakeSandbox:
    sandbox = FakeSandbox(slug_tests, slug_lint, **kw)  # type: ignore[arg-type]
    sandbox.collection_errors = slug_collection_errors
    return sandbox


# --- oracle for the multi-turn top-words task ----------------------------------------------------------


def topwords_tests(files: Files, paths: list[str]) -> Outcomes:
    source = files.get("textkit/stats.py", b"").decode()
    out: Outcomes = {}
    if "tests/test_stats.py" in paths:
        out.update({"tests.test_stats::test_words_are_lowercased": "passed", "tests.test_stats::test_word_counts": "passed", "tests.test_stats::test_empty_text": "passed"})
    if "tests/test_heldout_top_words.py" in paths and "def top_words" in source:
        out["tests.test_heldout_top_words::test_most_frequent_first"] = "passed"
        out["tests.test_heldout_top_words::test_ties_are_broken_alphabetically"] = "passed" if "item[0]" in source else "failed"
    if "tests/test_heldout_top_words_stopwords.py" in paths and "stopwords" in source:
        out["tests.test_heldout_top_words_stopwords::test_stopwords_are_excluded"] = "passed"
        out["tests.test_heldout_top_words_stopwords::test_stopwords_are_case_insensitive"] = "passed" if ".lower() for word in stopwords" in source else "failed"
    return out


def topwords_sandbox() -> FakeSandbox:
    sandbox = FakeSandbox(topwords_tests)
    sandbox.collection_errors = lambda files, paths: [
        p.removesuffix(".py").replace("/", ".")
        for p in paths
        if ("heldout_top_words.py" in p and "def top_words" not in files["textkit/stats.py"].decode())
        or ("stopwords" in p and "stopwords" not in files["textkit/stats.py"].decode())
    ]
    return sandbox
