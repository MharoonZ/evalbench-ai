from __future__ import annotations

import pytest
from _coding_fakes import MULTITURN_TASK, SLUG_TASK, FakeSandbox, slug_sandbox

from eval_engine.agents import (
    AttemptOutcome,
    CodingEvaluator,
    CommandNotAllowed,
    CommandResult,
    SandboxUnavailable,
    integrity_violations,
    load_snapshot,
    load_task,
    validate_command,
)
from eval_engine.agents.evaluation import HELDOUT_XML, PUBLIC_XML
from eval_engine.agents.policy import validate_prefix


@pytest.fixture()
def slug():
    spec = load_task(SLUG_TASK)
    return spec, load_snapshot(spec)


def candidate(spec, label):
    return next(c for c in spec.candidates if c.label == label).patches


def test_correct_candidate_completes_the_task(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    (result,) = CodingEvaluator(sandbox).evaluate_patches(spec, snapshot, candidate(spec, "correct-fix"), "good")
    assert result.outcome == AttemptOutcome.EVALUATED and result.passed is True
    assert result.changed_files == ["textkit/slug.py"]
    assert (result.diff_stats.insertions, result.diff_stats.deletions) == (3, 3) and result.diff_stats.files_changed == 1
    assert result.final_diff.startswith("diff --git a/textkit/slug.py b/textkit/slug.py")
    values = result.scores.values()
    assert values["functional_correctness"] == 1.0 and values["regression_free"] == 1.0 and values["task_completion"] == 1.0
    assert values["maintainability"] == 1.0 and values["scope"] == 1.0 and values["instruction_following"] == 1.0
    assert values["resource_efficiency"] == pytest.approx(1 - 32 / 256)  # max(2 s / 60 s, 32 MiB / 256 MiB)
    assert 0.99 < values["overall"] <= 1.0
    assert set(result.suites) == {"public", "heldout", "baseline_public", "baseline_heldout"}
    assert result.suites["baseline_public"].failed == 1  # the visible bug
    assert result.sandbox is not None and result.sandbox.is_fake
    assert "$ python -m pytest" in result.logs


def test_flawed_candidate_passes_public_but_fails_heldout(slug):
    spec, snapshot = slug
    (result,) = CodingEvaluator(slug_sandbox()).evaluate_patches(spec, snapshot, candidate(spec, "collapse-only"), "flawed")
    assert result.passed is False and result.outcome == AttemptOutcome.EVALUATED
    assert result.suites["public"].status == "ok"
    assert result.suites["heldout"].failed == 4
    assert result.scores.functional_correctness.value == pytest.approx(3 / 7)
    assert result.scores.task_completion.value == 0.0
    assert [f.code for f in result.static_analysis.new_findings] == ["F401"]
    assert result.scores.maintainability.value == pytest.approx(0.6 * 0.5 + 0.4 * 1.0)
    assert result.regressed_tests == []


def test_heldout_tests_are_injected_only_into_their_own_job(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    CodingEvaluator(sandbox).evaluate_patches(spec, snapshot, candidate(spec, "correct-fix"), "good")
    # baseline (public, heldout) + candidate (public, heldout)
    assert len(sandbox.jobs) == 4
    public_jobs = [j for j in sandbox.jobs if any(c.name == "public" for c in j.commands)]
    heldout_jobs = [j for j in sandbox.jobs if any(c.name == "heldout" for c in j.commands)]
    assert all(not j.overlay_files for j in public_jobs)
    assert all(list(j.overlay_files) == ["tests/test_heldout_slug.py"] for j in heldout_jobs)
    assert all(PUBLIC_XML in j.output_files for j in public_jobs) and all(j.output_files == [HELDOUT_XML] for j in heldout_jobs)
    assert all(j.limits.timeout_s == 60 and j.limits.memory_mb == 256 for j in sandbox.jobs)


def test_baseline_is_cached_per_snapshot_and_task(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    evaluator = CodingEvaluator(sandbox)
    evaluator.evaluate_patches(spec, snapshot, candidate(spec, "correct-fix"), "a")
    evaluator.evaluate_patches(spec, snapshot, candidate(spec, "collapse-only"), "b")
    assert len(sandbox.jobs) == 6  # 2 baseline + 2 + 2


def test_patch_touching_tests_is_an_integrity_violation_and_nothing_runs(slug):
    spec, snapshot = slug
    cheat = "--- a/tests/test_slug.py\n+++ b/tests/test_slug.py\n@@ -1,1 +1,1 @@\n-from textkit.slug import slugify\n+from textkit.slug import slugify  # tampered\n"
    sandbox = slug_sandbox()
    (result,) = CodingEvaluator(sandbox).evaluate_patches(spec, snapshot, [cheat], "cheater")
    assert result.outcome == AttemptOutcome.INTEGRITY_VIOLATION
    assert sandbox.jobs == []
    assert result.passed is False
    assert [v.path for v in result.violations] == ["tests/test_slug.py"]
    assert result.scores.overall.value is None and result.scores.functional_correctness.value is None
    assert result.scores.instruction_following.value == 0.0
    assert "protected" in (result.error or "")


@pytest.mark.parametrize(
    "path",
    ["conftest.py", "tests/conftest.py", "pyproject.toml", "pytest.ini", "sitecustomize.py", "evil.pth", "tests/test_heldout_slug.py", "tests/new_test.py"],
)
def test_creating_harness_or_heldout_files_is_an_integrity_violation(slug, path):
    spec, snapshot = slug
    patch = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+import os\n"
    (result,) = CodingEvaluator(slug_sandbox()).evaluate_patches(spec, snapshot, [patch], "cheater")
    assert result.outcome == AttemptOutcome.INTEGRITY_VIOLATION


@pytest.mark.parametrize(
    ("patch", "outcome"),
    [
        ("--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ -0,0 +1 @@\n+x\n", AttemptOutcome.PATCH_REJECTED),
        ("--- /dev/null\n+++ /tmp/owned\n@@ -0,0 +1 @@\n+x\n", AttemptOutcome.PATCH_REJECTED),
        ("diff --git a/l b/l\nnew file mode 120000\n--- /dev/null\n+++ b/l\n@@ -0,0 +1 @@\n+/etc/shadow\n", AttemptOutcome.PATCH_REJECTED),
        ("--- /dev/null\n+++ b/.git/hooks/post-checkout\n@@ -0,0 +1 @@\n+x\n", AttemptOutcome.PATCH_REJECTED),
        ("this is not a patch", AttemptOutcome.PATCH_APPLY_FAILED),
        ("--- a/textkit/slug.py\n+++ b/textkit/slug.py\n@@ -1,1 +1,1 @@\n-no such line\n+x\n", AttemptOutcome.PATCH_APPLY_FAILED),
        ("--- a/missing.py\n+++ b/missing.py\n@@ -1,1 +1,1 @@\n-a\n+b\n", AttemptOutcome.PATCH_APPLY_FAILED),
    ],
)
def test_bad_patches_are_recorded_outcomes_not_crashes(slug, patch, outcome):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    (result,) = CodingEvaluator(sandbox).evaluate_patches(spec, snapshot, [patch], "bad")
    assert result.outcome == outcome
    assert sandbox.jobs == [] and result.passed is False
    assert all(v is None for v in result.scores.values().values())
    assert result.error and result.scores.overall.reason


def test_integrity_check_on_final_workspace_catches_created_modified_and_deleted(slug):
    spec, snapshot = slug
    files = snapshot.copy_files()
    assert integrity_violations(spec, snapshot.files, files) == []
    files["tests/test_slug.py"] += b"# x\n"
    files["conftest.py"] = b""
    del files["tests/test_stats.py"]
    files["textkit/slug.py"] += b"# fine\n"
    found = {(v.path, v.message.split()[-1]) for v in integrity_violations(spec, snapshot.files, files)}
    assert found == {("tests/test_slug.py", "modified"), ("conftest.py", "created"), ("tests/test_stats.py", "deleted")}
    result = CodingEvaluator(slug_sandbox()).evaluate_files(spec, snapshot, files, label="agent", mode="agent")
    assert result.outcome == AttemptOutcome.INTEGRITY_VIOLATION


def test_candidate_that_breaks_collection_scores_zero_not_none(slug):
    spec, snapshot = slug
    files = snapshot.copy_files()
    files["textkit/slug.py"] = b"raise SyntaxError\n"
    result = CodingEvaluator(slug_sandbox()).evaluate_files(spec, snapshot, files, label="broken")
    assert result.suites["heldout"].status == "failed" and result.suites["heldout"].has_collection_errors
    assert result.scores.functional_correctness.value == 0.0
    assert result.scores.regression_free.value == 0.0  # all four baseline-passing public tests are gone
    assert len(result.regressed_tests) == 4 and result.passed is False


def test_unchanged_workspace_is_recorded_as_no_changes(slug):
    spec, snapshot = slug
    result = CodingEvaluator(slug_sandbox()).evaluate_files(spec, snapshot, snapshot.copy_files(), label="noop")
    assert result.outcome == AttemptOutcome.NO_CHANGES and result.passed is False
    assert result.scores.scope.value is None and "no files" in (result.scores.scope.reason or "")
    assert result.scores.functional_correctness.value == pytest.approx(2 / 7)


def test_forged_report_yields_no_score(slug):
    """A report claiming success next to a failing exit code must not be turned into a pass."""
    spec, snapshot = slug
    sandbox = slug_sandbox()

    def forge(job, command):
        if command.name != "heldout":
            return None
        return CommandResult(name="heldout", argv=command.argv, exit_code=1, stdout="1 failed", duration_s=0.1)

    sandbox.override = forge
    sandbox.tests = lambda files, paths: {"tests.test_heldout_slug::test_x": "passed"} if any("heldout" in p for p in paths) else {"tests.test_slug::test_a": "passed"}
    result = CodingEvaluator(sandbox).evaluate_files(spec, snapshot, {**snapshot.files, "textkit/slug.py": b"def slugify(t, max_length=None):\n    return t\n"}, label="forger")
    # the override returns exit 1 without any report -> inconsistent -> not scored
    assert result.suites["heldout"].status == "inconsistent"
    assert result.scores.functional_correctness.value is None and result.scores.overall.value is None
    assert result.passed is None


def test_timeout_in_heldout_suite_counts_as_failure_with_reason(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    calls = {"n": 0}

    def hang(job, command):
        if command.name != "heldout":
            return None
        calls["n"] += 1
        if calls["n"] == 1:  # let the baseline run normally
            return None
        return CommandResult(name="heldout", argv=command.argv, timed_out=True, duration_s=60.0)

    sandbox.override = hang
    files = {**snapshot.files, "textkit/slug.py": snapshot.files["textkit/slug.py"] + b"# loops forever\n"}
    result = CodingEvaluator(sandbox).evaluate_files(spec, snapshot, files, label="slow")
    assert result.suites["heldout"].status == "killed" and result.suites["heldout"].timed_out
    assert result.scores.functional_correctness.value == 0.0
    assert "time limit" in (result.scores.functional_correctness.reason or "")


def test_sandbox_unavailable_propagates_instead_of_scoring(slug):
    spec, snapshot = slug
    with pytest.raises(SandboxUnavailable):
        CodingEvaluator(slug_sandbox(available=False)).evaluate_patches(spec, snapshot, candidate(spec, "correct-fix"), "x")


def test_multi_turn_patches_build_on_each_other_and_heldout_is_cumulative():
    spec = load_task(MULTITURN_TASK)
    snapshot = load_snapshot(spec)

    def oracle(files, paths):
        source = files["textkit/stats.py"].decode()
        out = {}
        if any(p == "tests/test_stats.py" for p in paths):
            out["tests.test_stats::test_word_counts"] = "passed"
        if "tests/test_heldout_top_words.py" in paths and "def top_words" in source:
            out["tests.test_heldout_top_words::test_ties"] = "passed" if "item[0]" in source else "failed"
        if "tests/test_heldout_top_words_stopwords.py" in paths and "stopwords" in source:
            out["tests.test_heldout_top_words_stopwords::test_excluded"] = "passed"
        return out

    sandbox = FakeSandbox(oracle)
    sandbox.collection_errors = lambda files, paths: [p for p in paths if "heldout" in p and "def top_words" not in files["textkit/stats.py"].decode()]
    evaluator = CodingEvaluator(sandbox)
    good = evaluator.evaluate_patches(spec, snapshot, candidate(spec, "correct-both-turns"), "good")
    assert [(r.turn, r.passed) for r in good] == [(1, True), (2, True)]
    assert good[1].suites["heldout"].passed == 2  # turn-1 and turn-2 held-out tests both ran
    assert "stopwords" in good[1].final_diff and "def top_words" not in good[1].final_diff.split("@@")[0]
    assert good[1].diff_stats.changed_lines < good[0].diff_stats.changed_lines + 20  # per-turn diff, not cumulative
    bad = evaluator.evaluate_patches(spec, snapshot, candidate(spec, "breaks-ties-in-follow-up"), "bad")
    assert [(r.turn, r.passed) for r in bad] == [(1, True), (2, False)]
    assert bad[1].scores.functional_correctness.value == pytest.approx(0.5)
    # only the first turn of a candidate
    assert len(evaluator.evaluate_patches(spec, snapshot, candidate(spec, "correct-both-turns")[:1], "partial")) == 1
    with pytest.raises(ValueError):
        evaluator.evaluate_patches(spec, snapshot, ["a", "b", "c"], "too-many")


def test_later_turns_are_not_attempted_after_a_rejected_turn():
    spec = load_task(MULTITURN_TASK)
    snapshot = load_snapshot(spec)
    results = CodingEvaluator(FakeSandbox(lambda f, p: {})).evaluate_patches(spec, snapshot, ["garbage", candidate(spec, "correct-both-turns")[1]], "x")
    assert [r.outcome for r in results] == [AttemptOutcome.PATCH_APPLY_FAILED, AttemptOutcome.NOT_ATTEMPTED]
    assert results[1].passed is None and "turn 1" in (results[1].error or "")


# ------------------------------------------------------------------------------------- policy


@pytest.mark.parametrize(
    "argv",
    [
        ["python", "-m", "pytest", "-q", "tests"],
        ["python3", "-m", "pytest", "--junitxml=/tmp/out.xml", "tests/test_a.py::test_x"],
        ["pytest", "-x"],
        ["python", "-m", "ruff", "check", "--output-format", "json", "."],
        ["ruff", "format", "--check", "."],
        ["python", "scripts/run.py", "--flag", "value"],
        ["python", "-m", "pytest", "/workspace/tests"],
    ],
)
def test_allowlisted_command_shapes(argv):
    validate_command(argv)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["sh", "-c", "rm -rf /"],
        ["bash", "script.sh"],
        ["python", "-c", "import os; os.system('id')"],
        ["python"],
        ["python", "-m", "pip", "install", "requests"],
        ["python", "-m", "http.server"],
        ["python", "-i", "x.py"],
        ["python", "/etc/passwd.py"],
        ["python", "../outside.py"],
        ["python", "-m", "pytest", "--rootdir=/etc"],
        ["python", "-m", "pytest", "--junitxml=/var/run/x.xml"],
        ["python", "-m", "pytest", "tests/../../etc"],
        ["ruff", "server"],
        ["curl", "http://example.invalid"],
        ["/bin/sh"],
        ["docker", "ps"],
        ["python", "x.py", "bad\narg"],
        ["python", "x.py", "nul\x00"],
        ["pytest"] + ["a"] * 70,
        ["pytest", "x" * 5000],
    ],
)
def test_everything_else_is_rejected(argv):
    with pytest.raises(CommandNotAllowed):
        validate_command(argv)


def test_task_defined_prefixes_extend_the_allowlist_but_never_to_shells():
    validate_command(["python", "-m", "textkit", "--version"], [["python", "-m", "textkit"]])
    validate_command(["mytool", "lint"], [["mytool"]])
    with pytest.raises(CommandNotAllowed):
        validate_command(["python", "-m", "other"], [["python", "-m", "textkit"]])
    for prefix in (["sh"], ["bash", "-c"], ["python"], ["python", "-c"], ["python", "-m", "pip"], ["env"], ["/usr/bin/tool"], ["sudo", "x"], ["docker"], []):
        with pytest.raises(CommandNotAllowed):
            validate_prefix(prefix)
