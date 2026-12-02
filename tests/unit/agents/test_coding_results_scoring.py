from __future__ import annotations

import pytest
from _coding_fakes import junit_xml

from eval_engine.agents.patching import DiffStats
from eval_engine.agents.results import (
    AttemptScores,
    Finding,
    JUnitParseError,
    ScoreValue,
    StaticAnalysis,
    SuiteResult,
    TestCase,
    build_static,
    build_suite,
    new_findings,
    parse_junit,
    parse_ruff_json,
)
from eval_engine.agents.sandbox import CommandResult, ResourceLimits, ResourceUsage
from eval_engine.agents.scoring import (
    check_constraints,
    functional_correctness,
    instruction_following,
    maintainability,
    overall,
    regression_free,
    resource_efficiency,
    scope,
    task_completion,
    unexecuted_scores,
)
from eval_engine.agents.spec import Constraint, ScoreWeights

PYTEST_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="1" failures="1" skipped="1" tests="5" time="0.05">
<testcase classname="tests.test_m" name="test_ok" time="0.002" />
<testcase classname="tests.test_m" name="test_param[a-1]" time="0.001" />
<testcase classname="tests.test_m" name="test_bad" time="0.003"><failure message="assert 1 == 2">tests/test_m.py:3: AssertionError</failure></testcase>
<testcase classname="tests.test_m" name="test_skip" time="0.000"><skipped type="pytest.skip" message="later">reason</skipped></testcase>
<testcase classname="" name="tests.test_broken" time="0.000"><error message="collection failure">ImportError: nope</error></testcase>
</testsuite></testsuites>"""


def cmd(exit_code: int | None, **kw: object) -> CommandResult:
    return CommandResult(name="t", argv=["python", "-m", "pytest"], exit_code=exit_code, duration_s=0.5, **kw)  # type: ignore[arg-type]


def test_parse_junit_outcomes_names_and_durations():
    cases = parse_junit(PYTEST_XML)
    assert [(c.name, c.outcome) for c in cases] == [
        ("tests.test_m::test_ok", "passed"),
        ("tests.test_m::test_param[a-1]", "passed"),
        ("tests.test_m::test_bad", "failed"),
        ("tests.test_m::test_skip", "skipped"),
        ("tests.test_broken", "error"),
    ]
    assert cases[0].duration_ms == pytest.approx(2.0)
    assert "assert 1 == 2" in (cases[2].message or "")
    assert [c.is_collection_error for c in cases] == [False, False, False, False, True]


@pytest.mark.parametrize(
    "xml",
    [
        "not xml",
        "<html></html>",
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]><testsuites>&lol;</testsuites>',
        "<testsuites>" + "x" * 2_100_000 + "</testsuites>",
    ],
)
def test_parse_junit_rejects_hostile_or_broken_reports(xml):
    with pytest.raises(JUnitParseError):
        parse_junit(xml)


def test_duplicate_test_names_stay_unique():
    xml = '<testsuite><testcase classname="a" name="t"/><testcase classname="a" name="t"/></testsuite>'
    assert [c.name for c in parse_junit(xml)] == ["a::t", "a::t#2"]


def test_build_suite_cross_checks_exit_code_against_report():
    all_pass = junit_xml({"m::a": "passed", "m::b": "passed"})
    one_fail = junit_xml({"m::a": "passed", "m::b": "failed"})
    ok = build_suite("public", cmd(0), all_pass)
    assert (ok.status, ok.passed, ok.failed, ok.trusted) == ("ok", 2, 0, True)
    failed = build_suite("public", cmd(1), one_fail)
    assert (failed.status, failed.passed, failed.failed) == ("failed", 1, 1)
    # a forged "everything passed" report next to a failing exit code is not believed, and vice versa
    forged = build_suite("heldout", cmd(1), all_pass)
    assert (forged.status, forged.trusted) == ("inconsistent", False)
    assert build_suite("heldout", cmd(0), one_fail).status == "inconsistent"
    assert build_suite("heldout", cmd(0), None).status == "inconsistent"
    assert build_suite("heldout", cmd(0), "<broken").status == "inconsistent"


def test_build_suite_other_states():
    assert build_suite("s", None, None).status == "not_run"
    assert build_suite("s", CommandResult(name="t", argv=["x"], skipped_reason="killed earlier"), None).status == "not_run"
    timed_out = build_suite("s", cmd(None, timed_out=True), None)
    assert (timed_out.status, timed_out.timed_out) == ("killed", True)
    assert build_suite("s", cmd(137), None).status == "killed"
    assert build_suite("s", cmd(5), junit_xml({})).status == "no_tests"
    assert build_suite("s", cmd(0), junit_xml({"m::a": "skipped"})).status == "no_tests"
    assert build_suite("s", cmd(3), None).status == "error"
    assert build_suite("s", cmd(4), None).trusted is False
    collection = build_suite("s", cmd(2), junit_xml({}, ["tests.test_x"]))
    assert collection.status == "failed" and collection.has_collection_errors and collection.errors == 1


def test_ruff_parsing_and_new_findings_multiset():
    raw = '[{"code": "F401", "filename": "/workspace/pkg/m.py", "message": "`os` imported but unused", "location": {"row": 3, "column": 8}}, {"code": null, "filename": "/workspace/x.py", "message": "SyntaxError", "location": {"row": 1, "column": 1}}]'
    findings = parse_ruff_json(raw)
    assert [(f.path, f.code, f.line) for f in findings] == [("pkg/m.py", "F401", 3), ("x.py", "syntax-error", 1)]
    assert parse_ruff_json("") == []
    for bad in ("{", '{"a": 1}', "[1]"):
        with pytest.raises(ValueError):
            parse_ruff_json(bad)
    f = Finding(path="a.py", code="E1", message="m", line=1)
    moved = Finding(path="a.py", code="E1", message="m", line=99)
    other = Finding(path="a.py", code="E2", message="n", line=5)
    assert new_findings([f], [moved]) == []  # the same finding on a shifted line is not new
    assert new_findings([f], [moved, moved, other]) == [moved, other]  # a second occurrence is
    assert new_findings([], []) == []


def test_build_static_states():
    ok_cmd = CommandResult(name="static", argv=["ruff"], exit_code=0)
    baseline = build_static(ok_cmd, "[]")
    assert baseline.available and baseline.count == 0 and baseline.baseline_count is None
    candidate = build_static(ok_cmd, '[{"code": "F401", "filename": "/workspace/a.py", "message": "unused", "location": {"row": 1}}]', baseline)
    assert (candidate.count, candidate.baseline_count, len(candidate.new_findings)) == (1, 0, 1)
    assert build_static(None, None).available is False
    assert "no static analysis report" in (build_static(ok_cmd, None).reason or "")
    assert "not valid JSON" in (build_static(ok_cmd, "{").reason or "")
    assert build_static(CommandResult(name="static", argv=["ruff"], skipped_reason="killed"), None).reason == "killed"


# ------------------------------------------------------------------------------------- scoring


def suite(status: str, outcomes: dict[str, str], *, collection: bool = False) -> SuiteResult:
    tests = [TestCase(name=n, outcome=o) for n, o in outcomes.items()]  # type: ignore[arg-type]
    if collection:
        tests.append(TestCase(name="tests.test_x", outcome="error", is_collection_error=True))
    return SuiteResult(suite="s", status=status, tests=tests, trusted=status in ("ok", "failed", "killed"), reason=None if status in ("ok", "failed") else f"{status} reason")  # type: ignore[arg-type]


def test_functional_correctness_is_heldout_pass_rate():
    heldout = suite("failed", {"a": "passed", "b": "passed", "c": "failed", "d": "error"})
    score = functional_correctness(heldout, None)
    assert score.value == pytest.approx(0.5)
    assert score.details == {"passed": 2, "expected": 4, "status": "failed"}
    assert functional_correctness(suite("ok", {"a": "passed"}), None).value == 1.0


def test_functional_correctness_counts_tests_the_candidate_made_disappear():
    baseline = suite("failed", {"a": "failed", "b": "failed", "c": "passed", "d": "passed"})
    heldout = suite("failed", {"a": "passed"}, collection=True)  # the other three no longer collect
    assert functional_correctness(heldout, baseline).value == pytest.approx(0.25)
    nothing = suite("failed", {}, collection=True)
    assert functional_correctness(nothing, None).value == 0.0  # measured failure, not "missing"
    assert functional_correctness(suite("ok", {"a": "passed", "s": "skipped"}), None).details["expected"] == 1


def test_functional_correctness_missing_data_is_none_with_reason():
    for status in ("not_run", "inconsistent", "error", "no_tests"):
        score = functional_correctness(suite(status, {}), None)
        assert score.value is None and status in (score.reason or "")
    killed = functional_correctness(suite("killed", {}), suite("failed", {"a": "failed", "b": "failed"}))
    assert killed.value == 0.0 and killed.details["expected"] == 2


def test_regression_free_formula_and_missing_cases():
    baseline = suite("failed", {"a": "passed", "b": "passed", "c": "passed", "d": "passed", "new": "failed"})
    candidate = suite("failed", {"a": "passed", "b": "failed", "c": "error", "new": "passed"})  # d disappeared
    score = regression_free(candidate, baseline)
    assert score.value == pytest.approx(1 - 3 / 4)
    assert score.details["regressed"] == ["b", "c", "d"]
    assert regression_free(suite("ok", {"a": "passed"}), suite("ok", {"a": "passed"})).value == 1.0
    assert regression_free(candidate, None).value is None
    assert regression_free(candidate, suite("failed", {"x": "failed"})).reason == "no public test passed on the unpatched baseline"
    assert regression_free(suite("inconsistent", {}), baseline).value is None
    assert regression_free(suite("killed", {}), baseline).value == 0.0


def test_task_completion():
    one, none = ScoreValue(value=1.0), ScoreValue.missing("x")
    assert task_completion(one, one).value == 1.0
    assert task_completion(one, none).value == 1.0  # nothing to regress against
    assert task_completion(one, ScoreValue(value=0.9)).value == 0.0
    assert task_completion(ScoreValue(value=0.99), one).value == 0.0
    assert task_completion(none, one).value is None


def test_maintainability_formula():
    clean = StaticAnalysis(available=True, count=0, baseline_count=0)
    assert maintainability(clean, DiffStats(insertions=10, deletions=5), 60).value == pytest.approx(1.0)
    two_new = StaticAnalysis(available=True, count=2, baseline_count=0, new_findings=[Finding(path="a", code="F", message="m")] * 2)
    score = maintainability(two_new, DiffStats(insertions=100, deletions=20), 60)
    assert score.value == pytest.approx(0.6 * (1 / 3) + 0.4 * (60 / 120))
    assert score.details["new_findings"] == 2 and score.details["changed_lines"] == 120
    assert maintainability(StaticAnalysis(available=False, reason="disabled"), DiffStats(), 60).value is None
    assert maintainability(StaticAnalysis(available=True, count=0), DiffStats(), 60).value is None  # no baseline


def test_scope_formula():
    score = scope(["pkg/a.py", "pkg/b.py", "README.md", "setup.py"], ["pkg/"])
    assert score.value == pytest.approx(0.5) and score.details["out_of_scope"] == ["README.md", "setup.py"]
    assert scope(["pkg/a.py"], ["pkg/a.py"]).value == 1.0
    assert scope(["a.py"], []).value is None
    assert scope([], ["pkg/"]).value is None


def test_constraints_and_instruction_following():
    before = {"a.py": b"x = 1\n", "b.py": b"y = 1\n"}
    after = {"a.py": b"x = 1\nimport requests\n", "b.py": b"y = 2\n", "c.py": b"new\n"}
    from eval_engine.agents.patching import diff_stats

    constraints = [
        Constraint(description="free text"),
        Constraint.model_validate({"description": "few files", "check": {"type": "max_changed_files", "value": 2}}),
        Constraint.model_validate({"description": "small", "check": {"type": "max_changed_lines", "value": 10}}),
        Constraint.model_validate({"description": "no requests", "check": {"type": "forbidden_pattern", "value": r"^import requests"}}),
        Constraint.model_validate({"description": "must set y", "check": {"type": "required_pattern", "value": r"y = 2"}}),
        Constraint.model_validate({"description": "no new files", "check": {"type": "no_new_files"}}),
        Constraint.model_validate({"description": "hands off b", "check": {"type": "forbidden_paths", "value": ["b.py"]}}),
    ]
    results = check_constraints(constraints, before, after, diff_stats(before, after), protected_intact=True)
    assert [r["satisfied"] for r in results] == [True, None, False, True, False, True, False, False]
    assert results[2]["observed"] == 3 and results[6]["observed"] == ["c.py"]
    score = instruction_following(results)
    assert score.value == pytest.approx(3 / 7)
    assert score.details == {"satisfied": 3, "checked": 7, "not_checked": 1}
    assert instruction_following([{"satisfied": None}]).value is None
    violated = check_constraints([], before, before, diff_stats(before, before), protected_intact=False)
    assert instruction_following(violated).value == 0.0


def test_resource_efficiency_formula():
    limits = ResourceLimits(timeout_s=100, memory_mb=100)
    usage = ResourceUsage(wall_time_s=25, peak_memory_bytes=40 * 1024 * 1024)
    assert resource_efficiency(usage, limits).value == pytest.approx(0.6)  # 1 - max(0.25, 0.40)
    assert resource_efficiency(ResourceUsage(wall_time_s=25, notes=["no peak"]), limits).value == pytest.approx(0.75)
    assert resource_efficiency(ResourceUsage(wall_time_s=500), limits).value == 0.0
    missing = resource_efficiency(ResourceUsage(notes=["container was killed"]), limits)
    assert missing.value is None and "container was killed" in (missing.reason or "")


def test_overall_is_weighted_mean_over_available_components():
    scores = AttemptScores(
        functional_correctness=ScoreValue(value=0.5),
        regression_free=ScoreValue(value=1.0),
        task_completion=ScoreValue(value=0.0),
        maintainability=ScoreValue.missing("no ruff"),
        scope=ScoreValue(value=1.0),
        instruction_following=ScoreValue(value=1.0),
        resource_efficiency=ScoreValue.missing("not measured"),
    )
    result = overall(scores, ScoreWeights())
    expected = (0.40 * 0.5 + 0.20 * 1.0 + 0.10 * 0.0 + 0.05 * 1.0 + 0.10 * 1.0) / (0.40 + 0.20 + 0.10 + 0.05 + 0.10)
    assert result.value == pytest.approx(expected)
    assert result.details["missing_components"] == ["maintainability", "resource_efficiency"]
    assert sum(result.details["weights_used"].values()) == pytest.approx(1.0)
    scores.functional_correctness = ScoreValue.missing("suite did not run")
    assert overall(scores, ScoreWeights()).value is None


def test_unexecuted_scores_are_none_never_zero():
    scores = unexecuted_scores("patch rejected")
    assert all(v is None for v in scores.values().values())
    assert scores.overall.reason == "patch rejected"
    with_constraints = unexecuted_scores("integrity", [{"satisfied": False}])
    assert with_constraints.instruction_following.value == 0.0 and with_constraints.overall.value is None
