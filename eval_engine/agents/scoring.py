"""Scoring formulas for coding attempts (``formula_version = "coding-v1"``).

Every component is a number in [0, 1] (higher is better) or ``None`` together with the reason it could
not be measured. A missing measurement is never turned into 0: a zero always means "measured, and bad".

==========================  ==================================================================================
component                   formula
==========================  ==================================================================================
``functional_correctness``  ``passed_heldout / expected_heldout`` where ``expected_heldout`` is the union of
                            test ids collected for the candidate and for the unpatched baseline, minus tests
                            skipped for the candidate. A suite killed by the time/memory limit counts every
                            expected test as failed. ``None`` if the suite did not run, produced no tests, or
                            its report disagrees with its exit code.
``regression_free``         ``1 - regressed / baseline_passed`` over *public* tests; ``regressed`` are tests
                            that passed on the unpatched baseline and do not pass now (failed, errored or
                            disappeared). ``None`` if no public test passed on the baseline.
``task_completion``         ``1.0`` iff ``functional_correctness == 1`` and ``regression_free`` is 1 (or not
                            measurable because the task has no baseline-passing public tests); else ``0.0``.
                            ``None`` when functional correctness is unknown.
``maintainability``         ``0.6 * 1/(1 + new_findings) + 0.4 * min(1, line_budget / changed_lines)`` where
                            ``new_findings`` are static-analysis findings absent from the baseline and
                            ``changed_lines = insertions + deletions``. ``None`` without static analysis.
``scope``                   ``in_scope_files / changed_files`` against the task's ``expected_files`` patterns.
                            ``None`` if the task defines no expected scope or nothing changed.
``instruction_following``   ``satisfied / checked`` over machine-checkable constraints (protected paths intact
                            is always one of them). Free-text constraints are listed as not checked.
``resource_efficiency``     ``1 - max(wall_time / time_limit, peak_memory / memory_limit)`` clipped to [0, 1];
                            terms that were not measured are left out, ``None`` if neither was.
``overall``                 weighted mean of the available components with the task's weights renormalized
                            over them. ``None`` when ``functional_correctness`` is unavailable.
==========================  ==================================================================================
"""

from __future__ import annotations

import re
from typing import Any

from eval_engine.agents.patching import DiffStats, Files, added_lines, changed_paths, matches_any
from eval_engine.agents.results import (
    SCORE_NAMES,
    AttemptScores,
    BaselineResult,
    ScoreValue,
    StaticAnalysis,
    SuiteResult,
)
from eval_engine.agents.sandbox import ResourceLimits, ResourceUsage
from eval_engine.agents.spec import CodingTaskSpec, Constraint, ScoreWeights

STATIC_WEIGHT = 0.6
SIZE_WEIGHT = 0.4
_SCORABLE = ("ok", "failed", "killed")


def functional_correctness(heldout: SuiteResult, baseline_heldout: SuiteResult | None) -> ScoreValue:
    if heldout.status not in _SCORABLE:
        return ScoreValue.missing(f"held-out suite status is '{heldout.status}': {heldout.reason or 'no usable result'}")
    expected = set(heldout.collected_names)
    if baseline_heldout is not None:
        expected |= baseline_heldout.collected_names
    expected -= {t.name for t in heldout.tests if t.outcome == "skipped"}
    details: dict[str, Any] = {"passed": 0, "expected": len(expected), "status": heldout.status}
    if heldout.status == "killed":
        if not expected:
            return ScoreValue(value=0.0, reason=heldout.reason, details={**details, "note": "suite was killed before any test was known"})
        return ScoreValue(value=0.0, reason=heldout.reason, details=details)
    passed = len(heldout.passed_names & expected)
    details["passed"] = passed
    if not expected:
        if heldout.has_collection_errors:
            return ScoreValue(value=0.0, reason="held-out tests could not be collected with this change", details=details)
        return ScoreValue.missing("no held-out tests were collected", **details)
    return ScoreValue(value=passed / len(expected), details=details)


def regressed_tests(public: SuiteResult, baseline_public: SuiteResult) -> list[str]:
    """Public tests that passed on the unpatched baseline and do not pass for the candidate."""
    return sorted(baseline_public.passed_names - public.passed_names)


def regression_free(public: SuiteResult, baseline_public: SuiteResult | None) -> ScoreValue:
    if baseline_public is None or baseline_public.status not in ("ok", "failed"):
        status = baseline_public.status if baseline_public else "not_run"
        return ScoreValue.missing(f"no trustworthy baseline for the public tests (status '{status}')")
    baseline_passed = baseline_public.passed_names
    if not baseline_passed:
        return ScoreValue.missing("no public test passed on the unpatched baseline")
    if public.status not in _SCORABLE:
        return ScoreValue.missing(f"public suite status is '{public.status}': {public.reason or 'no usable result'}")
    regressed = sorted(baseline_passed) if public.status == "killed" else regressed_tests(public, baseline_public)
    return ScoreValue(
        value=1 - len(regressed) / len(baseline_passed),
        reason=public.reason if public.status == "killed" else None,
        details={"regressed": regressed, "baseline_passed": len(baseline_passed)},
    )


def task_completion(functional: ScoreValue, regression: ScoreValue) -> ScoreValue:
    if functional.value is None:
        return ScoreValue.missing("functional correctness is unknown")
    complete = functional.value == 1.0 and (regression.value is None or regression.value == 1.0)
    return ScoreValue(
        value=1.0 if complete else 0.0,
        details={"all_heldout_passed": functional.value == 1.0, "regressions_checked": regression.value is not None},
    )


def maintainability(static: StaticAnalysis, stats: DiffStats, line_budget: int) -> ScoreValue:
    if not static.available:
        return ScoreValue.missing(f"static analysis unavailable: {static.reason}")
    if static.baseline_count is None:
        return ScoreValue.missing("no static-analysis baseline to compare against")
    introduced = len(static.new_findings)
    static_part = 1 / (1 + introduced)
    changed = stats.changed_lines
    size_part = 1.0 if changed <= line_budget else line_budget / changed
    return ScoreValue(
        value=STATIC_WEIGHT * static_part + SIZE_WEIGHT * size_part,
        details={
            "new_findings": introduced,
            "static_component": static_part,
            "changed_lines": changed,
            "line_budget": line_budget,
            "size_component": size_part,
        },
    )


def scope(changed: list[str], expected_patterns: list[str]) -> ScoreValue:
    if not expected_patterns:
        return ScoreValue.missing("the task defines no expected scope (evaluation.expected_files)")
    if not changed:
        return ScoreValue.missing("no files were changed")
    outside = [p for p in changed if not matches_any(p, expected_patterns)]
    return ScoreValue(value=1 - len(outside) / len(changed), details={"out_of_scope": outside, "changed_files": len(changed)})


def check_constraints(
    constraints: list[Constraint], before: Files, after: Files, stats: DiffStats, *, protected_intact: bool
) -> list[dict[str, Any]]:
    """Evaluate every constraint; ``satisfied`` is ``None`` for free-text constraints nobody can check here."""
    changed = changed_paths(before, after)
    added = added_lines(before, after)
    results: list[dict[str, Any]] = [
        {"description": "Protected paths (tests and harness files) are not modified", "type": "protected_paths", "satisfied": protected_intact}
    ]
    for constraint in constraints:
        check = constraint.check
        entry: dict[str, Any] = {"description": constraint.description, "type": check.type if check else "free_text", "satisfied": None}
        if check is None:
            entry["note"] = "free-text constraint; not machine-checked"
        elif check.type == "max_changed_files":
            entry.update(satisfied=len(changed) <= int(check.value), observed=len(changed))  # type: ignore[arg-type]
        elif check.type == "max_changed_lines":
            entry.update(satisfied=stats.changed_lines <= int(check.value), observed=stats.changed_lines)  # type: ignore[arg-type]
        elif check.type == "no_new_files":
            new = [p for p in changed if p not in before]
            entry.update(satisfied=not new, observed=new)
        elif check.type == "forbidden_paths":
            hits = [p for p in changed if matches_any(p, list(check.value))]  # type: ignore[arg-type]
            entry.update(satisfied=not hits, observed=hits)
        else:
            pattern = re.compile(str(check.value))
            hits = [f"{path}: {line.strip()[:120]}" for path, lines in added.items() for line in lines if pattern.search(line)]
            if check.type == "forbidden_pattern":
                entry.update(satisfied=not hits, observed=hits[:10])
            else:
                entry.update(satisfied=bool(hits), observed=hits[:10])
        results.append(entry)
    return results


def instruction_following(constraint_results: list[dict[str, Any]]) -> ScoreValue:
    checked = [r for r in constraint_results if r["satisfied"] is not None]
    if not checked:
        return ScoreValue.missing("no machine-checkable constraints")
    satisfied = sum(1 for r in checked if r["satisfied"])
    return ScoreValue(
        value=satisfied / len(checked),
        details={"satisfied": satisfied, "checked": len(checked), "not_checked": len(constraint_results) - len(checked)},
    )


def resource_efficiency(usage: ResourceUsage, limits: ResourceLimits) -> ScoreValue:
    fractions: dict[str, float] = {}
    if usage.wall_time_s is not None:
        fractions["time_fraction"] = usage.wall_time_s / limits.timeout_s
    if usage.peak_memory_bytes is not None:
        fractions["memory_fraction"] = usage.peak_memory_bytes / (limits.memory_mb * 1024 * 1024)
    if not fractions:
        return ScoreValue.missing("resource usage was not measured: " + ("; ".join(usage.notes) or "no data"))
    value = min(1.0, max(0.0, 1 - max(fractions.values())))
    return ScoreValue(value=value, details={**fractions, "not_measured": usage.notes})


def overall(scores: AttemptScores, weights: ScoreWeights) -> ScoreValue:
    if scores.functional_correctness.value is None:
        return ScoreValue.missing("functional correctness is unavailable, so no overall score is reported")
    weight_map = weights.model_dump()
    used = {n: weight_map[n] for n in SCORE_NAMES if n != "overall" and getattr(scores, n).value is not None and weight_map[n] > 0}
    total = sum(used.values())
    if total <= 0:
        return ScoreValue.missing("all available components have zero weight")
    value = sum(getattr(scores, n).value * w for n, w in used.items()) / total
    missing = [n for n in SCORE_NAMES if n != "overall" and getattr(scores, n).value is None]
    return ScoreValue(value=value, details={"weights_used": {n: w / total for n, w in used.items()}, "missing_components": missing})


def score_attempt(
    spec: CodingTaskSpec,
    *,
    turn: int,
    public: SuiteResult,
    heldout: SuiteResult,
    baseline: BaselineResult | None,
    static: StaticAnalysis,
    stats: DiffStats,
    changed: list[str],
    constraint_results: list[dict[str, Any]],
    usage: ResourceUsage,
) -> AttemptScores:
    scores = AttemptScores()
    scores.functional_correctness = functional_correctness(heldout, baseline.heldout if baseline else None)
    scores.regression_free = regression_free(public, baseline.public if baseline else None)
    scores.task_completion = task_completion(scores.functional_correctness, scores.regression_free)
    scores.maintainability = maintainability(static, stats, spec.evaluation.diff_line_budget)
    scores.scope = scope(changed, spec.expected_files_for_turn(turn))
    scores.instruction_following = instruction_following(constraint_results)
    scores.resource_efficiency = resource_efficiency(usage, spec.limits)
    scores.overall = overall(scores, spec.evaluation.weights)
    return scores


def unexecuted_scores(reason: str, constraint_results: list[dict[str, Any]] | None = None) -> AttemptScores:
    """Scores for an attempt that never ran (rejected patch, integrity violation, agent failure)."""
    scores = AttemptScores()
    for name in SCORE_NAMES:
        setattr(scores, name, ScoreValue.missing(reason))
    if constraint_results is not None:
        scores.instruction_following = instruction_following(constraint_results)
    return scores
