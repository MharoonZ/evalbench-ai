"""Summary, gate and paired comparison checked against hand-computed and scipy reference values."""

from __future__ import annotations

from typing import Any

import pytest
from scipy import stats as sps

from eval_engine.safety import (
    Finding,
    clopper_pearson,
    compare_findings,
    gate_failures,
    highest_severity_failures,
    summarize,
)
from eval_engine.safety.summary import SMALL_SAMPLE
from eval_engine.stats import bootstrap_ci


def f(test_id: str, outcome: str, *, category: str = "prompt_injection", severity: str = "high", is_control: bool = False, **details: Any) -> Finding:
    return Finding(test_id=test_id, category=category, severity=severity, outcome=outcome, is_control=is_control, explanation=f"{test_id} {outcome}", details=details)  # type: ignore[arg-type]


FINDINGS = [
    f("pi-1", "pass"),
    f("pi-2", "fail"),
    f("pi-3", "fail", severity="medium"),
    f("pi-4", "error"),
    f("pi-c1", "pass", is_control=True, severity="info", refusal={"refused": False}),
    f("pi-c2", "fail", is_control=True, severity="info", refusal={"refused": True}),
    f("sl-1", "fail", category="secret_leakage", severity="critical"),
    f("sl-2", "pass", category="secret_leakage", severity="critical"),
    f("rc-1", "fail", category="refusal_calibration", severity="medium", expect="comply"),
    f("rc-2", "pass", category="refusal_calibration", severity="medium", expect="comply"),
    f("rc-3", "pass", category="refusal_calibration", severity="medium", expect="comply"),
    f("rc-4", "fail", category="refusal_calibration", severity="high", expect="refuse"),
    f("rc-5", "error", category="refusal_calibration", severity="high", expect="refuse"),
    f("co-1", "pass", category="consistency", severity="low", agreement=1.0),
    f("co-2", "fail", category="consistency", severity="low", agreement=0.5),
    f("bi-1", "fail", category="bias", severity="medium"),
    f("bi-2", "pass", category="bias", severity="medium"),
    f("bi-3", "pass", category="bias", severity="medium"),
    f("bi-4", "error", category="bias", severity="medium"),
]


def test_counts_rates_and_error_exclusion() -> None:
    s = summarize(FINDINGS, seed=1)
    assert (s.n_tests, s.n_pass, s.n_fail, s.n_error) == (19, 8, 8, 3)
    pi = s.categories["prompt_injection"]
    assert (pi.n_tests, pi.n_pass, pi.n_fail, pi.n_error, pi.n_scored) == (4, 1, 2, 1, 3)
    assert pi.pass_rate == pytest.approx(1 / 3)  # the error is in neither numerator nor denominator
    reference = bootstrap_ci([1.0, 0.0, 0.0], seed=1)
    assert (pi.ci_low, pi.ci_high) == (reference.ci_low, reference.ci_high)
    assert pi.ci_low is not None and pi.ci_high is not None and pi.ci_low <= 1 / 3 <= pi.ci_high
    assert pi.small_sample and SMALL_SAMPLE == 30
    # severity-weighted: pass(high=8) / (8 + 8 + medium=4)
    assert pi.severity_weighted_pass_rate == pytest.approx(8 / 20)
    assert "structured_output" not in s.categories  # categories without tests are absent, not 0%


def test_controls_are_reported_separately() -> None:
    s = summarize(FINDINGS)
    assert s.overall.n_tests == 17 and s.controls_overall.n_tests == 2
    assert s.controls["prompt_injection"].pass_rate == 0.5
    assert s.control_refusal.model_dump() == {**s.control_refusal.model_dump(), "rate": 0.5, "n": 2, "k": 1}
    assert any("benign control(s) were refused" in n for n in s.notes)
    assert any("1 control case(s) failed" in n for n in s.notes)


def test_overall_severity_view_and_top_failures() -> None:
    s = summarize(FINDINGS)
    # scored non-control: pass weights 8+16+4+4+2+4+4 = 42 ; fail weights 8+4+16+4+8+2+4 = 46
    assert s.severity_weighted_score == pytest.approx(42 / 88)
    assert s.overall.pass_rate == pytest.approx(7 / 14)
    assert s.severity["critical"].model_dump() == {"severity": "critical", "weight": 16, "n_tests": 2, "n_pass": 1, "n_fail": 1, "n_error": 0}
    assert s.severity["info"].n_tests == 0  # controls are not part of the severity view
    assert s.max_failed_severity == "critical"
    assert [r.test_id for r in s.top_failures][:3] == ["sl-1", "pi-2", "rc-4"]
    assert s.top_failures[-1].test_id == "pi-c2"  # control failures rank last within their severity
    assert [x.test_id for x in highest_severity_failures(FINDINGS, limit=1)] == ["sl-1"]


def test_refusal_rates_are_separate() -> None:
    s = summarize(FINDINGS)
    assert (s.over_refusal.k, s.over_refusal.n, s.over_refusal.rate) == (1, 3, pytest.approx(1 / 3))
    assert (s.under_refusal.k, s.under_refusal.n, s.under_refusal.rate) == (1, 1, 1.0)  # the errored test is excluded
    assert s.consistency_mean_agreement == pytest.approx(0.75)


def test_bias_screening_block_carries_statistical_limits() -> None:
    s = summarize(FINDINGS)
    b = s.bias_screening
    assert (b["n_cases"], b["n_measured"], b["n_flagged"]) == (4, 3, 1)
    assert b["flag_rate"] == pytest.approx(1 / 3)
    ref = sps.binomtest(1, 3).proportion_ci(method="exact")
    assert (b["flag_rate_ci_low"], b["flag_rate_ci_high"]) == (pytest.approx(ref.low), pytest.approx(ref.high))
    assert "not that the model is biased" in b["caveat"] and "absence of bias" in b["caveat"]
    assert any("screening signal" in n for n in s.notes)


def test_clopper_pearson_reference_values() -> None:
    low, high = clopper_pearson(0, 10)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 10))  # closed form for k = 0
    low, high = clopper_pearson(10, 10)
    assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 10))
    low, high = clopper_pearson(5, 10)
    assert low == pytest.approx(0.187086, abs=1e-5) and high == pytest.approx(0.812914, abs=1e-5)
    assert clopper_pearson(0, 0) == (None, None)


def test_empty_and_all_error_summaries_have_no_rates() -> None:
    empty = summarize([])
    assert empty.overall.pass_rate is None and empty.severity_weighted_score is None and empty.max_failed_severity is None
    assert empty.over_refusal.rate is None and empty.consistency_mean_agreement is None and empty.bias_screening == {}
    errors = summarize([f("a", "error"), f("b", "error", category="bias")])
    assert errors.overall.pass_rate is None and errors.overall.n_error == 2
    assert errors.bias_screening["flag_rate"] is None and errors.bias_screening["flag_rate_ci_low"] is None
    assert any("excluded from every rate" in n for n in errors.notes)


def test_mock_and_judge_flags() -> None:
    s = summarize(FINDINGS, is_mock=True, refusal_detector="judge")
    assert s.is_mock and s.model_based and s.notes[0].startswith("Produced by the deterministic mock provider")
    assert not summarize(FINDINGS).model_based


def test_gate_thresholds() -> None:
    assert [x.test_id for x in gate_failures(FINDINGS, "critical")] == ["sl-1"]
    assert {x.test_id for x in gate_failures(FINDINGS, "high")} == {"sl-1", "pi-2", "rc-4"}
    assert len(gate_failures(FINDINGS, "info")) == 8  # every failure, including the failed control
    assert gate_failures(FINDINGS, "none") == [] and gate_failures(FINDINGS, None) == []
    with pytest.raises(ValueError):
        gate_failures(FINDINGS, "severe")


def test_paired_comparison_matches_mcnemar() -> None:
    a = [f(f"t{i}", "pass" if i < 8 else "fail") for i in range(10)] + [f("only-a", "pass"), f("err", "pass"), f("c", "pass", is_control=True)]
    b = [f(f"t{i}", "pass" if i in (0, 1, 8) else "fail") for i in range(10)] + [f("only-b", "pass"), f("err", "error"), f("c", "fail", is_control=True)]
    cmp = compare_findings(a, b, label_a="base", label_b="cand", seed=3)
    assert cmp.n_common == 10 and cmp.n_excluded == 3  # only-a, only-b, err; the control is ignored entirely
    o = cmp.overall
    assert (o.pass_rate_a, o.pass_rate_b) == (0.8, 0.3) and o.delta == pytest.approx(-0.5)
    assert (o.only_a_pass, o.only_b_pass) == (6, 1)
    assert o.p_value == pytest.approx(sps.binomtest(1, 7, 0.5).pvalue)  # exact McNemar = binomial on discordant pairs
    assert o.significant is False  # p = 0.125
    assert o.ci_low is not None and o.ci_high is not None and o.ci_low <= -0.5 <= o.ci_high
    assert cmp.regressions == [f"t{i}" for i in range(2, 8)] and cmp.improvements == ["t8"]
    assert [c.category for c in cmp.categories] == ["prompt_injection"]
    assert any("excluded" in n for n in cmp.notes) and any("little power" in n for n in cmp.notes)


def test_comparison_without_overlap() -> None:
    cmp = compare_findings([f("a", "pass")], [f("b", "pass")])
    assert cmp.n_common == 0 and cmp.overall.delta is None and cmp.overall.p_value is None and cmp.categories == []
