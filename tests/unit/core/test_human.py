from __future__ import annotations

import pytest

from eval_engine.human import (
    DEFAULT_RUBRIC,
    AnnotationRecord,
    agreement_report,
    calibration_report,
    consensus,
    direction,
    flip_preference,
    position_bias,
    preference_record,
    presentation_order,
    to_canonical,
    to_displayed,
    validate_annotation,
    winner_to_canonical,
)
from eval_engine.stats import cohen_kappa, weighted_kappa


def ann(review, reviewer, pref=None, outcome="preference", a_first=True, **kw):
    return AnnotationRecord(review_id=review, reviewer=reviewer, preference=pref, outcome=outcome, a_shown_first=a_first, **kw)


def test_blind_orientation_round_trip():
    assert [flip_preference(p) for p in range(1, 9)] == [8, 7, 6, 5, 4, 3, 2, 1]
    for p in range(1, 9):
        for a_first in (True, False):
            assert to_displayed(to_canonical(p, a_first), a_first) == p
    assert to_canonical(1, True) == 1 and to_canonical(1, False) == 8, "'strongly prefer Response 1' means B when B was shown first"
    assert winner_to_canonical("1", True) == "A" and winner_to_canonical("1", False) == "B" and winner_to_canonical("tie", False) == "tie"
    with pytest.raises(ValueError):
        flip_preference(9)
    with pytest.raises(ValueError):
        winner_to_canonical("A", True)


def test_presentation_order_is_stable_balanced_and_reviewer_specific():
    orders = [presentation_order(f"item-{i}", "alice@example.com") for i in range(400)]
    assert orders == [presentation_order(f"item-{i}", "alice@example.com") for i in range(400)]
    assert 160 < sum(orders) < 240
    assert orders != [presentation_order(f"item-{i}", "bob@example.com") for i in range(400)]


def test_direction_and_consensus():
    assert direction("preference", 4) == "A" and direction("preference", 5) == "B" and direction("tie", None) == "tie"
    assert consensus([ann("r", "a", 2)], required=2).status == "pending"
    agreed = consensus([ann("r", "a", 2), ann("r", "b", 4)])
    assert agreed.status == "agreed" and agreed.direction == "A" and agreed.mean_preference == 3.0 and agreed.spread == 2
    assert consensus([ann("r", "a", 2), ann("r", "b", 7)]).status == "disagreement"
    assert consensus([ann("r", "a", 2), ann("r", "b", outcome="tie")]).status == "disagreement"
    assert consensus([ann("r", "a", outcome="tie"), ann("r", "b", outcome="tie")]).direction == "tie"


def test_annotation_validation_requires_evidence_based_rationales():
    full = {c["key"]: {"winner": "A", "rationale": "Response cites the correct figure."} for c in DEFAULT_RUBRIC}
    assert validate_annotation("preference", 2, full, "A is correct and complete; B is wrong.", DEFAULT_RUBRIC) == []
    problems = validate_annotation("preference", None, {}, "short", DEFAULT_RUBRIC)
    assert any("preference between 1 and 8" in p for p in problems) and any("overall rationale" in p for p in problems)
    assert any("'correctness' must be rated" in p for p in problems)
    weak = {**full, "correctness": {"winner": "A", "rationale": "ok"}}
    assert any("evidence-based rationale" in p for p in validate_annotation("preference", 2, weak, "long enough rationale here", DEFAULT_RUBRIC))
    assert validate_annotation("tie", None, {}, "Both answers are identical in content.", DEFAULT_RUBRIC) == []
    assert validate_annotation("tie", 3, {}, "Both answers are identical in content.", DEFAULT_RUBRIC) != []
    assert validate_annotation("maybe", None, {}, "x" * 30, DEFAULT_RUBRIC) != []
    assert any("unknown criterion" in p for p in validate_annotation("tie", None, {"nope": {"winner": "A"}}, "x" * 30, DEFAULT_RUBRIC))


def test_agreement_report_matches_direct_calculation():
    alice = [1, 2, 3, 6, 7, 8, 4, 5, 2, 7]
    bob = [2, 2, 5, 6, 8, 7, 3, 4, 1, 7]
    annotations = [ann(f"r{i}", "alice", p) for i, p in enumerate(alice)] + [ann(f"r{i}", "bob", p) for i, p in enumerate(bob)]
    annotations += [ann("r10", "alice", outcome="tie"), ann("r10", "bob", outcome="tie"), ann("r11", "alice", 2)]
    report = agreement_report(annotations)
    pair = report.pairs[0]
    da = ["A" if p <= 4 else "B" for p in alice] + ["tie"]
    db = ["A" if p <= 4 else "B" for p in bob] + ["tie"]
    assert pair.n_common == 11 and pair.n_ordinal == 10
    assert pair.percent_agreement_direction == pytest.approx(sum(x == y for x, y in zip(da, db, strict=True)) / 11)
    assert pair.cohen_kappa_direction == pytest.approx(cohen_kappa(da, db, labels=["A", "B", "tie", "insufficient_evidence", "invalid_comparison"]))
    assert pair.weighted_kappa_ordinal == pytest.approx(weighted_kappa(alice, bob, labels=list(range(1, 9))))
    assert pair.percent_agreement_exact == pytest.approx(3 / 10)
    assert report.krippendorff_alpha_ordinal is not None and 0.5 < report.krippendorff_alpha_ordinal < 1
    assert report.n_items == 12 and report.reviewers == ["alice", "bob"]
    solo = agreement_report([ann("r", "alice", 1)])
    assert solo.pairs == [] and solo.mean_cohen_kappa is None and "at least two reviewers" in solo.notes[0]


def test_position_bias_and_calibration():
    biased = [ann(f"r{i}", "a", 2, a_first=True) for i in range(10)] + [ann(f"x{i}", "a", 7, a_first=False) for i in range(10)]
    report = position_bias(biased)
    assert report.first_position_rate == 1.0 and report.p_value < 0.001
    balanced = [ann(f"r{i}", "a", 2, a_first=bool(i % 2)) for i in range(20)]
    assert position_bias(balanced).first_position_rate == 0.5
    assert position_bias([ann("r", "a", outcome="tie")]).first_position_rate is None
    gold = {"c1": 2, "c2": 7}
    rows = calibration_report([ann("c1", "alice", 1), ann("c2", "alice", 3), ann("c1", "bob", 2), ann("other", "bob", 8)], gold)
    alice, bob = rows
    assert (alice.n, alice.direction_accuracy, alice.mean_absolute_deviation) == (2, 0.5, 2.5)
    assert (bob.n, bob.direction_accuracy, bob.mean_absolute_deviation) == (1, 1.0, 0.0)


def test_preference_record():
    rec = preference_record(prompt="p", response_a="good", response_b="bad", final_direction="A", mean_preference=1.0, metadata={}, provenance={"x": 1})
    assert (rec["chosen"], rec["rejected"], rec["preference_strength"]) == ("good", "bad", 1.0)
    rec = preference_record(prompt="p", response_a="x", response_b="y", final_direction="B", mean_preference=5.0, metadata={}, provenance={})
    assert rec["chosen"] == "y" and rec["preference_strength"] == pytest.approx(0.5 / 3.5, abs=1e-4)
    assert preference_record(prompt="p", response_a="x", response_b="y", final_direction="tie", mean_preference=None, metadata={}, provenance={}) is None
