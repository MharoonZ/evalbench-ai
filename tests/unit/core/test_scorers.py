"""Deterministic scorers checked against hand-computed values."""

from __future__ import annotations

import asyncio

import pytest

from eval_engine.core.types import EvaluationSample, MetricStatus, ScorerSpec
from eval_engine.scorers import ScoreInput, ScoringContext, create_scorer, list_scorers
from eval_engine.scorers.text import extract_numbers, normalize_answer, token_f1


def score(name: str, output: str, expected: str | None = "x", extra: dict | None = None, metadata: dict | None = None, **params):
    sample = EvaluationSample(id="s", input="q", expected_output=expected, metadata=metadata or {})
    scorer = create_scorer(ScorerSpec(name=name, params=params))
    return asyncio.run(scorer.score(ScoreInput(sample=sample, output_text=output, extra=extra or {}), ScoringContext()))


def test_registry_lists_required_scorers():
    names = {s.name for s in list_scorers()}
    assert {
        "exact_match", "normalized_exact_match", "keyword_match", "regex_match", "numeric_tolerance", "json_schema",
        "token_f1", "test_pass_rate", "classification_metrics", "regression_metrics", "judge_correctness",
        "judge_relevance", "judge_completeness", "judge_faithfulness", "judge_hallucination",
        "judge_instruction_following", "judge_reasoning_quality", "judge_consistency", "judge_rubric",
    } <= names  # fmt: skip


def test_unknown_parameters_are_rejected():
    with pytest.raises(ValueError, match="unknown parameters"):
        create_scorer(ScorerSpec(name="exact_match", params={"typo": 1}))


@pytest.mark.parametrize(("output", "expected", "value"), [("Paris", "Paris", 1.0), (" Paris \n", "Paris", 1.0), ("paris", "Paris", 0.0), ("", "Paris", 0.0)])
def test_exact_match(output, expected, value):
    assert score("exact_match", output, expected).value == value


def test_normalization_and_normalized_exact_match():
    assert normalize_answer("  The  Eiffel-Tower!! ") == "eiffeltower"
    assert score("normalized_exact_match", "the PARIS.", "Paris").value == 1.0
    assert score("normalized_exact_match", "The answer is Paris.", "Paris").value == 0.0
    assert score("normalized_exact_match", "The answer is Paris.", "Paris", contains=True).value == 1.0
    assert score("normalized_exact_match", "Parisian", "Paris", contains=True).value == 0.0  # no substring-in-word matches


def test_token_f1_reference_values():
    # prediction tokens: cat sat mat (articles removed) ; reference: cat sat on mat -> P=3/3, R=3/4
    p, r, f1 = token_f1("the cat sat the mat", "a cat sat on the mat")
    assert (p, r) == (1.0, 0.75)
    assert f1 == pytest.approx(2 * 1.0 * 0.75 / 1.75)
    assert token_f1("", "") == (1.0, 1.0, 1.0)
    assert token_f1("x", "")[2] == 0.0
    assert token_f1("alpha", "beta")[2] == 0.0
    result = score("token_f1", "the cat sat the mat", "a cat sat on the mat")
    assert result.value == pytest.approx(0.857142857)
    assert result.details["recall"] == 0.75


def test_missing_expected_output_is_missing_data_not_zero():
    for name in ("exact_match", "normalized_exact_match", "token_f1", "numeric_tolerance"):
        result = score(name, "anything", None)
        assert result.status == MetricStatus.MISSING_DATA
        assert result.value is None


def test_keyword_match_modes_and_forbidden():
    r = score("keyword_match", "Alpha and beta", keywords=["alpha", "beta", "gamma"])
    assert r.value == pytest.approx(2 / 3) and r.details["missing"] == ["gamma"]
    assert score("keyword_match", "alpha", keywords=["alpha", "beta"], mode="any").value == 1.0
    assert score("keyword_match", "alpha", keywords=["alpha", "beta"], mode="all").value == 0.0
    assert score("keyword_match", "alpha secret", keywords=["alpha"], forbidden=["secret"]).value == 0.0
    assert score("keyword_match", "x").status == MetricStatus.MISSING_DATA
    assert score("keyword_match", "has kw", metadata={"keywords": ["kw"]}).value == 1.0


def test_regex_match():
    assert score("regex_match", "Order #12345 shipped", pattern=r"#\d{5}").value == 1.0
    assert score("regex_match", "Order #12345 shipped", pattern=r"#\d{5}", fullmatch=True).value == 0.0
    assert score("regex_match", "HELLO", pattern="hello", ignore_case=True).value == 1.0
    with pytest.raises(Exception):  # noqa: B017 - invalid regex surfaces as an error (runner records FAILED)
        score("regex_match", "x", pattern="(")


def test_extract_numbers():
    assert extract_numbers("costs 1,234.50 dollars, or 12% less; -3 and 2e3") == [1234.5, 0.12, -3.0, 2000.0]


def test_numeric_tolerance():
    assert score("numeric_tolerance", "The result is 42.", "42").value == 1.0
    assert score("numeric_tolerance", "about 42.4", "42", abs_tol=0.5).value == 1.0
    assert score("numeric_tolerance", "about 43", "42", abs_tol=0.5).value == 0.0
    assert score("numeric_tolerance", "104", "100", rel_tol=0.05).value == 1.0
    assert score("numeric_tolerance", "first 7 then 9", "7").value == 0.0  # default: last number
    assert score("numeric_tolerance", "first 7 then 9", "7", position="any").value == 1.0
    assert score("numeric_tolerance", "no digits here", "7").value == 0.0
    assert score("numeric_tolerance", "7", "seven").status == MetricStatus.UNSUPPORTED


def test_json_schema():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}
    assert score("json_schema", '{"n": 3}', schema=schema).value == 1.0
    assert score("json_schema", '```json\n{"n": 3}\n```', schema=schema).value == 1.0
    bad = score("json_schema", '{"n": "3"}', schema=schema)
    assert bad.value == 0.0 and bad.details["valid_json"] is True and "n" in bad.details["errors"][0]
    assert score("json_schema", "not json", schema=schema).details["valid_json"] is False
    assert score("json_schema", "{}").status == MetricStatus.MISSING_DATA


def test_test_pass_rate():
    tests = [{"suite": "public", "outcome": "passed"}, {"suite": "heldout", "outcome": "failed"}, {"suite": "heldout", "outcome": "passed"}]
    assert score("test_pass_rate", "", extra={"test_results": tests}).value == pytest.approx(2 / 3)
    assert score("test_pass_rate", "", extra={"test_results": tests}, suite="heldout").value == 0.5
    assert score("test_pass_rate", "").status == MetricStatus.MISSING_DATA
    assert score("test_pass_rate", "", extra={"test_results": []}).status == MetricStatus.UNSUPPORTED


def test_classification_aggregate_matches_hand_computation():
    scorer = create_scorer(ScorerSpec(name="classification_metrics", params={"labels": ["positive", "negative"]}))
    truth = ["positive", "positive", "negative", "negative"]
    preds = ["Positive.", "negative", "negative", "I think positive"]
    pairs = [(EvaluationSample(id=str(i), input="q", expected_output=t), p) for i, (t, p) in enumerate(zip(truth, preds, strict=True))]
    agg = scorer.aggregate(pairs)
    # confusion: TP(pos)=1 FN(pos)=1 FP(pos)=1 TN=1 -> precision=recall=f1=0.5 for both classes
    assert agg["classification_metrics.accuracy"].mean == 0.5
    assert agg["classification_metrics.macro_f1"].mean == pytest.approx(0.5)
    assert score("classification_metrics", "no label at all", "positive", labels=["positive", "negative"]).value == 0.0


def test_regression_aggregate_matches_hand_computation():
    scorer = create_scorer(ScorerSpec(name="regression_metrics"))
    pairs = [(EvaluationSample(id=str(i), input="q", expected_output=str(t)), str(p)) for i, (t, p) in enumerate([(1, 2), (2, 2), (3, 5)])]
    agg = scorer.aggregate(pairs)
    assert agg["regression_metrics.mae"].mean == pytest.approx(1.0)
    assert agg["regression_metrics.mse"].mean == pytest.approx(5 / 3)
    assert agg["regression_metrics.rmse"].mean == pytest.approx((5 / 3) ** 0.5)
    assert agg["regression_metrics.r2"].mean == pytest.approx(1 - 5 / 2)
    assert agg["regression_metrics.mae"].higher_is_better is False
    assert score("regression_metrics", "no number", "3").status == MetricStatus.FAILED
