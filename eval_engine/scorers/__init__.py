"""Pluggable scoring framework."""

from eval_engine.scorers import deterministic, judge  # noqa: F401  (registers built-in scorers)
from eval_engine.scorers.aggregation import composite_score, summarize_model, summarize_run
from eval_engine.scorers.base import (
    ScoreInput,
    Scorer,
    ScorerInfo,
    ScoringContext,
    UnknownScorerError,
    create_scorer,
    get_scorer_class,
    list_scorers,
    register_scorer,
)
from eval_engine.scorers.judge import (
    JudgeRunner,
    calibrate_judge,
    judge_agreement,
    position_bias_test,
    wrap_untrusted,
)

__all__ = [
    "JudgeRunner",
    "ScoreInput",
    "Scorer",
    "ScorerInfo",
    "ScoringContext",
    "UnknownScorerError",
    "calibrate_judge",
    "composite_score",
    "create_scorer",
    "get_scorer_class",
    "judge_agreement",
    "list_scorers",
    "position_bias_test",
    "register_scorer",
    "summarize_model",
    "summarize_run",
    "wrap_untrusted",
]
