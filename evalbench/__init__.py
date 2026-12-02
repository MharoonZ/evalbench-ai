"""EvalBench AI Python SDK.

The SDK is a thin, stable facade over :mod:`eval_engine`. It needs neither the API server nor a database.
"""

from eval_engine.core.types import (
    Dataset,
    EvaluationSample,
    EvaluationTask,
    JudgeConfig,
    MetricResult,
    ModelConfig,
    RunResult,
    RunSpec,
    ScorerSpec,
)
from eval_engine.datasets import load_dataset, validate_samples
from eval_engine.providers import ModelProvider, create_provider, list_providers, register_provider
from eval_engine.reporting import check_regressions, compare_models, compare_runs, render_report
from eval_engine.scorers import ScoreInput, Scorer, ScoringContext, list_scorers, register_scorer
from evalbench.config import ConfigError
from evalbench.sdk import evaluate, load_run, run_config

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "Dataset",
    "EvaluationSample",
    "EvaluationTask",
    "JudgeConfig",
    "MetricResult",
    "ModelConfig",
    "ModelProvider",
    "RunResult",
    "RunSpec",
    "ScoreInput",
    "Scorer",
    "ScorerSpec",
    "ScoringContext",
    "check_regressions",
    "compare_models",
    "compare_runs",
    "create_provider",
    "evaluate",
    "list_providers",
    "list_scorers",
    "load_dataset",
    "load_run",
    "register_provider",
    "register_scorer",
    "render_report",
    "run_config",
    "validate_samples",
]
