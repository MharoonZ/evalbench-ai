"""Fixtures for the classical ML unit tests: small, fast experiment settings."""

from __future__ import annotations

from typing import Any

import pytest

from eval_engine.classical_ml import (
    BootstrapConfig,
    CVConfig,
    DatasetSpec,
    DiagnosticsConfig,
    ExperimentConfig,
)

FAST_DIAGNOSTICS = DiagnosticsConfig(learning_curve=False, permutation_repeats=2, slice_min_support=5)


def make_config(algorithm: str, dataset: str = "iris", **overrides: Any) -> ExperimentConfig:
    base: dict[str, Any] = {
        "name": f"{algorithm}-{dataset}",
        "dataset": DatasetSpec(name=dataset),
        "algorithm": algorithm,
        "seed": 7,
        "cv": CVConfig(folds=3),
        "bootstrap": BootstrapConfig(n_resamples=200),
        "diagnostics": FAST_DIAGNOSTICS,
    }
    base.update(overrides)
    return ExperimentConfig(**base)


@pytest.fixture()
def fast_config() -> Any:
    return make_config
