"""Experiment configuration (pydantic) and the YAML loader used by ``evalbench ml train``.

One :class:`ExperimentConfig` describes a single model fit. A :class:`ExperimentGroupConfig` describes
several algorithms that share *the same* dataset, split, CV folds and seed, which is what makes paired
statistical comparisons between them valid; ``expand()`` turns it into individual experiment configs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

TaskType = Literal["classification", "regression", "clustering"]


class MLError(ValueError):
    """Base class for user-facing errors of the classical ML laboratory."""


class MLConfigError(MLError):
    """Invalid experiment configuration. ``errors`` lists one human-readable problem per entry."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


class MLUnavailableError(MLError):
    """A capability is missing on this host (e.g. PyTorch not installed, CUDA requested without a GPU)."""


class ExperimentCancelled(MLError):
    """Raised between phases when the caller's ``should_cancel`` callback returns true."""


class DatasetSpec(BaseModel):
    """Where the data comes from: a bundled dataset name, a CSV path, or an API artifact id."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(None, description="Bundled dataset (see `evalbench ml datasets`)")
    path: str | None = Field(None, description="CSV file; relative paths resolve against the config file")
    artifact_id: str | None = Field(
        None, description="Uploaded CSV artifact (resolved by the API layer only)"
    )
    target: str | None = Field(None, description="Target column of a CSV (omit for clustering)")
    task_type: TaskType | None = Field(None, description="Override the inferred task type of a CSV")
    drop_columns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> DatasetSpec:
        sources = [s for s in (self.name, self.path, self.artifact_id) if s]
        if len(sources) != 1:
            raise ValueError("dataset needs exactly one of `name`, `path` or `artifact_id`")
        return self


class SplitConfig(BaseModel):
    """Hold-out fractions, both expressed relative to the whole dataset."""

    model_config = ConfigDict(extra="forbid")

    test_size: float = Field(0.2, gt=0.0, le=0.5)
    val_size: float = Field(0.2, ge=0.0, le=0.5, description="0 disables the validation split")
    stratify: bool = Field(True, description="Stratify by class (classification only)")

    @model_validator(mode="after")
    def _leaves_training_data(self) -> SplitConfig:
        if self.test_size + self.val_size >= 0.9:
            raise ValueError("test_size + val_size must leave at least 10% of the data for training")
        return self


class CVConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folds: int = Field(5, ge=0, le=20, description="k for k-fold CV on the development set; 0 disables CV")

    @model_validator(mode="after")
    def _not_one(self) -> CVConfig:
        if self.folds == 1:
            raise ValueError("cv.folds must be 0 (disabled) or >= 2")
        return self


class SearchConfig(BaseModel):
    """Hyperparameter search. Candidates are scored on CV folds or the validation split, never on test."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["none", "grid", "random"] = "none"
    param_grid: dict[str, Any] = Field(
        default_factory=dict,
        description="name -> list of candidate values; for random search also {low, high, log?, type?}",
    )
    n_iter: int = Field(10, ge=1, le=200, description="Number of sampled candidates (random search)")
    strategy: Literal["cv", "validation"] = Field(
        "cv", description="Score candidates by CV or on the validation split"
    )
    scoring: str | None = Field(None, description="Defaults to the task's primary scoring")
    use_default_grid: bool = Field(
        False, description="Use the algorithm's built-in grid when param_grid is empty"
    )


class DiagnosticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_curve: bool = True
    learning_curve_points: int = Field(5, ge=2, le=10)
    learning_curve_folds: int = Field(3, ge=2, le=10)
    calibration_bins: int = Field(10, ge=2, le=50)
    permutation_importance: bool = True
    permutation_repeats: int = Field(5, ge=1, le=50)
    error_slices: bool = True
    slice_bins: int = Field(4, ge=2, le=10)
    slice_min_support: int = Field(10, ge=1)
    max_curve_points: int = Field(200, ge=10, le=1000)


class BootstrapConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_resamples: int = Field(1000, ge=0, le=20000, description="0 disables confidence intervals")
    confidence: float = Field(0.95, gt=0.5, lt=1.0)


class ExperimentConfig(BaseModel):
    """A single algorithm trained and evaluated on one dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    dataset: DatasetSpec
    algorithm: str
    params: dict[str, Any] = Field(default_factory=dict)
    search: SearchConfig = Field(default_factory=SearchConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    def checksum(self) -> str:
        """SHA-256 over the canonical JSON form; stored in the model sidecar and the manifest."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class AlgorithmSpec(BaseModel):
    """One member of an experiment group."""

    model_config = ConfigDict(extra="forbid")

    algorithm: str
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    search: SearchConfig = Field(default_factory=SearchConfig)


class ExperimentGroupConfig(BaseModel):
    """Several algorithms on the same dataset / split / folds / seed."""

    model_config = ConfigDict(extra="forbid")

    name: str = "ml-experiment"
    dataset: DatasetSpec
    seed: int = Field(0, ge=0, le=2**31 - 1)
    split: SplitConfig = Field(default_factory=SplitConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    experiments: list[AlgorithmSpec] = Field(..., min_length=1, max_length=20)

    def expand(self) -> list[ExperimentConfig]:
        seen: dict[str, int] = {}
        out: list[ExperimentConfig] = []
        for spec in self.experiments:
            base = spec.name or spec.algorithm
            seen[base] = seen.get(base, 0) + 1
            label = base if seen[base] == 1 else f"{base}-{seen[base]}"
            out.append(
                ExperimentConfig(
                    name=f"{self.name}/{label}",
                    dataset=self.dataset,
                    algorithm=spec.algorithm,
                    params=spec.params,
                    search=spec.search,
                    split=self.split,
                    cv=self.cv,
                    diagnostics=self.diagnostics,
                    bootstrap=self.bootstrap,
                    seed=self.seed,
                )
            )
        return out


def format_validation_error(exc: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()]


def parse_group_config(data: Any, *, base_dir: Path | None = None) -> ExperimentGroupConfig:
    """Validate a mapping as an experiment group.

    A file with a top-level ``algorithm`` key (single experiment) is accepted as a one-member group so
    both shapes work with the same command.
    """
    if not isinstance(data, dict):
        raise MLConfigError("experiment config must be a mapping")
    data = dict(data)
    if "algorithm" in data and "experiments" not in data:
        member = {k: data.pop(k) for k in ("algorithm", "params", "search") if k in data}
        data["experiments"] = [member]
    try:
        cfg = ExperimentGroupConfig.model_validate(data)
    except ValidationError as exc:
        raise MLConfigError("invalid ML experiment config", format_validation_error(exc)) from exc
    if cfg.dataset.path and base_dir is not None and not Path(cfg.dataset.path).is_absolute():
        cfg.dataset.path = str((base_dir / cfg.dataset.path).resolve())
    return cfg


def load_experiment_config(path: str | Path) -> ExperimentGroupConfig:
    """Load and validate a YAML experiment (group) config."""
    p = Path(path)
    if not p.exists():
        raise MLConfigError(f"config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise MLConfigError(f"{p}: invalid YAML: {exc}") from exc
    return parse_group_config(data, base_dir=p.parent)
