"""YAML evaluation configuration format for ``evalbench run``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval_engine.core.types import Budget, EvaluationTask, ModelConfig
from eval_engine.reporting.compare import RegressionThreshold


class ConfigError(ValueError):
    """Invalid configuration file. ``errors`` lists one human-readable problem per entry."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


class DatasetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    name: str | None = None
    expected_fingerprint: str | None = Field(None, description="Fail if the file content differs from this SHA-256")


class RegressionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str | None = Field(None, description="Run id of the baseline run")
    thresholds: list[RegressionThreshold] = Field(default_factory=list)


class RunConfigFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""
    seed: int = 0
    concurrency: int = Field(4, ge=1, le=256)
    max_sample_retries: int = Field(1, ge=0, le=5)
    sample_limit: int | None = Field(None, ge=1)
    budget: Budget = Field(default_factory=Budget)
    dataset: DatasetRef
    task: EvaluationTask
    models: list[ModelConfig] = Field(..., min_length=1)
    regression: RegressionConfig = Field(default_factory=RegressionConfig)


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{p}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: the top level of a config file must be a mapping")
    return data


def format_validation_error(exc: ValidationError) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()]


def parse_config(model: type[BaseModel], path: str | Path) -> Any:
    data = load_yaml(path)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        errors = format_validation_error(exc)
        raise ConfigError(f"{path}: {len(errors)} configuration error(s)", errors) from exc


def load_run_config(path: str | Path) -> RunConfigFile:
    cfg: RunConfigFile = parse_config(RunConfigFile, path)
    # dataset paths are resolved relative to the config file, so configs are relocatable
    ds = Path(cfg.dataset.path)
    if not ds.is_absolute():
        candidate = Path(path).parent / ds
        cfg.dataset.path = str(candidate if candidate.exists() else ds)
    return cfg
