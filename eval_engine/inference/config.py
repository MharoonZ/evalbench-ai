"""YAML configuration loader for inference benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from eval_engine.inference.types import BenchmarkConfig


class InferenceConfigError(ValueError):
    """Invalid benchmark configuration; ``errors`` lists one message per problem."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


def parse_benchmark_config(data: Any, source: str = "config") -> BenchmarkConfig:
    if not isinstance(data, dict):
        raise InferenceConfigError(f"{source}: expected a mapping at the top level")
    if "api_key" in data or "api_key" in (data.get("model") or {}):
        # Refuse rather than ignore: a key in a config file is a leak waiting to be committed.
        raise InferenceConfigError(
            f"{source}: raw API keys are not accepted; use `api_key_env` (the NAME of an environment variable)"
        )
    try:
        return BenchmarkConfig.model_validate(data)
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()]
        raise InferenceConfigError(f"{source}: invalid inference benchmark configuration", errors) from exc


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark file (see ``examples/inference.yaml``)."""
    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise InferenceConfigError(f"cannot read {p}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise InferenceConfigError(f"{p}: invalid YAML: {exc}") from exc
    return parse_benchmark_config(data, str(p))
