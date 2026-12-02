"""Model serialization with joblib plus a JSON metadata sidecar.

Security: a joblib file is a pickle. Loading one executes code chosen by whoever wrote the file, so only
load models you (or this platform) produced. The SHA-256 in the sidecar detects corruption and accidental
mix-ups; it is *not* a signature and offers no protection against a malicious author.
"""

from __future__ import annotations

import hashlib
import io
import platform
import warnings
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from eval_engine.classical_ml.config import MLError, TaskType

SIDECAR_SUFFIX = ".meta.json"
FORMAT_VERSION = 1


class ModelLoadError(MLError):
    """The model file or its sidecar is missing, corrupt or inconsistent."""


def _version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


class ModelMetadata(BaseModel):
    """Everything needed to use a serialized pipeline correctly and to trace where it came from."""

    format_version: int = FORMAT_VERSION
    experiment_name: str = ""
    algorithm: str
    task_type: TaskType
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    sklearn_version: str | None = Field(default_factory=lambda: _version("scikit-learn"))
    numpy_version: str | None = Field(default_factory=lambda: _version("numpy"))
    pandas_version: str | None = Field(default_factory=lambda: _version("pandas"))
    torch_version: str | None = None
    joblib_version: str | None = Field(default_factory=lambda: _version("joblib"))
    python_version: str = Field(default_factory=platform.python_version)
    feature_names: list[str] = Field(description="Input columns the pipeline expects, in order")
    numeric_features: list[str] = Field(default_factory=list)
    categorical_features: list[str] = Field(default_factory=list)
    target_name: str | None = None
    class_names: list[str] = Field(
        default_factory=list, description="Index = class code predicted by the pipeline"
    )
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    config_checksum: str = ""
    dataset_name: str = ""
    dataset_fingerprint: str = ""
    model_sha256: str | None = None
    model_size_bytes: int | None = None


def dump_model_bytes(model: Any) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    return buffer.getvalue()


def load_model_bytes(data: bytes, metadata: ModelMetadata | None = None) -> Any:
    """Deserialize a pipeline (trusted input only - see the module docstring)."""
    if metadata is not None:
        if metadata.model_sha256 and hashlib.sha256(data).hexdigest() != metadata.model_sha256:
            raise ModelLoadError("model file does not match the SHA-256 recorded in its metadata sidecar")
        current = _version("scikit-learn")
        if metadata.sklearn_version and current and metadata.sklearn_version != current:
            warnings.warn(
                f"model was serialized with scikit-learn {metadata.sklearn_version} but {current} is installed; "
                "predictions may differ or loading may fail",
                UserWarning,
                stacklevel=2,
            )
    try:
        return joblib.load(io.BytesIO(data))
    except Exception as exc:
        raise ModelLoadError(f"could not deserialize the model: {type(exc).__name__}: {exc}") from exc


def save_model(model: Any, metadata: ModelMetadata, path: str | Path) -> tuple[Path, Path]:
    """Write ``<path>`` (joblib) and ``<path>.meta.json``; returns both paths."""
    model_path = Path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    data = dump_model_bytes(model)
    model_path.write_bytes(data)
    stamped = metadata.model_copy(
        update={"model_sha256": hashlib.sha256(data).hexdigest(), "model_size_bytes": len(data)}
    )
    sidecar = model_path.with_name(model_path.name + SIDECAR_SUFFIX)
    sidecar.write_text(stamped.model_dump_json(indent=2), encoding="utf-8")
    return model_path, sidecar


def load_model(path: str | Path) -> tuple[Any, ModelMetadata]:
    """Load a pipeline and its sidecar, verifying the recorded checksum (trusted files only)."""
    model_path = Path(path)
    sidecar = model_path.with_name(model_path.name + SIDECAR_SUFFIX)
    if not model_path.exists():
        raise ModelLoadError(f"model file not found: {model_path}")
    if not sidecar.exists():
        raise ModelLoadError(f"metadata sidecar not found: {sidecar}")
    try:
        metadata = ModelMetadata.model_validate_json(sidecar.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ModelLoadError(f"invalid metadata sidecar {sidecar}: {exc}") from exc
    return load_model_bytes(model_path.read_bytes(), metadata), metadata


class Prediction(BaseModel):
    prediction: float | str | int
    probabilities: dict[str, float] | None = None


def records_to_frame(records: list[dict[str, Any]], metadata: ModelMetadata) -> pd.DataFrame:
    """Build the pipeline's input frame from JSON records: required columns, declared dtypes.

    Missing *values* (null) are fine - the pipeline imputes them - but a missing *column* is an error,
    because silently imputing a whole feature would produce confident nonsense.
    """
    if not records:
        raise MLError("at least one record is required")
    frame = pd.DataFrame.from_records(records)
    missing = [c for c in metadata.feature_names if c not in frame.columns]
    if missing:
        raise MLError(f"records are missing feature column(s): {missing[:20]}")
    frame = frame[metadata.feature_names].copy()
    for column in metadata.numeric_features:
        converted = pd.to_numeric(frame[column], errors="coerce")
        bad = converted.isna() & frame[column].notna()
        if bad.any():
            raise MLError(
                f"feature '{column}' must be numeric (bad value in record {int(np.flatnonzero(bad)[0])})"
            )
        frame[column] = converted.astype(float)
    for column in metadata.categorical_features:
        values = frame[column]
        frame[column] = values.map(
            lambda v: v if v is None or (isinstance(v, float) and np.isnan(v)) else _category_text(v)
        ).astype(object)
        frame.loc[values.isna(), column] = np.nan
    return frame


def _category_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def predict_records(model: Any, metadata: ModelMetadata, records: list[dict[str, Any]]) -> list[Prediction]:
    """Predict JSON records with a loaded pipeline, mapping class codes back to class names."""
    if metadata.task_type == "clustering":
        frame = records_to_frame(records, metadata)
        return [Prediction(prediction=int(c)) for c in model.predict(frame)]
    frame = records_to_frame(records, metadata)
    raw = model.predict(frame)
    if metadata.task_type == "regression":
        return [Prediction(prediction=float(v)) for v in raw]
    proba = model.predict_proba(frame) if hasattr(model, "predict_proba") else None
    out = []
    for i, code in enumerate(raw):
        probabilities = None
        if proba is not None:
            probabilities = {metadata.class_names[j]: float(p) for j, p in enumerate(proba[i])}
        out.append(Prediction(prediction=metadata.class_names[int(code)], probabilities=probabilities))
    return out
