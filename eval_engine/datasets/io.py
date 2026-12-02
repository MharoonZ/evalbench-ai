"""Dataset import/export: CSV, JSON and JSONL."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval_engine.core.types import Dataset, EvaluationSample

SUPPORTED_FORMATS = ("csv", "json", "jsonl")
_LIST_FIELDS = ("context_documents", "ground_truth_evidence", "tags")
_JSON_FIELDS = ("metadata", "rubric", "expected_tool_behavior")
_ALIASES = {
    "prompt": "input",
    "question": "input",
    "query": "input",
    "answer": "expected_output",
    "expected": "expected_output",
    "target": "expected_output",
    "reference": "expected_output",
    "contexts": "context_documents",
    "context": "context_documents",
    "evidence": "ground_truth_evidence",
    "sample_id": "id",
}
_KNOWN = set(EvaluationSample.model_fields)


class DatasetParseError(ValueError):
    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


def detect_format(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix == "ndjson":
        suffix = "jsonl"
    if suffix not in SUPPORTED_FORMATS:
        raise DatasetParseError(f"unsupported dataset format '.{suffix}'. Supported: {', '.join(SUPPORTED_FORMATS)}")
    return suffix


def _coerce_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    for raw_key, value in row.items():
        if raw_key is None:
            continue
        key = _ALIASES.get(str(raw_key).strip(), str(raw_key).strip())
        if isinstance(value, str):
            value = value.strip()
            if value == "" and key != "input":
                continue
        if value is None:
            continue
        if key in _LIST_FIELDS and isinstance(value, str):
            try:
                parsed = json.loads(value)
                value = parsed if isinstance(parsed, list) else [str(parsed)]
            except ValueError:
                value = [v.strip() for v in value.split("|") if v.strip()] if key == "tags" else [value]
        elif key in _JSON_FIELDS and isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError as exc:
                raise ValueError(f"field '{key}' is not valid JSON") from exc
        if key in _KNOWN:
            out[key] = value
        else:
            extras[key] = value
    if extras:
        meta = dict(out.get("metadata") or {})
        meta.update(extras)
        out["metadata"] = meta
    if "id" not in out:
        out["id"] = f"sample-{index + 1:05d}"
    out["id"] = str(out["id"])
    for key in ("expected_output", "input", "category", "difficulty"):
        if key in out and not isinstance(out[key], str):
            out[key] = json.dumps(out[key]) if isinstance(out[key], dict | list) else str(out[key])
    return out


def parse_rows(text: str, fmt: str) -> list[dict[str, Any]]:
    if fmt == "csv":
        return [dict(r) for r in csv.DictReader(io.StringIO(text))]
    if fmt == "jsonl":
        rows = []
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise DatasetParseError(f"line {n}: invalid JSON ({exc})") from exc
            if not isinstance(value, dict):
                raise DatasetParseError(f"line {n}: each JSONL line must be an object")
            rows.append(value)
        return rows
    if fmt == "json":
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise DatasetParseError(f"invalid JSON ({exc})") from exc
        if isinstance(value, dict):
            value = value.get("samples", value.get("data"))
        if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
            raise DatasetParseError("JSON datasets must be a list of objects or an object with a 'samples' list")
        return value
    raise DatasetParseError(f"unsupported format '{fmt}'")


def parse_samples(text: str, fmt: str) -> list[EvaluationSample]:
    """Parse raw text into samples. Raises :class:`DatasetParseError` listing every bad row."""
    rows = parse_rows(text.lstrip("﻿"), fmt)
    samples: list[EvaluationSample] = []
    errors: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        try:
            samples.append(EvaluationSample.model_validate(_coerce_row(row, i)))
        except ValidationError as exc:
            errors.append({"row": i + 1, "errors": [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]})
        except ValueError as exc:
            errors.append({"row": i + 1, "errors": [str(exc)]})
    if errors:
        raise DatasetParseError(f"{len(errors)} of {len(rows)} rows are invalid", errors)
    return samples


def load_dataset(path: str | Path, name: str | None = None, **kw: Any) -> Dataset:
    p = Path(path)
    samples = parse_samples(p.read_text(encoding="utf-8"), detect_format(p.name))
    return Dataset(name=name or p.stem, samples=samples, **kw)


def _row(sample: EvaluationSample) -> dict[str, Any]:
    return sample.model_dump(mode="json", exclude_none=True)


def export_samples(samples: list[EvaluationSample], fmt: str) -> str:
    if fmt == "jsonl":
        return "".join(json.dumps(_row(s), ensure_ascii=False, sort_keys=True) + "\n" for s in samples)
    if fmt == "json":
        return json.dumps([_row(s) for s in samples], ensure_ascii=False, indent=2, sort_keys=True)
    if fmt == "csv":
        fields = [f for f in EvaluationSample.model_fields]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for s in samples:
            row = s.model_dump(mode="json")
            for key, value in list(row.items()):
                if isinstance(value, dict | list):
                    row[key] = json.dumps(value, ensure_ascii=False, sort_keys=True) if value else ""
                elif value is None:
                    row[key] = ""
            writer.writerow(row)
        return buf.getvalue()
    raise DatasetParseError(f"unsupported format '{fmt}'")
