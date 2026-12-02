"""Dataset validation: missing fields, duplicates and structural problems."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from eval_engine.core.types import EvaluationSample


class ValidationIssue(BaseModel):
    level: Literal["error", "warning"]
    code: str
    message: str
    sample_ids: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    sample_count: int
    issues: list[ValidationIssue] = Field(default_factory=list)
    field_coverage: dict[str, float] = Field(default_factory=dict)
    categories: dict[str, int] = Field(default_factory=dict)
    difficulties: dict[str, int] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def find_duplicates(samples: list[EvaluationSample]) -> tuple[list[list[str]], list[list[str]]]:
    """Return (duplicate id groups, duplicate normalized-input groups)."""
    by_id: dict[str, list[str]] = defaultdict(list)
    by_input: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        by_id[s.id].append(s.id)
        by_input[normalize_text(s.input)].append(s.id)
    return [v for v in by_id.values() if len(v) > 1], [v for v in by_input.values() if len(v) > 1]


def validate_samples(
    samples: list[EvaluationSample],
    *,
    require_expected_output: bool = False,
    require_context: bool = False,
    allow_empty: bool = False,
) -> ValidationReport:
    report = ValidationReport(sample_count=len(samples))
    if not samples:
        if not allow_empty:
            report.issues.append(ValidationIssue(level="error", code="empty_dataset", message="dataset has no samples"))
        return report

    dup_ids, dup_inputs = find_duplicates(samples)
    for group in dup_ids:
        report.issues.append(
            ValidationIssue(level="error", code="duplicate_id", message=f"sample id '{group[0]}' appears {len(group)} times", sample_ids=group[:1])
        )
    for group in dup_inputs:
        if len(set(group)) > 1:
            report.issues.append(
                ValidationIssue(
                    level="warning",
                    code="duplicate_input",
                    message=f"{len(group)} samples share the same normalized input",
                    sample_ids=sorted(set(group)),
                )
            )

    empty_input = [s.id for s in samples if not s.input.strip()]
    if empty_input:
        report.issues.append(
            ValidationIssue(level="error", code="missing_input", message=f"{len(empty_input)} samples have an empty input", sample_ids=empty_input)
        )
    no_expected = [s.id for s in samples if s.expected_output is None or not str(s.expected_output).strip()]
    if no_expected:
        report.issues.append(
            ValidationIssue(
                level="error" if require_expected_output else "warning",
                code="missing_expected_output",
                message=f"{len(no_expected)} samples have no expected output; reference-based scorers will report MISSING_DATA",
                sample_ids=no_expected,
            )
        )
    no_context = [s.id for s in samples if not s.context_documents]
    if require_context and no_context:
        report.issues.append(
            ValidationIssue(level="error", code="missing_context", message=f"{len(no_context)} samples have no context documents", sample_ids=no_context)
        )

    n = len(samples)
    report.field_coverage = {
        "expected_output": 1 - len(no_expected) / n,
        "context_documents": 1 - len(no_context) / n,
        "ground_truth_evidence": sum(bool(s.ground_truth_evidence) for s in samples) / n,
        "category": sum(bool(s.category) for s in samples) / n,
        "difficulty": sum(bool(s.difficulty) for s in samples) / n,
        "tags": sum(bool(s.tags) for s in samples) / n,
        "rubric": sum(s.rubric is not None for s in samples) / n,
        "expected_tool_behavior": sum(s.expected_tool_behavior is not None for s in samples) / n,
    }
    for s in samples:
        if s.category:
            report.categories[s.category] = report.categories.get(s.category, 0) + 1
        if s.difficulty:
            report.difficulties[s.difficulty] = report.difficulties.get(s.difficulty, 0) + 1
    return report


def find_contamination(train: list[EvaluationSample], test: list[EvaluationSample]) -> list[tuple[str, str]]:
    """Pairs ``(train_id, test_id)`` whose normalized inputs are identical (train/test leakage)."""
    index: dict[str, str] = {}
    for s in train:
        index.setdefault(normalize_text(s.input), s.id)
    return [(index[k], s.id) for s in test if (k := normalize_text(s.input)) in index]
