"""Exceptions raised by the fine-tuning laboratory."""

from __future__ import annotations

from typing import Any


class FineTuningError(Exception):
    """Base class: invalid data or configuration detected while preparing or running a training job."""


class FineTuningUnavailable(FineTuningError):
    """A method or model cannot run in this deployment (missing dependency, no GPU, no network).

    ``requirements`` lists what would have to be true for the request to work, so that callers (API 503,
    CLI exit code 5) can explain the gap instead of pretending the work ran.
    """

    def __init__(self, message: str, *, requirements: list[str] | None = None, missing: list[str] | None = None) -> None:
        super().__init__(message)
        self.requirements = requirements or []
        self.missing = missing or []

    def details(self) -> dict[str, Any]:
        return {"requirements": self.requirements, "missing": self.missing}


class DataValidationError(FineTuningError):
    """The training data is malformed (bad roles, empty content, unreadable file ...)."""

    def __init__(self, message: str, *, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


class DataContaminationError(FineTuningError):
    """Train/evaluation leakage was found and the run was configured to fail on it."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}
