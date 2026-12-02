"""Scorer interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    EvaluationSample,
    MetricAggregate,
    MetricKind,
    MetricResult,
    ModelResponse,
    ScorerSpec,
)

if TYPE_CHECKING:
    from eval_engine.scorers.judge import JudgeRunner


class ScoreInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sample: EvaluationSample
    output_text: str
    structured_output: Any | None = None
    response: ModelResponse | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ScoringContext:
    def __init__(self, judge: JudgeRunner | None = None, cancel: CancellationToken | None = None) -> None:
        self.judge = judge
        self.cancel = cancel


class ScorerInfo(BaseModel):
    name: str
    kind: MetricKind
    description: str
    normalized: bool
    higher_is_better: bool
    requires: list[str]
    params: dict[str, str]
    aggregate_only: bool = False


class Scorer(ABC):
    """A scorer turns one model output into one :class:`MetricResult`.

    Implementations must return ``MetricResult.missing`` / ``unsupported`` instead of inventing a zero
    when they cannot score, and may raise – the runner converts exceptions into ``FAILED`` results.
    """

    name: ClassVar[str] = ""
    kind: ClassVar[MetricKind] = MetricKind.DETERMINISTIC
    description: ClassVar[str] = ""
    normalized: ClassVar[bool] = True
    higher_is_better: ClassVar[bool] = True
    requires: ClassVar[tuple[str, ...]] = ()
    param_docs: ClassVar[dict[str, str]] = {}

    def __init__(self, key: str | None = None, **params: Any) -> None:
        self.key = key or self.name
        unknown = set(params) - set(self.param_docs)
        if unknown:
            raise ValueError(f"scorer '{self.name}' got unknown parameters: {sorted(unknown)}")
        self.params = params

    def result(self, value: float, passed: bool | None = None, **details: Any) -> MetricResult:
        return MetricResult(
            metric=self.key,
            value=float(value),
            passed=passed,
            kind=self.kind,
            normalized=self.normalized,
            higher_is_better=self.higher_is_better,
            details=details,
        )

    def missing(self, what: str) -> MetricResult:
        r = MetricResult.missing(self.key, what, self.kind)
        r.normalized, r.higher_is_better = self.normalized, self.higher_is_better
        return r

    def unsupported(self, why: str) -> MetricResult:
        r = MetricResult.unsupported(self.key, why, self.kind)
        r.normalized, r.higher_is_better = self.normalized, self.higher_is_better
        return r

    @abstractmethod
    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult: ...

    def aggregate(self, pairs: list[tuple[EvaluationSample, str]]) -> dict[str, MetricAggregate]:
        """Optional dataset-level metrics (e.g. macro-F1) computed from all (sample, output) pairs."""
        return {}

    @classmethod
    def info(cls) -> ScorerInfo:
        return ScorerInfo(
            name=cls.name,
            kind=cls.kind,
            description=cls.description,
            normalized=cls.normalized,
            higher_is_better=cls.higher_is_better,
            requires=list(cls.requires),
            params=dict(cls.param_docs),
        )


_SCORERS: dict[str, type[Scorer]] = {}


class UnknownScorerError(KeyError):
    pass


def register_scorer(name: str) -> Callable[[type[Scorer]], type[Scorer]]:
    def deco(cls: type[Scorer]) -> type[Scorer]:
        cls.name = name
        _SCORERS[name] = cls
        return cls

    return deco


def _ensure_loaded() -> None:
    import eval_engine.scorers  # noqa: F401


def get_scorer_class(name: str) -> type[Scorer]:
    _ensure_loaded()
    try:
        return _SCORERS[name]
    except KeyError:
        raise UnknownScorerError(f"unknown scorer '{name}'. Known: {', '.join(sorted(_SCORERS))}") from None


def create_scorer(spec: ScorerSpec) -> Scorer:
    return get_scorer_class(spec.name)(key=spec.key, **spec.params)


def list_scorers() -> list[ScorerInfo]:
    _ensure_loaded()
    return [cls.info() for _, cls in sorted(_SCORERS.items())]
