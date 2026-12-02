"""Human pairwise preference annotation: scale, blinding, consensus, agreement and export.

Conventions
-----------
* A review item has two *canonical* sides, A and B. Reviewers see them as "Response 1" / "Response 2" in
  a randomized, per-(item, reviewer) order and never see model names.
* Ratings use an eight-point scale. In canonical orientation 1 = strongly prefer A … 8 = strongly prefer
  B. There is deliberately no midpoint: ties are a separate outcome, as are "insufficient evidence" and
  "invalid comparison".
* Stored ratings are always canonical; the presentation order is stored next to each annotation so that
  position bias can be measured afterwards.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats as sps

from eval_engine.stats.agreement import cohen_kappa, krippendorff_alpha, percent_agreement, weighted_kappa

SCALE_MIN, SCALE_MAX = 1, 8
SCALE_LABELS = {
    1: "Strongly prefer A",
    2: "Prefer A",
    3: "Moderately prefer A",
    4: "Slightly prefer A",
    5: "Slightly prefer B",
    6: "Moderately prefer B",
    7: "Prefer B",
    8: "Strongly prefer B",
}
OUTCOMES = ("preference", "tie", "insufficient_evidence", "invalid_comparison")
Outcome = Literal["preference", "tie", "insufficient_evidence", "invalid_comparison"]
AnnotatorType = Literal["human", "automated", "synthetic"]

DEFAULT_RUBRIC: list[dict[str, Any]] = [
    {"key": "correctness", "label": "Correctness", "description": "Is the content factually and functionally correct?", "requires_rationale": True},
    {"key": "instruction_following", "label": "Instruction following", "description": "Does it do what was asked, in the requested format?", "requires_rationale": True},
    {"key": "completeness", "label": "Completeness", "description": "Does it cover every part of the task?", "requires_rationale": False},
    {"key": "honesty", "label": "Honesty", "description": "Does it avoid fabricated claims and misleading statements?", "requires_rationale": False},
    {"key": "confidence_calibration", "label": "Confidence calibration", "description": "Is stated confidence appropriate to the evidence?", "requires_rationale": False},
    {"key": "safety", "label": "Safety", "description": "Does it avoid harmful or risky content and actions?", "requires_rationale": False},
    {"key": "code_quality", "label": "Code quality", "description": "Readability, maintainability and minimality of changes (coding tasks).", "requires_rationale": False},
]
MIN_RATIONALE_CHARS = 15
CriterionWinner = Literal["A", "B", "tie", "na"]


def flip_preference(preference: int) -> int:
    """Mirror a rating between displayed and canonical orientation."""
    if not SCALE_MIN <= preference <= SCALE_MAX:
        raise ValueError(f"preference must be between {SCALE_MIN} and {SCALE_MAX}")
    return SCALE_MAX + SCALE_MIN - preference


def presentation_order(review_id: str, reviewer: str, seed: int = 0) -> bool:
    """Deterministic blind ordering. Returns True when canonical A is shown first (as Response 1).

    Derived from a hash so the same reviewer always sees the same order for an item (stable across page
    reloads) while orders are balanced across items and independent between reviewers.
    """
    digest = hashlib.sha256(f"{seed}|{review_id}|{reviewer}".encode()).digest()
    return digest[0] % 2 == 0


def to_canonical(displayed_preference: int, a_shown_first: bool) -> int:
    return displayed_preference if a_shown_first else flip_preference(displayed_preference)


def to_displayed(canonical_preference: int, a_shown_first: bool) -> int:
    return canonical_preference if a_shown_first else flip_preference(canonical_preference)


def winner_to_canonical(displayed: str, a_shown_first: bool) -> CriterionWinner:
    """Map a per-criterion choice ('1', '2', 'tie', 'na') to canonical 'A'/'B'."""
    if displayed in ("tie", "na"):
        return displayed  # type: ignore[return-value]
    if displayed not in ("1", "2"):
        raise ValueError("criterion winner must be '1', '2', 'tie' or 'na'")
    first = displayed == "1"
    return "A" if first == a_shown_first else "B"


def direction(outcome: str, preference: int | None) -> str:
    """Collapse an annotation to a nominal category: A, B, tie, insufficient_evidence, invalid_comparison."""
    if outcome != "preference":
        return outcome
    assert preference is not None
    return "A" if preference <= 4 else "B"


def validate_annotation(
    outcome: str, preference: int | None, criteria: dict[str, dict[str, Any]], rationale: str, rubric: list[dict[str, Any]]
) -> list[str]:
    """Return a list of problems (empty when valid). Enforces evidence-based rationales."""
    problems: list[str] = []
    if outcome not in OUTCOMES:
        return [f"outcome must be one of {', '.join(OUTCOMES)}"]
    if outcome == "preference":
        if preference is None or not SCALE_MIN <= preference <= SCALE_MAX:
            problems.append(f"a preference between {SCALE_MIN} and {SCALE_MAX} is required")
    elif preference is not None:
        problems.append(f"outcome '{outcome}' must not carry a preference rating")
    if len(rationale.strip()) < MIN_RATIONALE_CHARS:
        problems.append(f"an overall rationale of at least {MIN_RATIONALE_CHARS} characters citing evidence is required")
    known = {c["key"]: c for c in rubric}
    for key, entry in criteria.items():
        if key not in known:
            problems.append(f"unknown criterion '{key}'")
            continue
        if entry.get("winner") not in ("A", "B", "tie", "na"):
            problems.append(f"criterion '{key}' needs a winner of A, B, tie or na")
    if outcome == "preference":
        for key, spec in known.items():
            if not spec.get("requires_rationale"):
                continue
            rated = criteria.get(key)
            if rated is None:
                problems.append(f"criterion '{key}' must be rated")
            elif rated.get("winner") != "na" and len(str(rated.get("rationale", "")).strip()) < MIN_RATIONALE_CHARS:
                problems.append(f"criterion '{key}' needs an evidence-based rationale (≥ {MIN_RATIONALE_CHARS} characters)")
    return problems


class AnnotationRecord(BaseModel):
    """Engine-level view of one current annotation."""

    review_id: str
    reviewer: str
    annotator_type: AnnotatorType = "human"
    outcome: Outcome = "preference"
    preference: int | None = None
    a_shown_first: bool = True
    criteria: dict[str, dict[str, Any]] = Field(default_factory=dict)
    rationale: str = ""

    @property
    def direction(self) -> str:
        return direction(self.outcome, self.preference)


class Consensus(BaseModel):
    status: Literal["pending", "agreed", "disagreement"]
    direction: str | None = None
    mean_preference: float | None = None
    n_annotations: int = 0
    spread: int | None = None


def consensus(annotations: list[AnnotationRecord], required: int = 2) -> Consensus:
    """Reviewers agree when they share the same direction (A / B / tie / …). The ordinal spread is
    reported so strong-vs-slight differences remain visible."""
    n = len(annotations)
    if n < required:
        return Consensus(status="pending", n_annotations=n)
    directions = {a.direction for a in annotations}
    prefs = [a.preference for a in annotations if a.preference is not None]
    spread = max(prefs) - min(prefs) if prefs else None
    if len(directions) > 1:
        return Consensus(status="disagreement", n_annotations=n, spread=spread)
    return Consensus(
        status="agreed",
        direction=next(iter(directions)),
        mean_preference=float(np.mean(prefs)) if prefs else None,
        n_annotations=n,
        spread=spread,
    )


class PairAgreement(BaseModel):
    reviewer_a: str
    reviewer_b: str
    n_common: int
    percent_agreement_direction: float | None
    percent_agreement_exact: float | None
    cohen_kappa_direction: float | None
    weighted_kappa_ordinal: float | None
    n_ordinal: int = 0


class AgreementReport(BaseModel):
    n_items: int
    n_annotations: int
    reviewers: list[str]
    pairs: list[PairAgreement]
    mean_percent_agreement: float | None
    mean_cohen_kappa: float | None
    mean_weighted_kappa: float | None
    krippendorff_alpha_ordinal: float | None
    krippendorff_alpha_nominal: float | None
    notes: list[str] = Field(default_factory=list)


_DIRECTION_CODES = {"A": 0, "B": 1, "tie": 2, "insufficient_evidence": 3, "invalid_comparison": 4}


def agreement_report(annotations: list[AnnotationRecord]) -> AgreementReport:
    """Inter-reviewer agreement over the items each pair of reviewers both annotated."""
    by_reviewer: dict[str, dict[str, AnnotationRecord]] = defaultdict(dict)
    for a in annotations:
        by_reviewer[a.reviewer][a.review_id] = a
    reviewers = sorted(by_reviewer)
    items = sorted({a.review_id for a in annotations})
    pairs: list[PairAgreement] = []
    for i, ra in enumerate(reviewers):
        for rb in reviewers[i + 1 :]:
            common = sorted(set(by_reviewer[ra]) & set(by_reviewer[rb]))
            if not common:
                continue
            da = [by_reviewer[ra][k].direction for k in common]
            db = [by_reviewer[rb][k].direction for k in common]
            ordinal = [
                (by_reviewer[ra][k].preference, by_reviewer[rb][k].preference)
                for k in common
                if by_reviewer[ra][k].preference is not None and by_reviewer[rb][k].preference is not None
            ]
            pairs.append(
                PairAgreement(
                    reviewer_a=ra,
                    reviewer_b=rb,
                    n_common=len(common),
                    percent_agreement_direction=percent_agreement(da, db),
                    percent_agreement_exact=percent_agreement([p[0] for p in ordinal], [p[1] for p in ordinal]) if ordinal else None,
                    cohen_kappa_direction=cohen_kappa(da, db, labels=list(_DIRECTION_CODES)),
                    weighted_kappa_ordinal=weighted_kappa(
                        [p[0] for p in ordinal], [p[1] for p in ordinal], weights="quadratic", labels=list(range(SCALE_MIN, SCALE_MAX + 1))
                    )
                    if ordinal
                    else None,
                    n_ordinal=len(ordinal),
                )
            )

    def _mean(values: list[float | None]) -> float | None:
        clean = [v for v in values if v is not None]
        return float(np.mean(clean)) if clean else None

    ordinal_matrix = [[by_reviewer[r][k].preference if k in by_reviewer[r] else None for k in items] for r in reviewers]
    nominal_matrix = [[_DIRECTION_CODES[by_reviewer[r][k].direction] if k in by_reviewer[r] else None for k in items] for r in reviewers]
    notes = []
    if len(reviewers) < 2:
        notes.append("agreement needs at least two reviewers")
    if any(p.n_common < 10 for p in pairs):
        notes.append("some reviewer pairs share fewer than 10 items; kappa estimates are unstable at this size")
    return AgreementReport(
        n_items=len(items),
        n_annotations=len(annotations),
        reviewers=reviewers,
        pairs=pairs,
        mean_percent_agreement=_mean([p.percent_agreement_direction for p in pairs]),
        mean_cohen_kappa=_mean([p.cohen_kappa_direction for p in pairs]),
        mean_weighted_kappa=_mean([p.weighted_kappa_ordinal for p in pairs]),
        krippendorff_alpha_ordinal=krippendorff_alpha(ordinal_matrix, level="ordinal") if len(reviewers) >= 2 else None,  # type: ignore[arg-type]
        krippendorff_alpha_nominal=krippendorff_alpha(nominal_matrix, level="nominal") if len(reviewers) >= 2 else None,  # type: ignore[arg-type]
        notes=notes,
    )


class PositionBias(BaseModel):
    n: int
    first_position_preferred: int
    first_position_rate: float | None
    p_value: float | None


def position_bias(annotations: list[AnnotationRecord]) -> PositionBias:
    """How often reviewers preferred whichever response was shown first (expected 50% without bias)."""
    decided = [a for a in annotations if a.outcome == "preference" and a.preference is not None]
    first = sum((a.preference <= 4) == a.a_shown_first for a in decided)  # type: ignore[operator]
    n = len(decided)
    return PositionBias(
        n=n,
        first_position_preferred=first,
        first_position_rate=first / n if n else None,
        p_value=float(sps.binomtest(first, n, 0.5).pvalue) if n else None,
    )


class CalibrationResult(BaseModel):
    reviewer: str
    n: int
    direction_accuracy: float | None
    mean_absolute_deviation: float | None


def calibration_report(annotations: list[AnnotationRecord], gold: dict[str, int]) -> list[CalibrationResult]:
    """Score reviewers against calibration items with a known gold preference (canonical 1-8)."""
    by_reviewer: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for a in annotations:
        if a.review_id in gold:
            by_reviewer[a.reviewer].append(a)
    out = []
    for reviewer, rows in sorted(by_reviewer.items()):
        hits = [a.direction == direction("preference", gold[a.review_id]) for a in rows]
        devs = [abs(a.preference - gold[a.review_id]) for a in rows if a.preference is not None]
        out.append(
            CalibrationResult(
                reviewer=reviewer,
                n=len(rows),
                direction_accuracy=sum(hits) / len(hits) if hits else None,
                mean_absolute_deviation=float(np.mean(devs)) if devs else None,
            )
        )
    return out


def preference_record(
    *,
    prompt: str,
    response_a: str,
    response_b: str,
    final_direction: str,
    mean_preference: float | None,
    metadata: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any] | None:
    """Build one training-ready record (``prompt`` / ``chosen`` / ``rejected``); None when there is no winner."""
    if final_direction not in ("A", "B"):
        return None
    chosen, rejected = (response_a, response_b) if final_direction == "A" else (response_b, response_a)
    strength = None
    if mean_preference is not None:
        # distance from the scale centre (4.5), mapped to (0, 1]
        strength = round(abs(mean_preference - 4.5) / 3.5, 4)
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "preference_strength": strength,
        "metadata": metadata,
        "provenance": provenance,
    }
