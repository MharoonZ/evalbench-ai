"""Human evaluation: blind pairwise review, agreement, adjudication and preference dataset export."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from eval_engine.human import (
    DEFAULT_RUBRIC,
    MIN_RATIONALE_CHARS,
    OUTCOMES,
    SCALE_LABELS,
    AnnotationRecord,
    agreement_report,
    calibration_report,
    consensus,
    direction,
    position_bias,
    preference_record,
    presentation_order,
    to_canonical,
    to_displayed,
    validate_annotation,
    winner_to_canonical,
)
from evalbench_api.deps import (
    DB,
    CurrentUser,
    Editor,
    Paging,
    Reviewer,
    audit,
    get_or_404,
    get_project,
    make_page,
    paginate,
)
from evalbench_api.errors import Conflict, NotFound, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import (
    AgentAttempt,
    CodingTask,
    DatasetSample,
    EvaluationRun,
    HumanReview,
    MetricResultRow,
    ModelConfigRow,
    PreferenceAnnotation,
    SampleResultRow,
    TestResult,
    User,
)

router = APIRouter(prefix="/reviews", tags=["human review"])


# ----------------------------------------------------------------------------------------- helpers


def _current(db: Any, review_id: uuid.UUID, annotator_type: str | None = "human") -> list[PreferenceAnnotation]:
    stmt = select(PreferenceAnnotation).where(PreferenceAnnotation.review_id == review_id, PreferenceAnnotation.is_current.is_(True))
    if annotator_type:
        stmt = stmt.where(PreferenceAnnotation.annotator_type == annotator_type)
    return list(db.scalars(stmt.order_by(PreferenceAnnotation.created_at)))


def _record(a: PreferenceAnnotation) -> AnnotationRecord:
    return AnnotationRecord(
        review_id=str(a.review_id),
        reviewer=a.reviewer_label,
        annotator_type=a.annotator_type,  # type: ignore[arg-type]
        outcome=a.outcome,  # type: ignore[arg-type]
        preference=a.preference,
        a_shown_first=a.a_shown_first,
        criteria=a.criteria or {},
        rationale=a.rationale,
    )


def refresh_status(db: Any, review: HumanReview) -> None:
    """Derive the workflow status from current human annotations (adjudication always wins)."""
    if review.adjudicated_outcome is not None:
        review.status = "invalid" if review.adjudicated_outcome == "invalid_comparison" else "resolved"
        return
    result = consensus([_record(a) for a in _current(db, review.id)], review.required_reviews)
    if result.status == "pending":
        review.status = "open"
    elif result.status == "disagreement":
        review.status = "needs_adjudication"
    else:
        review.status = "invalid" if result.direction == "invalid_comparison" else "resolved"


def _annotation_out(a: PreferenceAnnotation) -> dict[str, Any]:
    return {
        "id": str(a.id),
        "review_id": str(a.review_id),
        "reviewer": a.reviewer_label,
        "annotator_type": a.annotator_type,
        "revision": a.revision,
        "is_current": a.is_current,
        "outcome": a.outcome,
        "preference": a.preference,
        "preference_label": SCALE_LABELS.get(a.preference) if a.preference else None,
        "a_shown_first": a.a_shown_first,
        "criteria": a.criteria,
        "rationale": a.rationale,
        "time_spent_s": a.time_spent_s,
        "created_at": a.created_at.isoformat(),
    }


def _review_out(db: Any, r: HumanReview, user: User | None = None) -> dict[str, Any]:
    counts = dict(
        db.execute(
            select(PreferenceAnnotation.annotator_type, func.count())
            .where(PreferenceAnnotation.review_id == r.id, PreferenceAnnotation.is_current.is_(True))
            .group_by(PreferenceAnnotation.annotator_type)
        ).all()
    )
    mine = None
    if user is not None:
        mine = db.scalar(
            select(PreferenceAnnotation.id).where(
                PreferenceAnnotation.review_id == r.id,
                PreferenceAnnotation.reviewer_label == user.email,
                PreferenceAnnotation.annotator_type == "human",
                PreferenceAnnotation.is_current.is_(True),
            )
        )
    return {
        "id": str(r.id),
        "project_id": str(r.project_id),
        "batch": r.batch,
        "kind": r.kind,
        "status": r.status,
        "task_prompt_preview": r.task_prompt[:200],
        "required_reviews": r.required_reviews,
        "annotation_counts": {"human": counts.get("human", 0), "automated": counts.get("automated", 0), "synthetic": counts.get("synthetic", 0)},
        "annotated_by_me": mine is not None,
        "is_calibration": r.is_calibration,
        "data_origin": r.data_origin,
        "source_type": r.source_type,
        "adjudicated": r.adjudicated_outcome is not None,
        "created_at": r.created_at.isoformat(),
    }


def _blind_side(candidate: dict[str, Any]) -> dict[str, Any]:
    """Strip everything that could identify the model behind a response."""
    hidden = {"label", "model", "model_id", "provider", "model_config_id", "attempt_id", "sample_result_id", "agent"}
    return {k: v for k, v in candidate.items() if k not in hidden}


# ------------------------------------------------------------------------------------------ schemas


class Candidate(BaseModel):
    label: str = Field(..., description="Internal name (e.g. model name). Never shown to reviewers.")
    output_text: str = ""
    diff: str | None = None
    test_results: list[dict[str, Any]] | None = None
    metrics: dict[str, Any] | None = None
    trace: list[dict[str, Any]] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ReviewIn(BaseModel):
    project_id: uuid.UUID
    batch: str = Field("default", min_length=1, max_length=200)
    kind: str = Field("response", pattern="^(response|coding)$")
    task_prompt: str = Field(..., min_length=1)
    reference: str | None = None
    candidate_a: Candidate
    candidate_b: Candidate
    required_reviews: int = Field(2, ge=1, le=10)
    rubric: list[dict[str, Any]] | None = None
    is_calibration: bool = False
    gold_preference: int | None = Field(None, ge=1, le=8)
    data_origin: str = Field("real", pattern="^(synthetic|real)$")


class FromRunIn(BaseModel):
    run_id: uuid.UUID
    model_a: str
    model_b: str
    batch: str | None = None
    required_reviews: int = Field(2, ge=1, le=10)
    selection: str = Field("all", pattern="^(all|disagreements|failures)$", description="'disagreements' = samples where exactly one model passed")
    limit: int | None = Field(None, ge=1, le=5000)


class FromCodingIn(BaseModel):
    comparison_id: uuid.UUID
    candidate_a: str | None = Field(None, description="Candidate label; required when the comparison has more than two candidates")
    candidate_b: str | None = None
    batch: str | None = None
    required_reviews: int = Field(2, ge=1, le=10)


class CriterionIn(BaseModel):
    winner: str = Field(..., pattern="^(1|2|tie|na)$", description="'1' / '2' refer to the blinded Response 1 / Response 2")
    rationale: str = ""


class AnnotationIn(BaseModel):
    outcome: str = Field("preference", description=f"One of: {', '.join(OUTCOMES)}")
    preference: int | None = Field(None, ge=1, le=8, description="Blinded orientation: 1 = strongly prefer Response 1 … 8 = strongly prefer Response 2")
    criteria: dict[str, CriterionIn] = Field(default_factory=dict)
    rationale: str = ""
    time_spent_s: float | None = Field(None, ge=0)


class AdjudicationIn(BaseModel):
    outcome: str = Field("preference")
    preference: int | None = Field(None, ge=1, le=8, description="Canonical orientation: 1 = strongly prefer A … 8 = strongly prefer B")
    note: str = Field(..., min_length=MIN_RATIONALE_CHARS)


class AutoAnnotateIn(BaseModel):
    project_id: uuid.UUID
    batch: str
    judge_model_config_id: uuid.UUID


# ----------------------------------------------------------------------------------------- creation


@router.get("/meta")
def review_meta(_: CurrentUser) -> Any:
    """Scale, outcomes and the default rubric, for building the review form."""
    return {
        "scale": [{"value": k, "canonical_label": v} for k, v in SCALE_LABELS.items()],
        "blind_scale_labels": {
            "1": "Strongly prefer Response 1", "2": "Prefer Response 1", "3": "Moderately prefer Response 1", "4": "Slightly prefer Response 1",
            "5": "Slightly prefer Response 2", "6": "Moderately prefer Response 2", "7": "Prefer Response 2", "8": "Strongly prefer Response 2",
        },  # fmt: skip
        "outcomes": list(OUTCOMES),
        "default_rubric": DEFAULT_RUBRIC,
        "min_rationale_chars": MIN_RATIONALE_CHARS,
    }


@router.post("", status_code=201)
def create_review(body: ReviewIn, db: DB, user: Editor) -> Any:
    get_project(db, body.project_id)
    if body.is_calibration and body.gold_preference is None:
        raise Unprocessable("calibration items need a gold_preference")
    review = HumanReview(
        project_id=body.project_id,
        batch=body.batch,
        kind=body.kind,
        task_prompt=body.task_prompt,
        reference=body.reference,
        candidate_a=body.candidate_a.model_dump(),
        candidate_b=body.candidate_b.model_dump(),
        source_type="manual",
        source_id=uuid.uuid4(),
        source_key="manual",
        rubric=body.rubric or DEFAULT_RUBRIC,
        required_reviews=body.required_reviews,
        is_calibration=body.is_calibration,
        gold_preference=body.gold_preference,
        data_origin=body.data_origin,
    )
    db.add(review)
    audit(db, user, "review.create", "human_review", review.id, batch=body.batch)
    db.commit()
    return _review_out(db, review, user)


@router.post("/from-run", status_code=201)
def reviews_from_run(body: FromRunIn, db: DB, user: Editor) -> Any:
    """Create one blind comparison per sample from two models of a finished evaluation run."""
    run = get_or_404(db, EvaluationRun, body.run_id, "evaluation run")
    labels = {rm.label: rm for rm in run.run_models}
    for name in (body.model_a, body.model_b):
        if name not in labels:
            raise NotFound(f"model '{name}' is not part of this run")
    if body.model_a == body.model_b:
        raise Unprocessable("choose two different models")

    def rows(label: str) -> dict[uuid.UUID, SampleResultRow]:
        return {r.dataset_sample_id: r for r in db.scalars(select(SampleResultRow).where(SampleResultRow.run_model_id == labels[label].id, SampleResultRow.status == "COMPLETED"))}

    ra, rb = rows(body.model_a), rows(body.model_b)
    common = [sid for sid in ra if sid in rb]
    if body.selection == "disagreements":
        common = [s for s in common if ra[s].passed is not None and rb[s].passed is not None and ra[s].passed != rb[s].passed]
    elif body.selection == "failures":
        common = [s for s in common if ra[s].passed is False or rb[s].passed is False]
    samples = {s.id: s for s in db.scalars(select(DatasetSample).where(DatasetSample.id.in_(common)))} if common else {}
    common.sort(key=lambda s: samples[s].position)
    if body.limit:
        common = common[: body.limit]
    is_mock = any(labels[n].model_snapshot.get("provider") == "mock" for n in (body.model_a, body.model_b))
    batch = body.batch or f"run-{str(run.id)[:8]}-{body.model_a}-vs-{body.model_b}"

    def candidate(label: str, row: SampleResultRow) -> dict[str, Any]:
        metrics = {m.metric_key: {"value": m.value, "status": m.status, "kind": (m.details or {}).get("_kind", "deterministic")} for m in db.scalars(select(MetricResultRow).where(MetricResultRow.sample_result_id == row.id))}
        return {"label": label, "output_text": row.output_text or "", "metrics": metrics, "sample_result_id": str(row.id), "extra": {"latency_ms": row.latency_ms, "passed": row.passed}}

    created = skipped = 0
    for sid in common:
        sample = samples[sid]
        exists = db.scalar(
            select(HumanReview.id).where(
                HumanReview.project_id == run.project_id, HumanReview.batch == batch, HumanReview.source_type == "evaluation_run",
                HumanReview.source_id == run.id, HumanReview.source_key == sample.sample_key,
            )  # fmt: skip
        )
        if exists:
            skipped += 1
            continue
        db.add(
            HumanReview(
                project_id=run.project_id,
                batch=batch,
                kind="response",
                task_prompt=ra[sid].prompt or sample.input,
                reference=sample.expected_output,
                candidate_a=candidate(body.model_a, ra[sid]),
                candidate_b=candidate(body.model_b, rb[sid]),
                source_type="evaluation_run",
                source_id=run.id,
                source_key=sample.sample_key,
                rubric=[c for c in DEFAULT_RUBRIC if c["key"] != "code_quality"],
                required_reviews=body.required_reviews,
                data_origin="synthetic" if is_mock else "real",
            )
        )
        created += 1
    audit(db, user, "review.from_run", "evaluation_run", run.id, batch=batch, created=created)
    db.commit()
    return {"batch": batch, "created": created, "skipped_existing": skipped, "data_origin": "synthetic" if is_mock else "real"}


@router.post("/from-coding", status_code=201)
def review_from_coding(body: FromCodingIn, db: DB, user: Editor) -> Any:
    """Create a blind comparison of the two candidate solutions of a coding evaluation."""
    attempts = list(db.scalars(select(AgentAttempt).where(AgentAttempt.comparison_id == body.comparison_id).order_by(AgentAttempt.created_at)))
    # one entry per candidate: its final turn (multi-turn tasks create one attempt per turn)
    final: dict[str, AgentAttempt] = {}
    for attempt in attempts:
        if attempt.label not in final or attempt.turn >= final[attempt.label].turn:
            final[attempt.label] = attempt
    labels = list(final)
    if body.candidate_a or body.candidate_b:
        if not (body.candidate_a in final and body.candidate_b in final) or body.candidate_a == body.candidate_b:
            raise Unprocessable(f"candidate_a and candidate_b must be two different labels of this comparison: {labels}")
        labels = [body.candidate_a, body.candidate_b]
    if len(labels) < 2:
        raise NotFound("coding comparison not found or it has fewer than two candidates")
    if len(labels) > 2:
        raise Unprocessable(f"this comparison has {len(labels)} candidates; choose two with candidate_a and candidate_b: {labels}")
    a, b = final[labels[0]], final[labels[1]]
    if any(x.status not in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED") for x in (a, b)):
        raise Conflict("the coding attempts have not finished yet")
    task = get_or_404(db, CodingTask, a.coding_task_id, "coding task")
    batch = body.batch or f"coding-{str(body.comparison_id)[:8]}"
    if db.scalar(select(HumanReview.id).where(HumanReview.project_id == task.project_id, HumanReview.batch == batch, HumanReview.source_type == "coding_comparison", HumanReview.source_id == body.comparison_id)):
        raise Conflict("a review for this comparison already exists in this batch")

    def candidate(att: AgentAttempt) -> dict[str, Any]:
        tests = [{"suite": t.suite, "name": t.test_name, "outcome": t.outcome, "message": (t.message or "")[:500]} for t in db.scalars(select(TestResult).where(TestResult.agent_attempt_id == att.id).order_by(TestResult.suite, TestResult.test_name))]
        return {
            "label": att.label,
            "attempt_id": str(att.id),
            "output_text": "",
            "diff": att.final_diff or att.patch or "",
            "test_results": tests,
            "metrics": att.scores,
            "extra": {"changed_files": att.changed_files, "diff_stats": att.diff_stats, "static_analysis": att.static_analysis, "status": att.status},
        }

    review = HumanReview(
        project_id=task.project_id,
        batch=batch,
        kind="coding",
        task_prompt=task.problem_statement + (f"\n\nExpected behaviour:\n{task.expected_behavior}" if task.expected_behavior else ""),
        candidate_a=candidate(a),
        candidate_b=candidate(b),
        source_type="coding_comparison",
        source_id=body.comparison_id,
        source_key=task.name,
        rubric=DEFAULT_RUBRIC,
        required_reviews=body.required_reviews,
        data_origin="synthetic" if task.is_synthetic else "real",
    )
    db.add(review)
    audit(db, user, "review.from_coding", "human_review", review.id, comparison_id=str(body.comparison_id))
    db.commit()
    return _review_out(db, review, user)


# ------------------------------------------------------------------------------------------ reading


@router.get("")
def list_reviews(
    db: DB,
    user: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID | None = None,
    batch: str | None = None,
    status: str | None = None,
    pending_for_me: bool = False,
) -> Any:
    stmt = select(HumanReview).order_by(HumanReview.created_at, HumanReview.id)
    if project_id:
        stmt = stmt.where(HumanReview.project_id == project_id)
    if batch:
        stmt = stmt.where(HumanReview.batch == batch)
    if status:
        stmt = stmt.where(HumanReview.status == status)
    if pending_for_me:
        done = select(PreferenceAnnotation.review_id).where(PreferenceAnnotation.reviewer_label == user.email, PreferenceAnnotation.annotator_type == "human", PreferenceAnnotation.is_current.is_(True))
        stmt = stmt.where(HumanReview.id.not_in(done), HumanReview.status.in_(("open", "needs_adjudication")))
    rows, total = paginate(db, stmt, paging)
    return make_page([_review_out(db, r, user) for r in rows], total, paging)


@router.get("/batches")
def list_batches(db: DB, user: CurrentUser, project_id: uuid.UUID | None = None) -> Any:
    """Review batches with progress counters."""
    stmt = select(HumanReview.batch, HumanReview.status, HumanReview.kind, HumanReview.data_origin, func.count()).group_by(
        HumanReview.batch, HumanReview.status, HumanReview.kind, HumanReview.data_origin
    )
    if project_id:
        stmt = stmt.where(HumanReview.project_id == project_id)
    out: dict[str, dict[str, Any]] = {}
    for batch, status, kind, origin, n in db.execute(stmt).all():
        entry = out.setdefault(batch, {"batch": batch, "total": 0, "open": 0, "needs_adjudication": 0, "resolved": 0, "invalid": 0, "kinds": [], "data_origins": []})
        entry[status] += n
        entry["total"] += n
        if kind not in entry["kinds"]:
            entry["kinds"].append(kind)
        if origin not in entry["data_origins"]:
            entry["data_origins"].append(origin)
    mine_stmt = (
        select(HumanReview.batch, func.count())
        .join(PreferenceAnnotation, PreferenceAnnotation.review_id == HumanReview.id)
        .where(PreferenceAnnotation.reviewer_label == user.email, PreferenceAnnotation.annotator_type == "human", PreferenceAnnotation.is_current.is_(True))
        .group_by(HumanReview.batch)
    )
    if project_id:
        mine_stmt = mine_stmt.where(HumanReview.project_id == project_id)
    for batch, n in db.execute(mine_stmt).all():
        if batch in out:
            out[batch]["annotated_by_me"] = n
    return sorted(out.values(), key=lambda b: b["batch"])


@router.get("/next")
def next_review(db: DB, user: Reviewer, project_id: uuid.UUID | None = None, batch: str | None = None) -> Any:
    """The next item this reviewer has not annotated yet (or ``null`` when the queue is empty)."""
    done = select(PreferenceAnnotation.review_id).where(PreferenceAnnotation.reviewer_label == user.email, PreferenceAnnotation.annotator_type == "human", PreferenceAnnotation.is_current.is_(True))
    stmt = select(HumanReview).where(HumanReview.id.not_in(done), HumanReview.status == "open").order_by(HumanReview.created_at, HumanReview.id)
    if project_id:
        stmt = stmt.where(HumanReview.project_id == project_id)
    if batch:
        stmt = stmt.where(HumanReview.batch == batch)
    review = db.scalars(stmt.limit(1)).first()
    return {"review_id": str(review.id) if review else None}


@router.get("/{review_id}/blind")
def blind_view(review_id: uuid.UUID, db: DB, user: Reviewer) -> Any:
    """What a reviewer sees: the task and two anonymised responses in a randomized, stable order."""
    review = get_or_404(db, HumanReview, review_id, "review")
    a_first = presentation_order(str(review.id), user.email)
    first, second = (review.candidate_a, review.candidate_b) if a_first else (review.candidate_b, review.candidate_a)
    mine = db.scalar(
        select(PreferenceAnnotation).where(
            PreferenceAnnotation.review_id == review.id, PreferenceAnnotation.reviewer_label == user.email,
            PreferenceAnnotation.annotator_type == "human", PreferenceAnnotation.is_current.is_(True),
        )  # fmt: skip
    )
    my_annotation = None
    if mine is not None:
        flip = {"A": "1" if mine.a_shown_first else "2", "B": "2" if mine.a_shown_first else "1", "tie": "tie", "na": "na"}
        my_annotation = {
            "outcome": mine.outcome,
            "preference": to_displayed(mine.preference, mine.a_shown_first) if mine.preference else None,
            "criteria": {k: {"winner": flip[v["winner"]], "rationale": v.get("rationale", "")} for k, v in (mine.criteria or {}).items()},
            "rationale": mine.rationale,
            "revision": mine.revision,
        }
    return {
        "id": str(review.id),
        "batch": review.batch,
        "kind": review.kind,
        "status": review.status,
        "task_prompt": review.task_prompt,
        "reference": review.reference,
        "response_1": _blind_side(first),
        "response_2": _blind_side(second),
        "rubric": review.rubric,
        "data_origin": review.data_origin,
        "is_calibration": False,  # never disclosed to the reviewer
        "my_annotation": my_annotation,
    }


@router.get("/{review_id}")
def review_detail(review_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Unblinded detail with every annotation (editors only: reveals which model is which)."""
    review = get_or_404(db, HumanReview, review_id, "review")
    annotations = list(db.scalars(select(PreferenceAnnotation).where(PreferenceAnnotation.review_id == review.id).order_by(PreferenceAnnotation.created_at)))
    current_humans = [_record(a) for a in annotations if a.is_current and a.annotator_type == "human"]
    out = _review_out(db, review, user)
    out.update(
        {
            "task_prompt": review.task_prompt,
            "reference": review.reference,
            "candidate_a": review.candidate_a,
            "candidate_b": review.candidate_b,
            "rubric": review.rubric,
            "gold_preference": review.gold_preference,
            "consensus": consensus(current_humans, review.required_reviews).model_dump(),
            "adjudication": {"outcome": review.adjudicated_outcome, "preference": review.adjudicated_preference, "note": review.adjudication_note} if review.adjudicated_outcome else None,
            "annotations": [_annotation_out(a) for a in annotations if a.is_current],
            "history": [_annotation_out(a) for a in annotations if not a.is_current],
        }
    )
    return out


# --------------------------------------------------------------------------------------- annotating


def _store_annotation(
    db: Any, review: HumanReview, *, reviewer_label: str, reviewer_id: uuid.UUID | None, annotator_type: str, a_shown_first: bool,
    outcome: str, preference: int | None, criteria: dict[str, Any], rationale: str, time_spent_s: float | None = None,
) -> PreferenceAnnotation:  # fmt: skip
    previous = db.scalar(
        select(PreferenceAnnotation).where(
            PreferenceAnnotation.review_id == review.id, PreferenceAnnotation.reviewer_label == reviewer_label,
            PreferenceAnnotation.annotator_type == annotator_type, PreferenceAnnotation.is_current.is_(True),
        )  # fmt: skip
    )
    revision = 1
    if previous is not None:
        previous.is_current = False  # kept as review history
        revision = previous.revision + 1
        db.flush()
    row = PreferenceAnnotation(
        review_id=review.id, reviewer_id=reviewer_id, reviewer_label=reviewer_label, revision=revision, annotator_type=annotator_type,
        a_shown_first=a_shown_first, outcome=outcome, preference=preference, criteria=criteria, rationale=rationale, time_spent_s=time_spent_s,
    )  # fmt: skip
    db.add(row)
    db.flush()
    return row


@router.post("/{review_id}/annotations", status_code=201)
def annotate(review_id: uuid.UUID, body: AnnotationIn, db: DB, user: Reviewer) -> Any:
    """Submit (or revise) the caller's independent judgement. Ratings arrive in blinded orientation and
    are stored in canonical orientation together with the presentation order that was used."""
    review = get_or_404(db, HumanReview, review_id, "review")
    if review.adjudicated_outcome is not None:
        raise Conflict("this review has been adjudicated and is closed")
    a_first = presentation_order(str(review.id), user.email)
    preference = to_canonical(body.preference, a_first) if body.preference is not None else None
    criteria = {k: {"winner": winner_to_canonical(v.winner, a_first), "rationale": v.rationale.strip()} for k, v in body.criteria.items()}
    problems = validate_annotation(body.outcome, preference, criteria, body.rationale, review.rubric or DEFAULT_RUBRIC)
    if problems:
        raise Unprocessable("annotation is incomplete", details=problems)
    row = _store_annotation(
        db, review, reviewer_label=user.email, reviewer_id=user.id, annotator_type="human", a_shown_first=a_first,
        outcome=body.outcome, preference=preference, criteria=criteria, rationale=body.rationale.strip(), time_spent_s=body.time_spent_s,
    )  # fmt: skip
    refresh_status(db, review)
    audit(db, user, "review.annotate", "human_review", review.id, revision=row.revision)
    db.commit()
    # deliberately does not reveal other reviewers' judgements or model identities
    return {"id": str(row.id), "revision": row.revision, "review_status": review.status}


class SyntheticAnnotationIn(BaseModel):
    reviewer_label: str = Field(..., min_length=1, max_length=200, description="Name of the simulated reviewer")
    outcome: str = "preference"
    preference: int | None = Field(None, ge=1, le=8, description="Canonical orientation (1 = strongly prefer A)")
    rationale: str = "Synthetic demonstration annotation."


@router.post("/{review_id}/synthetic-annotations", status_code=201)
def add_synthetic_annotation(review_id: uuid.UUID, body: SyntheticAnnotationIn, db: DB, user: Editor) -> Any:
    """Store a simulated annotation for demonstrations and tests. It is saved with
    ``annotator_type='synthetic'``, never counts towards a review's human consensus, and is only ever
    exported in a file of its own."""
    review = get_or_404(db, HumanReview, review_id, "review")
    if body.outcome not in OUTCOMES or (body.outcome == "preference") != (body.preference is not None):
        raise Unprocessable("invalid outcome / preference combination")
    label = f"synthetic:{body.reviewer_label}"
    row = _store_annotation(
        db, review, reviewer_label=label, reviewer_id=None, annotator_type="synthetic", a_shown_first=presentation_order(str(review.id), label),
        outcome=body.outcome, preference=body.preference, criteria={}, rationale=body.rationale,
    )  # fmt: skip
    audit(db, user, "review.synthetic_annotation", "human_review", review.id)
    db.commit()
    return {"id": str(row.id), "annotator_type": "synthetic", "revision": row.revision}


@router.post("/{review_id}/adjudicate")
def adjudicate(review_id: uuid.UUID, body: AdjudicationIn, db: DB, user: Editor) -> Any:
    """Resolve a disagreement. The adjudicated result overrides the consensus in exports."""
    review = get_or_404(db, HumanReview, review_id, "review")
    if body.outcome not in OUTCOMES:
        raise Unprocessable(f"outcome must be one of {', '.join(OUTCOMES)}")
    if (body.outcome == "preference") != (body.preference is not None):
        raise Unprocessable("a preference rating is required for outcome 'preference' and forbidden otherwise")
    review.adjudicated_outcome = body.outcome
    review.adjudicated_preference = body.preference
    review.adjudicated_by = user.id
    review.adjudication_note = body.note
    refresh_status(db, review)
    audit(db, user, "review.adjudicate", "human_review", review.id, outcome=body.outcome)
    db.commit()
    return _review_out(db, review, user)


@router.post("/auto-annotate", status_code=202)
def auto_annotate(body: AutoAnnotateIn, db: DB, user: Editor) -> Any:
    """Queue automated (LLM judge) annotations for a batch. Stored with ``annotator_type='automated'`` and
    never mixed with human annotations."""
    get_project(db, body.project_id)
    judge = get_or_404(db, ModelConfigRow, body.judge_model_config_id, "judge model configuration")
    n = db.scalar(select(func.count()).select_from(HumanReview).where(HumanReview.project_id == body.project_id, HumanReview.batch == body.batch)) or 0
    if n == 0:
        raise NotFound(f"batch '{body.batch}' has no review items")
    audit(db, user, "review.auto_annotate", "human_review", None, batch=body.batch, judge=judge.name)
    db.commit()
    job_id = dispatch("reviews.auto_annotate", body.project_id, body.batch, body.judge_model_config_id)
    return {"job_id": job_id, "batch": body.batch, "items": n, "annotator_type": "automated"}


# ----------------------------------------------------------------------------- agreement and export


def _batch_reviews(db: Any, project_id: uuid.UUID | None, batch: str | None) -> list[HumanReview]:
    stmt = select(HumanReview)
    if project_id:
        stmt = stmt.where(HumanReview.project_id == project_id)
    if batch:
        stmt = stmt.where(HumanReview.batch == batch)
    return list(db.scalars(stmt.order_by(HumanReview.created_at, HumanReview.id)))


def _batch_annotations(db: Any, reviews: list[HumanReview], annotator_type: str) -> list[PreferenceAnnotation]:
    ids = [r.id for r in reviews]
    if not ids:
        return []
    return list(
        db.scalars(
            select(PreferenceAnnotation).where(
                PreferenceAnnotation.review_id.in_(ids), PreferenceAnnotation.is_current.is_(True), PreferenceAnnotation.annotator_type == annotator_type
            )
        )
    )


@router.get("/stats/agreement")
def agreement(
    db: DB,
    _: CurrentUser,
    project_id: uuid.UUID | None = None,
    batch: str | None = None,
    annotator_type: Annotated[str, Query(pattern="^(human|automated|synthetic)$")] = "human",
) -> Any:
    """Reviewer agreement: percentage agreement, Cohen's kappa, weighted kappa and Krippendorff's alpha,
    plus position-bias and calibration diagnostics. Computed per annotator type, never mixed."""
    reviews = _batch_reviews(db, project_id, batch)
    rows = _batch_annotations(db, reviews, annotator_type)
    records = [_record(a) for a in rows]
    # Automated pairwise judgements are asked in both presentation orders (see tasks/reviews.py).
    checks = [c for a in rows if isinstance(c := (a.criteria or {}).get("_order_check"), dict)]
    order_consistency = None
    if checks:
        inconsistent = [c for c in checks if not c.get("consistent")]
        flips_to_first = sum(int(c.get("first_position_picks", 0)) for c in inconsistent)
        calls = 2 * len(inconsistent)
        order_consistency = {
            "n_comparisons": len(checks),
            "consistent": len(checks) - len(inconsistent),
            "inconsistent": len(inconsistent),
            "consistency_rate": (len(checks) - len(inconsistent)) / len(checks),
            "first_position_pick_rate_when_inconsistent": flips_to_first / calls if calls else None,
            "note": "Each comparison was judged in both orders; inconsistent comparisons have no winner and are excluded from exports.",
        }
    gold = {str(r.id): r.gold_preference for r in reviews if r.is_calibration and r.gold_preference is not None}
    return {
        "annotator_type": annotator_type,
        "agreement": agreement_report(records).model_dump(),
        # for order-checked automated judgements the stored single order is not meaningful: use order_consistency
        "position_bias": position_bias([] if checks else records).model_dump(),
        "order_consistency": order_consistency,
        "calibration": [c.model_dump() for c in calibration_report(records, gold)],
        "status_counts": {s: sum(r.status == s for r in reviews) for s in ("open", "needs_adjudication", "resolved", "invalid")},
    }


def _final(review: HumanReview, records: list[AnnotationRecord]) -> tuple[str | None, float | None, str]:
    """(direction, mean preference, how it was decided)."""
    if review.adjudicated_outcome is not None:
        pref = review.adjudicated_preference
        return direction(review.adjudicated_outcome, pref), float(pref) if pref else None, "adjudicated"
    result = consensus(records, review.required_reviews)
    if result.status == "agreed":
        return result.direction, result.mean_preference, "consensus"
    return None, None, result.status


@router.get("/export/preferences")
def export_preferences(
    db: DB,
    user: Editor,
    project_id: uuid.UUID | None = None,
    batch: str | None = None,
    format: Annotated[str, Query(pattern="^(preference|raw)$")] = "preference",
    annotator_type: Annotated[str, Query(pattern="^(human|automated|synthetic)$")] = "human",
    include_calibration: bool = False,
) -> Response:
    """Export a preference dataset as JSONL.

    * ``preference`` — one record per resolved comparison: ``prompt``, ``chosen``, ``rejected``,
      ``preference_strength``, ``metadata`` and ``provenance`` (directly usable for DPO-style training).
      Ties, invalid comparisons, unresolved disagreements and under-reviewed items are excluded and
      counted in the response headers.
    * ``raw`` — one record per current annotation.

    Exactly one annotator type is exported per file so human, automated and synthetic labels never mix.
    """
    reviews = [r for r in _batch_reviews(db, project_id, batch) if include_calibration or not r.is_calibration]
    by_review: dict[uuid.UUID, list[PreferenceAnnotation]] = {}
    for a in _batch_annotations(db, reviews, annotator_type):
        by_review.setdefault(a.review_id, []).append(a)
    lines: list[str] = []
    excluded = {"no_winner": 0, "unresolved": 0}
    for review in reviews:
        annotations = by_review.get(review.id, [])
        if format == "raw":
            for a in annotations:
                lines.append(json.dumps({**_annotation_out(a), "prompt": review.task_prompt, "batch": review.batch, "data_origin": review.data_origin}, ensure_ascii=False))
            continue
        records = [_record(a) for a in annotations]
        final, mean_pref, decided_by = _final(review, records) if annotator_type == "human" else (
            (consensus(records, 1).direction, consensus(records, 1).mean_preference, "automated") if records else (None, None, "pending")
        )
        if final is None:
            excluded["unresolved"] += 1
            continue

        def text(candidate: dict[str, Any]) -> str:
            return candidate.get("diff") or candidate.get("output_text") or ""

        record = preference_record(
            prompt=review.task_prompt,
            response_a=text(review.candidate_a),
            response_b=text(review.candidate_b),
            final_direction=final,
            mean_preference=mean_pref,
            metadata={"kind": review.kind, "batch": review.batch, "reference": review.reference, "is_calibration": review.is_calibration},
            provenance={
                "review_id": str(review.id),
                "annotator_type": annotator_type,
                "data_origin": review.data_origin,
                "decided_by": decided_by,
                "n_annotations": len(records),
                "reviewers": sorted(r.reviewer for r in records),
                "preferences": [r.preference for r in records],
                "source_type": review.source_type,
                "source_id": str(review.source_id) if review.source_id else None,
                "source_key": review.source_key,
                "chosen_label": (review.candidate_a if final == "A" else review.candidate_b).get("label"),
                "rejected_label": (review.candidate_b if final == "A" else review.candidate_a).get("label"),
                "exported_at": datetime.now().astimezone().isoformat(),
            },
        )
        if record is None:
            excluded["no_winner"] += 1
            continue
        lines.append(json.dumps(record, ensure_ascii=False))
    audit(db, user, "review.export", "human_review", None, batch=batch, format=format, annotator_type=annotator_type, records=len(lines))
    db.commit()
    name = f"preferences-{batch or 'all'}-{annotator_type}-{format}.jsonl".replace('"', "")
    return Response(
        "\n".join(lines) + ("\n" if lines else ""),
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="{name}"',
            "X-Records": str(len(lines)),
            "X-Excluded-No-Winner": str(excluded["no_winner"]),
            "X-Excluded-Unresolved": str(excluded["unresolved"]),
            "Access-Control-Expose-Headers": "X-Records, X-Excluded-No-Winner, X-Excluded-Unresolved, Content-Disposition",
        },
    )
