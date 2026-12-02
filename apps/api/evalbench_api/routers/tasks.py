"""Reusable, versioned evaluation task definitions."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from eval_engine.core.types import EvaluationTask, ScorerSpec
from eval_engine.scorers import UnknownScorerError, create_scorer
from evalbench_api.deps import (
    DB,
    CurrentUser,
    Editor,
    Page,
    Paging,
    audit,
    get_or_404,
    get_project,
    make_page,
    paginate,
)
from evalbench_api.errors import Unprocessable
from evalbench_api.models import EvaluationTaskRow, ModelConfigRow
from evalbench_api.schemas.common import ORM

router = APIRouter(prefix="/tasks", tags=["evaluation tasks"])


class TaskIn(BaseModel):
    project_id: uuid.UUID
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    task_type: str = "generation"
    prompt_template: str = "{input}"
    scorers: list[ScorerSpec] = Field(..., min_length=1)
    pass_threshold: float = Field(0.5, ge=0, le=1)
    primary_metric: str | None = None
    judge_model_config_id: uuid.UUID | None = None


class TaskOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    version: int
    description: str
    task_type: str
    definition: dict[str, Any]
    judge_model_config_id: uuid.UUID | None
    archived: bool
    created_at: datetime


def validate_task(body: TaskIn, db: Any) -> EvaluationTask:
    keys = [s.key for s in body.scorers]
    if len(set(keys)) != len(keys):
        raise Unprocessable("scorer keys must be unique; use 'alias' when a scorer is used more than once")
    needs_judge = False
    for spec in body.scorers:
        try:
            scorer = create_scorer(spec)
        except UnknownScorerError as exc:
            raise Unprocessable(str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise Unprocessable(str(exc)) from exc
        needs_judge = needs_judge or scorer.kind.value == "model_based"
    if body.primary_metric and body.primary_metric not in keys:
        raise Unprocessable(f"primary_metric '{body.primary_metric}' is not one of the scorer keys {keys}")
    if needs_judge and body.judge_model_config_id is None:
        raise Unprocessable("this task uses model-based scorers and needs judge_model_config_id")
    if body.judge_model_config_id:
        judge = get_or_404(db, ModelConfigRow, body.judge_model_config_id, "judge model configuration")
        if judge.project_id != body.project_id:
            raise Unprocessable("the judge model belongs to a different project")
    return EvaluationTask(
        name=body.name,
        description=body.description,
        task_type=body.task_type,
        prompt_template=body.prompt_template,
        scorers=body.scorers,
        pass_threshold=body.pass_threshold,
        primary_metric=body.primary_metric,
    )


@router.get("", response_model=Page[TaskOut])
def list_tasks(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID | None = None, latest_only: bool = True) -> Any:
    stmt = select(EvaluationTaskRow).where(EvaluationTaskRow.archived.is_(False)).order_by(EvaluationTaskRow.created_at.desc())
    if project_id:
        stmt = stmt.where(EvaluationTaskRow.project_id == project_id)
    if latest_only:
        latest = select(EvaluationTaskRow.project_id, EvaluationTaskRow.name, func.max(EvaluationTaskRow.version).label("v")).group_by(EvaluationTaskRow.project_id, EvaluationTaskRow.name).subquery()
        stmt = stmt.join(latest, (EvaluationTaskRow.project_id == latest.c.project_id) & (EvaluationTaskRow.name == latest.c.name) & (EvaluationTaskRow.version == latest.c.v))
    rows, total = paginate(db, stmt, paging)
    return make_page(rows, total, paging)


@router.post("", response_model=TaskOut, status_code=201)
def create_task(body: TaskIn, db: DB, user: Editor) -> Any:
    """Create a task. Re-using an existing name creates the next version; old versions stay intact."""
    get_project(db, body.project_id)
    task = validate_task(body, db)
    latest = db.scalar(select(func.max(EvaluationTaskRow.version)).where(EvaluationTaskRow.project_id == body.project_id, EvaluationTaskRow.name == body.name)) or 0
    row = EvaluationTaskRow(
        project_id=body.project_id,
        name=body.name,
        version=latest + 1,
        description=body.description,
        task_type=body.task_type,
        definition=task.model_dump(mode="json", exclude={"judge"}),
        judge_model_config_id=body.judge_model_config_id,
    )
    db.add(row)
    audit(db, user, "task.create", "evaluation_task", row.id, version=row.version)
    db.commit()
    return row


@router.get("/{task_id}", response_model=TaskOut)
def get_task(task_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return get_or_404(db, EvaluationTaskRow, task_id, "evaluation task")


@router.get("/{task_id}/versions", response_model=list[TaskOut])
def task_versions(task_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    task = get_or_404(db, EvaluationTaskRow, task_id, "evaluation task")
    return list(
        db.scalars(select(EvaluationTaskRow).where(EvaluationTaskRow.project_id == task.project_id, EvaluationTaskRow.name == task.name).order_by(EvaluationTaskRow.version.desc()))
    )


@router.delete("/{task_id}", status_code=204)
def archive_task(task_id: uuid.UUID, db: DB, user: Editor) -> None:
    task = get_or_404(db, EvaluationTaskRow, task_id, "evaluation task")
    task.archived = True
    audit(db, user, "task.archive", "evaluation_task", task.id)
    db.commit()
