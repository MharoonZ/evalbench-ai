"""Automated (LLM judge) pairwise annotations. Kept strictly separate from human annotations."""

from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import select

from eval_engine.core.types import JudgeConfig
from eval_engine.human import presentation_order
from eval_engine.scorers.judge import JudgeError, JudgeRunner
from evalbench_api.db import session_scope
from evalbench_api.jobs import job
from evalbench_api.models import HumanReview, ModelConfigRow
from evalbench_api.services.converters import model_row_to_config

log = logging.getLogger("evalbench.reviews")


@job("reviews.auto_annotate")
def auto_annotate(project_id: str, batch: str, judge_model_config_id: str) -> None:
    from evalbench_api.routers.reviews import _store_annotation

    with session_scope() as db:
        judge_row = db.get(ModelConfigRow, uuid.UUID(str(judge_model_config_id)))
        if judge_row is None:
            return
        cfg = model_row_to_config(judge_row)
        reviews = list(db.scalars(select(HumanReview).where(HumanReview.project_id == uuid.UUID(str(project_id)), HumanReview.batch == batch)))
        runner = JudgeRunner(JudgeConfig(model=cfg))
        label = f"judge:{cfg.name}"

        async def run() -> None:
            for review in reviews:
                # the judge also gets a randomized order so automated position bias can be measured
                a_first = presentation_order(str(review.id), label)
                first, second = (review.candidate_a, review.candidate_b) if a_first else (review.candidate_b, review.candidate_a)

                def text(c: dict) -> str:  # type: ignore[type-arg]
                    return c.get("diff") or c.get("output_text") or ""

                try:
                    verdict = await runner.judge_pair(review.task_prompt, text(first), text(second), reference=review.reference)
                except JudgeError as exc:
                    log.warning("judge failed for review %s: %s", review.id, exc)
                    continue  # a failed judgement is simply absent; it is never recorded as a tie
                if verdict.winner == "tie":
                    outcome, preference = "tie", None
                else:
                    first_wins = verdict.winner == "A"
                    outcome, preference = "preference", 2 if (first_wins == a_first) else 7
                _store_annotation(
                    db, review, reviewer_label=label, reviewer_id=None, annotator_type="automated", a_shown_first=a_first,
                    outcome=outcome, preference=preference, criteria={}, rationale=verdict.rationale or "automated judgement",
                )  # fmt: skip
            await runner.aclose()

        asyncio.run(run())
