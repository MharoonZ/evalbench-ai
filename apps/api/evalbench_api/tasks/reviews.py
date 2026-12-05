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

                def text(c: dict) -> str:  # type: ignore[type-arg]
                    return c.get("diff") or c.get("output_text") or ""

                # Each comparison is judged in BOTH presentation orders. A verdict counts only when the
                # two agree; a judge that flips with the order has not told us which answer is better.
                try:
                    checked = await runner.judge_pair_both_orders(
                        review.task_prompt, text(review.candidate_a), text(review.candidate_b), reference=review.reference
                    )
                except JudgeError as exc:
                    log.warning("judge failed for review %s: %s", review.id, exc)
                    continue  # a failed judgement is simply absent; it is never recorded as a tie
                order_check = {"forward": checked.forward, "swapped": checked.swapped, "consistent": checked.consistent, "first_position_picks": checked.first_position_picks}
                if not checked.consistent:
                    outcome, preference = "insufficient_evidence", None
                    rationale = f"Order-inconsistent judgement: picked {checked.forward} with A first and {checked.swapped} with B first. No winner recorded."
                elif checked.winner == "tie":
                    outcome, preference, rationale = "tie", None, checked.rationale or "automated judgement: tie in both orders"
                else:
                    outcome, preference = "preference", 2 if checked.winner == "A" else 7
                    rationale = checked.rationale or "automated judgement, consistent in both orders"
                _store_annotation(
                    db, review, reviewer_label=label, reviewer_id=None, annotator_type="automated", a_shown_first=presentation_order(str(review.id), label),
                    outcome=outcome, preference=preference, criteria={"_order_check": order_check}, rationale=rationale,
                )  # fmt: skip
            await runner.aclose()

        asyncio.run(run())
