"""Failure attribution: *where* in the pipeline did a wrong answer go wrong?

Decision rule (applied per question, in this order)
---------------------------------------------------
0. Not classifiable -> ``stage=None``: the pipeline errored, there is no generator (retrieval-only
   experiment), or correctness could not be measured (no expected answer).
1. ``answer_correctness >= correctness_threshold`` -> ``none`` (no failure), whatever retrieval did.
2. The question is unanswerable and the model answered anyway -> ``generation``. No evidence exists, so
   no retrieval result could have made the answer right; declining was the generator's job.
3. The question has no relevance labels -> ``stage=None`` (cannot tell retrieval from generation).
4. Some required relevance unit (relevant document, or evidence passage at chunk level) is **not among
   the retrieved top-K** -> ``retrieval``.
5. All units were retrieved but some is **not in the prompt context** (cut by the budget) -> ``context``.
6. Otherwise all evidence was in front of the model -> ``generation``.

"All units" is deliberately strict: for a question that needs two documents, finding only one is a
retrieval failure. The rule assigns exactly one stage - the *earliest* one that lost evidence - because
that is the stage that must be fixed first; it does not claim later stages would have succeeded.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from eval_engine.core.types import MetricResult, MetricStatus
from eval_engine.rag.metrics import RelevanceJudgement
from eval_engine.rag.types import Chunk, FailureStage, RagQuestion, ScoredChunk


class Attribution(BaseModel):
    correct: bool | None
    stage: FailureStage | None
    diagnosis: str


def attribute_failure(
    question: RagQuestion,
    correctness: MetricResult | None,
    judgement: RelevanceJudgement | None,
    retrieved: list[ScoredChunk],
    *,
    correctness_threshold: float = 0.5,
    abstained: bool | None = None,
    index_chunks: Iterable[Chunk] | None = None,
) -> Attribution:
    """Apply the decision rule above. ``index_chunks`` (all chunks of the index) only refines the wording
    of retrieval failures: it lets the diagnosis say when *no* chunk contains an evidence passage in full,
    i.e. when the chunking - not the ranking - made the evidence unretrievable."""
    if correctness is None:
        return Attribution(correct=None, stage=None, diagnosis="Not classified: no answer was generated.")
    if correctness.status != MetricStatus.OK or correctness.value is None:
        return Attribution(correct=None, stage=None, diagnosis="Not classified: answer correctness could not be measured (no expected answer).")
    if correctness.value >= correctness_threshold:
        text = "Correct: the model abstained on an unanswerable question." if not question.answerable else "Correct answer."
        return Attribution(correct=True, stage="none", diagnosis=text)
    if not question.answerable:
        return Attribution(
            correct=False,
            stage="generation",
            diagnosis="Generation failure: the corpus does not contain the answer, but the model answered instead of abstaining.",
        )
    if judgement is None:
        return Attribution(correct=False, stage=None, diagnosis="Wrong answer, not classified: the question has no relevance labels.")

    unit_name = "document" if judgement.level == "document" else "evidence passage"
    required = set(judgement.units)
    missing = sorted(required - judgement.covered())
    if missing:
        detail = f"{len(missing)} of {len(required)} required {unit_name}(s) not in the top {len(retrieved)} ({', '.join(missing)})"
        hint = ""
        if judgement.level == "chunk" and any(c.doc_key in question.relevant_doc_ids for c in retrieved):
            hint = " A chunk of a relevant document was retrieved, but not one containing the whole evidence passage."
        if judgement.unit_spans and index_chunks is not None:
            chunks = list(index_chunks)
            split = [
                unit
                for unit in missing
                if not any(c.doc_key == judgement.unit_spans[unit][0] and c.start_char <= judgement.unit_spans[unit][1] and judgement.unit_spans[unit][2] <= c.end_char for c in chunks)
            ]
            if split:
                hint = (
                    f" No chunk of this index contains {', '.join(split)} in full: the chunking split the passage, so no ranking "
                    "could have retrieved it. Use larger chunks or more overlap."
                )
        return Attribution(correct=False, stage="retrieval", diagnosis=f"Retrieval failure: {detail}.{hint}")
    in_context = [i for i, c in enumerate(retrieved) if c.in_context]
    cut = sorted(required - judgement.covered(in_context))
    if cut:
        ranks = [c.rank for c, units in zip(retrieved, judgement.chunk_units, strict=True) if set(units) & set(cut)]
        return Attribution(
            correct=False,
            stage="context",
            diagnosis=(
                f"Context-construction failure: the evidence was retrieved (rank {', '.join(map(str, ranks))}) but cut by the "
                f"context budget; only the top {len(in_context)} chunk(s) fit."
            ),
        )
    if abstained:
        why = "the model abstained although the evidence was in its context"
    else:
        why = "the evidence was in the context but the answer does not match the expected answer"
    return Attribution(correct=False, stage="generation", diagnosis=f"Generation failure: {why}.")
