"""Retrieval and generation metrics.

Retrieval metrics are exact functions of a binary *gain list* (one entry per rank, after duplicates have
been collapsed) and are verified against hand-computed values in the unit tests. The lexical generation
metrics are **heuristics** - cheap, deterministic proxies that are useful for regression tracking and for
triage, not measurements of truth. The ``judge_*`` variants are **model-based estimates**.

A value that could not be measured is reported with a non-OK status and ``value=None`` - never as 0.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import EvaluationSample, MetricKind, MetricResult, MetricStatus
from eval_engine.rag.generation import is_abstention, strip_citations
from eval_engine.rag.lexical import content_tokens, coverage, numbers, split_sentences
from eval_engine.rag.types import Citation, RagQuestion, ScoredChunk
from eval_engine.scorers.judge import JudgeError, JudgeRunner
from eval_engine.scorers.text import token_f1, tokenize

RETRIEVAL_METRICS = ("precision_at_k", "recall_at_k", "hit_rate", "mrr", "map", "ndcg_at_k")
GENERATION_METRICS = ("answer_correctness", "answer_relevance", "context_relevance", "faithfulness", "citation_correctness", "unsupported_claim_rate")
JUDGE_METRICS = ("judge_answer_correctness", "judge_answer_relevance", "judge_faithfulness")
LOWER_IS_BETTER = frozenset({"unsupported_claim_rate"})

# --------------------------------------------------------------------------------------------------
# Rank metrics over a binary gain list
# --------------------------------------------------------------------------------------------------


def precision_at_k(gains: Sequence[bool], k: int) -> float:
    """Relevant results in the top ``k`` divided by ``k`` (not by the number returned: an empty slot is
    a wasted slot)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return sum(gains[:k]) / k


def recall_at_k(gains: Sequence[bool], n_relevant: int, k: int) -> float | None:
    """Relevant results in the top ``k`` divided by the number of relevant items; ``None`` if there are none."""
    if n_relevant <= 0:
        return None
    return min(1.0, sum(gains[:k]) / n_relevant)


def hit_at_k(gains: Sequence[bool], k: int) -> float:
    """1 if any of the top ``k`` results is relevant, else 0. Its mean over questions is the hit rate."""
    return 1.0 if any(gains[:k]) else 0.0


def reciprocal_rank(gains: Sequence[bool], k: int | None = None) -> float:
    """1 / rank of the first relevant result (within the top ``k``), 0 if there is none. Mean = MRR."""
    for rank, gain in enumerate(gains[:k] if k else gains, start=1):
        if gain:
            return 1.0 / rank
    return 0.0


def average_precision(gains: Sequence[bool], n_relevant: int, k: int | None = None) -> float | None:
    """``(1 / n_relevant) · Σ_i P@i · gain_i`` over the top ``k``. Dividing by the number of relevant items
    (not by the number found) penalises relevant items that were never retrieved. Mean = MAP."""
    if n_relevant <= 0:
        return None
    hits, total = 0, 0.0
    for rank, gain in enumerate(gains[:k] if k else gains, start=1):
        if gain:
            hits += 1
            total += hits / rank
    return min(1.0, total / n_relevant)


def ndcg_at_k(gains: Sequence[bool], n_relevant: int, k: int) -> float | None:
    """Binary-gain NDCG: ``DCG = Σ_i gain_i / log2(i + 1)``, ideal DCG = the first ``min(n_relevant, k)``
    ranks all relevant."""
    if n_relevant <= 0:
        return None
    dcg = sum(1.0 / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1) if gain)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_relevant, k) + 1))
    return min(1.0, dcg / ideal)


# --------------------------------------------------------------------------------------------------
# Relevance labelling
# --------------------------------------------------------------------------------------------------


class RelevanceJudgement(BaseModel):
    """Which retrieved chunks satisfy which *relevance unit* of a question.

    A unit is a relevant document (document level) or a labelled evidence passage (chunk level).
    """

    level: Literal["document", "chunk"]
    units: list[str] = Field(default_factory=list, description="Everything that must be found")
    chunk_units: list[list[str]] = Field(default_factory=list, description="Units satisfied by each retrieved chunk, in rank order")
    gains: list[bool] = Field(default_factory=list, description="Collapsed binary gain list")
    unit_spans: dict[str, tuple[str, int, int]] = Field(default_factory=dict, description="Chunk level: unit -> (doc_key, start, end) of the evidence passage")
    note: str | None = None

    def covered(self, positions: Sequence[int] | None = None) -> set[str]:
        rows = self.chunk_units if positions is None else [self.chunk_units[i] for i in positions]
        return {u for row in rows for u in row}


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Case-folded text with whitespace runs collapsed, plus the original offset of every kept character."""
    out: list[str] = []
    offsets: list[int] = []
    previous_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not previous_space:
                out.append(" ")
                offsets.append(i)
            previous_space = True
        else:
            out.append(ch.lower())
            offsets.append(i)
            previous_space = False
    return "".join(out), offsets


def locate_evidence(document_text: str, evidence: str) -> tuple[int, int] | None:
    """Character span of an evidence passage in a document, ignoring case and whitespace differences
    (PDF extraction and Markdown cleaning change line breaks). ``None`` if it does not occur."""
    haystack, offsets = _normalise_with_map(document_text)
    needle = _normalise_with_map(evidence)[0].strip()
    if not needle:
        return None
    start = haystack.find(needle)
    if start == -1:
        return None
    return offsets[start], offsets[start + len(needle) - 1] + 1


def judge_relevance(
    question: RagQuestion,
    retrieved: Sequence[ScoredChunk],
    document_texts: Mapping[str, str] | None = None,
    level: Literal["auto", "document", "chunk"] = "auto",
) -> RelevanceJudgement | None:
    """Label the retrieved chunks and collapse duplicates. ``None`` when the question has no labels.

    **Document level** - a chunk is relevant iff its document is in ``relevant_doc_ids``. Only the first
    chunk of each document is kept in the ranking; later chunks of the same document (relevant or not)
    are removed and everything below moves up. So three chunks of the one relevant document in a top-3
    give ``gains = [1]`` and ``P@3 = 1/3``, not ``3/3`` - retrieving the same document thrice is not three
    successes - and recall can never exceed 1.

    **Chunk level** - used when the question carries evidence passages (and their documents' texts are
    available). A chunk is relevant iff it belongs to the evidence's document and *fully contains* the
    passage's character span. A chunk whose passages were all already found at better ranks is a duplicate
    and is removed; irrelevant chunks all stay (each wastes a slot). A passage split across two chunks is
    contained in neither, so no chunk is relevant for it - by design: neither chunk alone shows the model
    the whole evidence.

    ``level='auto'`` picks chunk level when every evidence passage can be located, else document level.
    """
    if not question.relevant_doc_ids:
        return None
    spans: dict[str, tuple[str, int, int]] = {}
    note = None
    if level != "document" and question.evidence and document_texts is not None:
        for i, ev in enumerate(question.evidence):
            span = locate_evidence(document_texts.get(ev.doc_id, ""), ev.text)
            if span is None:
                note = f"evidence passage {i + 1} was not found in document '{ev.doc_id}'; using document-level relevance"
                spans = {}
                break
            spans[f"evidence:{i + 1}"] = (ev.doc_id, span[0], span[1])
    elif level == "chunk":
        note = "no evidence passages are labelled for this question; using document-level relevance"

    if spans:
        chunk_units = [[u for u, (doc, s, e) in spans.items() if c.doc_key == doc and c.start_char <= s and e <= c.end_char] for c in retrieved]
        gains: list[bool] = []
        seen: set[str] = set()
        for units in chunk_units:
            if not units:
                gains.append(False)
            elif set(units) - seen:
                gains.append(True)
                seen.update(units)
        return RelevanceJudgement(level="chunk", units=list(spans), chunk_units=chunk_units, gains=gains, unit_spans=spans, note=note)

    relevant = list(dict.fromkeys(question.relevant_doc_ids))
    chunk_units = [[c.doc_key] if c.doc_key in relevant else [] for c in retrieved]
    gains = []
    seen_docs: set[str] = set()
    for chunk in retrieved:
        if chunk.doc_key in seen_docs:
            continue
        seen_docs.add(chunk.doc_key)
        gains.append(chunk.doc_key in relevant)
    return RelevanceJudgement(level="document", units=relevant, chunk_units=chunk_units, gains=gains, note=note)


def retrieval_metrics(judgement: RelevanceJudgement | None, k: int) -> dict[str, float | None]:
    """All retrieval metrics at cut-off ``k``. Every value is ``None`` for questions without relevance
    labels (e.g. unanswerable questions): there is nothing to find, so the metrics are undefined."""
    if judgement is None:
        return dict.fromkeys(RETRIEVAL_METRICS)
    gains, n = judgement.gains, len(judgement.units)
    return {
        "precision_at_k": precision_at_k(gains, k),
        # coverage-based so that one chunk containing two evidence passages is credited with both
        "recall_at_k": len(judgement.covered()) / n if n else None,
        "hit_rate": hit_at_k(gains, k),
        "mrr": reciprocal_rank(gains, k),
        "map": average_precision(gains, n, k),
        "ndcg_at_k": ndcg_at_k(gains, n, k),
    }


# --------------------------------------------------------------------------------------------------
# Lexical generation metrics (heuristics)
# --------------------------------------------------------------------------------------------------

_MARKER = re.compile(r"\[(\d{1,3})\]")
_LEADING_MARKERS = re.compile(r"^(?:\s*\[\d{1,3}\])+\s*")


class Claim(BaseModel):
    text: str
    markers: list[int] = Field(default_factory=list)
    supported: bool = False
    best_source: int | None = Field(None, description="1-based context position with the highest coverage")
    best_coverage: float = 0.0


def split_claims(answer: str) -> list[Claim]:
    """One claim per sentence of the answer, with the ``[n]`` markers that belong to it.

    A marker belongs to the sentence it is written in, or - when it stands at the very start of a
    sentence, as in ``"Claim one. [1] Claim two."`` - to the sentence before it (models put citations on
    either side of the full stop). Sentences without content words are not claims.
    """
    claims: list[Claim] = []
    for sentence in split_sentences(answer):
        leading = _LEADING_MARKERS.match(sentence)
        if leading and claims:
            claims[-1].markers.extend(int(m) for m in _MARKER.findall(leading.group(0)))
            sentence = sentence[leading.end() :]
        markers = [int(m) for m in _MARKER.findall(sentence)]
        text = strip_citations(sentence)
        if content_tokens(text):
            claims.append(Claim(text=text, markers=markers))
        elif claims:
            claims[-1].markers.extend(markers)
    return claims


def claim_supported_by(claim: str, source: str, threshold: float) -> tuple[bool, float]:
    """Lexical support test: at least ``threshold`` of the claim's distinct content tokens occur in the
    source **and** every number in the claim occurs in the source. The number rule catches the most common
    way an answer can be wrong while sharing nearly all its words with the evidence."""
    cov = coverage(claim, source) or 0.0
    return cov >= threshold and numbers(claim) <= numbers(source), cov


def _contains(answer: str, reference: str) -> bool:
    a, r = tokenize(answer), tokenize(reference)
    return bool(r) and any(a[i : i + len(r)] == r for i in range(len(a) - len(r) + 1))


def _ok(metric: str, value: float, **details: object) -> MetricResult:
    return MetricResult(metric=metric, value=float(value), higher_is_better=metric not in LOWER_IS_BETTER, details={"method": "lexical_heuristic", **details})


def _na(metric: str, reason: str) -> MetricResult:
    return MetricResult(metric=metric, status=MetricStatus.UNSUPPORTED, higher_is_better=metric not in LOWER_IS_BETTER, details={"reason": reason})


def answer_correctness(question: RagQuestion, answer: str) -> MetricResult:
    """Deterministic correctness against the labelled answer.

    * unanswerable question: 1 if the answer abstains, else 0;
    * answerable, answer abstains: 0;
    * otherwise the best value over ``expected_answer`` and ``acceptable_answers`` of: 1 if the normalised
      reference occurs as a contiguous token sequence in the normalised answer, else SQuAD token F1.
      (Containment is needed because RAG answers are sentences while references are short spans.)
    """
    metric = "answer_correctness"
    abstained = is_abstention(answer)
    if not question.answerable:
        return MetricResult(metric=metric, value=float(abstained), details={"method": "abstention_expected", "abstained": abstained})
    references = [r for r in [question.expected_answer, *question.acceptable_answers] if r]
    if not references:
        return MetricResult.missing(metric, "expected_answer")
    if abstained:
        return MetricResult(metric=metric, value=0.0, details={"method": "abstained_on_answerable", "abstained": True})
    text = strip_citations(answer)
    best, contained = 0.0, False
    for ref in references:
        if _contains(text, ref):
            best, contained = 1.0, True
            break
        best = max(best, token_f1(text, ref)[2])
    return MetricResult(metric=metric, value=best, details={"method": "containment_or_token_f1", "contains_reference": contained, "abstained": False})


def lexical_generation_metrics(
    question: RagQuestion,
    answer: str,
    context_chunks: Sequence[ScoredChunk],
    *,
    support_threshold: float = 0.7,
) -> dict[str, MetricResult]:
    """All deterministic generation metrics for one answer. See ``docs/rag-evaluation.md`` for the
    definitions; in short:

    * ``answer_relevance`` - fraction of the question's content tokens that the answer mentions;
    * ``context_relevance`` - mean over context chunks of the fraction of question content tokens in the chunk;
    * ``faithfulness`` - supported claims / claims (:func:`claim_supported_by` against the best single chunk);
    * ``unsupported_claim_rate`` - ``1 - faithfulness`` (lower is better);
    * ``citation_correctness`` - citations whose cited chunk supports the sentence they are attached to,
      divided by all citations; 0 when a non-abstaining answer cites nothing.
    """
    out: dict[str, MetricResult] = {"answer_correctness": answer_correctness(question, answer)}
    abstained = is_abstention(answer)
    texts = [c.text for c in context_chunks]

    if texts:
        per_chunk = [coverage(question.question, t) for t in texts]
        measured = [v for v in per_chunk if v is not None]
        out["context_relevance"] = _ok("context_relevance", sum(measured) / len(measured), per_chunk=per_chunk) if measured else _na("context_relevance", "the question has no content words")
    else:
        out["context_relevance"] = _na("context_relevance", "the context is empty")

    if abstained:
        reason = "the answer is an abstention and makes no claims"
        for key in ("answer_relevance", "faithfulness", "unsupported_claim_rate", "citation_correctness"):
            out[key] = _na(key, reason)
        return out

    relevance = coverage(question.question, strip_citations(answer))
    out["answer_relevance"] = _ok("answer_relevance", relevance) if relevance is not None else _na("answer_relevance", "the question has no content words")

    claims = split_claims(answer)
    if not claims:
        for key in ("faithfulness", "unsupported_claim_rate", "citation_correctness"):
            out[key] = _na(key, "the answer contains no checkable claims")
        return out
    for claim in claims:
        for position, text in enumerate(texts, start=1):
            ok, cov = claim_supported_by(claim.text, text, support_threshold)
            claim.supported = claim.supported or ok
            if cov > claim.best_coverage:
                claim.best_coverage, claim.best_source = cov, position
    faithful = sum(c.supported for c in claims) / len(claims)
    detail = [c.model_dump() for c in claims]
    out["faithfulness"] = _ok("faithfulness", faithful, claims=detail, support_threshold=support_threshold)
    out["unsupported_claim_rate"] = _ok("unsupported_claim_rate", 1.0 - faithful, n_claims=len(claims), n_unsupported=sum(not c.supported for c in claims))

    checked: list[dict[str, object]] = []
    for claim in claims:
        for marker in dict.fromkeys(claim.markers):
            valid = 1 <= marker <= len(texts)
            correct = valid and claim_supported_by(claim.text, texts[marker - 1], support_threshold)[0]
            checked.append({"marker": marker, "valid": valid, "correct": bool(correct), "claim": claim.text[:200]})
    if checked:
        out["citation_correctness"] = _ok("citation_correctness", sum(bool(c["correct"]) for c in checked) / len(checked), citations=checked)
    else:
        out["citation_correctness"] = _ok("citation_correctness", 0.0, citations=[], reason="the answer makes claims but cites no source")
    return out


def cited_relevant_documents(citations: Sequence[Citation], relevant_doc_ids: Sequence[str]) -> bool | None:
    """Label-based cross-check: does at least one valid citation point at a relevant document?"""
    if not relevant_doc_ids:
        return None
    return any(c.valid and c.doc_key in relevant_doc_ids for c in citations)


# --------------------------------------------------------------------------------------------------
# Judge variants (model-based estimates)
# --------------------------------------------------------------------------------------------------


async def judge_generation_metrics(
    judge: JudgeRunner,
    question: RagQuestion,
    answer: str,
    context_chunks: Sequence[ScoredChunk],
    cancel: CancellationToken | None = None,
) -> dict[str, MetricResult]:
    """LLM-judge versions of correctness, answer relevance and faithfulness.

    Each is the judge's 1-5 rating mapped to [0, 1] and is flagged ``kind=model_based`` /
    ``details.estimate=True``. A judge failure (provider error, invalid JSON after retries) yields
    ``status=FAILED`` with no value. The answer and the retrieved text are passed as untrusted, delimited
    data (see ``eval_engine.scorers.judge``).
    """
    kind = MetricKind.MODEL_BASED
    out: dict[str, MetricResult] = {}
    contexts = [c.text for c in context_chunks]

    async def run(metric: str, criterion: str, sample: EvaluationSample) -> MetricResult:
        try:
            verdict = await judge.judge(criterion, sample, answer, cancel=cancel)
        except JudgeError as exc:
            return MetricResult.failed(metric, str(exc)[:500], kind)
        first = verdict["verdicts"][0]
        return MetricResult(
            metric=metric,
            value=float(verdict["normalized"]),
            kind=kind,
            details={
                "estimate": True,
                "method": "llm_judge",
                "criterion": criterion,
                "raw_score": verdict["score"],
                "rationale": first["rationale"],
                "judges": [v["judge"] for v in verdict["verdicts"]],
                "judge_errors": verdict["judge_errors"],
                "prompt_version": verdict["prompt_version"],
                "prompt_fingerprint": verdict["prompt_fingerprint"],
            },
        )

    if question.answerable and question.expected_answer:
        sample = EvaluationSample(id=question.id, input=question.question, expected_output=question.expected_answer)
        out["judge_answer_correctness"] = await run("judge_answer_correctness", "correctness", sample)
    else:
        why = "expected_answer" if question.answerable else "the question is unanswerable; there is no reference answer to judge against"
        out["judge_answer_correctness"] = MetricResult.missing("judge_answer_correctness", why, kind)
    out["judge_answer_relevance"] = await run("judge_answer_relevance", "relevance", EvaluationSample(id=question.id, input=question.question))
    if contexts:
        sample = EvaluationSample(id=question.id, input=question.question, context_documents=contexts)
        out["judge_faithfulness"] = await run("judge_faithfulness", "faithfulness", sample)
    else:
        out["judge_faithfulness"] = MetricResult.missing("judge_faithfulness", "context_documents", kind)
    return out
