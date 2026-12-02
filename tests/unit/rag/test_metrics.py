"""Retrieval metrics (reference-checked), relevance labelling, generation heuristics and judge variants."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, ndcg_score

from eval_engine.core.types import JudgeConfig, MetricKind, MetricStatus, ModelConfig
from eval_engine.rag import (
    RagQuestion,
    ScoredChunk,
    answer_correctness,
    average_precision,
    hit_at_k,
    judge_generation_metrics,
    judge_relevance,
    lexical_generation_metrics,
    locate_evidence,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_metrics,
)
from eval_engine.rag.metrics import cited_relevant_documents, claim_supported_by, split_claims
from eval_engine.rag.types import Citation
from eval_engine.scorers.judge import JudgeRunner

T, F = True, False


def sc(doc: str, rank: int, text: str = "", start: int = 0, end: int = 0, in_context: bool = True) -> ScoredChunk:
    return ScoredChunk(chunk_id=f"{doc}#h#{rank}", doc_key=doc, text=text, start_char=start, end_char=end, rank=rank, score=1.0 / rank, retriever="bm25", in_context=in_context)


# ---------------------------------------------------------------------------------- rank metrics


def test_rank_metrics_hand_computed() -> None:
    """gains = [0, 1, 0, 1, 0], 3 relevant items in total (one never retrieved)."""
    gains = [F, T, F, T, F]
    assert precision_at_k(gains, 5) == pytest.approx(2 / 5) and precision_at_k(gains, 1) == 0.0 and precision_at_k(gains, 2) == 0.5
    assert precision_at_k(gains, 10) == pytest.approx(2 / 10)  # divides by k even when fewer results exist
    assert recall_at_k(gains, 3, 5) == pytest.approx(2 / 3) and recall_at_k(gains, 3, 3) == pytest.approx(1 / 3)
    assert hit_at_k(gains, 1) == 0.0 and hit_at_k(gains, 2) == 1.0
    assert reciprocal_rank(gains) == 0.5 and reciprocal_rank(gains, 1) == 0.0 and reciprocal_rank([F, F, F, T]) == 0.25
    # AP = (1/3) * (P@2 + P@4) = (1/3) * (1/2 + 2/4)
    assert average_precision(gains, 3) == pytest.approx(1 / 3)
    assert average_precision(gains, 3, k=3) == pytest.approx((1 / 2) / 3)
    # DCG@5 = 1/log2(3) + 1/log2(5) ; IDCG@5 = 1 + 1/log2(3) + 1/log2(4)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + 0.5)
    assert ndcg_at_k(gains, 3, 5) == pytest.approx(expected) == pytest.approx(0.498189, abs=1e-6)
    # IDCG is capped at k: with k=1 and a relevant top hit the result is perfect
    assert ndcg_at_k([T, F], 3, 1) == 1.0 and ndcg_at_k([F, T], 3, 1) == 0.0


def test_rank_metrics_edge_cases() -> None:
    assert precision_at_k([], 3) == 0.0 and hit_at_k([], 3) == 0.0 and reciprocal_rank([]) == 0.0
    assert recall_at_k([], 2, 3) == 0.0 and average_precision([], 2) == 0.0 and ndcg_at_k([], 2, 3) == 0.0
    # nothing is relevant -> recall-type metrics are undefined (None), never 0
    assert recall_at_k([F, F], 0, 2) is None and average_precision([F], 0) is None and ndcg_at_k([F], 0, 1) is None
    perfect = [T, T, T]
    assert (precision_at_k(perfect, 3), recall_at_k(perfect, 3, 3), reciprocal_rank(perfect), average_precision(perfect, 3), ndcg_at_k(perfect, 3, 3)) == (1.0, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        precision_at_k([T], 0)


@pytest.mark.parametrize("seed", range(8))
def test_ndcg_and_ap_agree_with_sklearn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    gains = [bool(x) for x in rng.integers(0, 2, size=n)]
    missing = int(rng.integers(0, 3))  # relevant items that were never retrieved
    n_relevant = sum(gains) + missing
    if n_relevant == 0:
        gains[0], n_relevant = True, 1
    k = int(rng.integers(1, n + 1))
    # sklearn view: retrieved items by descending score, then the missing relevant ones at the very bottom
    y_true = np.array([[*map(float, gains), *[1.0] * missing]])
    y_score = np.array([[*np.linspace(1.0, 0.5, n), *[-1.0] * missing]])
    assert ndcg_at_k(gains, n_relevant, k) == pytest.approx(ndcg_score(y_true, y_score, k=k))
    if missing == 0:  # sklearn's AP ranks every item; ours truncates at the retrieved list
        assert average_precision(gains, n_relevant) == pytest.approx(average_precision_score(y_true[0], y_score[0]))


# ----------------------------------------------------------------------------- relevance labelling


def test_document_level_relevance_collapses_duplicate_documents() -> None:
    question = RagQuestion(id="q", question="?", expected_answer="a", relevant_doc_ids=["A", "B"])
    retrieved = [sc("A", 1), sc("A", 2), sc("X", 3), sc("X", 4), sc("B", 5)]
    judgement = judge_relevance(question, retrieved)
    assert judgement is not None and judgement.level == "document" and judgement.units == ["A", "B"]
    assert judgement.chunk_units == [["A"], ["A"], [], [], ["B"]]  # every chunk of a relevant doc is *labelled* relevant
    assert judgement.gains == [T, F, T]  # ... but the ranking is A, X, B: duplicates removed
    metrics = retrieval_metrics(judgement, 5)
    assert metrics == {
        "precision_at_k": pytest.approx(2 / 5),
        "recall_at_k": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "map": pytest.approx((1 + 2 / 3) / 2),
        "ndcg_at_k": pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))),
    }
    # three chunks of the single relevant document: one success, not three
    single = judge_relevance(RagQuestion(id="q", question="?", relevant_doc_ids=["A"]), [sc("A", 1), sc("A", 2), sc("A", 3)])
    assert single is not None and single.gains == [T] and retrieval_metrics(single, 3)["precision_at_k"] == pytest.approx(1 / 3)
    assert retrieval_metrics(single, 3)["recall_at_k"] == 1.0
    miss = judge_relevance(question, [sc("X", 1), sc("Y", 2)])
    assert miss is not None and retrieval_metrics(miss, 2) == {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_rate": 0.0, "mrr": 0.0, "map": 0.0, "ndcg_at_k": 0.0}
    empty = judge_relevance(question, [])
    assert empty is not None and retrieval_metrics(empty, 3)["recall_at_k"] == 0.0


def test_unlabelled_questions_have_undefined_retrieval_metrics() -> None:
    question = RagQuestion(id="q", question="?", answerable=False)
    assert judge_relevance(question, [sc("A", 1)]) is None
    assert retrieval_metrics(None, 3) == {"precision_at_k": None, "recall_at_k": None, "hit_rate": None, "mrr": None, "map": None, "ndcg_at_k": None}


def test_locate_evidence_ignores_case_and_whitespace() -> None:
    text = "Intro line.\nThe vault  holds\n1,137,400 accessions. End."
    span = locate_evidence(text, "the vault holds 1,137,400   ACCESSIONS.")
    assert span is not None and text[span[0] : span[1]] == "The vault  holds\n1,137,400 accessions."
    assert locate_evidence(text, "not there") is None and locate_evidence(text, "   ") is None


def test_chunk_level_relevance_requires_the_whole_passage() -> None:
    text = "Alpha fact one. The answer is forty-two. Omega fact."
    start = text.index("The answer")
    end = start + len("The answer is forty-two.")
    question = RagQuestion(id="q", question="?", expected_answer="forty-two", relevant_doc_ids=["D"], evidence=[{"doc_id": "D", "text": "The answer is forty-two."}])
    retrieved = [
        sc("D", 1, start=0, end=start + 10),  # right document, passage cut in half -> not relevant
        sc("X", 2, start=start, end=end),  # right offsets, wrong document -> not relevant
        sc("D", 3, start=start, end=end),  # contains the passage
        sc("D", 4, start=start - 5, end=len(text)),  # contains it again -> duplicate
    ]
    judgement = judge_relevance(question, retrieved, {"D": text})
    assert judgement is not None and judgement.level == "chunk" and judgement.units == ["evidence:1"]
    assert judgement.chunk_units == [[], [], ["evidence:1"], ["evidence:1"]]
    assert judgement.gains == [F, F, T] and judgement.unit_spans == {"evidence:1": ("D", start, end)}
    metrics = retrieval_metrics(judgement, 4)
    assert metrics["mrr"] == pytest.approx(1 / 3) and metrics["precision_at_k"] == 0.25 and metrics["recall_at_k"] == 1.0
    assert metrics["map"] == pytest.approx(1 / 3) and metrics["ndcg_at_k"] == pytest.approx(1 / math.log2(4))

    # explicit document level ignores the passage
    by_doc = judge_relevance(question, retrieved, {"D": text}, level="document")
    assert by_doc is not None and by_doc.level == "document" and by_doc.gains == [T, F]
    # evidence that cannot be located (or no document texts) falls back to document level, with a note
    stale = RagQuestion(id="q", question="?", relevant_doc_ids=["D"], evidence=[{"doc_id": "D", "text": "text that was edited away"}])
    fallback = judge_relevance(stale, retrieved, {"D": text})
    assert fallback is not None and fallback.level == "document" and "not found in document 'D'" in (fallback.note or "")
    assert judge_relevance(question, retrieved, None).level == "document"  # type: ignore[union-attr]
    no_evidence = judge_relevance(RagQuestion(id="q", question="?", relevant_doc_ids=["D"]), retrieved, {"D": text}, level="chunk")
    assert no_evidence is not None and no_evidence.level == "document" and "no evidence passages" in (no_evidence.note or "")


def test_chunk_level_two_passages_and_one_chunk_covering_both() -> None:
    text = "First fact here. Filler filler filler. Second fact there."
    a, b = text.index("First"), text.index("Second")
    question = RagQuestion(
        id="q", question="?", relevant_doc_ids=["D"], evidence=[{"doc_id": "D", "text": "First fact here."}, {"doc_id": "D", "text": "Second fact there."}]
    )
    separate = judge_relevance(question, [sc("D", 1, start=b, end=len(text)), sc("Z", 2), sc("D", 3, start=a, end=20)], {"D": text})
    assert separate is not None and separate.gains == [T, F, T] and separate.covered() == {"evidence:1", "evidence:2"}
    assert separate.covered([0]) == {"evidence:2"}
    assert retrieval_metrics(separate, 3)["recall_at_k"] == 1.0
    both = judge_relevance(question, [sc("D", 1, start=0, end=len(text))], {"D": text})
    assert both is not None and both.gains == [T] and retrieval_metrics(both, 3)["recall_at_k"] == 1.0  # coverage-based recall
    half = judge_relevance(question, [sc("D", 1, start=a, end=20)], {"D": text})
    assert half is not None and retrieval_metrics(half, 3)["recall_at_k"] == 0.5


def test_question_label_validation() -> None:
    with pytest.raises(ValueError, match="unanswerable question cannot list relevant documents"):
        RagQuestion(id="q", question="?", answerable=False, relevant_doc_ids=["A"])
    with pytest.raises(ValueError, match="evidence refers to documents not in relevant_doc_ids"):
        RagQuestion(id="q", question="?", relevant_doc_ids=["A"], evidence=[{"doc_id": "B", "text": "x"}])


# ----------------------------------------------------------------------------- generation heuristics

CONTEXT = [
    sc("charter", 1, "The consortium was founded on 14 March 1994 in Orrendal. The charter was ratified by 41 delegates."),
    sc("vault", 2, "Each chamber is held at minus 18 degrees Celsius. The vault holds 2.4 million accessions."),
]
Q_FOUNDED = RagQuestion(id="q", question="When was the consortium founded?", expected_answer="14 March 1994", acceptable_answers=["March 14, 1994"], relevant_doc_ids=["charter"])


def test_answer_correctness_rules() -> None:
    contained = answer_correctness(Q_FOUNDED, "The consortium was founded on 14 March 1994 in Orrendal. [1]")
    assert contained.value == 1.0 and contained.details["contains_reference"] is True and contained.kind == MetricKind.DETERMINISTIC
    assert answer_correctness(Q_FOUNDED, "It began on March 14, 1994.").value == 1.0  # acceptable alternative
    # no containment -> SQuAD token F1 against the best reference: pred {founded, in, 1994}, ref {14, march, 1994} -> P=R=1/3
    partial = answer_correctness(Q_FOUNDED, "Founded in 1994.")
    assert partial.value == pytest.approx(1 / 3) and partial.details["contains_reference"] is False
    assert answer_correctness(Q_FOUNDED, "It was founded in 1987.").value == 0.0
    # containment needs whole tokens in order: "1994" inside "19940" or reordered tokens do not count
    assert answer_correctness(RagQuestion(id="q", question="?", expected_answer="41"), "There were 410 delegates.").value == 0.0
    assert answer_correctness(Q_FOUNDED, "I cannot answer this from the provided sources.").value == 0.0  # abstained on answerable
    unanswerable = RagQuestion(id="u", question="Who is the CEO?", answerable=False)
    assert answer_correctness(unanswerable, "I cannot answer this from the provided sources.").value == 1.0
    wrong = answer_correctness(unanswerable, "The CEO is Jane Doe. [1]")
    assert wrong.value == 0.0 and wrong.details == {"method": "abstention_expected", "abstained": False}
    missing = answer_correctness(RagQuestion(id="n", question="?"), "Some answer.")
    assert missing.status == MetricStatus.MISSING_DATA and missing.value is None  # unmeasurable, not 0


def test_claims_and_support_rule() -> None:
    claims = split_claims("The vault is cold [2]. It holds seeds. [1][2] Thanks! [3]")
    assert [(c.text, c.markers) for c in claims] == [("The vault is cold.", [2]), ("It holds seeds.", [1, 2]), ("Thanks!", [3])]
    assert split_claims("[1]") == [] and split_claims("") == []
    source = "Each chamber is held at minus 18 degrees Celsius."
    assert claim_supported_by("Each chamber is held at minus 18 degrees.", source, 0.7) == (True, 1.0)
    # same words, different number -> unsupported regardless of token coverage
    ok, cov = claim_supported_by("Each chamber is held at minus 81 degrees Celsius.", source, 0.7)
    assert ok is False and cov == pytest.approx(5 / 6)
    assert claim_supported_by("Chambers are warm and humid in summer.", source, 0.7) == (False, pytest.approx(1 / 4))
    assert claim_supported_by("Each chamber is held at minus 18 degrees Celsius by pumps.", source, 0.7)[0] is True  # 6/7 >= 0.7
    assert claim_supported_by("Each chamber is held at minus 18 degrees Celsius by pumps.", source, 0.9)[0] is False


def test_lexical_generation_metrics_supported_answer() -> None:
    m = lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1994 in Orrendal. [1]", CONTEXT)
    assert set(m) == {"answer_correctness", "answer_relevance", "context_relevance", "faithfulness", "unsupported_claim_rate", "citation_correctness"}
    assert all(x.status == MetricStatus.OK and x.kind == MetricKind.DETERMINISTIC for x in m.values())
    assert m["answer_correctness"].value == 1.0 and m["faithfulness"].value == 1.0 and m["citation_correctness"].value == 1.0
    assert m["unsupported_claim_rate"].value == 0.0 and m["unsupported_claim_rate"].higher_is_better is False
    assert m["answer_relevance"].value == 1.0  # question content tokens {consortium, founded} both in the answer
    assert m["context_relevance"].value == pytest.approx(0.5) and m["context_relevance"].details["per_chunk"] == [1.0, 0.0]
    assert m["faithfulness"].details["method"] == "lexical_heuristic" and m["faithfulness"].details["claims"][0]["best_source"] == 1


def test_lexical_generation_metrics_detect_failures() -> None:
    # right sentence, wrong source number
    wrong_cite = lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1994. [2]", CONTEXT)
    assert wrong_cite["faithfulness"].value == 1.0 and wrong_cite["citation_correctness"].value == 0.0
    assert wrong_cite["citation_correctness"].details["citations"] == [{"marker": 2, "valid": True, "correct": False, "claim": "The consortium was founded on 14 March 1994."}]
    # fabricated citation number
    invalid = lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1994. [7]", CONTEXT)
    assert invalid["citation_correctness"].value == 0.0 and invalid["citation_correctness"].details["citations"][0]["valid"] is False
    # no citation at all: a measured 0, with the reason
    uncited = lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1994.", CONTEXT)
    assert uncited["citation_correctness"].value == 0.0 and "cites no source" in uncited["citation_correctness"].details["reason"]
    # one supported and one invented claim; one good and one bad citation
    mixed = lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1994 [1]. Its first director was a famous astronaut [1].", CONTEXT)
    assert mixed["faithfulness"].value == 0.5 and mixed["unsupported_claim_rate"].value == 0.5 and mixed["citation_correctness"].value == 0.5
    assert mixed["unsupported_claim_rate"].details == {"method": "lexical_heuristic", "n_claims": 2, "n_unsupported": 1}
    # ignoring the context entirely
    ignored = lexical_generation_metrics(Q_FOUNDED, "From general knowledge, such organisations usually start in spring.", CONTEXT)
    assert ignored["faithfulness"].value == 0.0 and ignored["answer_correctness"].value == 0.0 and ignored["answer_relevance"].value == 0.0
    # wrong number is caught although nearly every word matches
    assert lexical_generation_metrics(Q_FOUNDED, "The consortium was founded on 14 March 1949 in Orrendal. [1]", CONTEXT)["faithfulness"].value == 0.0


def test_metrics_that_do_not_apply_are_not_zero() -> None:
    abstained = lexical_generation_metrics(Q_FOUNDED, "I cannot answer this from the provided sources.", CONTEXT)
    assert abstained["answer_correctness"].value == 0.0  # this one IS measured: abstaining on an answerable question is wrong
    for key in ("answer_relevance", "faithfulness", "unsupported_claim_rate", "citation_correctness"):
        assert abstained[key].status == MetricStatus.UNSUPPORTED and abstained[key].value is None and "abstention" in abstained[key].details["reason"]
    assert abstained["context_relevance"].status == MetricStatus.OK
    no_context = lexical_generation_metrics(Q_FOUNDED, "It was founded in 1994. [1]", [])
    assert no_context["context_relevance"].status == MetricStatus.UNSUPPORTED and no_context["context_relevance"].value is None
    assert no_context["faithfulness"].value == 0.0 and no_context["citation_correctness"].value == 0.0  # claims with nothing to support them
    no_content = lexical_generation_metrics(RagQuestion(id="q", question="Who is it?", expected_answer="x"), "Yes. [1]", CONTEXT)
    assert no_content["answer_relevance"].status == MetricStatus.UNSUPPORTED and no_content["context_relevance"].status == MetricStatus.UNSUPPORTED
    assert no_content["faithfulness"].status == MetricStatus.OK  # "Yes." is a (tiny) claim


def test_cited_relevant_documents() -> None:
    cites = [Citation(marker=1, valid=True, chunk_id="a#h#0", doc_key="a"), Citation(marker=9, valid=False)]
    assert cited_relevant_documents(cites, ["a"]) is True and cited_relevant_documents(cites, ["b"]) is False
    assert cited_relevant_documents(cites, []) is None and cited_relevant_documents([], ["a"]) is False


# ------------------------------------------------------------------------------------ judge variants


def _judge(model_id: str = "mock-judge", **extra: object) -> JudgeRunner:
    return JudgeRunner(JudgeConfig(model=ModelConfig(name="judge", provider="mock", model_id=model_id, extra=dict(extra), retry={"max_retries": 0})))


def test_judge_metrics_are_flagged_as_model_based_estimates() -> None:
    good = asyncio.run(judge_generation_metrics(_judge(), Q_FOUNDED, "The consortium was founded on 14 March 1994 in Orrendal. [1]", CONTEXT))
    assert set(good) == {"judge_answer_correctness", "judge_answer_relevance", "judge_faithfulness"}
    for metric in good.values():
        assert metric.status == MetricStatus.OK and metric.kind == MetricKind.MODEL_BASED and metric.details["estimate"] is True
        assert metric.value is not None and 0.0 <= metric.value <= 1.0 and metric.details["prompt_version"] == "v1" and metric.details["rationale"]
    bad = asyncio.run(judge_generation_metrics(_judge(), Q_FOUNDED, "Bananas are yellow and grow in bunches.", CONTEXT))
    assert bad["judge_faithfulness"].value < good["judge_faithfulness"].value  # type: ignore[operator]
    assert bad["judge_answer_correctness"].value <= good["judge_answer_correctness"].value  # type: ignore[operator]


def test_judge_metrics_missing_inputs_and_failures() -> None:
    unanswerable = RagQuestion(id="u", question="Who is the CEO?", answerable=False)
    out = asyncio.run(judge_generation_metrics(_judge(), unanswerable, "I cannot answer this.", []))
    assert out["judge_answer_correctness"].status == MetricStatus.MISSING_DATA and out["judge_answer_correctness"].value is None
    assert out["judge_faithfulness"].status == MetricStatus.MISSING_DATA and out["judge_faithfulness"].details == {"missing": "context_documents"}
    assert out["judge_answer_relevance"].status == MetricStatus.OK
    # a judge that errors on every call: FAILED with an explanation and no value - never a score of 0
    failed = asyncio.run(judge_generation_metrics(_judge(hard_error_rate=1.0), Q_FOUNDED, "Founded in 1994. [1]", CONTEXT))
    for metric in failed.values():
        assert metric.status == MetricStatus.FAILED and metric.value is None and metric.kind == MetricKind.MODEL_BASED
        assert "judge call failed" in metric.details["error"]
