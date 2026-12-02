"""Experiment runner, summaries with bootstrap CIs, sweeps, comparison and the bundled benchmark."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import JudgeConfig, MetricStatus, ModelConfig
from eval_engine.rag import (
    GENERATION_METRICS,
    JUDGE_METRICS,
    RETRIEVAL_METRICS,
    ChunkingConfig,
    ComparisonInput,
    ContextConfig,
    EmbedderSpec,
    EmbedderUnavailable,
    ExperimentConfig,
    InMemoryIndex,
    QuestionFileError,
    RagQuestion,
    RetrievalConfig,
    SweepError,
    arun_experiment,
    compare_experiments,
    expand_sweep,
    load_benchmark_corpus,
    load_benchmark_questions,
    load_questions,
    locate_evidence,
    parse_questions,
    question_metric_values,
    result_status,
    run_experiment,
    run_sweep,
    validate_question_labels,
)
from eval_engine.stats import bootstrap_ci

DOCS = load_benchmark_corpus()
QUESTIONS = load_benchmark_questions()


def mock(model_id: str = "mock-strong", **extra: float) -> ModelConfig:
    return ModelConfig(name=model_id, provider="mock", model_id=model_id, extra=extra, retry={"max_retries": 0})


def config(**kw) -> ExperimentConfig:  # type: ignore[no-untyped-def]
    kw.setdefault("retrieval", RetrievalConfig(top_k=3))
    return ExperimentConfig(**kw)


# ------------------------------------------------------------------------------------------ benchmark


def test_bundled_benchmark_is_consistent_and_labelled_synthetic() -> None:
    assert len(DOCS) == 14 and all(d.is_synthetic for d in DOCS)
    assert {d.source_type for d in DOCS} == {"txt", "md", "json", "pdf"} and sum(d.source_type == "pdf" for d in DOCS) == 1
    assert all("synthetic" in d.text.lower() for d in DOCS)  # every document says so in its own text
    assert len(QUESTIONS) == 25 and sum(not q.answerable for q in QUESTIONS) == 3 and sum(len(q.relevant_doc_ids) == 2 for q in QUESTIONS) == 2
    by_key = {d.doc_key: d for d in DOCS}
    assert validate_question_labels(QUESTIONS, set(by_key)) == []
    for q in QUESTIONS:
        if not q.answerable:
            assert q.expected_answer is None and not q.relevant_doc_ids
            continue
        assert q.expected_answer and q.evidence
        for ev in q.evidence:
            span = locate_evidence(by_key[ev.doc_id].text, ev.text)
            assert span is not None, f"{q.id}: evidence not found in {ev.doc_id}"
    raw = json.loads((Path(__file__).resolve().parents[3] / "benchmarks" / "rag" / "questions.json").read_text())
    assert raw["is_synthetic"] is True
    assert validate_question_labels([RagQuestion(id="x", question="?", relevant_doc_ids=["ghost"])], set(by_key)) == ["question 'x' lists relevant documents that are not in the collection: ['ghost']"]


def test_question_file_errors(tmp_path: Path) -> None:
    good = tmp_path / "q.jsonl"
    good.write_text('{"id": "a", "question": "One?"}\n\n{"id": "b", "question": "Two?", "answerable": false}\n')
    assert [q.id for q in load_questions(good)] == ["a", "b"]
    with pytest.raises(QuestionFileError, match="not found"):
        load_questions(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    with pytest.raises(QuestionFileError, match="invalid JSON"):
        load_questions(bad)
    with pytest.raises(QuestionFileError, match="non-empty list"):
        parse_questions([])
    with pytest.raises(QuestionFileError, match="question 2: question: Field required"):
        parse_questions([{"id": "a", "question": "ok"}, {"id": "b"}])
    with pytest.raises(QuestionFileError, match="duplicate question ids"):
        parse_questions([{"id": "a", "question": "x"}, {"id": "a", "question": "y"}])


# --------------------------------------------------------------------------------------------- runner


def test_experiment_is_deterministic_and_complete() -> None:
    cfg = config(generator=mock(), seed=3)
    first = run_experiment(cfg, DOCS, QUESTIONS)
    second = run_experiment(cfg, DOCS, QUESTIONS)
    strip = {"latency_ms"}
    assert [r.model_dump(exclude=strip) for r in first.results] == [r.model_dump(exclude=strip) for r in second.results]
    assert first.summary.model_dump(exclude={"latency_ms_mean"}) == second.summary.model_dump(exclude={"latency_ms_mean"})
    assert first.status == "COMPLETED" and first.config_hash == cfg.config_hash() and len(first.config_hash) == 16
    assert [r.question_id for r in first.results] == [q.id for q in QUESTIONS]

    s = first.summary
    assert (s.n_questions, s.n_answerable, s.n_errors, s.k, s.n_documents) == (25, 22, 0, 3, 14)
    assert s.is_mock is True and s.embedding_label == "hashing:hashing-v1" and "not a neural model" in s.embedding_note
    assert set(s.retrieval) == set(RETRIEVAL_METRICS) and set(s.generation) == set(GENERATION_METRICS)
    assert sum(s.failure_stages.values()) == 25 and s.failure_stages["error"] == 0 and s.failure_stages["none"] == s.n_correct
    assert s.accuracy == pytest.approx(s.n_correct / 25)
    for r in first.results:
        assert len(r.retrieved) == 3 and [c.rank for c in r.retrieved] == [1, 2, 3]
        assert r.context.chunk_ids == [c.chunk_id for c in r.retrieved if c.in_context]
        assert r.failure_stage in ("none", "retrieval", "context", "generation") and r.diagnosis
        assert (r.correct is True) == (r.failure_stage == "none")
        if r.answerable:
            assert r.relevance_level == "chunk" and all(c.is_relevant is not None for c in r.retrieved)
            assert all(v is not None for v in r.retrieval_metrics.values())
        else:
            assert r.relevance_level is None and all(v is None for v in r.retrieval_metrics.values())


def test_summary_means_and_bootstrap_intervals_match_stats_module() -> None:
    result = run_experiment(config(generator=mock(), seed=11), DOCS, QUESTIONS)
    for metric in ("recall_at_k", "mrr"):
        values = [r.retrieval_metrics[metric] for r in result.results if r.retrieval_metrics[metric] is not None]
        boot = bootstrap_ci(values, seed=11)  # type: ignore[arg-type]
        summary = result.summary.retrieval[metric]
        assert (summary.n, summary.n_not_measured) == (22, 3)
        assert (summary.mean, summary.ci_low, summary.ci_high) == (boot.estimate, boot.ci_low, boot.ci_high)
        assert summary.mean == pytest.approx(sum(values) / len(values))  # type: ignore[arg-type]
    faithful = [m.value for r in result.results if (m := r.generation_metrics["faithfulness"]).status == MetricStatus.OK]
    summary = result.summary.generation["faithfulness"]
    assert summary.n == len(faithful) < 25 and summary.n_not_measured == 25 - len(faithful)  # abstentions are not zeros
    assert summary.mean == pytest.approx(sum(faithful) / len(faithful))  # type: ignore[arg-type]
    assert result.summary.generation["unsupported_claim_rate"].higher_is_better is False
    # the seed only drives the bootstrap resampling: the mean is unaffected
    mrr_values = [v for r in result.results if (v := r.retrieval_metrics["mrr"]) is not None]
    other = run_experiment(config(generator=mock(), seed=12), DOCS, QUESTIONS).summary.retrieval["mrr"]
    assert other.mean == result.summary.retrieval["mrr"].mean
    assert (other.ci_low, other.ci_high) == (bootstrap_ci(mrr_values, seed=12).ci_low, bootstrap_ci(mrr_values, seed=12).ci_high)


def test_pipeline_stages_cause_the_failures_they_should() -> None:
    """A perfect extractive generator isolates retrieval and context failures; a context-ignoring one
    turns everything answerable into generation failures."""
    perfect = mock(rag_ignore_context=0.0, rag_wrong_citation=0.0, rag_wrong_sentence=0.0)
    wide = run_experiment(config(generator=perfect, retrieval=RetrievalConfig(strategy="hybrid", top_k=5)), DOCS, QUESTIONS)
    narrow = run_experiment(
        config(generator=perfect, chunking=ChunkingConfig(strategy="fixed", chunk_size=150, chunk_overlap=75), retrieval=RetrievalConfig(strategy="dense", top_k=5), context=ContextConfig(max_chars=160)),
        DOCS,
        QUESTIONS,
    )
    assert wide.summary.failure_stages["context"] == 0
    assert narrow.summary.failure_stages["context"] >= 1 and narrow.summary.failure_stages["retrieval"] > wide.summary.failure_stages["retrieval"]
    assert narrow.summary.retrieval["recall_at_k"].mean < wide.summary.retrieval["recall_at_k"].mean  # type: ignore[operator]
    assert narrow.summary.accuracy < wide.summary.accuracy  # type: ignore[operator]
    assert wide.summary.generation["citation_correctness"].mean == 1.0  # no injected citation defects
    for r in narrow.results:
        if r.failure_stage == "context":
            assert len(r.context.chunk_ids) < len(r.retrieved) and any(c.is_relevant and not c.in_context for c in r.retrieved)
        if r.failure_stage == "retrieval":
            assert r.retrieval_metrics["recall_at_k"] < 1.0  # type: ignore[operator]

    ignoring = run_experiment(config(generator=mock(rag_ignore_context=1.0), retrieval=RetrievalConfig(top_k=5)), DOCS, QUESTIONS)
    assert ignoring.summary.accuracy == 0.0 and ignoring.summary.generation["faithfulness"].mean == 0.0
    assert ignoring.summary.generation["citation_correctness"].mean == 0.0
    stages = ignoring.summary.failure_stages
    assert stages["none"] == 0 and stages["generation"] >= stages["retrieval"] and stages["generation"] + stages["retrieval"] == 25
    assert ignoring.summary.retrieval == wide.summary.retrieval  # retrieval metrics do not depend on the generator


def test_retrieval_only_experiment() -> None:
    result = run_experiment(config(retrieval=RetrievalConfig(strategy="bm25", top_k=5)), DOCS, QUESTIONS)
    assert result.status == "COMPLETED" and result.summary.is_mock is False
    assert result.summary.generation == {} and result.summary.accuracy is None and result.summary.failure_stages == {}
    assert all(r.answer is None and r.failure_stage is None and not r.generation_metrics and "retrieval-only" in (r.diagnosis or "") for r in result.results)
    assert result.summary.retrieval["hit_rate"].mean > 0.8  # type: ignore[operator]


def test_judge_metrics_are_added_and_summarised_as_model_based() -> None:
    judge = JudgeConfig(model=ModelConfig(name="judge", provider="mock", model_id="mock-judge"))
    result = run_experiment(config(generator=mock(), judge=judge), DOCS, QUESTIONS[:8] + QUESTIONS[-2:])
    assert set(result.summary.generation) == {*GENERATION_METRICS, *JUDGE_METRICS}
    for key in JUDGE_METRICS:
        assert result.summary.generation[key].kind == "model_based"
    assert result.summary.generation["answer_correctness"].kind == "deterministic"
    assert result.summary.generation["judge_answer_correctness"].n == 8 and result.summary.generation["judge_answer_correctness"].n_not_measured == 2
    assert result.results[0].generation_metrics["judge_faithfulness"].details["estimate"] is True


def test_generation_failures_are_reported_not_scored() -> None:
    always_down = run_experiment(config(generator=mock(hard_error_rate=1.0)), DOCS, QUESTIONS[:6])
    assert always_down.status == "FAILED" and "all 6 questions failed" in (always_down.status_reason or "")
    assert always_down.summary.n_errors == 6 and always_down.summary.accuracy is None and always_down.summary.failure_stages["error"] == 6
    assert always_down.summary.generation["answer_correctness"].mean is None and always_down.summary.generation["answer_correctness"].n_not_measured == 6
    assert always_down.summary.retrieval["recall_at_k"].n == 6  # retrieval was measured before generation failed
    first = always_down.results[0]
    assert first.answer is None and first.correct is None and first.failure_stage is None and "generation failed: provider_error" in (first.error or "")
    assert first.retrieved and not first.generation_metrics and question_metric_values(first)["recall_at_k"] is not None

    flaky = run_experiment(config(generator=mock(hard_error_rate=0.4)), DOCS, QUESTIONS)
    assert flaky.status == "PARTIALLY_COMPLETED" and 0 < flaky.summary.n_errors < 25
    assert flaky.summary.generation["answer_correctness"].n + flaky.summary.n_errors == 25
    assert f"{flaky.summary.n_errors} of 25 questions failed" in (flaky.status_reason or "")


def test_retrieval_errors_are_contained_per_question() -> None:
    index = InMemoryIndex.build(DOCS)

    class Boom:
        def search(self, vector, k):  # type: ignore[no-untyped-def]
            raise RuntimeError("vector store offline sk-ant-api03-SECRETSECRETSECRETSECRET")

    index.dense = Boom()  # type: ignore[assignment]
    result = asyncio.run(arun_experiment(config(generator=mock()), DOCS, QUESTIONS[:3], index=index))
    assert result.status == "FAILED" and result.summary.n_errors == 3
    assert all(r.error and r.error.startswith("retrieval failed: RuntimeError") and not r.retrieved for r in result.results)
    assert "SECRETSECRET" not in (result.results[0].error or "")  # errors are redacted
    assert result.summary.retrieval["recall_at_k"].n == 0 and result.summary.retrieval["recall_at_k"].mean is None
    assert question_metric_values(result.results[0]) == {}


def test_unavailable_components_raise_before_any_work() -> None:
    with pytest.raises(EmbedderUnavailable, match="sentence-transformers"):
        run_experiment(config(embedding=EmbedderSpec(kind="sentence-transformers", model="all-MiniLM-L6-v2")), DOCS, QUESTIONS[:1])
    from eval_engine.rag import RerankerUnavailable

    with pytest.raises(RerankerUnavailable):
        run_experiment(config(retrieval=RetrievalConfig(reranker="cross-encoder")), DOCS, QUESTIONS[:1])


def test_cancellation_and_callbacks() -> None:
    seen: list[str] = []
    token = CancellationToken()

    def on_result(result) -> None:  # type: ignore[no-untyped-def]
        seen.append(result.question_id)
        if len(seen) == 2:
            token.cancel()

    result = asyncio.run(arun_experiment(config(generator=mock(), concurrency=1), DOCS, QUESTIONS, cancel=token, on_result=on_result))
    assert result.status == "CANCELLED" and "cancelled after 2 of 25 questions" in (result.status_reason or "")
    assert seen == ["q01", "q02"] and [r.question_id for r in result.results] == seen

    async def collect() -> list[str]:
        got: list[str] = []

        async def async_callback(r) -> None:  # type: ignore[no-untyped-def]
            got.append(r.question_id)

        await arun_experiment(config(), DOCS, QUESTIONS[:3], on_result=async_callback)
        return got

    assert sorted(asyncio.run(collect())) == ["q01", "q02", "q03"]
    assert result_status([], 5) == ("COMPLETED", None)


# --------------------------------------------------------------------------------------------- sweeps


def test_expand_sweep() -> None:
    base = config(name="base", generator=mock())
    assert expand_sweep(base, {}) == [base]
    grid = {"chunking.chunk_size": [200, 400], "retrieval.strategy": ["bm25", "dense", "hybrid"], "generator": [mock("mock-strong").model_dump(), mock("mock-weak").model_dump()]}
    configs = expand_sweep(base, grid)
    assert len(configs) == 12 and len({c.config_hash() for c in configs}) == 12
    assert configs[0].name == "base | chunk_size=200, strategy=bm25, generator=mock-strong"
    assert (configs[-1].chunking.chunk_size, configs[-1].retrieval.strategy, configs[-1].generator.model_id) == (400, "hybrid", "mock-weak")  # type: ignore[union-attr]
    assert all(c.retrieval.top_k == 3 for c in configs)  # untouched settings are inherited
    assert expand_sweep(ExperimentConfig(), {"retrieval.top_k": [1]})[0].name == "top_k=1"

    with pytest.raises(SweepError, match=r"invalid sweep combination \(chunk_size=100, chunk_overlap=100\).*chunk_overlap must be smaller"):
        expand_sweep(base, {"chunking.chunk_size": [100], "chunking.chunk_overlap": [100]})
    with pytest.raises(SweepError, match="non-empty list"):
        expand_sweep(base, {"retrieval.top_k": []})
    with pytest.raises(SweepError, match="non-empty list"):
        expand_sweep(base, {"retrieval.top_k": 5})  # type: ignore[dict-item]
    with pytest.raises(SweepError, match="70 configurations; the maximum is 64"):
        expand_sweep(base, {"retrieval.top_k": list(range(1, 71))})
    with pytest.raises(SweepError, match="'nope' is not a configuration section"):
        expand_sweep(base, {"nope.deeper.x": [1]})
    with pytest.raises(SweepError, match="invalid sweep combination"):
        expand_sweep(base, {"retrieval.unknown_knob": [1]})
    with pytest.raises(SweepError, match="strategy"):
        expand_sweep(base, {"retrieval.strategy": ["telepathy"]})


def test_sweep_and_comparison_table() -> None:
    base = config(name="s", generator=mock())
    grid = {"retrieval.top_k": [1, 4], "generator": [mock("mock-strong").model_dump(), mock("mock-weak").model_dump()]}
    results = run_sweep(base, grid, DOCS, QUESTIONS)
    assert len(results) == 4 and all(r.status == "COMPLETED" for r in results)
    assert results[0].summary.n_chunks == results[3].summary.n_chunks  # one shared index
    cmp = compare_experiments([ComparisonInput.from_result(r, experiment_id=f"e{i}") for i, r in enumerate(results)], seed=5)
    assert cmp.varied == ["generator.model_id", "generator.name", "retrieval.top_k"] and cmp.baseline_id == "e0"
    assert [r.params["retrieval.top_k"] for r in cmp.rows] == [1, 1, 4, 4]
    assert cmp.metrics == [*RETRIEVAL_METRICS, *GENERATION_METRICS]
    assert cmp.rows[0].vs_baseline == {} and set(cmp.rows[2].vs_baseline) == set(cmp.metrics)
    # more retrieved chunks can only add evidence: recall@4 >= recall@1 on every question
    delta = cmp.rows[2].vs_baseline["recall_at_k"]
    assert delta.n_pairs == 22 and delta.wins_a == 0 and delta.mean_delta >= 0 and delta.test == "paired_bootstrap"  # type: ignore[operator]
    assert delta.mean_delta == pytest.approx(results[2].summary.retrieval["recall_at_k"].mean - results[0].summary.retrieval["recall_at_k"].mean)  # type: ignore[operator]
    # same retrieval, different generator: identical retrieval metrics, zero delta
    same = cmp.rows[1].vs_baseline["recall_at_k"]
    assert same.mean_delta == 0 and same.ties == 22
    assert cmp.best["recall_at_k"] == "e2"  # ties go to the first experiment with the best mean
    lowest = min(r.metrics["unsupported_claim_rate"].mean for r in cmp.rows)  # type: ignore[type-var]
    assert next(r for r in cmp.rows if r.experiment_id == cmp.best["unsupported_claim_rate"]).metrics["unsupported_claim_rate"].mean == lowest
    assert cmp.rows[0].accuracy > cmp.rows[1].accuracy  # type: ignore[operator]  # strong beats weak at equal retrieval
    assert any("mock generator" in n for n in cmp.notes) and any("multiple-comparison" in n for n in cmp.notes)
    assert compare_experiments([]).rows == []


def test_embedding_variants_can_be_swept() -> None:
    results = run_sweep(config(retrieval=RetrievalConfig(strategy="dense", top_k=3)), {"embedding.model": ["hashing-v1", "hashing-word-v1"]}, DOCS, QUESTIONS)
    assert [r.summary.embedding_label for r in results] == ["hashing:hashing-v1", "hashing:hashing-word-v1"]
    assert results[0].results[0].retrieved[0].chunk_id != results[1].results[0].retrieved[0].chunk_id  # distinct index namespaces
    assert results[0].config_hash != results[1].config_hash
