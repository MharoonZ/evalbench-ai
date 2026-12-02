"""Evaluation runner: isolation, retries, cancellation, resume, budgets, reproducibility."""

from __future__ import annotations

import asyncio

import pytest

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    Budget,
    Dataset,
    EvaluationSample,
    EvaluationTask,
    FailureCategory,
    InvalidTransition,
    JudgeConfig,
    MetricStatus,
    ModelConfig,
    Pricing,
    RunSpec,
    RunStatus,
    SampleStatus,
    ScorerSpec,
    assert_transition,
)
from eval_engine.runners import DatasetMismatchError, EvaluationRunner, FileRunStore, InMemoryRunStore
from eval_engine.scorers import ScoreInput, Scorer, ScoringContext, register_scorer


def dataset(n: int = 20) -> Dataset:
    return Dataset(name="d", samples=[EvaluationSample(id=f"s{i:02d}", input=f"What is {i}+1?", expected_output=str(i + 1)) for i in range(n)])


def mock(name: str, **extra) -> ModelConfig:
    return ModelConfig(name=name, provider="mock", model_id=name, extra={"latency_ms": 0, "verbosity": 0.0, **extra})


def spec_for(ds: Dataset, models: list[ModelConfig], **kw) -> RunSpec:
    kw.setdefault("task", EvaluationTask(name="t", scorers=[ScorerSpec(name="normalized_exact_match"), ScorerSpec(name="token_f1")]))
    return RunSpec(models=models, dataset_name=ds.name, dataset_fingerprint=ds.fingerprint(), **kw)


def test_state_machine():
    assert_transition("QUEUED", "RUNNING")
    assert_transition(RunStatus.FAILED, RunStatus.QUEUED)
    assert_transition("RUNNING", "RUNNING")
    for bad in [("COMPLETED", "RUNNING"), ("COMPLETED", "QUEUED"), ("PENDING", "COMPLETED"), ("CANCELLED", "RUNNING")]:
        with pytest.raises(InvalidTransition):
            assert_transition(*bad)
    assert RunStatus.PARTIALLY_COMPLETED.is_terminal and not RunStatus.QUEUED.is_terminal


def test_multi_model_run_completes_and_is_reproducible():
    ds = dataset()
    spec = spec_for(ds, [mock("mock-strong"), mock("mock-weak")], seed=3, concurrency=8)
    a = EvaluationRunner().run_sync(spec, ds)
    b = EvaluationRunner().run_sync(spec.model_copy(update={"run_id": "other"}), ds)
    assert a.status == RunStatus.COMPLETED and len(a.results) == 40
    assert [r.response.output_text for r in a.results] == [r.response.output_text for r in b.results]
    assert a.spec.config_checksum() == b.spec.config_checksum(), "run id and name are not part of the config identity"
    strong, weak = a.summaries["mock-strong"], a.summaries["mock-weak"]
    assert strong.metrics["normalized_exact_match"].mean > weak.metrics["normalized_exact_match"].mean
    assert strong.n_completed == 20 and strong.tokens_estimated is True and strong.latency_ms_p50 is not None
    c = EvaluationRunner().run_sync(spec_for(ds, [mock("mock-strong"), mock("mock-weak")], seed=4), ds)
    assert [r.response.output_text for r in a.results] != [r.response.output_text for r in c.results]


def test_dataset_mismatch_is_refused():
    ds = dataset(3)
    spec = spec_for(ds, [mock("m")])
    changed = Dataset(name="d", samples=[*ds.samples[:-1], ds.samples[-1].model_copy(update={"input": "tampered"})])
    with pytest.raises(DatasetMismatchError):
        EvaluationRunner().run_sync(spec, changed)


def test_failures_are_isolated_and_never_scored_as_zero():
    ds = dataset(30)
    spec = spec_for(ds, [mock("good", accuracy=1.0), mock("bad", hard_error_rate=1.0, accuracy=1.0)], max_sample_retries=0)
    spec.models[1].retry.max_retries = 0
    result = EvaluationRunner().run_sync(spec, ds)
    assert result.status == RunStatus.PARTIALLY_COMPLETED
    good, bad = result.summaries["good"], result.summaries["bad"]
    assert good.n_completed == 30 and good.metrics["normalized_exact_match"].mean == 1.0
    assert bad.n_failed == 30 and bad.n_completed == 0
    assert bad.metrics == {} and bad.pass_rate is None and bad.composite_score is None, "no metric value may be invented for failed cells"
    assert bad.failure_categories == {"provider_error": 30}
    failed = next(r for r in result.results if r.model_name == "bad")
    assert failed.status == SampleStatus.FAILED and failed.metrics == [] and failed.failure_category == FailureCategory.PROVIDER_ERROR


def test_all_failed_run_is_failed_and_unknown_provider_is_isolated():
    ds = dataset(4)
    spec = spec_for(ds, [ModelConfig(name="ghost", provider="does-not-exist", model_id="x"), mock("ok", accuracy=1.0)])
    result = EvaluationRunner().run_sync(spec, ds)
    assert result.status == RunStatus.PARTIALLY_COMPLETED
    assert result.summaries["ghost"].failure_categories == {"invalid_request": 4}
    only_bad = spec_for(ds, [ModelConfig(name="nokey", provider="openai", model_id="gpt-4o", api_key_env="EVALBENCH_TEST_UNSET_KEY")])
    result = EvaluationRunner().run_sync(only_bad, ds)
    assert result.status == RunStatus.FAILED and "EVALBENCH_TEST_UNSET_KEY" in result.results[0].error


def test_per_sample_retry_recovers_transient_failures():
    ds = dataset(10)
    cfg = mock("flaky", transient_error_rate=1.0, accuracy=1.0)
    cfg.retry.max_retries = 0  # provider gives up immediately; the runner's per-sample retry must recover
    ok = EvaluationRunner().run_sync(spec_for(ds, [cfg], max_sample_retries=1), ds)
    assert ok.status == RunStatus.COMPLETED and all(r.attempts == 2 for r in ok.results)
    assert any(e.type == "retry" for e in ok.results[0].trace.events)
    cfg2 = mock("flaky2", transient_error_rate=1.0)
    cfg2.retry.max_retries = 0
    no_retry = EvaluationRunner().run_sync(spec_for(ds, [cfg2], max_sample_retries=0), ds)
    assert no_retry.status == RunStatus.FAILED
    assert no_retry.summaries["flaky2"].failure_categories == {"rate_limited": 10}


def test_scorer_exception_becomes_failed_metric():
    @register_scorer("always_explodes")
    class Explodes(Scorer):
        async def score(self, inp: ScoreInput, ctx: ScoringContext):
            raise RuntimeError("scorer bug")

    ds = dataset(5)
    task = EvaluationTask(name="t", scorers=[ScorerSpec(name="normalized_exact_match"), ScorerSpec(name="always_explodes")])
    result = EvaluationRunner().run_sync(spec_for(ds, [mock("m", accuracy=1.0)], task=task), ds)
    assert result.status == RunStatus.COMPLETED, "the model call succeeded; only one metric failed"
    agg = result.summaries["m"].metrics["always_explodes"]
    assert (agg.n_failed, agg.n_ok, agg.mean) == (5, 0, None)
    metric = result.results[0].metric("always_explodes")
    assert metric.status == MetricStatus.FAILED and "scorer bug" in metric.details["error"]
    assert result.summaries["m"].composite_score == 1.0 and "always_explodes" in result.summaries["m"].composite_note


def test_judge_scorer_without_judge_is_unsupported_and_with_judge_is_model_based():
    ds = dataset(6)
    task = EvaluationTask(name="t", scorers=[ScorerSpec(name="judge_correctness")])
    result = EvaluationRunner().run_sync(spec_for(ds, [mock("m", accuracy=1.0)], task=task), ds)
    agg = result.summaries["m"].metrics["judge_correctness"]
    assert agg.n_unsupported == 6 and agg.mean is None
    task.judge = JudgeConfig(model=ModelConfig(name="j", provider="mock", model_id="mock-judge"))
    result = EvaluationRunner().run_sync(spec_for(ds, [mock("m", accuracy=1.0)], task=task), ds)
    agg = result.summaries["m"].metrics["judge_correctness"]
    assert agg.mean == 1.0 and agg.kind.value == "model_based"
    details = result.results[0].metric("judge_correctness").details
    assert details["estimate"] is True and details["prompt_version"] == "v1" and details["rationale"]


def test_cancellation_keeps_finished_cells_and_resume_completes_the_rest():
    ds = dataset(40)
    store = InMemoryRunStore()
    token = CancellationToken()

    def on_progress(done: int, total: int, failed: int) -> None:
        if done >= 10:
            token.cancel()

    spec = spec_for(ds, [mock("m", accuracy=1.0, latency_ms=1)], concurrency=2)
    first = EvaluationRunner(store=store, on_progress=on_progress).run_sync(spec, ds, token)
    assert first.status == RunStatus.CANCELLED
    done = [r for r in first.results if r.status == SampleStatus.COMPLETED]
    cancelled = [r for r in first.results if r.status == SampleStatus.CANCELLED]
    assert 10 <= len(done) < 40 and len(done) + len(cancelled) == 40
    assert all(r.failure_category == FailureCategory.CANCELLED for r in cancelled)

    calls = []
    second = EvaluationRunner(store=store, on_progress=lambda d, t, f: calls.append(d)).run_sync(spec, ds)
    assert second.status == RunStatus.COMPLETED and len(second.results) == 40
    assert calls[0] == len(done), "resume starts from the cells that were already completed"
    assert len(calls) - 1 == 40 - len(done), "only missing cells are executed again"


def test_resume_from_file_store_survives_torn_writes(tmp_path):
    ds = dataset(8)
    store = FileRunStore(tmp_path)
    spec = spec_for(ds, [mock("m", accuracy=1.0)])
    store.create(spec)
    EvaluationRunner(store=store).run_sync(spec, ds)
    path = store.run_dir(spec.run_id) / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:5]) + "\n" + lines[5][:40])  # simulate a crash mid-write
    assert len(store.load_results(spec.run_id)) == 5
    result = EvaluationRunner(store=store).run_sync(spec, ds)
    assert result.status == RunStatus.COMPLETED and len(result.results) == 8
    assert store.load_spec(spec.run_id).config_checksum() == spec.config_checksum()
    with pytest.raises(ValueError):
        store.run_dir("../escape")


def test_token_and_cost_budgets_stop_scheduling_new_cells():
    ds = dataset(50)
    spec = spec_for(ds, [mock("m", accuracy=1.0)], concurrency=1, budget=Budget(max_total_tokens=60))
    result = EvaluationRunner().run_sync(spec, ds)
    assert result.status == RunStatus.PARTIALLY_COMPLETED and "token budget" in result.status_reason
    skipped = [r for r in result.results if r.status == SampleStatus.SKIPPED]
    assert skipped and all(r.failure_category == FailureCategory.BUDGET_EXCEEDED for r in skipped)
    assert result.summaries["m"].n_skipped == len(skipped) and result.summaries["m"].n_failed == 0

    priced = mock("p", accuracy=1.0)
    priced.pricing = Pricing(input_per_mtok=1_000_000, output_per_mtok=1_000_000)  # $1 per token
    result = EvaluationRunner().run_sync(spec_for(ds, [priced], concurrency=1, budget=Budget(max_cost_usd=25)), ds)
    assert result.status == RunStatus.PARTIALLY_COMPLETED and "cost budget" in result.status_reason
    assert 25 <= result.summaries["p"].cost_usd < 40


def test_sample_limit_is_deterministic_and_concurrency_is_bounded():
    ds = dataset(30)
    spec = spec_for(ds, [mock("m")], sample_limit=7, seed=5)
    a = EvaluationRunner().run_sync(spec, ds)
    b = EvaluationRunner().run_sync(spec, ds)
    assert {r.sample_id for r in a.results} == {r.sample_id for r in b.results} and len(a.results) == 7

    active = {"now": 0, "max": 0}

    class Probe(Scorer):
        async def score(self, inp, ctx):
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            await asyncio.sleep(0.005)
            active["now"] -= 1
            return self.result(1.0)

    register_scorer("probe_concurrency")(Probe)
    task = EvaluationTask(name="t", scorers=[ScorerSpec(name="probe_concurrency")])
    EvaluationRunner().run_sync(spec_for(ds, [mock("m")], task=task, concurrency=3), ds)
    assert active["max"] <= 3 and active["max"] >= 2


def test_trace_records_prompt_model_call_and_scorers():
    ds = dataset(1)
    task = EvaluationTask(name="t", prompt_template="Q: {input}\nA:", scorers=[ScorerSpec(name="exact_match")])
    result = EvaluationRunner().run_sync(spec_for(ds, [mock("m", accuracy=1.0)], task=task), ds)
    events = result.results[0].trace.events
    assert [e.type for e in events] == ["prompt", "model_call", "scorer"]
    assert events[0].payload["prompt"] == "Q: What is 0+1?\nA:" and events[1].duration_ms is not None
    assert [e.seq for e in events] == [0, 1, 2]


def test_duplicate_model_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        spec_for(dataset(1), [mock("same"), mock("same")])
