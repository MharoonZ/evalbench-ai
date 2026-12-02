from __future__ import annotations

import csv
import io
import json

import pytest

from eval_engine.core.types import (
    Dataset,
    EvaluationSample,
    EvaluationTask,
    ModelConfig,
    RetryPolicy,
    RunSpec,
    ScorerSpec,
)
from eval_engine.reporting import (
    RegressionThreshold,
    ReportUnavailable,
    build_manifest,
    check_regressions,
    compare_models,
    compare_runs,
    render_report,
)
from eval_engine.runners import EvaluationRunner


def run(models: dict[str, dict], n: int = 40, seed: int = 1, inputs_suffix: str = ""):
    ds = Dataset(name="d", samples=[EvaluationSample(id=f"s{i:02d}", input=f"Q{i}{inputs_suffix}", expected_output=f"answer {i}") for i in range(n)])
    cfgs = [ModelConfig(name=k, provider="mock", model_id=k, retry=RetryPolicy(max_retries=0), extra={"latency_ms": 0, "verbosity": 0.0, **v}) for k, v in models.items()]
    task = EvaluationTask(name="t", description="unit test objective", scorers=[ScorerSpec(name="normalized_exact_match", weight=2), ScorerSpec(name="token_f1")])
    spec = RunSpec(name="unit <run> & co", task=task, models=cfgs, dataset_name="d", dataset_fingerprint=ds.fingerprint(), seed=seed, max_sample_retries=0)
    result = EvaluationRunner().run_sync(spec, ds)
    result.manifest = build_manifest(spec)
    return result


@pytest.fixture(scope="module")
def result():
    return run({"good": {"accuracy": 0.95}, "poor": {"accuracy": 0.3}, "broken": {"hard_error_rate": 1.0}})


def test_manifest_contains_reproducibility_fields(result):
    m = result.manifest
    assert m["seed"] == 1 and m["dataset"]["sha256"] == result.spec.dataset_fingerprint and m["config_sha256"] == result.spec.config_checksum()
    assert {"commit", "dirty"} <= set(m["git"]) and m["packages"]["numpy"] and m["hardware"]["cpu_count"]
    assert m["hardware"]["gpu"]["available"] is False and "reason" in m["hardware"]["gpu"], "no GPU is reported honestly, never invented"
    assert [x["name"] for x in m["models"]] == ["good", "poor", "broken"] and "created_at" in m


def test_json_report_has_every_required_section(result):
    payload = json.loads(render_report(result, "json"))
    for key in ("objective", "run", "dataset", "task", "models", "metric_definitions", "aggregate_results", "sample_results", "failure_classification", "limitations", "manifest", "reproduction"):
        assert key in payload, key
    assert payload["objective"] == "unit test objective"
    assert payload["dataset"]["sample_count"] == 40 and payload["dataset"]["sha256"] == result.spec.dataset_fingerprint
    assert "MOCK" in payload["synthetic_notice"]
    assert payload["failure_classification"]["broken"] == {"provider_error": 40}
    agg = payload["aggregate_results"]["good"]["metrics"]["normalized_exact_match"]
    assert agg["ci_low"] <= agg["mean"] <= agg["ci_high"] and agg["n_ok"] == 40
    assert payload["aggregate_results"]["broken"]["metrics"] == {} and payload["aggregate_results"]["broken"]["pass_rate"] is None
    assert len(payload["sample_results"]) == 120 and any("evalbench run" in step for step in payload["reproduction"])
    assert {d["key"]: d["weight"] for d in payload["metric_definitions"]} == {"normalized_exact_match": 2.0, "token_f1": 1.0}


def test_jsonl_and_csv_reports(result):
    lines = [json.loads(x) for x in render_report(result, "jsonl").splitlines()]
    assert len(lines) == 120 and {"sample_id", "model", "status", "metrics", "prompt"} <= set(lines[0])
    rows = list(csv.DictReader(io.StringIO(render_report(result, "csv"))))
    assert len(rows) == 120
    broken = next(r for r in rows if r["model"] == "broken")
    assert broken["status"] == "FAILED" and broken["metric.normalized_exact_match"] == "", "failed cells have an empty metric, not 0"
    good = next(r for r in rows if r["model"] == "good")
    assert good["metric.normalized_exact_match"] in {"0.0", "1.0"} and good["metric.normalized_exact_match.status"] == "OK"


def test_markdown_and_html_reports_escape_content(result):
    md = render_report(result, "markdown")
    assert "## Aggregate results" in md and "## Limitations" in md and "## Reproduction" in md and "Synthetic data" in md
    html_report = render_report(result, "html")
    assert "<h2>Aggregate results</h2>" in html_report and "unit &lt;run&gt; &amp; co" in html_report and "<run>" not in html_report
    assert "provider_error" in html_report and "Manifest" in html_report


def test_html_report_neutralizes_model_output_markup():
    ds = Dataset(name="d", samples=[EvaluationSample(id="x", input="q", expected_output="<script>alert(1)</script>")])
    spec = RunSpec(task=EvaluationTask(name="t"), models=[ModelConfig(name="m", provider="mock", model_id="m", extra={"accuracy": 1.0, "verbosity": 0.0})], dataset_name="d", dataset_fingerprint=ds.fingerprint())
    out = render_report(EvaluationRunner().run_sync(spec, ds), "html")
    assert "<script>alert(1)</script>" not in out and "&lt;script&gt;" in out
    csv_out = render_report(EvaluationRunner().run_sync(spec, Dataset(name="d", samples=ds.samples)), "csv")
    assert "<script>" in csv_out  # CSV is data; only formula prefixes are neutralized
    formula = Dataset(name="d", samples=[EvaluationSample(id="x", input="q", expected_output="=HYPERLINK(1)")])
    spec2 = spec.model_copy(update={"dataset_fingerprint": formula.fingerprint()})
    assert "'=HYPERLINK(1)" in render_report(EvaluationRunner().run_sync(spec2, formula), "csv")


def test_pdf_is_optional_and_unknown_format_is_rejected(result):
    try:
        import weasyprint  # noqa: F401
    except Exception:
        with pytest.raises(ReportUnavailable, match="pdf"):
            render_report(result, "pdf")
    with pytest.raises(ValueError, match="unknown report format"):
        render_report(result, "docx")


def test_compare_models_paired_statistics(result):
    cmp = compare_models(result, "poor", "good")
    em = next(m for m in cmp.metrics if m.metric == "normalized_exact_match")
    assert cmp.n_common == 40 and em.verdict == "b_better" and em.comparison.mean_delta > 0.4
    assert em.comparison.ci_low > 0 and em.mcnemar["only_b_correct"] > em.mcnemar["only_a_correct"]
    assert sum(cmp.outcomes.values()) == 40 and cmp.outcomes.get("only_b", 0) > 0 and len(cmp.samples) == 40
    assert next(m for m in compare_models(result, "good", "poor").metrics if m.metric == "normalized_exact_match").verdict == "a_better"
    same = compare_models(result, "good", "good")
    assert all(m.verdict == "no_significant_difference" and m.comparison.mean_delta == 0 for m in same.metrics)
    broken = compare_models(result, "good", "broken")
    assert broken.metrics == [] and any("no samples with valid results" in n for n in broken.notes), "failed cells are excluded, not zeros"
    with pytest.raises(KeyError):
        compare_models(result, "good", "missing")


def test_regression_gate_against_baseline():
    baseline = run({"m": {"accuracy": 0.9}})
    worse = run({"m": {"accuracy": 0.4}})
    cmp = compare_runs(baseline, worse)
    gate = check_regressions(cmp, [RegressionThreshold(metric="normalized_exact_match", max_drop=0.05)])
    assert not gate.passed and gate.violations[0].rule == "max_drop" and "worsened" in gate.violations[0].message
    assert check_regressions(cmp, [RegressionThreshold(metric="normalized_exact_match", max_drop=0.9)]).passed
    floor = check_regressions(cmp, [RegressionThreshold(metric="token_f1", min_value=0.8)])
    assert not floor.passed and floor.violations[0].rule == "min_value"
    assert check_regressions(compare_runs(baseline, baseline), [RegressionThreshold(metric="token_f1", max_drop=0.0)]).passed
    missing = check_regressions(cmp, [RegressionThreshold(metric="not_a_metric", max_drop=0.1)])
    assert not missing.passed and missing.violations[0].rule == "no_data", "a gate that cannot be evaluated fails closed"


def test_compare_runs_warns_on_different_datasets():
    a, b = run({"m": {"accuracy": 0.9}}), run({"m": {"accuracy": 0.9}}, inputs_suffix="?")
    assert any("different dataset versions" in n for n in compare_runs(a, b).notes)
