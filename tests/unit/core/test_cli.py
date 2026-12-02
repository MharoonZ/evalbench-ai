"""CLI and YAML configuration: validation errors and machine-readable exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from evalbench.cli.main import app
from evalbench.config import ConfigError, load_run_config
from evalbench.exit_codes import ExitCode

REPO = Path(__file__).resolve().parents[3]
runner = CliRunner()


def write_config(tmp_path: Path, **overrides) -> Path:
    cfg = {
        "name": "cli-test",
        "seed": 3,
        "dataset": {"path": str(REPO / "benchmarks/llm/synthetic_qa.jsonl")},
        "task": {"name": "qa", "prompt_template": "{context}\n\n{input}", "scorers": [{"name": "normalized_exact_match"}, {"name": "token_f1"}]},
        "models": [{"name": "mock-strong", "provider": "mock", "model_id": "mock-strong"}, {"name": "mock-weak", "provider": "mock", "model_id": "mock-weak"}],
    }
    cfg.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def invoke(*args: str):
    return runner.invoke(app, list(args))


def test_example_config_is_valid_and_paths_resolve_relative_to_the_file():
    cfg = load_run_config(REPO / "examples/llm.yaml")
    assert Path(cfg.dataset.path).exists() and [m.name for m in cfg.models] == ["mock-strong", "mock-weak"]


def test_config_errors_are_precise(tmp_path):
    bad = write_config(tmp_path, models=[], concurrency=0, unknown_key=1)
    with pytest.raises(ConfigError) as exc:
        load_run_config(bad)
    joined = "\n".join(exc.value.errors)
    assert "models" in joined and "concurrency" in joined and "unknown_key" in joined
    (tmp_path / "broken.yaml").write_text("a: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_run_config(tmp_path / "broken.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_run_config(tmp_path / "list.yaml")
    with pytest.raises(ConfigError, match="not found"):
        load_run_config(tmp_path / "missing.yaml")


def test_run_compare_report_workflow(tmp_path):
    runs = tmp_path / "runs"
    result = invoke("run", "--config", str(write_config(tmp_path)), "--runs-dir", str(runs), "--json")
    assert result.exit_code == ExitCode.OK, result.output
    payload = json.loads(result.stdout)
    run_id = payload["run_id"]
    assert payload["status"] == "COMPLETED" and len(payload["dataset_sha256"]) == 64
    assert payload["summaries"]["mock-strong"]["metrics"]["token_f1"]["mean"] > payload["summaries"]["mock-weak"]["metrics"]["token_f1"]["mean"]
    assert (runs / run_id / "results.jsonl").exists() and (runs / run_id / "manifest.json").exists()

    again = json.loads(invoke("run", "--config", str(write_config(tmp_path)), "--runs-dir", str(runs), "--json").stdout)
    assert again["config_sha256"] == payload["config_sha256"]
    for model in ("mock-strong", "mock-weak"):  # timings differ between runs; scores must not
        assert again["summaries"][model]["metrics"] == payload["summaries"][model]["metrics"], "same config and seed reproduce the scores"

    cmp = invoke("compare", run_id, "--runs-dir", str(runs), "--json")
    assert cmp.exit_code == 0 and json.loads(cmp.stdout)["comparison"]["label_b"] == "mock-weak"
    gated = invoke("compare", run_id, "--models", "mock-strong,mock-weak", "--max-drop", "token_f1=0.01", "--runs-dir", str(runs))
    assert gated.exit_code == ExitCode.REGRESSION
    assert invoke("compare", run_id, again["run_id"], "--max-drop", "token_f1=0.01", "--runs-dir", str(runs)).exit_code == ExitCode.OK
    assert invoke("compare", run_id[:8], "--runs-dir", str(runs)).exit_code == 0, "unique id prefixes are accepted"
    assert invoke("compare", "nope", "--runs-dir", str(runs)).exit_code == ExitCode.INVALID_CONFIG

    for fmt in ("html", "md", "json", "csv", "jsonl"):
        out = tmp_path / f"report.{fmt}"
        assert invoke("report", run_id, "--format", fmt, "--output", str(out), "--runs-dir", str(runs)).exit_code == 0
        assert out.stat().st_size > 500
    assert invoke("report", run_id, "--format", "docx", "--runs-dir", str(runs)).exit_code == ExitCode.INVALID_CONFIG
    listed = json.loads(invoke("runs", "--runs-dir", str(runs), "--json").stdout)
    assert {r["run_id"] for r in listed} == {run_id, again["run_id"]}


def test_exit_codes_for_failures_and_regression_gate(tmp_path):
    runs = tmp_path / "runs"
    invalid = invoke("run", "--config", str(write_config(tmp_path, models=[])), "--runs-dir", str(runs), "--json")
    assert invalid.exit_code == ExitCode.INVALID_CONFIG and json.loads(invalid.stdout)["ok"] is False

    flaky = write_config(tmp_path, models=[{"name": "broken", "provider": "mock", "model_id": "m", "extra": {"hard_error_rate": 1.0}, "retry": {"max_retries": 0}}])
    failed = invoke("run", "--config", str(flaky), "--runs-dir", str(runs), "--json")
    assert failed.exit_code == ExitCode.EVALUATION_FAILED and json.loads(failed.stdout)["status"] == "FAILED"

    one = {"models": [{"name": "m", "provider": "mock", "model_id": "mock-strong"}]}
    baseline = json.loads(invoke("run", "--config", str(write_config(tmp_path, **one)), "--runs-dir", str(runs), "--json").stdout)
    worse = write_config(
        tmp_path,
        models=[{"name": "m", "provider": "mock", "model_id": "mock-weak"}],
        regression={"baseline": baseline["run_id"], "thresholds": [{"metric": "normalized_exact_match", "max_drop": 0.05}]},
    )
    gate = invoke("run", "--config", str(worse), "--runs-dir", str(runs), "--json")
    assert gate.exit_code == ExitCode.REGRESSION
    assert json.loads(gate.stdout)["regression"]["violations"][0]["metric"] == "normalized_exact_match"

    pinned = write_config(tmp_path, dataset={"path": str(REPO / "benchmarks/llm/synthetic_qa.jsonl"), "expected_fingerprint": "0" * 64})
    assert invoke("run", "--config", str(pinned), "--runs-dir", str(runs)).exit_code == ExitCode.INVALID_CONFIG


def test_dataset_and_models_commands(tmp_path):
    ok = invoke("dataset", "validate", str(REPO / "benchmarks/llm/synthetic_qa.jsonl"), "--json")
    assert ok.exit_code == 0 and json.loads(ok.stdout)["report"]["sample_count"] == 34
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "input": "x"}\n{"id": "a", "input": "y"}\n')
    assert invoke("dataset", "validate", str(bad)).exit_code == ExitCode.INVALID_CONFIG
    warn = tmp_path / "warn.jsonl"
    warn.write_text('{"id": "a", "input": "x"}\n')
    assert invoke("dataset", "validate", str(warn)).exit_code == 0
    assert invoke("dataset", "validate", str(warn), "--strict").exit_code == ExitCode.INVALID_CONFIG
    assert invoke("dataset", "validate", str(tmp_path / "missing.csv")).exit_code == ExitCode.INVALID_CONFIG
    out = tmp_path / "out.csv"
    assert invoke("dataset", "import", str(REPO / "benchmarks/llm/synthetic_qa.jsonl"), "--out", str(out)).exit_code == 0
    assert json.loads(invoke("dataset", "validate", str(out), "--json").stdout)["fingerprint"] == json.loads(ok.stdout)["fingerprint"]
    providers = json.loads(invoke("models", "list", "--json").stdout)
    assert "anthropic" in providers["providers"] and "mock-strong" in providers["mock_profiles"]
    assert invoke("version").exit_code == 0
