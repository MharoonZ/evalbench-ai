"""`evalbench inference ...` commands (the mock target starts a local server automatically)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode

runner = CliRunner()
BASE: dict[str, Any] = {
    "name": "cli-demo",
    "target": "mock",
    "mock": {"ttft_ms": 5, "per_token_delay_ms": 1, "max_concurrency": 2},
    "load": {
        "num_requests": 10,
        "concurrency": 2,
        "warmup_requests": 1,
        "input_tokens": 16,
        "output_tokens": 3,
    },
}


def write(tmp_path: Path, **overrides: Any) -> Path:
    path = tmp_path / "inference.yaml"
    path.write_text(yaml.safe_dump({**BASE, **overrides}))
    return path


def test_benchmark_json_output_and_files(tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["inference", "benchmark", "--config", str(write(tmp_path)), "--json", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["kind"] == "benchmark" and payload["status"] == "COMPLETED"
    assert payload["is_mock_target"] is True and payload["summary"]["is_mock_target"] is True
    assert payload["summary"]["successful"] == 10 and payload["summary"]["warmup_requests"] == 1
    assert payload["summary"]["token_count_source"] == "provider"
    assert payload["summary"]["gpu"]["available"] is False and payload["summary"]["gpu"]["reason"]
    assert "requests" not in payload
    rows = list(csv.DictReader((out / "cli-demo.requests.csv").open()))
    assert len(rows) == 11
    saved = json.loads((out / "cli-demo.json").read_text())
    assert saved["series"]["requests_total"] == 10 and saved["result"]["summary"]["successful"] == 10


def test_benchmark_table_labels_the_mock_target(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["inference", "benchmark", "-c", str(write(tmp_path, load={**BASE["load"], "stream": False}))]
    )
    assert result.exit_code == 0, result.output
    assert "MOCK TARGET" in result.output and "closed loop" in result.output
    assert "n/a" in result.output  # TTFT is unavailable without streaming, and says so


def test_sweep_from_config_and_no_sweep_flag(tmp_path: Path) -> None:
    cfg = write(tmp_path, sweep={"parameter": "output_tokens", "values": [1, 6]})
    result = runner.invoke(app, ["inference", "benchmark", "--config", str(cfg), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert (
        payload["kind"] == "sweep"
        and payload["parameter"] == "output_tokens"
        and payload["is_mock_target"] is True
    )
    assert [row["value"] for row in payload["table"]] == [1, 6]
    assert payload["table"][1]["latency_p50_ms"] > payload["table"][0]["latency_p50_ms"]
    assert payload["table"][1]["output_tokens_per_second"] > payload["table"][0]["output_tokens_per_second"]
    single = runner.invoke(app, ["inference", "benchmark", "--config", str(cfg), "--no-sweep", "--json"])
    assert json.loads(single.stdout)["kind"] == "benchmark"
    table = runner.invoke(app, ["inference", "benchmark", "--config", str(cfg)])
    assert table.exit_code == 0 and "sweep over output_tokens" in table.output


def test_failed_benchmark_exit_code(tmp_path: Path) -> None:
    cfg = write(tmp_path, mock={"error_rate": 1.0}, load={"num_requests": 3, "concurrency": 1})
    result = runner.invoke(app, ["inference", "benchmark", "--config", str(cfg), "--json"])
    assert result.exit_code == int(ExitCode.EVALUATION_FAILED)
    payload = json.loads(result.stdout)
    assert (
        payload["ok"] is False and payload["status"] == "FAILED" and payload["summary"]["latency_ms"] is None
    )


@pytest.mark.parametrize(
    ("content", "needle"),
    [
        ("load: {num_requests: -5}\n", "load.num_requests"),
        ("target: endpoint\n", "requires a `model`"),
        ("model: {name: m, provider: vllm, model_id: x, api_key: sk-nope}\n", "raw API keys"),
        ("[1, 2]\n", "mapping"),
        ("a: [unclosed\n", "invalid YAML"),
    ],
)
def test_invalid_config_exit_code(tmp_path: Path, content: str, needle: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    result = runner.invoke(app, ["inference", "benchmark", "--config", str(path), "--json"])
    assert result.exit_code == int(ExitCode.INVALID_CONFIG)
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and needle in json.dumps(payload)


def test_missing_config_and_bad_tokenizer(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["inference", "benchmark", "--config", str(tmp_path / "nope.yaml")])
    assert missing.exit_code == int(ExitCode.INVALID_CONFIG)
    cfg = write(tmp_path, load={**BASE["load"], "tokenizer_path": str(tmp_path / "no-tokenizer")})
    result = runner.invoke(app, ["inference", "benchmark", "--config", str(cfg), "--json"])
    assert result.exit_code == int(ExitCode.INVALID_CONFIG) and "does not exist" in result.stdout


def test_mock_server_rejects_invalid_options() -> None:
    result = runner.invoke(app, ["inference", "mock-server", "--error-rate", "0.9", "--timeout-rate", "0.9"])
    assert result.exit_code == int(ExitCode.INVALID_CONFIG)
    assert "--port" in runner.invoke(app, ["inference", "mock-server", "--help"]).output


@pytest.mark.torch
def test_precision_command() -> None:
    pytest.importorskip("torch")
    result = runner.invoke(app, ["inference", "precision", "--train-steps", "20", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["is_synthetic"] is True and payload["device"] == "cpu"
    assert payload["variants"][0]["name"] == "float32" and payload["untested_paths"]
    table = runner.invoke(app, ["inference", "precision", "--train-steps", "0"])
    assert table.exit_code == 0 and "SYNTHETIC" in table.output and "not executed here" in table.output
    unavailable = runner.invoke(app, ["inference", "precision", "--device", "cuda", "--json"])
    assert unavailable.exit_code == int(ExitCode.UNAVAILABLE) and "CUDA" in unavailable.stdout
    assert runner.invoke(app, ["inference", "precision", "--device", "tpu"]).exit_code == int(
        ExitCode.INVALID_CONFIG
    )
