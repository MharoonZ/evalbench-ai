"""CLI: ``evalbench ml train`` / ``datasets`` / ``algorithms``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_engine.classical_ml import load_model
from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode

runner = CliRunner()

CONFIG = """
name: cli-demo
seed: 5
dataset: {name: iris}
cv: {folds: 3}
bootstrap: {n_resamples: 200}
diagnostics: {learning_curve: false, permutation_repeats: 2}
experiments:
  - algorithm: logistic_regression
  - algorithm: knn
    params: {n_neighbors: 7}
"""


@pytest.fixture()
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "ml.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_train_json_with_output_dir(config_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["ml", "train", "--config", str(config_path), "--json", "--output-dir", str(out)]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["seed"] == 5
    assert [e["algorithm"] for e in payload["experiments"]] == ["logistic_regression", "knn"]
    assert payload["experiments"][0]["metrics"]["test"]["accuracy"] > 0.8
    comparison = payload["comparison"]
    assert len(comparison["rows"]) == 2 and len(comparison["pairwise"]) == 1
    assert comparison["pairwise"][0]["same_test_set"] is True

    assert sorted(p.name for p in out.iterdir()) == ["comparison.json", "knn", "logistic_regression"]
    assert json.loads((out / "comparison.json").read_text())["primary_metric"] == "f1_macro"
    _model, metadata = load_model(out / "knn" / "model.joblib")
    assert (
        metadata.algorithm == "knn"
        and metadata.params["n_neighbors"] == 7
        and metadata.class_names[0] == "setosa"
    )
    assert payload["files"]["cli-demo/knn"]["model"] == str(out / "knn" / "model.joblib")

    # same config, same seed -> byte-identical metrics on a second invocation
    again = json.loads(runner.invoke(app, ["ml", "train", "-c", str(config_path), "--json"]).stdout)
    assert [e["metrics"] for e in again["experiments"]] == [e["metrics"] for e in payload["experiments"]]


def test_train_human_readable_output(config_path: Path) -> None:
    result = runner.invoke(app, ["ml", "train", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "logistic_regression" in result.output and "knn" in result.output
    assert "mcnemar_exact" in result.output and "test split" in result.output


def test_train_failures_use_machine_readable_exit_codes(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["ml", "train", "--config", str(tmp_path / "nope.yaml"), "--json"])
    assert missing.exit_code == ExitCode.INVALID_CONFIG
    assert json.loads(missing.stdout)["ok"] is False

    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset: {name: iris}\nexperiments: [{algorithm: ridge}]\n", encoding="utf-8")
    wrong_task = runner.invoke(app, ["ml", "train", "--config", str(bad), "--json"])
    assert wrong_task.exit_code == ExitCode.INVALID_CONFIG
    assert "does not support classification" in json.loads(wrong_task.stdout)["error"]

    bad.write_text(
        "dataset: {name: iris}\nexperiments: [{algorithm: knn}]\nsplit: {test_size: 0.9}\n", encoding="utf-8"
    )
    invalid = runner.invoke(app, ["ml", "train", "--config", str(bad), "--json"])
    assert invalid.exit_code == ExitCode.INVALID_CONFIG
    assert any("split.test_size" in e for e in json.loads(invalid.stdout)["errors"])

    bad.write_text(
        "dataset: {path: missing.csv, target: y}\nexperiments: [{algorithm: knn}]\n", encoding="utf-8"
    )
    no_data = runner.invoke(app, ["ml", "train", "--config", str(bad), "--json"])
    assert no_data.exit_code == ExitCode.EVALUATION_FAILED
    assert "not found" in json.loads(no_data.stdout)["error"]


def test_datasets_and_algorithms_commands() -> None:
    result = runner.invoke(app, ["ml", "datasets", "--json"])
    assert result.exit_code == 0
    datasets = {d["name"]: d for d in json.loads(result.stdout)["datasets"]}
    assert set(datasets) == {"iris", "wine", "breast_cancer", "digits", "diabetes", "synthetic_churn"}
    assert datasets["synthetic_churn"]["is_synthetic"] is True and datasets["iris"]["is_synthetic"] is False
    assert "eda" not in datasets["iris"]

    with_eda = json.loads(runner.invoke(app, ["ml", "datasets", "--json", "--eda"]).stdout)["datasets"]
    assert next(d for d in with_eda if d["name"] == "wine")["eda"]["n_rows"] == 178

    table = runner.invoke(app, ["ml", "datasets"])
    assert table.exit_code == 0 and "synthetic_churn" in table.output and "diabetes" in table.output

    algorithms = json.loads(runner.invoke(app, ["ml", "algorithms", "--json"]).stdout)["algorithms"]
    assert {a["name"] for a in algorithms} >= {"logistic_regression", "kmeans", "mlp"}
    assert runner.invoke(app, ["ml", "algorithms"]).exit_code == 0
