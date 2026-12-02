"""``evalbench finetune`` commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

pytest.importorskip("torch")

from eval_engine.fine_tuning import benchmark_dir, detect_capabilities
from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode

runner = CliRunner()
BENCH = benchmark_dir()


def _config(tmp_path: Path, base_dir: Path, **extra: Any) -> Path:
    cfg = {
        "method": "sft",
        "output_dir": "out",
        "model": {"kind": "pretrained", "name_or_path": str(base_dir), "local_files_only": True},
        "training": {"max_steps": 6, "eval_steps": 3, "save_steps": 3},
        "evaluation": {"n_resamples": 200},
        **extra,
    }
    path = tmp_path / "finetune.yaml"
    path.write_text(json.dumps(cfg), encoding="utf-8")  # JSON is valid YAML
    return path


def test_run_json_output_and_result_file(tmp_path: Path, base_dir: Path) -> None:
    result = runner.invoke(app, ["finetune", "run", "--config", str(_config(tmp_path, base_dir)), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["status"] == "completed" and payload["method"] == "sft" and payload["executed_on"] == "cpu"
    assert payload["metrics"]["steps"] == 6 and len(payload["history"]) == 6 and payload["comparison"]["n_pairs"] == 60
    assert payload["tuned_eval"]["loss"] < payload["base_eval"]["loss"]
    out = tmp_path / "out"
    assert Path(payload["result_file"]) == out / "result.json" and json.loads((out / "result.json").read_text())["metrics"]["steps"] == 6
    assert (out / "final" / "model.safetensors").is_file() and [c["step"] for c in payload["checkpoints"]] == [3, 6]


def test_run_human_output_overrides_and_resume(tmp_path: Path, base_dir: Path) -> None:
    cfg = _config(tmp_path, base_dir)
    assert runner.invoke(app, ["finetune", "run", "-c", str(cfg), "-o", str(tmp_path / "first"), "--json"]).exit_code == 0
    result = runner.invoke(app, ["finetune", "run", "-c", str(cfg), "--method", "lora", "--seed", "3", "--lr", "0.01", "--epochs", "1", "-o", str(tmp_path / "other")])
    assert result.exit_code == 0, result.output
    stored = json.loads((tmp_path / "other" / "result.json").read_text())["config"]
    assert (stored["method"], stored["seed"], stored["training"]["learning_rate"], stored["training"]["num_epochs"]) == ("lora", 3, 0.01, 1.0)
    assert stored["training"]["max_steps"] == 6, "overrides must not discard the rest of the training section"
    text = " ".join(result.output.split())
    assert "lora on" in text and "executed on cpu" in text and "Base vs fine-tuned on the same held-out set" in text
    assert "mixed precision: requested=off applied=False" in text and "GPU memory: n/a - no CUDA device" in text
    assert "validation loss" in text and "checkpoint step 6" in text
    assert (tmp_path / "other" / "final" / "adapter_model.safetensors").is_file()
    resumed = runner.invoke(app, ["finetune", "run", "-c", str(cfg), "-o", str(tmp_path / "first"), "--resume", "latest", "--json"])
    assert resumed.exit_code == 0 and json.loads(resumed.stdout)["metrics"]["resumed_at_step"] == 6


def test_run_failure_exit_codes(tmp_path: Path, base_dir: Path) -> None:
    missing = runner.invoke(app, ["finetune", "run", "--config", str(tmp_path / "nope.yaml"), "--json"])
    assert missing.exit_code == ExitCode.INVALID_CONFIG and json.loads(missing.stdout)["ok"] is False
    bad = tmp_path / "bad.yaml"
    bad.write_text("training: {learning_rate: -1}\nmethod: magic\n", encoding="utf-8")
    invalid = runner.invoke(app, ["finetune", "run", "--config", str(bad), "--json"])
    payload = json.loads(invalid.stdout)
    assert invalid.exit_code == ExitCode.INVALID_CONFIG and any(e.startswith("training.learning_rate") for e in payload["errors"])
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    assert runner.invoke(app, ["finetune", "run", "--config", str(bad)]).exit_code == ExitCode.INVALID_CONFIG

    if not detect_capabilities().methods["qlora"].runnable:
        qlora = runner.invoke(app, ["finetune", "run", "--config", str(_config(tmp_path, base_dir)), "--method", "qlora", "--json"])
        payload = json.loads(qlora.stdout)
        assert qlora.exit_code == ExitCode.UNAVAILABLE and "unavailable" in payload["error"] and any("bitsandbytes" in e for e in payload["errors"])

    leak = tmp_path / "leak.jsonl"
    leak.write_text((BENCH / "instruct_train.jsonl").read_text() + (BENCH / "instruct_test.jsonl").read_text().replace("test-", "copy-"), encoding="utf-8")
    cfg = _config(tmp_path, base_dir, data={"train_path": str(leak), "test_path": str(BENCH / "instruct_test.jsonl"), "on_contamination": "fail"})
    contaminated = runner.invoke(app, ["finetune", "run", "--config", str(cfg), "--json"])
    payload = json.loads(contaminated.stdout)
    assert contaminated.exit_code == ExitCode.EVALUATION_FAILED and "contamination detected" in payload["error"]
    assert sum(int(e.split()[0]) for e in payload["errors"]) == 60 and all("shared prompt(s) between" in e for e in payload["errors"])


def test_check_data_on_the_bundled_benchmark() -> None:
    result = runner.invoke(app, ["finetune", "check-data", str(BENCH / "instruct_train.jsonl"), "--test", str(BENCH / "instruct_test.jsonl"), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    report = payload["report"]
    assert payload["ok"] and payload["tokenizer"] == "tiny synthetic demo tokenizer"
    assert report["splits"] == {"train": 320, "validation": 40, "test": 60} and report["contamination"]["total"] == 0
    assert report["template"]["ok"] and report["template"]["generation_prompt_is_prefix"]
    assert report["tokenization"]["train"]["token_length"]["max"] == 14 and report["tokenization"]["train"]["unk_token_rate"] == 0.0
    text = runner.invoke(app, ["finetune", "check-data", str(BENCH / "instruct_train.jsonl"), "--max-length", "10"])
    assert text.exit_code == 0 and "no train/evaluation contamination found" in text.output and "truncated=" in text.output
    prefs = runner.invoke(app, ["finetune", "check-data", str(BENCH / "preferences_train.jsonl"), "--kind", "preference", "--test", str(BENCH / "preferences_test.jsonl"), "--json"])
    assert prefs.exit_code == 0 and json.loads(prefs.stdout)["report"]["kind"] == "preference"


def test_check_data_reports_contamination_duplicates_and_bad_files(tmp_path: Path, base_dir: Path) -> None:
    rows = [{"id": f"r{i}", "prompt": f"order item {i}", "completion": "done"} for i in range(20)]
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps(r) + "\n" for r in [*rows, {**rows[0], "id": "dup"}]), encoding="utf-8")
    test = tmp_path / "test.jsonl"
    test.write_text("".join(json.dumps({**r, "id": f"t{i}"}) + "\n" for i, r in enumerate(rows[:3])), encoding="utf-8")
    args = ["finetune", "check-data", str(train), "--test", str(test), "--tokenizer", str(base_dir)]
    lenient = runner.invoke(app, [*args, "--json"])
    payload = json.loads(lenient.stdout)
    assert lenient.exit_code == 0 and payload["ok"] and payload["report"]["contamination"]["total"] == 3
    assert payload["report"]["duplicates"]["train"]["exact_rows_found"] + payload["report"]["duplicates"]["validation"]["exact_rows_found"] <= 1
    assert payload["report"]["tokenization"]["train"]["unk_token_rate"] > 0, "'item' and the numbers are not in the demo vocabulary"
    strict = runner.invoke(app, [*args, "--fail-on-contamination"])
    assert strict.exit_code == ExitCode.EVALUATION_FAILED and "contamination" in strict.output and "problems found" in strict.output

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"messages": [{"role": "assistant", "content": "hi"}]}\n{"prompt": "x"}\n', encoding="utf-8")
    invalid = runner.invoke(app, ["finetune", "check-data", str(broken), "--json"])
    payload = json.loads(invalid.stdout)
    assert invalid.exit_code == ExitCode.INVALID_CONFIG and len(payload["errors"]) == 2 and "no user message" in payload["errors"][0]
    assert runner.invoke(app, ["finetune", "check-data", str(tmp_path / "missing.jsonl")]).exit_code == ExitCode.INVALID_CONFIG
    assert runner.invoke(app, ["finetune", "check-data", str(train), "--kind", "other"]).exit_code == ExitCode.INVALID_CONFIG
    no_tok = runner.invoke(app, ["finetune", "check-data", str(train), "--tokenizer", str(tmp_path / "no-tokenizer"), "--json"])
    assert no_tok.exit_code == ExitCode.UNAVAILABLE and "cannot load tokenizer" in json.loads(no_tok.stdout)["error"]


def test_capabilities_command() -> None:
    result = runner.invoke(app, ["finetune", "capabilities", "--json"])
    payload = json.loads(result.stdout)
    assert result.exit_code == 0 and set(payload["methods"]) == {"sft", "lora", "qlora", "dpo"}
    text = runner.invoke(app, ["finetune", "capabilities"])
    assert "sft" in text.output and ("unavailable" in text.output) == (not all(m["runnable"] for m in payload["methods"].values()))
