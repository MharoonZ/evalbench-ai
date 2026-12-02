"""End-to-end pipeline on the tiny synthetic model: SFT, LoRA, checkpoints, resume, hygiene, unavailability.

Every assertion here is about a *real effect* of training a ~350k-parameter model on CPU with a fixed
seed (losses going down on held-out data, weights that did or did not change) - not about model quality.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from eval_engine.core.cancel import CancellationToken  # noqa: E402
from eval_engine.fine_tuning import (  # noqa: E402
    DataContaminationError,
    DataValidationError,
    FineTuneConfig,
    FineTuningUnavailable,
    benchmark_dir,
    default_config,
    detect_capabilities,
    run_finetune,
)
from eval_engine.fine_tuning.trainer import directory_digest  # noqa: E402

FAST = {"num_epochs": 3, "eval_steps": 10, "save_steps": 20}


def _state(path: str | Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(Path(path) / "model.safetensors"))


def test_sft_improves_held_out_loss_and_records_everything(make_config: Callable[..., FineTuneConfig], base_dir: Path) -> None:
    stages: list[str] = []
    result = run_finetune(make_config("sft", training=FAST), on_stage=lambda name, payload: stages.append(name))
    assert stages == ["model_loaded", "data_prepared", "base_evaluated", "training_started"]
    assert result.status == "completed" and result.executed_on == "cpu" and result.hardware["device"] == "cpu"
    assert result.hardware["cuda_device"] is None and result.hardware["cpu_count"] >= 1
    assert not result.is_synthetic_demo and result.disclaimer is None, "a model loaded from a directory is not labelled as the built-in demo"

    # --- tracking
    p, m = result.parameters, result.metrics
    assert p["trainable"] == p["total"] == p["base_total"] and p["trainable_percent"] == 100.0 and p["adapter"] == 0
    assert m["steps"] == m["planned_steps"] == 60 == len(result.history) and m["epochs"] == 3.0 and m["warmup_steps"] == 3
    assert m["train_duration_s"] > 0 and m["total_duration_s"] >= m["train_duration_s"]
    assert m["memory"]["peak_rss_mb"] > 50 and m["memory"]["gpu_peak_memory_mb"] is None and "no CUDA device" in m["memory"]["gpu_memory_reason"]
    assert m["mixed_precision"] == {"requested": "off", "applied": False, "dtype": None, "reason": "not requested"}
    assert m["final_train_loss"] < 0.5 * m["first_train_loss"] and m["lora_base_weights_unchanged"] is None
    lrs = [r.learning_rate for r in result.history]
    assert max(lrs) == pytest.approx(0.004) and lrs[0] < lrs[2] and lrs[-1] < 1e-4, "warm-up then cosine decay"
    evals = [(r.step, r.eval_loss) for r in result.history if r.eval_loss is not None]
    assert [s for s, _ in evals] == [10, 20, 30, 40, 50, 60] and evals[-1][1] < evals[0][1]
    assert m["best_eval_loss"] == min(v for _, v in evals)

    # --- data report
    report = result.data_report
    assert report.splits == {"train": 320, "validation": 40, "test": 60} and report.split_source == "mixed" and report.is_synthetic
    assert report.contamination.total == 0 and report.template.ok and report.template.generation_prompt_is_prefix
    assert report.tokenization["train"].n_truncated == 0 and report.tokenization["train"].unk_token_rate == 0.0

    # --- base vs tuned on the same held-out examples, with uncertainty
    assert result.base_eval["per_example"]["id"] == result.tuned_eval["per_example"]["id"] and result.base_eval["n_examples"] == 60
    assert result.tuned_eval["loss"] < result.base_eval["loss"]
    loss = result.comparison.metric("loss")
    assert loss.improved is True and loss.ci_high < 0 and loss.n_pairs == 60 and loss.wins_tuned == 60
    f1 = result.comparison.metric("token_f1")
    assert f1.improved is True and f1.tuned > f1.base and result.comparison.mcnemar_metric == "exact_match"
    assert "loss" in result.comparison.summary and "CI" in result.comparison.summary

    # --- checkpoints: on disk, hashed, best tracked, retention applied
    assert [c.step for c in result.checkpoints] == [40, 60] or [c.step for c in result.checkpoints][-1] == 60
    for ckpt in result.checkpoints:
        assert directory_digest(Path(ckpt.path)) == (ckpt.size_bytes, ckpt.sha256)
        assert (Path(ckpt.path) / "trainer_state.pt").is_file()
    assert sum(c.is_best for c in result.checkpoints) == 1
    assert next(c for c in result.checkpoints if c.is_best).step == m["best_step"]

    # --- artifacts stay local and the tuned model really differs from the base
    out = Path(result.artifacts["output_dir"])
    assert Path(result.artifacts["final_model_dir"]).parent == out and Path(result.artifacts["checkpoints_dir"]).parent == out
    base, tuned = _state(base_dir), _state(result.artifacts["final_model_dir"])
    assert base.keys() == tuned.keys() and not all(torch.equal(base[k], tuned[k]) for k in base)
    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(result.artifacts["final_model_dir"], local_files_only=True)
    assert reloaded.num_parameters() == p["total"]
    json.dumps(result.model_dump(mode="json"))  # the whole result must be JSON-serializable for the API / CLI


@pytest.mark.training
def test_lora_trains_only_the_adapter_and_leaves_base_weights_unchanged(make_config: Callable[..., FineTuneConfig], base_dir: Path) -> None:
    pytest.importorskip("peft")
    result = run_finetune(make_config("lora", training={**FAST, "learning_rate": 0.005}))
    p = result.parameters
    assert p["base_total"] == 353_856 and p["adapter"] == p["trainable"] == 73_728 and p["total"] == p["base_total"] + p["adapter"]
    assert p["trainable_percent"] == pytest.approx(100 * 73_728 / 427_584, abs=1e-3)
    assert result.metrics["lora_base_weights_unchanged"] is True

    # independent proof: merge nothing, just read the tensors PEFT holds for the base model after training
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    final = Path(result.artifacts["final_model_dir"])
    assert (final / "adapter_model.safetensors").is_file() and not (final / "model.safetensors").exists(), "LoRA saves the adapter only"
    original = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True)
    peft_model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True), str(final))
    tuned_base = {n.replace(".base_layer", ""): t for n, t in peft_model.get_base_model().named_parameters() if "lora_" not in n}
    for name, tensor in original.named_parameters():
        assert torch.equal(tensor, tuned_base[name]), name
    lora_b = [t for n, t in peft_model.named_parameters() if "lora_B" in n]
    assert lora_b and all(float(t.abs().sum()) > 0 for t in lora_b), "B starts at zero, so non-zero B means the adapter was trained"

    # ...and the adapter has a real effect on held-out data
    assert result.tuned_eval["loss"] < result.base_eval["loss"]
    loss = result.comparison.metric("loss")
    assert loss.improved is True and loss.ci_high < 0
    adapter_ckpt = result.checkpoints[-1]
    assert adapter_ckpt.size_bytes < 2_500_000 and (Path(adapter_ckpt.path) / "adapter_model.safetensors").is_file()


def test_pipeline_resume_reproduces_the_uninterrupted_run(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    training = {"num_epochs": 2, "eval_steps": 10, "save_steps": 10, "keep_last_k": 5}
    full = run_finetune(make_config("sft", training=training, output_dir=str(tmp_path / "full")))
    assert full.metrics["steps"] == 40

    token = CancellationToken()
    first = run_finetune(
        make_config("sft", training=training, output_dir=str(tmp_path / "resumed")), cancel=token, on_log=lambda r: token.cancel() if r.step == 25 else None
    )
    assert first.status == "cancelled" and first.metrics["steps"] == 25 and first.tuned_eval == {} and first.comparison is None
    assert first.metrics["stop_reason"] == "cancelled" and first.artifacts["final_model_dir"] is None
    assert [c.step for c in first.checkpoints] == [10, 20]

    resumed = run_finetune(make_config("sft", training={**training, "resume_from_checkpoint": "latest"}, output_dir=str(tmp_path / "resumed")))
    assert resumed.status == "completed" and resumed.metrics["resumed_at_step"] == 20 and resumed.metrics["steps"] == 40
    assert resumed.metrics["resumed_from"].endswith("checkpoint-20")
    a, b = _state(full.artifacts["final_model_dir"]), _state(resumed.artifacts["final_model_dir"])
    assert all(torch.equal(a[k], b[k]) for k in a), "resume must reproduce the final weights bit-for-bit"
    assert [c.sha256 for c in resumed.checkpoints] == [c.sha256 for c in full.checkpoints]
    assert [(r.step, r.train_loss, r.eval_loss) for r in resumed.history] == [(r.step, r.train_loss, r.eval_loss) for r in full.history]
    assert resumed.tuned_eval["loss"] == pytest.approx(full.tuned_eval["loss"], rel=1e-6)


def test_same_seed_is_reproducible_and_a_different_seed_is_not(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    training = {"max_steps": 12, "eval_steps": 6, "save_steps": None}
    runs = [
        run_finetune(make_config("sft", training=training, seed=seed, output_dir=str(tmp_path / name), evaluation={"generate": False}))
        for seed, name in ((0, "a"), (0, "b"), (1, "c"))
    ]
    losses = [[r.train_loss for r in run.history] for run in runs]
    assert losses[0] == losses[1] and losses[0] != losses[2]
    assert runs[0].checkpoints[-1].sha256 == runs[1].checkpoints[-1].sha256 != runs[2].checkpoints[-1].sha256
    assert runs[0].base_eval["exact_match"] is None and [m.metric for m in runs[0].comparison.metrics] == ["loss"]


def _write(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_contamination_is_reported_in_the_data_report_or_fails_the_run(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    bench = benchmark_dir()
    train = [json.loads(line) for line in (bench / "instruct_train.jsonl").read_text().splitlines()][:80]
    test = [json.loads(line) for line in (bench / "instruct_test.jsonl").read_text().splitlines()][:20]
    leaked = [{**row, "id": f"leak-{i}"} for i, row in enumerate(test[:5])]  # five test rows copied into the training file
    data = {"train_path": _write(tmp_path / "train.jsonl", train + leaked), "test_path": _write(tmp_path / "test.jsonl", test)}
    training = {"max_steps": 4, "eval_steps": 2, "save_steps": None}

    reported = run_finetune(make_config("sft", data={**data, "on_contamination": "report"}, training=training))
    contamination = reported.data_report.contamination
    assert contamination.total == 5 and contamination.action == "report" and contamination.dropped_from_training == 0
    assert {(c.train_side, c.eval_side) for c in contamination.checks} == {("train", "test")}
    assert sorted(pair[1] for pair in contamination.checks[0].pairs) == [f"test-{i:04d}" for i in range(5)]
    assert any("held-out metrics are optimistic" in w for w in reported.data_report.warnings)
    assert not reported.data_report.is_synthetic, "user-supplied files are not labelled as the bundled synthetic set"

    with pytest.raises(DataContaminationError, match="on_contamination is 'fail'") as err:
        run_finetune(make_config("sft", data={**data, "on_contamination": "fail"}, training=training))
    assert err.value.report["contamination"]["total"] == 5 and err.value.report["splits"]["test"] == 20

    dropped = run_finetune(make_config("sft", data={**data, "on_contamination": "drop"}, training=training))
    assert dropped.data_report.contamination.dropped_from_training == 5
    assert dropped.data_report.splits["train"] + dropped.data_report.splits["validation"] == 80


def test_truncation_and_bad_data_are_surfaced(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    training = {"max_steps": 2, "eval_steps": 2, "save_steps": None}
    truncated = run_finetune(make_config("sft", data={"max_length": 11}, training=training, evaluation={"generate": False}))
    stats = truncated.data_report.tokenization["train"]
    assert stats.n_truncated == stats.n_examples == 320 and stats.completion_tokens_truncated > 0
    assert any("truncated" in w and "max_length=11" in w for w in truncated.data_report.warnings)
    with pytest.raises(DataValidationError, match="no training example fits"):
        run_finetune(make_config("sft", data={"max_length": 7}, training=training))
    with pytest.raises(DataValidationError, match="roles must alternate"):
        bad = _write(tmp_path / "bad.jsonl", [{"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]}])
        run_finetune(make_config("sft", data={"train_path": bad}, training=training))
    with pytest.raises(DataValidationError, match="cannot read"):
        run_finetune(make_config("sft", data={"train_path": str(tmp_path / "missing.jsonl")}, training=training))


def test_qlora_and_gpu_requests_are_unavailable_here_not_silently_downgraded(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    caps = detect_capabilities()
    if caps.methods["qlora"].runnable:
        pytest.skip("this machine can run QLoRA; the unavailable path cannot be exercised")
    with pytest.raises(FineTuningUnavailable, match="'qlora' is unavailable") as err:
        run_finetune(make_config("qlora"))
    assert set(err.value.missing) <= {"bitsandbytes", "cuda", "peft"} and err.value.missing
    assert any("bitsandbytes" in r for r in err.value.requirements) and any("CUDA" in r for r in err.value.requirements)
    assert not (tmp_path / "run").exists(), "nothing may be written for a run that cannot start"
    if not caps.cuda:
        with pytest.raises(FineTuningUnavailable, match="no CUDA device"):
            run_finetune(make_config("sft", device="cuda"))


def test_missing_or_remote_models_fail_with_an_unavailable_explanation(tmp_path: Path) -> None:
    cfg = default_config("sft", output_dir=str(tmp_path / "out"), model={"kind": "pretrained", "name_or_path": str(tmp_path / "no-such-model"), "local_files_only": True})
    with pytest.raises(FineTuningUnavailable, match="cannot load base model") as err:
        run_finetune(cfg)
    assert "not a local directory" in str(err.value) and err.value.missing == ["model"]
    not_a_model = tmp_path / "empty-dir"
    not_a_model.mkdir()
    cfg.model.name_or_path = str(not_a_model)
    with pytest.raises(FineTuningUnavailable, match="not a loadable causal-LM checkpoint"):
        run_finetune(cfg)


@pytest.mark.slow
def test_tiny_demo_end_to_end_learns_the_synthetic_task(tmp_path: Path) -> None:
    """The bundled demonstration exactly as `evalbench finetune run --config examples/finetune.yaml` runs it:
    tokenizer training, random-init GPT-2, brief pre-training, SFT, base vs tuned on the held-out set."""
    threads_before = torch.get_num_threads()
    result = run_finetune(default_config("sft", output_dir=str(tmp_path / "demo")))
    assert torch.get_num_threads() == threads_before, "the thread limit used for the tiny model must be restored"
    assert result.is_synthetic_demo and "not model quality" in result.disclaimer and result.base_model == "tiny-gpt2-synthetic(L3-H4-E96)"
    model = result.metrics["model"]
    assert model["kind"] == "tiny" and model["is_synthetic"] and model["pretrain"]["final_loss"] < model["pretrain"]["first_loss"]
    assert 200_000 < result.parameters["total"] < 500_000 and result.executed_on == "cpu"
    assert (Path(result.artifacts["base_model_dir"]) / "model.safetensors").is_file()

    assert result.base_eval["exact_match"]["estimate"] == 0.0, "the pre-trained base has never seen the mapping"
    assert result.tuned_eval["loss"] < 0.1 < result.base_eval["loss"]
    em = result.comparison.metric("exact_match")
    assert em.tuned >= 0.9 and em.improved is True and em.ci_low > 0.5
    assert result.comparison.mcnemar["only_b_correct"] >= 54 and result.comparison.mcnemar["p_value"] < 1e-6
    first = result.tuned_eval["examples"][0]
    assert first["prediction"] == first["reference"] and first["reference"].startswith("ticket ")
    assert result.metrics["train_duration_s"] < 60
