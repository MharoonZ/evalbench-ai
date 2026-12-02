"""DPO: the objective against hand-computed values, sequence log-probabilities, both backends."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from eval_engine.core.cancel import CancellationToken  # noqa: E402
from eval_engine.fine_tuning import (  # noqa: E402
    FineTuneConfig,
    FineTuningError,
    FineTuningUnavailable,
    benchmark_dir,
    load_preference_file,
    run_finetune,
)
from eval_engine.fine_tuning.dpo import (  # noqa: E402
    NativeDPO,
    compare_preference_evals,
    completion_logprobs,
    dpo_loss,
    encode_preferences,
    evaluate_preferences,
    resolve_backend,
    score_preferences,
)


def test_dpo_loss_matches_hand_computed_values() -> None:
    pc, pr = torch.tensor([-2.0, -5.0, -1.0]), torch.tensor([-3.0, -4.0, -1.0])
    rc, rr = torch.tensor([-2.5, -4.0, -1.0]), torch.tensor([-2.0, -4.5, -1.0])
    # logits = (pc - rc) - (pr - rr) = [0.5 + 1.0, -1.0 - 0.5, 0] = [1.5, -1.5, 0]
    beta = 0.5
    expected = sum(math.log(1 + math.exp(-beta * x)) for x in (1.5, -1.5, 0.0)) / 3
    loss, stats = dpo_loss(pc, pr, rc, rr, beta)
    assert float(loss) == pytest.approx(expected, rel=1e-6)
    assert stats["reward_accuracy"] == pytest.approx(1 / 3) and stats["reward_margin"] == pytest.approx(0.0)
    # policy == reference: every logit is 0 and the loss is exactly ln 2, whatever beta is
    same, same_stats = dpo_loss(pc, pr, pc, pr, beta=7.0)
    assert float(same) == pytest.approx(math.log(2)) and same_stats["reward_accuracy"] == 0.0
    # the gradient pushes the chosen log-probability up and the rejected one down
    c, r = torch.tensor([-2.0], requires_grad=True), torch.tensor([-2.0], requires_grad=True)
    dpo_loss(c, r, torch.tensor([-2.0]), torch.tensor([-2.0]), 0.1)[0].backward()
    assert c.grad.item() == pytest.approx(-0.05) and r.grad.item() == pytest.approx(0.05)


def test_sequence_logprobs_sum_only_completion_tokens(tiny: tuple[Any, Any]) -> None:
    model, tokenizer = tiny
    ids = tokenizer("<|user|> order large amber lantern <|end|> <|assistant|> ticket vosk miro tane done <|end|>", add_special_tokens=False)["input_ids"]
    prompt, completion = ids[:7], ids[7:]
    pad = int(tokenizer.pad_token_id)
    with torch.no_grad():
        got = completion_logprobs(model, [prompt, prompt[:4]], [completion, completion[:2]], pad)
        logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0], dim=-1)
        manual = sum(float(logp[pos - 1, ids[pos]]) for pos in range(7, len(ids)))
        alone = completion_logprobs(model, [prompt[:4]], [completion[:2]], pad)
    assert float(got[0]) == pytest.approx(manual, rel=1e-5)
    assert float(got[1]) == pytest.approx(float(alone[0]), rel=1e-5), "right padding must not change a shorter row"
    assert float(got[0]) < 0


def test_preference_encoding_truncation(tiny: tuple[Any, Any]) -> None:
    _, tokenizer = tiny
    prefs = load_preference_file(benchmark_dir() / "preferences_test.jsonl")[:6]
    encoded, stats = encode_preferences(tokenizer, prefs, max_length=64)
    assert stats.n_kept == 6 and stats.n_truncated == 0 and stats.n_dropped == 0
    first = encoded[0]
    assert tokenizer.convert_ids_to_tokens(first.prompt_ids)[-1] == "<|assistant|>"
    assert first.chosen_ids[-1] == first.rejected_ids[-1] == tokenizer.eos_token_id
    short, short_stats = encode_preferences(tokenizer, prefs, max_length=len(first.prompt_ids) + 2)
    assert all(len(e.chosen_ids) <= 2 and len(e.rejected_ids) <= 2 for e in short) and short_stats.n_truncated == len(short) > 0
    none, none_stats = encode_preferences(tokenizer, prefs, max_length=3)
    assert none == [] and none_stats.n_dropped == 6


def test_native_dpo_starts_at_ln2_and_learns_the_preference(base_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True)
    train, _ = encode_preferences(tokenizer, load_preference_file(benchmark_dir() / "preferences_train.jsonl")[:64], max_length=64)
    held_out, _ = encode_preferences(tokenizer, load_preference_file(benchmark_dir() / "preferences_test.jsonl"), max_length=64)
    pad = int(tokenizer.pad_token_id)
    before = evaluate_preferences(model, held_out, label="base", pad_token_id=pad, n_resamples=200)
    native = NativeDPO(model, model, train, held_out[:16], beta=0.1, pad_token_id=pad)
    assert native.validation_loss() == pytest.approx(math.log(2), abs=1e-5)
    loss, stats = native.loss(list(range(8)))
    assert float(loss) == pytest.approx(math.log(2), abs=1e-5) and stats["reward_margin"] == pytest.approx(0.0, abs=1e-5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for step in range(12):
        loss, stats = native.loss(list(range((step * 8) % 64, (step * 8) % 64 + 8)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(loss) < 0.3 and stats["reward_accuracy"] == 1.0
    assert native.validation_loss() < 0.3
    after = evaluate_preferences(model, held_out, label="tuned", pad_token_id=pad, n_resamples=200)
    assert after.preference_accuracy.estimate > before.preference_accuracy.estimate
    cmp = compare_preference_evals(before, after, n_resamples=300)
    margin = cmp.metric("preference_margin")
    assert margin.improved is True and margin.ci_low > 0 and cmp.mcnemar_metric == "preference_accuracy"
    # the paired margin difference is the DPO reward margin / beta, computed from the two reports
    chosen, rejected = score_preferences(model, held_out, pad_token_id=pad)
    ref_c, ref_r = before.per_example["chosen_logprob"], before.per_example["rejected_logprob"]
    reward_margin = sum((c - rc) - (r - rr) for c, r, rc, rr in zip(chosen, rejected, ref_c, ref_r, strict=True)) / len(chosen)
    assert margin.delta == pytest.approx(reward_margin, rel=1e-4)
    with pytest.raises(FineTuningError, match="same pairs"):
        compare_preference_evals(before, evaluate_preferences(model, held_out[:5], label="t", pad_token_id=pad, n_resamples=200))
    assert evaluate_preferences(model, [], label="x", pad_token_id=pad).preference_accuracy is None


def test_backend_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    cfg = FineTuneConfig(method="dpo")
    assert resolve_backend(cfg)[0] == ("trl" if importlib.util.find_spec("trl") else "native")
    assert resolve_backend(cfg.model_copy(update={"dpo": cfg.dpo.model_copy(update={"backend": "native"})})) == ("native", "requested explicitly")
    resuming = FineTuneConfig(method="dpo", training={"resume_from_checkpoint": "latest"})
    assert resolve_backend(resuming)[0] == "native" and "only supported by the native loop" in resolve_backend(resuming)[1]
    with pytest.raises(FineTuningError, match="does not support early_stopping_patience"):
        resolve_backend(FineTuneConfig(method="dpo", dpo={"backend": "trl"}, training={"early_stopping_patience": 2}))
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "trl" else real(name, *a))
    assert resolve_backend(cfg) == ("native", "TRL is not installed")
    with pytest.raises(FineTuningUnavailable, match="TRL is not installed"):
        resolve_backend(FineTuneConfig(method="dpo", dpo={"backend": "trl"}))


def _assert_dpo_result(result: Any, backend: str) -> None:
    assert result.status == "completed" and result.method == "dpo" and result.executed_on == "cpu"
    assert result.metrics["dpo"]["backend"] == backend
    assert result.data_report.kind == "preference" and result.data_report.is_synthetic
    assert result.data_report.splits == {"train": 142, "validation": 18, "test": 48} and result.data_report.contamination.total == 0
    assert result.history[0].train_loss == pytest.approx(math.log(2), abs=2e-4), "policy == reference at step 1"
    assert result.history[-1].train_loss < 0.2
    assert any(r.eval_loss is not None for r in result.history) and all(r.learning_rate is not None for r in result.history)
    assert result.base_eval["kind"] == "preference" and result.base_eval["per_example"]["id"] == result.tuned_eval["per_example"]["id"]
    margin, accuracy = result.comparison.metric("preference_margin"), result.comparison.metric("preference_accuracy")
    assert margin.improved is True and margin.ci_low > 0 and margin.n_pairs == 48
    assert accuracy.tuned > accuracy.base and accuracy.tuned > 0.9
    assert result.checkpoints and Path(result.checkpoints[-1].path, "model.safetensors").is_file()
    assert Path(result.artifacts["final_model_dir"], "tokenizer.json").is_file()


@pytest.mark.training
def test_dpo_pipeline_with_trl_backend(make_config: Callable[..., FineTuneConfig], capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("trl")
    result = run_finetune(make_config("dpo", dpo={"backend": "trl"}))
    _assert_dpo_result(result, "trl")
    assert [c.step for c in result.checkpoints] == [result.metrics["steps"]] == [18]
    assert result.history[-1].extra["reward_accuracy"] == 1.0
    assert capsys.readouterr().out == "", "TRL progress output must not leak to stdout"


def test_dpo_pipeline_with_native_backend_supports_checkpoints_and_lora(make_config: Callable[..., FineTuneConfig]) -> None:
    result = run_finetune(make_config("dpo", dpo={"backend": "native"}, training={"save_steps": 6}))
    _assert_dpo_result(result, "native")
    assert [c.step for c in result.checkpoints][-1] == 18 and any(c.is_best for c in result.checkpoints)
    assert result.metrics["lora_base_weights_unchanged"] is None and result.parameters["trainable"] == result.parameters["total"]


@pytest.mark.training
def test_dpo_with_lora_policy_keeps_the_base_frozen(make_config: Callable[..., FineTuneConfig]) -> None:
    pytest.importorskip("peft")
    result = run_finetune(make_config("dpo", dpo={"backend": "native", "use_lora": True}, training={"learning_rate": 0.01}))
    assert result.parameters["trainable"] == result.parameters["adapter"] < result.parameters["base_total"]
    assert result.metrics["lora_base_weights_unchanged"] is True
    assert result.comparison.metric("preference_margin").improved is True
    assert Path(result.checkpoints[-1].path, "adapter_model.safetensors").is_file()


def test_dpo_cancellation_and_data_errors(make_config: Callable[..., FineTuneConfig], tmp_path: Path) -> None:
    token = CancellationToken()
    seen: list[int] = []
    result = run_finetune(make_config("dpo"), cancel=token, on_log=lambda r: (seen.append(r.step), token.cancel() if r.step >= 3 else None))
    assert result.status == "cancelled" and result.metrics["steps"] < 18 and result.tuned_eval == {} and result.comparison is None
    assert result.artifacts["final_model_dir"] is None and result.base_eval["n_examples"] == 48

    bad = tmp_path / "prefs.jsonl"
    bad.write_text('{"prompt": "p", "chosen": "same", "rejected": "same"}\n', encoding="utf-8")
    from eval_engine.fine_tuning import DataValidationError

    with pytest.raises(DataValidationError, match="identical"):
        run_finetune(make_config("dpo", dpo={"preferences_train_path": str(bad)}))
