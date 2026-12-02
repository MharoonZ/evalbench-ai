"""Capabilities, the tiny demo model, LoRA wiring, evaluation and the paired comparison."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval_engine.fine_tuning import (  # noqa: E402
    Capabilities,
    DataConfig,
    FineTuneConfig,
    FineTuningError,
    FineTuningUnavailable,
    LoraSettings,
    TinyModelConfig,
    benchmark_dir,
    compare_evals,
    compare_metric,
    default_config,
    detect_capabilities,
    ensure_method_available,
    evaluate_model,
    load_chat_file,
    load_config,
    load_preference_file,
    prepare_splits,
)
from eval_engine.fine_tuning.data import ChatMessage, collate, tokenize_examples  # noqa: E402
from eval_engine.fine_tuning.evaluate import (  # noqa: E402
    EvalReport,
    example_nll,
    generate_completions,
    mean_loss,
    stop_token_ids,
)
from eval_engine.fine_tuning.modeling import (  # noqa: E402
    apply_lora,
    base_weights_fingerprint,
    count_parameters,
    resolve_device,
)
from eval_engine.fine_tuning.tiny import build_tiny_model, build_tiny_tokenizer, pretrain_tiny, read_corpus  # noqa: E402
from eval_engine.stats import mcnemar_test, paired_bootstrap  # noqa: E402

REPO = Path(__file__).parents[3]

# ----------------------------------------------------------------------------------- capabilities


def test_capabilities_are_truthful_for_this_machine() -> None:
    caps = detect_capabilities()
    assert caps.torch and caps.transformers and caps.tokenizers
    assert caps.cuda == torch.cuda.is_available()
    assert caps.device == ("cuda" if caps.cuda else "cpu")
    assert caps.methods["sft"].runnable and caps.methods["dpo"].runnable
    assert caps.methods["lora"].runnable == caps.peft
    qlora = caps.methods["qlora"]
    assert qlora.runnable == (caps.peft and caps.bitsandbytes and caps.cuda)
    assert not qlora.tested_here
    if not caps.cuda:
        assert not qlora.runnable and "cuda" in qlora.missing and "CUDA" in (qlora.reason or "")
        assert caps.gpu["available"] is False and caps.gpu["devices"] == [] and caps.gpu["reason"]
        assert caps.mixed_precision["supported"] is False
        assert any("No GPU fine-tuning has been run" in n for n in caps.notes)


def test_unavailable_methods_raise_with_requirements() -> None:
    cpu_only = detect_capabilities().model_copy(deep=True)
    cpu_only.methods["qlora"].runnable = False
    cpu_only.methods["qlora"].missing = ["bitsandbytes", "cuda"]
    cpu_only.methods["qlora"].reason = "missing: bitsandbytes; cuda"
    with pytest.raises(FineTuningUnavailable, match="'qlora' is unavailable") as err:
        ensure_method_available("qlora", cpu_only)
    assert err.value.missing == ["bitsandbytes", "cuda"] and len(err.value.requirements) == 6
    assert err.value.details()["requirements"] == err.value.requirements
    with pytest.raises(FineTuningUnavailable, match="unknown fine-tuning method"):
        ensure_method_available("mlp", cpu_only)
    ensure_method_available("sft", cpu_only)


def test_capabilities_without_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    import eval_engine.fine_tuning.capabilities as mod

    monkeypatch.setattr(mod, "_has", lambda name: name not in ("peft", "trl", "bitsandbytes"))
    caps: Capabilities = mod.detect_capabilities()
    assert not caps.peft and not caps.methods["lora"].runnable and caps.methods["lora"].missing == ["peft"]
    assert caps.methods["sft"].runnable and caps.methods["dpo"].runnable, "native DPO needs neither PEFT nor TRL"


def test_resolve_device() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        with pytest.raises(FineTuningUnavailable, match="no CUDA device") as err:
            resolve_device("cuda")
        assert err.value.missing == ["cuda"]


# ----------------------------------------------------------------------------------------- config


def test_config_validation_and_defaults(tmp_path: Path) -> None:
    cfg = default_config("lora")
    assert cfg.is_synthetic_demo and cfg.model.label == "tiny-gpt2-synthetic(L3-H4-E96)" and cfg.lora.r == 16
    assert not FineTuneConfig(data=DataConfig(train_path="x.jsonl")).is_synthetic_demo
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        FineTuneConfig.model_validate({"training": {"learning_rat": 1}})
    with pytest.raises(ValueError, match="name_or_path is required"):
        FineTuneConfig.model_validate({"model": {"kind": "pretrained"}})
    with pytest.raises(ValueError, match="never executes model repository code"):
        FineTuneConfig.model_validate({"model": {"kind": "pretrained", "name_or_path": "x/y", "trust_remote_code": True}})
    with pytest.raises(ValueError, match="divisible by n_head"):
        TinyModelConfig(n_embd=50, n_head=4)
    path = tmp_path / "cfg" / "ft.yaml"
    path.parent.mkdir()
    path.write_text("method: dpo\noutput_dir: out\ndata: {train_path: data/train.jsonl}\nmodel: {kind: pretrained, name_or_path: org/model}\n", encoding="utf-8")
    loaded = load_config(path)
    assert loaded.output_dir == str(tmp_path / "cfg" / "out") and loaded.data.train_path == str(tmp_path / "cfg" / "data" / "train.jsonl")
    assert loaded.model.name_or_path == "org/model", "a Hub id must not be turned into a path"
    example = load_config(REPO / "examples" / "finetune.yaml")
    assert example.is_synthetic_demo and example.method == "sft" and example.training == default_config("sft").training


# -------------------------------------------------------------------------- bundled benchmark data


def test_bundled_benchmark_is_reproducible_valid_and_uncontaminated() -> None:
    bench = benchmark_dir()
    check = subprocess.run([sys.executable, str(bench / "generate.py"), "--check"], capture_output=True, text=True, timeout=60)
    assert check.returncode == 0, check.stderr
    train, test = load_chat_file(bench / "instruct_train.jsonl"), load_chat_file(bench / "instruct_test.jsonl")
    assert (len(train), len(test)) == (360, 60)
    _, report = prepare_splits(train, None, test, DataConfig(on_contamination="fail"))
    assert report.contamination.total == 0
    assert all(d.exact_rows_found == 0 and d.duplicate_prompt_groups == 0 for d in report.duplicates.values())
    prefs_train, prefs_test = load_preference_file(bench / "preferences_train.jsonl"), load_preference_file(bench / "preferences_test.jsonl")
    assert (len(prefs_train), len(prefs_test)) == (160, 48)
    _, pref_report = prepare_splits(prefs_train, None, prefs_test, DataConfig(on_contamination="fail"), kind="preference")
    assert pref_report.contamination.total == 0
    assert "synthetic" in (bench / "README.md").read_text(encoding="utf-8").lower()


# ------------------------------------------------------------------------------------- tiny model


def test_tiny_tokenizer_and_model_are_built_offline_and_deterministically() -> None:
    cfg = TinyModelConfig()
    lines, dialogues = read_corpus(cfg)
    texts = [*lines, *(m["content"] for d in dialogues for m in d)]
    tok = build_tiny_tokenizer(texts, cfg)
    assert build_tiny_tokenizer(list(reversed(texts)), cfg).get_vocab() == tok.get_vocab(), "vocabulary must not depend on input order"
    assert tok.unk_token_id not in tok("please pack giant crimson teapot", add_special_tokens=False)["input_ids"]
    assert tok.decode(tok("ticket lume ful obo done")["input_ids"]) == "ticket lume ful obo done"
    assert tok.convert_ids_to_tokens(tok("<|user|> hi <|end|>", add_special_tokens=False)["input_ids"])[::2] == ["<|user|>", "<|end|>"]
    model = build_tiny_model(tok, cfg, seed=3)
    counts = count_parameters(model)
    assert 200_000 < counts.total < 500_000 and counts.trainable == counts.total
    again = build_tiny_model(tok, cfg, seed=3)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), again.parameters(), strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(model.parameters(), build_tiny_model(tok, cfg, seed=4).parameters(), strict=True))


def test_bpe_tokenizer_round_trips() -> None:
    cfg = TinyModelConfig(tokenizer="bpe", bpe_vocab_size=300)
    lines, _ = read_corpus(cfg)
    tok = build_tiny_tokenizer(lines, cfg)
    text = "the clerk moves a bucket on the top shelf ."
    ids = tok(text, add_special_tokens=False)["input_ids"]
    assert tok.decode(ids).strip() == text and len(tok) <= 300 and tok.unk_token_id not in ids


def test_pretraining_lowers_the_language_model_loss() -> None:
    cfg = TinyModelConfig(n_layer=1, n_head=2, n_embd=32, pretrain_steps=40)
    lines, dialogues = read_corpus(cfg)
    tok = build_tiny_tokenizer([*lines, *(m["content"] for d in dialogues for m in d)], cfg)
    model = build_tiny_model(tok, cfg, seed=0)
    losses = pretrain_tiny(model, tok, lines, dialogues, cfg, seed=0)
    assert len(losses) == 40 and losses[0] == pytest.approx(math.log(len(tok)), rel=0.15), "a random model starts near ln(vocab)"
    assert np.mean(losses[-5:]) < 0.6 * losses[0]
    assert not model.training
    assert pretrain_tiny(model, tok, lines, dialogues, TinyModelConfig(pretrain_steps=0)) == []


def test_missing_corpus_is_a_data_error(tmp_path: Path) -> None:
    from eval_engine.fine_tuning import DataValidationError

    with pytest.raises(DataValidationError, match="cannot read the pre-training corpus"):
        read_corpus(TinyModelConfig(corpus_path=str(tmp_path / "nope.txt")))
    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="is empty"):
        read_corpus(TinyModelConfig(corpus_path=str(empty)))


# ------------------------------------------------------------------------------------------- LoRA


@pytest.mark.training
def test_lora_freezes_the_base_and_adds_only_adapter_parameters(base_dir: Path) -> None:
    pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True)
    base = count_parameters(model)
    fingerprint = base_weights_fingerprint(model)
    wrapped = apply_lora(model, LoraSettings(r=4, alpha=8))
    counts = count_parameters(wrapped)
    trainable = [n for n, p in wrapped.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    # 3 layers x (c_attn 96->288, attn c_proj 96->96, c_fc 96->384, mlp c_proj 384->96), rank 4: r * (fan_in + fan_out) each
    expected = 3 * 4 * ((96 + 288) + (96 + 96) + (96 + 384) + (384 + 96))
    assert counts.trainable == expected == counts.total - base.total
    assert counts.trainable_percent == pytest.approx(100 * expected / (base.total + expected))
    assert base_weights_fingerprint(wrapped) == fingerprint, "attaching adapters must not alter (or re-key) the base weights"
    with torch.no_grad():
        next(p for n, p in wrapped.named_parameters() if "lora_" not in n).add_(1.0)
    assert base_weights_fingerprint(wrapped) != fingerprint, "the fingerprint must notice a changed base weight"
    with pytest.raises(FineTuningError, match=r"Set lora\.target_modules"):
        apply_lora(AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True), LoraSettings(target_modules=["does_not_exist"]))


# ------------------------------------------------------------------------------------- evaluation


def test_example_loss_matches_the_transformers_loss(tiny: tuple[Any, Any]) -> None:
    model, tokenizer = tiny
    data = load_chat_file(benchmark_dir() / "instruct_test.jsonl")[:7]
    encoded, _ = tokenize_examples(tokenizer, data, max_length=64)
    pad = int(tokenizer.pad_token_id)
    rows = example_nll(model, encoded, pad_token_id=pad, batch_size=3)
    assert [n for _, n in rows] == [6] * 7
    with torch.no_grad():
        for enc, (total, count) in zip(encoded, rows, strict=True):
            reference = model(**collate([enc], pad)).loss  # HF: mean cross-entropy over the supervised tokens
            assert total / count == pytest.approx(float(reference), rel=1e-5)
        batch_reference = float(model(**collate(encoded, pad)).loss)
    assert mean_loss(model, encoded, pad_token_id=pad, batch_size=4) == pytest.approx(batch_reference, rel=1e-5)
    assert mean_loss(model, [], pad_token_id=pad) is None


def test_evaluate_model_report(tiny: tuple[Any, Any]) -> None:
    model, tokenizer = tiny
    data = load_chat_file(benchmark_dir() / "instruct_test.jsonl")[:12]
    report = evaluate_model(model, tokenizer, data, label="base", max_length=64, max_new_tokens=8, n_resamples=200, keep_examples=5)
    assert report.n_examples == 12 and report.n_tokens == 72 and report.generated and len(report.examples) == 5
    assert report.perplexity == pytest.approx(math.exp(report.loss))
    assert report.per_example["id"] == [e.id for e in data] and len(report.per_example["loss"]) == 12
    assert report.loss == pytest.approx(np.mean(report.per_example["loss"])), "equal token counts: token-weighted == example mean"
    assert report.example_loss.ci_low <= report.example_loss.estimate <= report.example_loss.ci_high
    assert 0.0 <= report.exact_match.estimate <= 1.0 and all(v in (0.0, 1.0) for v in report.per_example["exact_match"])
    assert not model.training
    no_gen = evaluate_model(model, tokenizer, data, label="base", max_length=64, generate=False, n_resamples=200)
    assert no_gen.exact_match is None and no_gen.loss == pytest.approx(report.loss) and no_gen.per_example["exact_match"] == [None] * 12
    empty = evaluate_model(model, tokenizer, [], label="base")
    assert empty.loss is None and "nothing was evaluated" in empty.notes[0]
    # an example whose prompt alone exceeds max_length has no loss but is still listed
    clipped = evaluate_model(model, tokenizer, data[:2], label="base", max_length=5, generate=False, n_resamples=200)
    assert clipped.loss is None and clipped.per_example["loss"] == [None, None] and "have no loss" in clipped.notes[0]


def test_generation_is_greedy_stops_at_end_of_turn_and_respects_the_context(tiny: tuple[Any, Any]) -> None:
    model, tokenizer = tiny
    assert stop_token_ids(tokenizer) == [tokenizer.eos_token_id]
    prompts = [[ChatMessage(role="user", content=c)] for c in ("hello there", "order large amber lantern", "thank you", "hello there")]
    first = generate_completions(model, tokenizer, prompts, max_new_tokens=6, batch_size=2)
    assert first == generate_completions(model, tokenizer, list(reversed(prompts)), max_new_tokens=6)[::-1], "batching must not change results"
    assert first[0] == first[3] and all("<|" not in text for text in first)
    assert all(len(text.split()) <= 6 for text in first)
    one = generate_completions(model, tokenizer, prompts[:1], max_new_tokens=1)
    assert len(one[0].split()) <= 1
    long_prompt = [[ChatMessage(role="user", content=" ".join(["lantern"] * 80))]]
    assert generate_completions(model, tokenizer, long_prompt, max_new_tokens=4) == [""], "a full context window leaves no room to generate"


def _report(label: str, ids: list[str], loss: list[float | None], em: list[float | None]) -> EvalReport:
    return EvalReport(label=label, n_examples=len(ids), per_example={"id": ids, "loss": loss, "exact_match": em, "token_f1": em})


def test_compare_metric_matches_the_shared_paired_bootstrap() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(2.0, 0.3, 40).tolist()
    tuned = (np.asarray(base) - 0.5 + rng.normal(0, 0.1, 40)).tolist()
    cmp = compare_metric("loss", base, tuned, higher_is_better=False, n_resamples=1000, seed=1)
    ref = paired_bootstrap(base, tuned, n_resamples=1000, seed=1)
    assert (cmp.delta, cmp.ci_low, cmp.ci_high, cmp.p_value) == (ref.mean_delta, ref.ci_low, ref.ci_high, ref.p_value)
    assert cmp.delta == pytest.approx(np.mean(tuned) - np.mean(base)) and cmp.improved is True
    assert (cmp.wins_tuned, cmp.wins_base) == (40, 0), "for a lower-is-better metric a win is a lower value"
    assert compare_metric("loss", tuned, base, higher_is_better=False, n_resamples=500).improved is False
    assert compare_metric("exact_match", base, tuned, higher_is_better=True, n_resamples=500).improved is False
    noise = rng.normal(0, 1, 40).tolist()
    assert compare_metric("x", noise, (np.asarray(noise) + rng.normal(0, 1, 40) * 0.5).tolist(), higher_is_better=True, n_resamples=500).improved is None
    partial = compare_metric("x", [1.0, None, 2.0], [2.0, 3.0, None], higher_is_better=True)
    assert partial.n_pairs == 1 and partial.delta == 1.0 and partial.improved is None, "one pair is never conclusive"
    assert compare_metric("x", [None], [None], higher_is_better=True).delta is None


def test_compare_evals_pairs_by_id_and_reports_mcnemar() -> None:
    ids = [f"t{i}" for i in range(40)]
    base_em = [0.0] * 30 + [1.0] * 10
    tuned_em = [1.0] * 25 + [0.0] * 5 + [1.0] * 8 + [0.0] * 2
    base = _report("base", ids, [3.0 + 0.01 * i for i in range(40)], base_em)
    order = list(reversed(range(40)))  # the tuned report lists the same examples in another order
    tuned = _report("tuned", [ids[i] for i in order], [1.0 + 0.01 * i for i in order], [tuned_em[i] for i in order])
    cmp = compare_evals(base, tuned, n_resamples=500)
    assert cmp.n_pairs == 40 and [m.metric for m in cmp.metrics] == ["loss", "exact_match", "token_f1"]
    loss = cmp.metric("loss")
    assert loss.delta == pytest.approx(-2.0) and loss.ci_low == pytest.approx(-2.0) and loss.improved is True
    em = cmp.metric("exact_match")
    assert em.base == 0.25 and em.tuned == pytest.approx(33 / 40) and em.improved is True and (em.wins_tuned, em.wins_base) == (25, 2)
    assert cmp.mcnemar == mcnemar_test([v == 1.0 for v in base_em], [v == 1.0 for v in tuned_em]) and cmp.mcnemar["discordant"] == 27
    assert "loss 3.1950 -> 1.1950 (delta -2.0000" in cmp.summary and not cmp.notes

    subset = _report("tuned", [*ids[:10], "other"], [1.0] * 11, [1.0] * 11)
    partial = compare_evals(base, subset, n_resamples=200)
    assert partial.n_pairs == 10 and any("intersection" in n for n in partial.notes) and any("only 10 paired examples" in n for n in partial.notes)
    loss_only = compare_evals(_report("b", ids, [1.0] * 40, [None] * 40), _report("t", ids, [1.0] * 40, [None] * 40), n_resamples=200)
    assert [m.metric for m in loss_only.metrics] == ["loss"] and loss_only.mcnemar is None and loss_only.metrics[0].improved is None
