"""Data preparation: parsing, role validation, splits, duplicates, contamination, templates, tokenization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval_engine.fine_tuning import (
    ChatExample,
    DataConfig,
    DataContaminationError,
    DataValidationError,
    check_contamination,
    load_chat_file,
    load_preference_file,
    parse_chat_records,
    parse_preference_records,
    prepare_splits,
    tokenize_examples,
    validate_chat_template,
    validate_roles,
)
from eval_engine.fine_tuning.data import IGNORE_INDEX, collate, encode_example, split_examples


def chat(i: int, prompt: str | None = None, completion: str = "ticket vosk miro tane done") -> dict[str, Any]:
    return {"id": f"ex-{i}", "prompt": prompt or f"order large amber lantern number {i}", "completion": completion}


def examples(n: int) -> list[ChatExample]:
    return parse_chat_records([chat(i) for i in range(n)])


# ------------------------------------------------------------------------------------------- parsing


def test_parses_messages_and_prompt_completion_formats() -> None:
    parsed = parse_chat_records(
        [
            {"id": "a", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
            {"prompt": "order small teal kettle", "completion": "ticket brim sabe pim done", "system": "warehouse bot"},
            {"prompt": "x", "response": "y"},
        ]
    )
    assert [e.id for e in parsed] == ["a", "row-00001", "row-00002"]
    assert parsed[0].completion == "hello" and [m.role for m in parsed[0].prompt_messages] == ["system", "user"]
    assert [m.role for m in parsed[1].messages] == ["system", "user", "assistant"]
    assert parsed[1].prompt_text == "system: warehouse bot\nuser: order small teal kettle"


@pytest.mark.parametrize(
    ("messages", "fragment"),
    [
        ([], "no messages"),
        ([{"role": "user", "content": "hi"}], "no assistant message"),
        ([{"role": "assistant", "content": "hi"}], "no user message"),
        ([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}], "alternate"),
        ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}], "last message must be from the assistant"),
        ([{"role": "user", "content": "a"}, {"role": "system", "content": "s"}, {"role": "assistant", "content": "b"}], "only allowed as the first"),
        ([{"role": "tool", "content": "a"}, {"role": "assistant", "content": "b"}], "unknown role"),
        ([{"role": "user", "content": "  "}, {"role": "assistant", "content": "b"}], "empty content"),
        ([{"role": "user"}, {"role": "assistant", "content": "b"}], "'role' and 'content'"),
    ],
)
def test_validate_roles_rejects_bad_conversations(messages: list[dict[str, Any]], fragment: str) -> None:
    problems = validate_roles(messages)
    assert problems and any(fragment in p for p in problems), problems


def test_validate_roles_accepts_multi_turn() -> None:
    turns = [{"role": r, "content": "x"} for r in ("system", "user", "assistant", "user", "assistant")]
    assert validate_roles(turns) == []
    assert validate_roles(turns[:2], require_final_assistant=False) == []
    assert validate_roles(turns[:3], require_final_assistant=False) == ["a prompt must end with a user message"]


def test_parse_collects_every_error_and_rejects_duplicate_ids() -> None:
    with pytest.raises(DataValidationError) as err:
        parse_chat_records([chat(0), {"id": "bad"}, "not an object", chat(0)])
    assert len(err.value.errors) == 3
    assert "needs either 'messages' or 'prompt' + 'completion'" in err.value.errors[0]
    assert "duplicate id 'ex-0'" in err.value.errors[2]
    with pytest.raises(DataValidationError, match="no chat records"):
        parse_chat_records([])


def test_preference_records() -> None:
    prefs = parse_preference_records(
        [
            {"prompt": "order x", "chosen": "ticket a", "rejected": "no"},
            {"prompt": [{"role": "user", "content": "order y"}], "chosen": [{"role": "assistant", "content": "ticket b"}], "rejected": "nope"},
        ]
    )
    assert prefs[1].chosen == "ticket b" and prefs[0].prompt_messages[0].role == "user"
    with pytest.raises(DataValidationError, match="identical"):
        parse_preference_records([{"prompt": "p", "chosen": "Same  thing", "rejected": "same thing"}])
    with pytest.raises(DataValidationError, match="missing field"):
        parse_preference_records([{"prompt": "p", "chosen": "a"}])
    with pytest.raises(DataValidationError, match="must end with a user message"):
        parse_preference_records([{"prompt": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "chosen": "x", "rejected": "y"}])


def test_file_loading_errors(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="cannot read"):
        load_chat_file(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(chat(0)) + "\n{not json}\n\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="line 2: invalid JSON"):
        load_chat_file(bad)
    as_json = tmp_path / "data.json"
    as_json.write_text(json.dumps([chat(0), chat(1)]), encoding="utf-8")
    assert len(load_chat_file(as_json)) == 2
    as_json.write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(DataValidationError, match="list of records"):
        load_chat_file(as_json)
    prefs = tmp_path / "prefs.jsonl"
    prefs.write_text(json.dumps({"prompt": "p", "chosen": "a", "rejected": "b"}) + "\n", encoding="utf-8")
    assert load_preference_file(prefs)[0].id == "pref-00000"


# ---------------------------------------------------------------------------- splits and hygiene


def test_splits_are_deterministic_exact_and_order_independent() -> None:
    data = examples(100)
    ratios = {"train": 0.8, "validation": 0.1, "test": 0.1}
    first = split_examples(data, ratios, seed=3)
    again = split_examples(list(reversed(data)), ratios, seed=3)
    assert {k: len(v) for k, v in first.items()} == {"train": 80, "validation": 10, "test": 10}
    assert {k: sorted(e.id for e in v) for k, v in first.items()} == {k: sorted(e.id for e in v) for k, v in again.items()}
    other_seed = split_examples(data, ratios, seed=4)
    assert sorted(e.id for e in other_seed["test"]) != sorted(e.id for e in first["test"])
    ids = [e.id for split in first.values() for e in split]
    assert len(ids) == len(set(ids)) == 100


def test_prepare_splits_uses_given_test_file_and_reports_sources() -> None:
    train, test = examples(40), parse_chat_records([chat(100 + i) for i in range(10)])
    splits, report = prepare_splits(train, None, test, DataConfig(), seed=0)
    assert report.split_source == "mixed"
    assert len(splits["test"]) == 10 and len(splits["train"]) + len(splits["validation"]) == 40
    # the test share of the ratios is dropped: 0.8 / 0.9 of 40 = 35.6 -> 36 (largest remainder)
    assert report.splits == {"train": 36, "validation": 4, "test": 10}
    assert report.contamination.total == 0 and not report.warnings


def test_exact_duplicates_are_removed_and_same_prompt_groups_reported() -> None:
    records = [chat(i) for i in range(10)]
    records.append({"id": "dup-exact", "prompt": records[0]["prompt"].upper() + "  ", "completion": records[0]["completion"]})
    records.append({"id": "dup-prompt", "prompt": records[1]["prompt"], "completion": "a different answer"})
    data = parse_chat_records(records)
    cfg = DataConfig(split_ratios={"train": 1.0})
    splits, report = prepare_splits(data, None, None, cfg)
    dup = report.duplicates["train"]
    assert dup.exact_rows_found == 1 and dup.exact_rows_removed == 1
    assert dup.duplicate_prompt_groups == 1 and dup.examples == [["dup-prompt", "ex-1"]]
    assert len(splits["train"]) == 11 and "dup-exact" not in {e.id for e in splits["train"]}
    kept, report = prepare_splits(data, None, None, DataConfig(split_ratios={"train": 1.0}, deduplicate=False))
    assert len(kept["train"]) == 12 and report.duplicates["train"].exact_rows_found == 1 and report.duplicates["train"].exact_rows_removed == 0


def _leaky() -> tuple[list[ChatExample], list[ChatExample]]:
    train = examples(20)
    test = parse_chat_records(
        [
            {"id": "leak-0", "prompt": "ORDER large amber   lantern number 3", "completion": "whatever"},  # same prompt after normalization
            {"id": "leak-1", "prompt": "order large amber lantern number 7", "completion": "ticket vosk miro tane done"},
            {"id": "clean-0", "prompt": "order small teal kettle", "completion": "ticket brim sabe pim done"},
        ]
    )
    return train, test


def test_contamination_is_detected_and_reported() -> None:
    train, test = _leaky()
    splits, report = prepare_splits(train, [], test, DataConfig(on_contamination="report"))
    assert report.contamination.total == 2 and report.contamination.contaminated
    check = report.contamination.checks[0]
    assert (check.train_side, check.eval_side, check.count) == ("train", "test", 2)
    assert sorted(check.pairs) == [("ex-3", "leak-0"), ("ex-7", "leak-1")]
    assert len(splits["train"]) == 20, "report mode must not change the data"
    assert any("held-out metrics are optimistic" in w for w in report.warnings)


def test_contamination_can_fail_the_run_with_the_full_report() -> None:
    train, test = _leaky()
    with pytest.raises(DataContaminationError, match="2 train/test shared prompt") as err:
        prepare_splits(train, [], test, DataConfig(on_contamination="fail"))
    assert err.value.report["contamination"]["total"] == 2
    assert err.value.report["splits"]["test"] == 3
    assert err.value.report["contamination"]["checks"][0]["pairs"]


def test_contamination_drop_removes_leaks_from_the_training_side_only() -> None:
    train, test = _leaky()
    splits, report = prepare_splits(train, [], test, DataConfig(on_contamination="drop"))
    assert report.contamination.dropped_from_training == 2 and len(splits["train"]) == 18 and len(splits["test"]) == 3
    assert not {"ex-3", "ex-7"} & {e.id for e in splits["train"]}
    _, clean = check_contamination(splits)
    assert clean.total == 0


def test_random_split_of_data_with_repeated_prompts_leaks() -> None:
    """The classic mistake: paraphrase-free duplicates split at random end up on both sides."""
    records = [{"id": f"a-{i}", "prompt": f"order item {i % 10}", "completion": f"answer {i}"} for i in range(60)]
    _, report = prepare_splits(parse_chat_records(records), None, None, DataConfig(split_ratios={"train": 0.5, "test": 0.5}), seed=1)
    assert report.contamination.total > 0


def test_empty_training_split_and_missing_eval_splits() -> None:
    with pytest.raises(DataValidationError, match="training split is empty"):
        prepare_splits(examples(1), None, None, DataConfig(split_ratios={"train": 0.01, "test": 0.99}))
    _, report = prepare_splits(examples(5), None, None, DataConfig(split_ratios={"train": 1.0}))
    assert any("no held-out test split" in w for w in report.warnings) and any("no validation split" in w for w in report.warnings)
    with pytest.raises(ValueError, match="positive 'train' share"):
        DataConfig(split_ratios={"train": 0, "test": 1})


# --------------------------------------------------------------------- chat template + tokenization


def test_template_validation_on_the_tiny_tokenizer(tiny: tuple[Any, Any]) -> None:
    _, tokenizer = tiny
    data = load_chat_file(Path(__file__).parents[3] / "benchmarks" / "finetune" / "instruct_train.jsonl")
    report = validate_chat_template(tokenizer, data)
    assert report.ok and report.renders and report.template_source == "tokenizer"
    assert report.generation_prompt_distinct and report.generation_prompt_is_prefix and report.completion_ends_with_eos
    assert report.system_role_supported is True and report.examples_checked == 50
    assert report.special_tokens["eos_token"].token == "<|end|>" and report.special_tokens["pad_token"].present
    assert report.rendered_example == "<|user|> order medium amber basket <|end|> <|assistant|> ticket dorl miro sol done <|end|> "
    assert not report.pad_token_fallback and not report.errors


def test_template_problems_are_reported(tiny: tuple[Any, Any]) -> None:
    import copy

    data = examples(3)
    broken = copy.deepcopy(tiny[1])
    report = validate_chat_template(broken, data, override="{% for m in messages %}{{ m['missing']['x'] }}{% endfor %}")
    assert not report.ok and not report.renders and report.template_source == "config"
    assert "failed to render example 'ex-0'" in report.errors[0]

    no_gen = copy.deepcopy(tiny[1])
    report = validate_chat_template(no_gen, data, override="{% for m in messages %}{{ m['content'] + ' ' }}{% endfor %}")
    assert report.ok and report.generation_prompt_distinct is False and report.completion_ends_with_eos is False
    assert any("add_generation_prompt has no effect" in w for w in report.warnings)
    assert any("does not emit the EOS token" in w for w in report.warnings)

    with_system = parse_chat_records([{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}])
    report = validate_chat_template(copy.deepcopy(tiny[1]), with_system, override="{% for m in messages %}{% if m['role'] != 'system' %}{{ m['content'] }}{% endif %}{% endfor %}{% if add_generation_prompt %}>{% endif %}")
    assert not report.ok and "does not render the system role" in report.errors[0]


def test_fallback_template_and_pad_fallback_for_tokenizers_without_either(tiny: tuple[Any, Any]) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.train_from_iterator(["order large amber lantern number ticket vosk miro tane done ### User : Assistant 0 1 2"], trainers.WordLevelTrainer(special_tokens=["[UNK]", "</s>"]))
    plain = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="</s>")
    assert plain.chat_template is None and plain.pad_token is None
    report = validate_chat_template(plain, examples(3))
    assert report.ok and report.template_source == "fallback" and report.pad_token_fallback
    assert plain.pad_token == "</s>" and report.completion_ends_with_eos
    assert any("no chat template" in w for w in report.warnings) and any("EOS is used for padding" in w for w in report.warnings)

    no_eos = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
    report = validate_chat_template(no_eos, examples(2), override="{{ messages[0]['content'] }}")
    assert not report.ok and any("no EOS token" in e for e in report.errors)


def test_tokenization_masks_the_prompt_and_supervises_the_completion(tiny: tuple[Any, Any]) -> None:
    _, tokenizer = tiny
    ex = parse_chat_records([{"id": "a", "prompt": "order large amber lantern", "completion": "ticket vosk miro tane done"}])[0]
    enc = encode_example(tokenizer, ex, max_length=64)
    tokens = tokenizer.convert_ids_to_tokens(enc.input_ids)
    assert tokens == ["<|user|>", "order", "large", "amber", "lantern", "<|end|>", "<|assistant|>", "ticket", "vosk", "miro", "tane", "done", "<|end|>"]
    assert enc.prompt_length == 7 and enc.completion_tokens == 6 and enc.prefix_ok
    assert enc.labels[:7] == [IGNORE_INDEX] * 7 and enc.labels[7:] == enc.input_ids[7:]
    assert enc.labels[-1] == tokenizer.eos_token_id, "the end-of-turn token must be learned or generation never stops"
    full = encode_example(tokenizer, ex, max_length=64, train_on_prompt=True)
    assert full.labels == full.input_ids


def test_truncation_statistics(tiny: tuple[Any, Any]) -> None:
    _, tokenizer = tiny
    data = parse_chat_records(
        [
            {"id": "short", "prompt": "order lantern", "completion": "ticket vosk done"},  # 4 + 1 + 4 = 9 tokens
            {"id": "cut", "prompt": "order large amber lantern", "completion": "ticket vosk miro tane done"},  # 13 tokens
            {"id": "gone", "prompt": "order large amber lantern please pack the kettle", "completion": "ticket"},  # prompt alone is 11
            {"id": "unk", "prompt": "order zzzunknownzzz", "completion": "done"},
        ]
    )
    kept, stats = tokenize_examples(tokenizer, data, max_length=10)
    assert [e.id for e in kept] == ["short", "cut", "unk"]
    assert (stats.n_examples, stats.n_kept, stats.n_truncated, stats.n_dropped) == (4, 3, 1, 1)
    assert stats.token_length is not None and (stats.token_length.min, stats.token_length.max) == (7, 13)
    assert stats.completion_tokens_total == 4 + 6 + 2 + 2 and stats.completion_tokens_truncated == 3 + 2
    assert len(kept[1].input_ids) == 10 and kept[1].truncated_tokens == 3
    assert stats.unk_token_rate == pytest.approx(1 / (9 + 10 + 10 + 7))


def test_collate_pads_right_and_masks_padding(tiny: tuple[Any, Any]) -> None:
    _, tokenizer = tiny
    data = parse_chat_records([{"id": "a", "prompt": "order lantern", "completion": "done"}, {"id": "b", "prompt": "order large amber lantern", "completion": "ticket vosk done"}])
    encoded, _ = tokenize_examples(tokenizer, data, max_length=64)
    batch = collate(encoded, int(tokenizer.pad_token_id))
    assert batch["input_ids"].shape == (2, 11)
    assert batch["attention_mask"].sum(dim=1).tolist() == [7, 11]
    assert batch["input_ids"][0, 7:].tolist() == [tokenizer.pad_token_id] * 4
    assert batch["labels"][0, 7:].tolist() == [IGNORE_INDEX] * 4
    assert (batch["labels"] != IGNORE_INDEX).sum(dim=1).tolist() == [2, 4]
