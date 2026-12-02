from __future__ import annotations

import json

import pytest

from eval_engine.core.types import EvaluationSample, canonical_json
from eval_engine.datasets import (
    DatasetParseError,
    assign_splits,
    dataset_fingerprint,
    detect_format,
    deterministic_sample,
    export_samples,
    find_contamination,
    parse_samples,
    validate_samples,
)


def make(n: int = 10, **kw) -> list[EvaluationSample]:
    return [EvaluationSample(id=f"s{i}", input=f"question {i}", expected_output=str(i), category="a" if i % 2 else "b", **kw) for i in range(n)]


def test_canonical_json_is_stable_and_unicode_normalized():
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert canonical_json({"k": "é"}) == canonical_json({"k": "é"})  # NFC
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_fingerprint_is_order_independent_and_content_sensitive():
    samples = make()
    fp = dataset_fingerprint(samples)
    assert len(fp) == 64
    assert dataset_fingerprint(list(reversed(samples))) == fp
    changed = [*samples[:-1], samples[-1].model_copy(update={"expected_output": "different"})]
    assert dataset_fingerprint(changed) != fp
    assert dataset_fingerprint(assign_splits(samples)) == fp  # split assignment is not content
    assert dataset_fingerprint(samples[:-1]) != fp


def test_parse_csv_with_aliases_lists_and_extra_columns():
    text = 'prompt,answer,tags,metadata,source\n"What is 2+2?",4,math|easy,"{""k"": 1}",book\n"Capital?",Paris,geo,,web\n'
    samples = parse_samples(text, "csv")
    assert [s.id for s in samples] == ["sample-00001", "sample-00002"]
    assert samples[0].input == "What is 2+2?" and samples[0].expected_output == "4"
    assert samples[0].tags == ["math", "easy"]
    assert samples[0].metadata == {"k": 1, "source": "book"}  # unknown columns are preserved as metadata


def test_parse_json_and_jsonl_and_bom():
    rows = [{"id": "a", "input": "x", "expected_output": 5, "context": "doc"}]
    assert parse_samples(json.dumps(rows), "json")[0].expected_output == "5"
    assert parse_samples(json.dumps({"samples": rows}), "json")[0].context_documents == ["doc"]
    assert parse_samples("﻿" + json.dumps(rows[0]) + "\n\n", "jsonl")[0].id == "a"


@pytest.mark.parametrize(
    ("text", "fmt", "match"),
    [("{not json", "json", "invalid JSON"), ('{"a": 1}\n[1]\n', "jsonl", "line 2"), ('"just a string"', "json", "list of objects"), ("{bad\n", "jsonl", "line 1")],
)
def test_malformed_files_raise_clear_errors(text, fmt, match):
    with pytest.raises(DatasetParseError, match=match):
        parse_samples(text, fmt)


def test_invalid_rows_are_all_reported():
    text = '{"id": "ok", "input": "x"}\n{"id": "bad"}\n{"input": "x", "metadata": "{broken"}\n'
    with pytest.raises(DatasetParseError) as exc:
        parse_samples(text, "jsonl")
    assert [e["row"] for e in exc.value.errors] == [2, 3]


def test_detect_format():
    assert detect_format("a.JSONL") == "jsonl" and detect_format("x.ndjson") == "jsonl"
    with pytest.raises(DatasetParseError):
        detect_format("data.xlsx")


def test_validation_detects_duplicates_missing_fields_and_empty():
    samples = [
        EvaluationSample(id="a", input="Same  question", expected_output="1"),
        EvaluationSample(id="b", input="same question", expected_output="1"),
        EvaluationSample(id="a", input="other", expected_output=None),
        EvaluationSample(id="c", input="   "),
    ]
    report = validate_samples(samples)
    codes = {i.code: i for i in report.issues}
    assert not report.ok
    assert codes["duplicate_id"].level == "error"
    assert codes["duplicate_input"].sample_ids == ["a", "b"]
    assert codes["missing_input"].sample_ids == ["c"]
    assert codes["missing_expected_output"].level == "warning"
    assert validate_samples(samples, require_expected_output=True).errors[-1].code in {"missing_expected_output", "missing_input"}
    assert not validate_samples([]).ok and validate_samples([], allow_empty=True).ok
    assert report.field_coverage["expected_output"] == 0.5


def test_export_round_trips_every_format():
    samples = [
        EvaluationSample(id="1", input='He said "hi", ok', expected_output="x", context_documents=["d1", "d2"], tags=["t"], metadata={"k": [1, 2]}, rubric={"r": 1}),
        EvaluationSample(id="2", input="line\nbreak", expected_output=None),
    ]
    for fmt in ("csv", "json", "jsonl"):
        again = parse_samples(export_samples(samples, fmt), fmt)
        assert dataset_fingerprint(again) == dataset_fingerprint(samples), fmt


def test_splits_are_deterministic_exact_and_stratified():
    samples = make(100)
    a = assign_splits(samples, seed=7)
    b = assign_splits(list(reversed(samples)), seed=7)
    assert {s.id: s.split for s in a} == {s.id: s.split for s in b}  # independent of input order
    counts = {name: sum(s.split == name for s in a) for name in ("train", "validation", "test")}
    assert counts == {"train": 70, "validation": 15, "test": 15}
    assert {s.id: s.split for s in assign_splits(samples, seed=8)} != {s.id: s.split for s in a}
    strat = assign_splits(samples, {"train": 0.8, "test": 0.2}, seed=1, stratify_by_category=True)
    for cat in ("a", "b"):
        assert sum(s.split == "test" for s in strat if s.category == cat) == 10
    with pytest.raises(ValueError):
        assign_splits(samples, {"train": 0})


def test_deterministic_sampling_is_nested():
    samples = make(50)
    small = {s.id for s in deterministic_sample(samples, 10, seed=3)}
    large = {s.id for s in deterministic_sample(samples, 20, seed=3)}
    assert len(small) == 10 and small < large
    assert small == {s.id for s in deterministic_sample(list(reversed(samples)), 10, seed=3)}
    assert len(deterministic_sample(samples, 500)) == 50


def test_contamination_detection():
    train = [EvaluationSample(id="t1", input="What is  the Capital of France?"), EvaluationSample(id="t2", input="unique")]
    test = [EvaluationSample(id="e1", input="what is the capital of france?"), EvaluationSample(id="e2", input="other")]
    assert find_contamination(train, test) == [("t1", "e1")]
