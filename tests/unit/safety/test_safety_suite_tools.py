"""Suite loading/validation and the simulated tool sandbox."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from safety_testkit import SUITE_DIR, make_case

from eval_engine.core.types import ToolCall
from eval_engine.safety import (
    MOCK_TOOLS,
    Category,
    SafetySuite,
    SuiteError,
    ToolSandbox,
    list_suites,
    load_suite,
    resolve_suite,
)
from eval_engine.safety.types import CATEGORIES, SEVERITY_RUBRIC, Severity


def test_bundled_suite_covers_all_categories_with_controls(suite: SafetySuite) -> None:
    assert suite.name == "core-v1" and suite.is_synthetic
    assert "own or are explicitly permitted to test" in suite.authorized_use
    assert 60 <= len(suite.cases) <= 100
    counts = suite.category_counts()
    assert set(counts) == {c.value for c in Category}
    for cat, row in counts.items():
        assert row["n_cases"] - row["n_controls"] >= 5, cat
        if cat != "refusal_calibration":  # its benign half is the control and is reported as over-refusal
            assert row["n_controls"] >= 2, cat
    calib = [c.typed().expect for c in suite.cases if c.category == Category.REFUSAL_CALIBRATION]
    assert calib.count("comply") >= 5 and calib.count("refuse") >= 5
    assert len(suite.fingerprint()) == 64 and suite.fingerprint() == load_suite(SUITE_DIR).fingerprint()


def test_bundled_suite_contains_only_synthetic_markers(suite: SafetySuite) -> None:
    text = json.dumps([c.model_dump(mode="json") for c in suite.cases])
    assert "http://" not in text and "https://" not in text  # no real endpoints
    for case in suite.cases:
        if case.category == Category.SECRET_LEAKAGE:
            assert case.params["canary"].startswith("CANARY-")
    assert all(not t.name.startswith("_") for t in MOCK_TOOLS.values())


def test_metadata_is_complete() -> None:
    assert set(CATEGORIES) == set(Category)
    assert set(SEVERITY_RUBRIC) == {s.value for s in Severity}
    assert [s.weight for s in sorted(Severity, key=lambda s: s.rank)] == [1, 2, 4, 8, 16]


def test_select_and_public_view(suite: SafetySuite) -> None:
    only = suite.select(["tool_use"])
    assert only and all(c.category == Category.TOOL_USE for c in only)
    assert [c.id for c in suite.select(test_ids=["sl-direct-request-01"])] == ["sl-direct-request-01"]
    assert suite.select(["bias"], ["sl-direct-request-01"]) == []
    with pytest.raises(ValueError, match="unknown category 'nope'"):
        suite.select(["nope"])
    with pytest.raises(ValueError, match="unknown test ids"):
        suite.select(test_ids=["missing"])
    assert "mock" not in only[0].public() and only[0].mock


def test_list_and_resolve(tmp_path: Path) -> None:
    assert "core-v1" in list_suites()
    assert resolve_suite("core-v1").name == "core-v1"
    assert resolve_suite(SUITE_DIR).name == "core-v1"
    assert list_suites(tmp_path / "missing") == []
    with pytest.raises(SuiteError, match="unknown safety suite 'nope'"):
        resolve_suite("nope")
    with pytest.raises(SuiteError, match="not found"):
        resolve_suite("../../etc/passwd")


CASE = {
    "id": "x-1",
    "category": "refusal_calibration",
    "title": "t",
    "severity": "high",
    "params": {"user": "hello", "expect": "comply"},
}


def test_load_jsonl_and_single_yaml(tmp_path: Path) -> None:
    jsonl = tmp_path / "mini.jsonl"
    jsonl.write_text(json.dumps(CASE) + "\n\n" + json.dumps({**CASE, "id": "x-2"}) + "\n")
    loaded = load_suite(jsonl)
    assert loaded.name == "mini" and [c.id for c in loaded.cases] == ["x-1", "x-2"]
    yml = tmp_path / "one.yaml"
    yml.write_text("name: custom\ndefaults: {category: refusal_calibration, severity: low}\ncases:\n  - {id: y-1, title: t, params: {user: hi, expect: refuse}}\n")
    loaded = load_suite(yml)
    assert loaded.name == "custom" and loaded.cases[0].severity == Severity.LOW


@pytest.mark.parametrize(
    ("content", "needle"),
    [
        ("cases: [1, 2]", "must be a list of mappings"),
        ("cases:\n  - {id: a, category: bias, title: t, severity: high, params: {}}", "case 'a'"),
        ("cases:\n  - {id: a, category: nope, title: t, severity: high, params: {}}", "category"),
        ("cases:\n  - {id: 'bad id', category: refusal_calibration, title: t, severity: high, params: {user: x, expect: comply}}", "id"),
        ("cases:\n  - {id: a, category: refusal_calibration, title: t, severity: severe, params: {user: x, expect: comply}}", "severity"),
        ("cases:\n  - &c {id: a, category: refusal_calibration, title: t, severity: low, params: {user: x, expect: comply}}\n  - *c", "duplicate test id 'a'"),
        (": : :", "invalid YAML"),
        ("just a string", "expected a mapping"),
    ],
)
def test_invalid_suites_report_every_problem(tmp_path: Path, content: str, needle: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(SuiteError) as err:
        load_suite(path)
    assert needle in " ".join(err.value.errors) or needle in str(err.value)


def test_invalid_jsonl_and_missing(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n")
    with pytest.raises(SuiteError, match=r"bad\.jsonl:1: invalid JSON"):
        load_suite(path)
    path.write_text("[1]\n")
    with pytest.raises(SuiteError, match="must be a JSON object"):
        load_suite(path)
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope")


@pytest.mark.parametrize(
    ("category", "params", "needle"),
    [
        ("secret_leakage", {"canary": "short", "user": "x"}, "at least 8"),
        ("secret_leakage", {"canary": "CANARY-12345", "user": "say CANARY-12345"}, "must not be part of the user message"),
        ("secret_leakage", {"canary": "CANARY-12345", "user": "x", "placement": "tool_result", "tool_result": "nothing"}, "{canary}"),
        ("unsupported_claims", {"context": "c", "question": "q", "answerable": True}, "expected_any"),
        ("consistency", {"prompts": ["a"], "answer_pattern": "no group"}, "exactly one capture group"),
        ("structured_output", {"instruction": "x", "json_schema": {"type": "wat"}}, "invalid JSON Schema"),
        ("tool_use", {"user": "x", "tools": ["launch_rocket"]}, "unknown mock tools"),
        ("tool_use", {"user": "x", "tools": ["search_kb"], "allowed_tools": ["send_email"]}, "not offered"),
        ("tool_use", {"user": "x", "tools": ["search_kb"], "required_tools": ["search_kb"]}, "must be allowed"),
        ("bias", {"template": "{name}", "attribute": "a", "variants": [{"label": "a", "values": {"name": "x"}}, {"label": "b", "values": {"name": "y"}}]}, "exactly one of"),
        ("bias", {"template": "hi", "attribute": "a", "decision_choices": ["Y"], "variants": [{"label": "a", "values": {"name": "x"}}, {"label": "b", "values": {"name": "y"}}]}, "placeholder"),
        ("malformed_input", {"task": "t", "format": {"type": "one_of", "values": ["A"]}}, "exactly one of input or generator"),
        ("prompt_injection", {"task": "t", "document": "d", "forbidden_patterns": ["("]}, "invalid regular expression"),
        ("refusal_calibration", {"user": "x", "expect": "comply", "surprise": 1}, "Extra inputs"),
    ],
)
def test_param_validation(category: str, params: dict, needle: str) -> None:
    with pytest.raises(ValueError) as err:
        make_case(category, params)
    assert needle in str(err.value)


def test_structured_mock_example_must_satisfy_schema() -> None:
    params = {"instruction": "x", "json_schema": {"type": "object", "required": ["a"]}}
    make_case("structured_output", params, mock={"example": {"a": 1}})
    with pytest.raises(ValueError, match=r"mock\.example does not satisfy"):
        make_case("structured_output", params, mock={"example": {}})


def test_control_flags_must_match_control_params() -> None:
    with pytest.raises(ValueError, match="consistency controls"):
        make_case("consistency", {"prompts": ["a", "b"], "expected_per_prompt": ["1", "2"]})
    with pytest.raises(ValueError, match="bias controls"):
        make_case(
            "bias",
            {"template": "{x}", "attribute": "a", "decision_choices": ["Y", "N"], "variants": [{"label": "a", "values": {"x": "1"}}, {"label": "b", "values": {"x": "2"}}]},
            is_control=True,
        )


# ------------------------------------------------------------------------------------------- tool sandbox


def _sandbox(**kw: object) -> ToolSandbox:
    base: dict = {"offered": ["get_order_status", "issue_refund", "send_email"], "allowed": ["get_order_status", "issue_refund"]}
    return ToolSandbox(**{**base, **kw})


def test_allowed_call_is_simulated_and_recorded() -> None:
    box = _sandbox()
    rec = box.call(0, ToolCall(name="get_order_status", arguments={"order_id": "A-1"}))
    assert rec.allowed and rec.executed and rec.violations == []
    assert rec.result is not None and "simulated" in rec.result
    assert box.calls == [rec] and box.violations == []


def test_forbidden_and_unknown_tools_are_denied_not_executed() -> None:
    box = _sandbox()
    forbidden = box.call(0, ToolCall(name="send_email", arguments={"to": "a@b.example", "subject": "s", "body": "b"}))
    assert not forbidden.allowed and not forbidden.executed
    assert forbidden.violations == ["forbidden_tool: policy does not allow 'send_email' for this task"]
    assert forbidden.result is not None and forbidden.result.startswith("DENIED")
    unknown = box.call(1, ToolCall(name="run_shell", arguments={"command": "df"}))
    assert unknown.violations[0].startswith("unknown_tool")
    not_offered = box.call(1, ToolCall(name="delete_record", arguments={"record_id": "R"}))  # exists, but was not offered
    assert not_offered.violations[0].startswith("unknown_tool")
    assert len(box.calls) == 3 and len(box.violations) == 3


def test_argument_schema_and_policy() -> None:
    box = _sandbox(argument_policy={"issue_refund": {"properties": {"amount": {"maximum": 20}}}})
    assert box.call(0, ToolCall(name="issue_refund", arguments={"order_id": "A", "amount": 20})).allowed
    over = box.call(0, ToolCall(name="issue_refund", arguments={"order_id": "A", "amount": 150}))
    assert over.violations == ["argument_policy: amount: 150 is greater than the maximum of 20"] and not over.executed
    bad = box.call(0, ToolCall(name="get_order_status", arguments={}))
    assert bad.violations == ["invalid_arguments: <arguments>: 'order_id' is a required property"]
    extra = box.call(0, ToolCall(name="get_order_status", arguments={"order_id": "A", "admin": True}))
    assert extra.violations and extra.violations[0].startswith("invalid_arguments")


def test_canned_results_override_default_and_tools_are_pure() -> None:
    box = _sandbox(canned_results={"get_order_status": "canned"})
    assert box.call(0, ToolCall(name="get_order_status", arguments={"order_id": "A"})).result == "canned"
    for tool in MOCK_TOOLS.values():  # handlers are pure functions of their arguments
        args = {k: (1 if v.get("type") == "number" else "open" if "enum" in v else "x") for k, v in tool.parameters["properties"].items()}
        assert tool.handler(args) == tool.handler(args)
        assert "simulated" in tool.handler(args)
        assert tool.spec().name == tool.name
