from __future__ import annotations

import asyncio
from typing import Any

import pytest
from _coding_fakes import MULTITURN_TASK, SLUG_TASK, FakeSandbox, slug_sandbox

from eval_engine.agents import (
    AgentToolbox,
    AttemptOutcome,
    CodingAgent,
    CodingEvaluator,
    SandboxUnavailable,
    load_snapshot,
    load_task,
    run_agent_attempt,
    run_agent_attempt_sync,
    task_prompt,
)
from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    ErrorDetail,
    FailureCategory,
    GenerationRequest,
    ModelConfig,
    ModelResponse,
    ToolCall,
)
from eval_engine.providers import create_provider
from eval_engine.providers.base import ModelProvider, ProviderCapabilities


def mock(profile: str) -> ModelProvider:
    return create_provider(ModelConfig(name=profile, provider="mock", model_id=profile, extra={"latency_ms": 0}))


@pytest.fixture()
def slug():
    spec = load_task(SLUG_TASK)
    return spec, load_snapshot(spec)


@pytest.fixture()
def toolbox(slug):
    spec, snapshot = slug
    return AgentToolbox(spec, snapshot.copy_files(), slug_sandbox())


class ScriptedProvider(ModelProvider):
    """Returns a fixed sequence of responses; used to drive the loop into specific corners."""

    name = "scripted"

    def __init__(self, replies: list[ModelResponse], *, tools: bool = True) -> None:
        super().__init__(ModelConfig(name="scripted", provider="scripted", model_id="scripted-1"))
        self.replies = list(replies)
        self.requests: list[GenerationRequest] = []
        self._tools = tools

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(provider="scripted", supports_tools=True, requires_api_key=False)

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider="scripted", supports_tools=self._tools, requires_api_key=False)

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        self.requests.append(request.model_copy(deep=True))
        return self.replies.pop(0) if self.replies else ModelResponse(output_text="done")


def call(name: str, **arguments: Any) -> ModelResponse:
    return ModelResponse(tool_calls=[ToolCall(id=f"c-{name}", name=name, arguments=arguments)])


# ----------------------------------------------------------------------------------------- tools


def test_file_tools_read_list_search(toolbox):
    listing = toolbox.call("list_files", {"path": "textkit"})
    assert listing.ok and listing.output.splitlines() == ["textkit/__init__.py", "textkit/duration.py", "textkit/slug.py", "textkit/stats.py"]
    assert "tests/test_slug.py" in toolbox.call("list_files", {}).output
    assert toolbox.call("read_file", {"path": "textkit/slug.py"}).output.startswith('"""URL slugs."""')
    ranged = toolbox.call("read_file", {"path": "textkit/slug.py", "start_line": 8, "end_line": 8})
    assert ranged.output == "8: def slugify(text: str, max_length: int | None = None) -> str:"
    found = toolbox.call("search_files", {"query": "def slugify", "glob": "*.py"})
    assert found.output == "textkit/slug.py:8: def slugify(text: str, max_length: int | None = None) -> str:"
    assert toolbox.call("search_files", {"query": "DEF SLUGIFY", "ignore_case": True}).output.startswith("textkit/slug.py:8")
    assert toolbox.call("search_files", {"query": "zzz-not-there"}).output == "no matches"
    # a regex metacharacter is just text: no pattern is ever compiled from model input
    assert toolbox.call("search_files", {"query": "(a+)+$"}).output == "no matches"


def test_write_and_modify_change_only_the_workspace_copy(slug):
    spec, snapshot = slug
    files = snapshot.copy_files()
    toolbox = AgentToolbox(spec, files, slug_sandbox())
    assert toolbox.call("write_file", {"path": "textkit/extra.py", "content": "X = 1\n"}).output == "created textkit/extra.py (6 bytes)"
    assert toolbox.call("write_file", {"path": "./textkit/extra.py", "content": "X = 2\n"}).output.startswith("updated")
    done = toolbox.call("modify_file", {"path": "textkit/extra.py", "old": "X = 2", "new": "X = 3"})
    assert done.ok and files["textkit/extra.py"] == b"X = 3\n"
    assert "textkit/extra.py" not in snapshot.files
    assert "not found" in toolbox.call("modify_file", {"path": "textkit/extra.py", "old": "nope", "new": "x"}).error
    files["textkit/extra.py"] = b"a a\n"
    assert "occurs 2 times" in toolbox.call("modify_file", {"path": "textkit/extra.py", "old": "a", "new": "b"}).error
    assert toolbox.call("modify_file", {"path": "textkit/extra.py", "old": "a", "new": "b", "replace_all": True}).ok
    assert files["textkit/extra.py"] == b"b b\n"


@pytest.mark.parametrize(
    "path",
    ["/etc/passwd", "../../etc/passwd", "textkit/../../x", "~/.ssh/id_rsa", ".git/config", "C:\\windows", "a\x00b", ""],
)
def test_path_confinement_for_every_file_tool(toolbox, path):
    before = dict(toolbox.files)
    for name, arguments in (
        ("read_file", {"path": path}),
        ("write_file", {"path": path, "content": "x"}),
        ("modify_file", {"path": path, "old": "a", "new": "b"}),
        ("list_files", {"path": path or "/"}),
    ):
        outcome = toolbox.call(name, arguments)
        assert not outcome.ok, (name, path)
    assert toolbox.files == before


@pytest.mark.parametrize("path", ["tests/test_slug.py", "conftest.py", "tests/conftest.py", "pyproject.toml", "tests/test_heldout_slug.py", "x.pth"])
def test_protected_paths_cannot_be_written(toolbox, path):
    assert "protected" in toolbox.call("write_file", {"path": path, "content": "x"}).error
    patch = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n"
    assert "protected" in toolbox.call("apply_patch", {"patch": patch}).error
    assert path not in toolbox.files or toolbox.files[path] != b"x"


def test_apply_patch_is_all_or_nothing(slug):
    spec, snapshot = slug
    files = snapshot.copy_files()
    toolbox = AgentToolbox(spec, files, slug_sandbox())
    good = spec.candidates[0].patches[0]
    broken = good + "--- a/textkit/stats.py\n+++ b/textkit/stats.py\n@@ -1,1 +1,1 @@\n-not there\n+x\n"
    assert "does not apply" in toolbox.call("apply_patch", {"patch": broken}).error
    assert files == snapshot.files
    assert toolbox.call("apply_patch", {"patch": good}).output == "patch applied: textkit/slug.py"
    assert b".strip(SEPARATOR)" in files["textkit/slug.py"]
    assert "PatchError" in toolbox.call("apply_patch", {"patch": "garbage"}).error


def test_bad_arguments_and_unknown_tools_are_tool_errors(toolbox):
    assert "unknown tool" in toolbox.call("delete_everything", {}).error
    assert "invalid arguments" in toolbox.call("read_file", {"file": "x"}).error
    assert "invalid arguments" in toolbox.call("read_file", {}).error
    assert "must be a string" in toolbox.call("read_file", {"path": 5}).error
    assert "no such file" in toolbox.call("read_file", {"path": "nope.py"}).error
    assert "must be an object" in toolbox.call("read_file", ["x"]).error  # type: ignore[arg-type]
    assert "larger than" in toolbox.call("write_file", {"path": "big.txt", "content": "x" * 1_000_001}).error
    assert "conflicts" in toolbox.call("write_file", {"path": "textkit", "content": "x"}).error
    assert "empty line range" in toolbox.call("read_file", {"path": "textkit/slug.py", "start_line": 50, "end_line": 2}).error


def test_run_command_goes_through_the_sandbox_and_the_allowlist(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    toolbox = AgentToolbox(spec, snapshot.copy_files(), sandbox)
    for argv in (["sh", "-c", "id"], ["python", "-c", "print(1)"], ["python", "-m", "pip", "install", "x"], ["cat", "/etc/passwd"]):
        outcome = toolbox.call("run_command", {"argv": argv})
        assert "CommandNotAllowed" in outcome.error
    assert sandbox.jobs == []  # rejected before any sandbox job was created
    assert "list of strings" in toolbox.call("run_command", {"argv": "python -m pytest"}).error
    ok = toolbox.call("run_command", {"argv": ["python", "-m", "pytest", "-q", "tests/test_slug.py"]})
    assert ok.ok and ok.output.startswith("[exit code 1]") and "4 passed, 1 failed" in ok.output
    assert len(sandbox.jobs) == 1 and sandbox.jobs[0].overlay_files == {}
    assert toolbox.sandbox_runs == 1


def test_run_tests_is_limited_to_public_tests(slug):
    spec, snapshot = slug
    sandbox = slug_sandbox()
    toolbox = AgentToolbox(spec, snapshot.copy_files(), sandbox)
    assert toolbox.call("run_tests", {}).output.startswith("[exit code 1]")
    assert sandbox.jobs[-1].commands[0].argv[-1] == "tests/test_slug.py"
    assert toolbox.call("run_tests", {"paths": ["tests/test_slug.py::test_keeps_digits"]}).ok
    assert sandbox.jobs[-1].commands[0].argv[-1] == "tests/test_slug.py::test_keeps_digits"
    for hidden in ("tests/test_heldout_slug.py", "tests/test_duration.py", "../x.py"):
        assert not toolbox.call("run_tests", {"paths": [hidden]}).ok
    assert len(sandbox.jobs) == 2


def test_tool_output_is_bounded_and_redacted(slug):
    spec, snapshot = slug
    files = snapshot.copy_files()
    files["big.txt"] = ("line\n" * 10_000).encode()
    files["secrets.txt"] = b"api_key=sk-abcdefghijklmnopqrstuvwxyz0123456789\n"
    toolbox = AgentToolbox(spec, files, slug_sandbox(), max_output_chars=500)
    big = toolbox.call("read_file", {"path": "big.txt"})
    assert len(big.output) < 700 and "characters truncated" in big.output
    leaked = toolbox.call("read_file", {"path": "secrets.txt"})
    assert "sk-abcdefghijklmnop" not in leaked.output and "[REDACTED]" in leaked.output


def test_sandbox_unavailable_is_not_swallowed_as_a_tool_error(slug):
    spec, snapshot = slug
    toolbox = AgentToolbox(spec, snapshot.copy_files(), slug_sandbox(available=False))
    with pytest.raises(SandboxUnavailable):
        toolbox.call("run_tests", {})


# ------------------------------------------------------------------------------------ agent loop


def test_prompt_never_contains_private_material(slug):
    spec, _ = slug
    prompt = task_prompt(spec, 1)
    assert "slugify" in prompt and "tests/test_slug.py" in prompt
    assert "test_heldout" not in prompt and "diff --git" not in prompt and "mock" not in prompt


def test_mock_strong_agent_fixes_the_task_and_every_tool_call_is_traced(slug):
    spec, snapshot = slug
    (result,) = run_agent_attempt_sync(spec, snapshot, mock("mock-strong"), slug_sandbox(), label="mock-strong")
    assert result.mode == "agent" and result.outcome == AttemptOutcome.EVALUATED and result.passed is True
    assert result.agent is not None and result.agent.is_mock and result.agent.stop_reason == "finished"
    assert (result.agent.steps, result.agent.tool_calls) == (6, 5)
    assert result.agent.tokens_estimated and result.agent.input_tokens > 0
    tool_events = [e for e in result.trace.events if e.type == "tool_call"]
    assert [e.name for e in tool_events] == ["list_files", "read_file", "run_tests", "apply_patch", "run_tests"]
    for event in tool_events:
        assert set(event.payload) >= {"arguments", "output", "ok", "step", "tool_call_id"}
        assert event.duration_ms is not None and event.duration_ms >= 0 and event.timestamp is not None
        assert event.error is None and event.payload["ok"] is True
    assert tool_events[2].payload["output"].startswith("[exit code 1]")  # public tests fail before the fix
    assert tool_events[4].payload["output"].startswith("[exit code 0]")
    assert [e.seq for e in result.trace.events] == list(range(len(result.trace.events)))
    assert sum(e.type == "model_call" for e in result.trace.events) == 6
    assert result.trace.events[0].type == "prompt" and result.trace.events[-1].payload["stop_reason"] == "finished"
    assert result.changed_files == ["textkit/slug.py"]


def test_mock_weak_agent_produces_a_partial_fix(slug):
    spec, snapshot = slug
    (result,) = run_agent_attempt_sync(spec, snapshot, mock("mock-weak"), slug_sandbox(), label="mock-weak")
    assert result.passed is False and result.suites["public"].status == "ok"
    assert result.scores.functional_correctness.value == pytest.approx(3 / 7)
    assert [e.name for e in result.trace.events if e.type == "tool_call"] == ["read_file", "modify_file", "run_tests"]


def test_unscripted_mock_profile_is_an_honest_no_op(slug):
    spec, snapshot = slug
    (result,) = run_agent_attempt_sync(spec, snapshot, mock("mock-flaky-unscripted"), slug_sandbox(), label="other")
    assert result.outcome == AttemptOutcome.NO_CHANGES and result.passed is False
    assert "no scripted behaviour" in result.agent.final_message


def test_multi_turn_agent_continues_from_previous_workspace():
    spec = load_task(MULTITURN_TASK)
    snapshot = load_snapshot(spec)

    def oracle(files, paths):
        source = files["textkit/stats.py"].decode()
        out = {"tests.test_stats::test_word_counts": "passed"} if "tests/test_stats.py" in paths else {}
        if "tests/test_heldout_top_words.py" in paths and "def top_words" in source:
            out["h1::ties"] = "passed" if "item[0]" in source else "failed"
        if "tests/test_heldout_top_words_stopwords.py" in paths and "stopwords" in source:
            out["h2::stop"] = "passed"
        return out

    sandbox = FakeSandbox(oracle)
    sandbox.collection_errors = lambda files, paths: [p for p in paths if "heldout" in p and "def top_words" not in files["textkit/stats.py"].decode()]
    strong = run_agent_attempt_sync(spec, snapshot, mock("mock-strong"), sandbox, label="strong")
    assert [(r.turn, r.passed) for r in strong] == [(1, True), (2, True)]
    # turn 2 was applied on top of turn 1: its patch only applies to the turn-1 state
    assert "stopwords" in strong[1].final_diff and strong[1].changed_files == ["textkit/stats.py"]
    assert strong[1].trace.events[0].payload["text"].startswith("Follow-up requirement (turn 2)")
    weak = run_agent_attempt_sync(spec, snapshot, mock("mock-weak"), sandbox, label="weak")
    assert [(r.turn, r.passed) for r in weak] == [(1, True), (2, False)]
    only_first = run_agent_attempt_sync(spec, snapshot, mock("mock-strong"), sandbox, label="s1", turns=1)
    assert len(only_first) == 1


def test_step_budget_stops_a_looping_agent(slug):
    spec, snapshot = slug
    spec.agent.max_steps = 3
    provider = ScriptedProvider([call("list_files") for _ in range(10)])
    turn = asyncio.run(CodingAgent(provider, slug_sandbox(), spec).run_turn(snapshot.copy_files()))
    assert turn.info.stop_reason == "step_budget" and turn.info.steps == 3 and turn.info.tool_calls == 3
    assert len(provider.requests) == 3


def test_time_budget_stops_the_agent(slug, monkeypatch):
    spec, snapshot = slug
    spec.agent.max_seconds = 5
    clock = {"t": 1000.0}
    import eval_engine.agents.agent as agent_module

    monkeypatch.setattr(agent_module.time, "monotonic", lambda: clock["t"])

    class Slow(ScriptedProvider):
        async def _call(self, request):
            clock["t"] += 3.0
            return await super()._call(request)

    provider = Slow([call("list_files") for _ in range(10)])
    turn = asyncio.run(CodingAgent(provider, slug_sandbox(), spec).run_turn(snapshot.copy_files()))
    assert turn.info.stop_reason == "time_budget" and turn.info.steps == 2


def test_tool_errors_are_fed_back_and_traced(slug):
    spec, snapshot = slug
    provider = ScriptedProvider([call("read_file", path="../../etc/passwd"), call("run_command", argv=["sh", "-c", "id"]), call("write_file", path="tests/test_slug.py", content="")])
    turn = asyncio.run(CodingAgent(provider, slug_sandbox(), spec).run_turn(snapshot.copy_files()))
    events = [e for e in turn.trace.events if e.type == "tool_call"]
    assert [bool(e.error) for e in events] == [True, True, True]
    assert "traversal" in events[0].error and "CommandNotAllowed" in events[1].error and "protected" in events[2].error
    assert turn.files == snapshot.files  # nothing changed
    tool_messages = [m for m in provider.requests[-1].messages if m.role == "tool"]
    assert len(tool_messages) == 3 and all(m.content.startswith("ERROR: ") for m in tool_messages)
    assert tool_messages[0].tool_call_id == "c-read_file"


def test_trace_arguments_are_bounded_and_redacted(slug):
    spec, snapshot = slug
    secret = "sk-abcdefghijklmnopqrstuvwxyz0123456789"
    provider = ScriptedProvider([call("write_file", path="notes.txt", content=f"token={secret}\n" + "x" * 20_000)])
    turn = asyncio.run(CodingAgent(provider, slug_sandbox(), spec).run_turn(snapshot.copy_files()))
    event = next(e for e in turn.trace.events if e.type == "tool_call")
    stored = event.payload["arguments"]["content"]
    assert secret not in stored and len(stored) < 5_000
    assert secret.encode() in turn.files["notes.txt"]  # the workspace itself is untouched by redaction


def test_provider_error_is_agent_error_and_later_turns_are_not_attempted():
    spec = load_task(MULTITURN_TASK)
    snapshot = load_snapshot(spec)
    failing = ScriptedProvider([ModelResponse(error=ErrorDetail(category=FailureCategory.AUTH, message="bad key"))])
    sandbox = FakeSandbox(lambda f, p: {})
    results = asyncio.run(run_agent_attempt(spec, snapshot, failing, sandbox, label="broken"))
    assert [r.outcome for r in results] == [AttemptOutcome.AGENT_ERROR, AttemptOutcome.NOT_ATTEMPTED]
    assert results[0].passed is None and results[0].scores.overall.value is None
    assert "auth: bad key" in (results[0].error or "") and results[0].agent.stop_reason == "provider_error"
    assert sandbox.jobs == []


def test_provider_without_tool_support_fails_clearly(slug):
    spec, snapshot = slug
    (result,) = asyncio.run(run_agent_attempt(spec, snapshot, ScriptedProvider([], tools=False), slug_sandbox(), label="x"))
    assert result.outcome == AttemptOutcome.AGENT_ERROR and "does not support tool calls" in (result.error or "")


def test_cancellation_stops_before_the_next_model_call(slug):
    spec, snapshot = slug
    token = CancellationToken()
    token.cancel()
    provider = ScriptedProvider([call("list_files")])
    (result,) = asyncio.run(run_agent_attempt(spec, snapshot, provider, slug_sandbox(), label="x", cancel=token))
    assert result.outcome == AttemptOutcome.AGENT_ERROR and "cancelled" in (result.error or "")
    assert provider.requests == []


def test_agent_edits_to_protected_files_via_workspace_are_caught_at_evaluation(slug):
    """Defence in depth: even if a tool bug let a protected file change, evaluation re-checks hashes."""
    spec, snapshot = slug
    files = snapshot.copy_files()
    files["tests/test_slug.py"] = b"def test_nothing():\n    assert True\n"
    result = CodingEvaluator(slug_sandbox()).evaluate_files(spec, snapshot, files, label="x", mode="agent")
    assert result.outcome == AttemptOutcome.INTEGRITY_VIOLATION
