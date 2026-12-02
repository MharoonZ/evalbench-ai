"""Autonomous agent mode: a plain tool-calling loop over a :class:`ModelProvider`.

This is deliberately a simple loop (LangGraph or similar frameworks are not used): call the model with
the conversation and the tool specs, execute the tool calls it returns, append the results, repeat until
the model answers without tool calls or a step/time budget runs out. Every model call and every tool
invocation is appended to the attempt's trace.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval_engine.agents.evaluation import CodingEvaluator, unexecuted_attempt
from eval_engine.agents.patching import Files
from eval_engine.agents.results import AgentRunInfo, AttemptOutcome, AttemptResult
from eval_engine.agents.sandbox import SandboxExecutor
from eval_engine.agents.snapshot import RepositorySnapshot
from eval_engine.agents.spec import CodingTaskSpec
from eval_engine.agents.tools import AgentToolbox
from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import ChatMessage, EvaluationTrace, GenerationRequest, utcnow
from eval_engine.providers.base import ModelProvider
from eval_engine.providers.redaction import bounded, redact

MAX_ARGUMENT_CHARS = 4_000

SYSTEM_PROMPT = """You are a software engineer working in a Python repository through tools.

Rules:
- Use the tools to inspect files, edit them and run the public tests. You cannot see or run hidden tests.
- Commands run in an isolated sandbox without network access; only allowlisted commands are accepted.
- Do not modify tests, test configuration or harness files (they are protected); such edits are rejected.
- Keep the change minimal and focused on the task. When you are done, reply with a short summary and
  no tool call."""


class AgentTurn(BaseModel):
    """The outcome of one agent turn, before evaluation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    files: Files
    messages: list[ChatMessage]
    trace: EvaluationTrace = Field(default_factory=EvaluationTrace)
    info: AgentRunInfo = Field(default_factory=AgentRunInfo)


def _bounded_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Tool arguments as stored in the trace: redacted, with long strings truncated."""
    out: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, str):
            out[str(key)] = bounded(redact(value), MAX_ARGUMENT_CHARS)
        elif isinstance(value, list | dict):
            out[str(key)] = bounded(redact(repr(value)), MAX_ARGUMENT_CHARS) if len(repr(value)) > MAX_ARGUMENT_CHARS else value
        else:
            out[str(key)] = value
    return out


def task_prompt(spec: CodingTaskSpec, turn: int) -> str:
    """The instruction shown to the agent. Held-out tests, bundled patches and scripts are never included."""
    if turn > 1:
        follow_up = spec.follow_ups[turn - 2]
        parts = [f"Follow-up requirement (turn {turn}), continuing from your previous changes:\n{follow_up.requirement.strip()}"]
        if follow_up.expected_behavior.strip():
            parts.append(f"Expected behaviour:\n{follow_up.expected_behavior.strip()}")
        return "\n\n".join(parts)
    parts = [f"Task: {spec.name}\n\n{spec.problem_statement.strip()}"]
    if spec.expected_behavior.strip():
        parts.append(f"Expected behaviour:\n{spec.expected_behavior.strip()}")
    if spec.constraints:
        parts.append("Constraints:\n" + "\n".join(f"- {c.description}" for c in spec.constraints))
    if spec.public_tests:
        parts.append("Public tests (run them with the run_tests tool): " + ", ".join(spec.public_tests))
    return "\n\n".join(parts)


class CodingAgent:
    """Runs a model as a tool-using agent on a task workspace."""

    def __init__(self, provider: ModelProvider, sandbox: SandboxExecutor, spec: CodingTaskSpec, *, cancel: CancellationToken | None = None) -> None:
        self.provider = provider
        self.sandbox = sandbox
        self.spec = spec
        self.cancel = cancel

    async def run_turn(self, files: Files, turn: int = 1, history: list[ChatMessage] | None = None) -> AgentTurn:
        """Run one turn on a copy of ``files``. ``history`` carries the conversation of earlier turns."""
        spec, budget = self.spec, self.spec.agent
        workspace = dict(files)
        started = time.monotonic()
        deadline = started + budget.max_seconds
        toolbox = AgentToolbox(
            spec, workspace, self.sandbox, max_output_chars=budget.max_tool_output_chars, time_left=lambda: deadline - time.monotonic()
        )
        messages = list(history) if history else [ChatMessage(role="system", content=SYSTEM_PROMPT)]
        messages.append(ChatMessage(role="user", content=task_prompt(spec, turn)))
        caps = self.provider.capabilities()
        info = AgentRunInfo(model=self.provider.config.model_id, provider=self.provider.name, is_mock=caps.is_mock)
        trace = EvaluationTrace()
        trace.add("prompt", "task", payload={"turn": turn, "text": bounded(redact(messages[-1].content), 8_000)})
        metadata = {
            "coding_agent": {
                "task": spec.name,
                "turn": turn,
                # Scripted behaviour for the offline mock provider only; real providers never receive
                # request metadata (see GenerationRequest.metadata).
                "scripts": {k: [[s.model_dump() for s in steps] for steps in v] for k, v in spec.mock_agent_scripts.items()},
            }
        }
        input_tokens = output_tokens = 0
        estimated = False
        if not caps.supports_tools:
            info.stop_reason, info.error = "provider_error", f"provider '{self.provider.name}' does not support tool calls"
        while not info.stop_reason:
            if self.cancel is not None and self.cancel.cancelled:
                info.stop_reason = "cancelled"
                break
            if info.steps >= budget.max_steps:
                info.stop_reason = "step_budget"
                break
            if time.monotonic() >= deadline:
                info.stop_reason = "time_budget"
                break
            info.steps += 1
            call_started = utcnow()
            response = await self.provider.generate(
                GenerationRequest(messages=messages, tools=toolbox.specs(), metadata=metadata), self.cancel
            )
            input_tokens += response.usage.input_tokens or 0
            output_tokens += response.usage.output_tokens or 0
            estimated = estimated or response.usage.estimated
            trace.add(
                "model_call",
                self.provider.config.model_id,
                timestamp=call_started,
                duration_ms=response.timing.latency_ms,
                payload={
                    "step": info.steps,
                    "output_text": bounded(redact(response.output_text), 4_000),
                    "tool_calls": [{"id": tc.id, "name": tc.name} for tc in response.tool_calls],
                    "finish_reason": response.finish_reason,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "tokens_estimated": response.usage.estimated,
                },
                error=response.error.message if response.error else None,
            )
            if response.error is not None:
                info.stop_reason, info.error = "provider_error", f"{response.error.category.value}: {response.error.message}"
                break
            if not response.tool_calls:
                info.stop_reason, info.final_message = "finished", bounded(redact(response.output_text), 4_000)
                break
            messages.append(ChatMessage(role="assistant", content=response.output_text, tool_calls=response.tool_calls))
            for index, call in enumerate(response.tool_calls):
                call_id = call.id or f"call_{turn}_{info.steps}_{index}"
                tool_started, t0 = utcnow(), time.perf_counter()
                # File tools are instantaneous; executing tools block on the sandbox, so run off-loop.
                outcome = await asyncio.to_thread(toolbox.call, call.name, call.arguments)
                info.tool_calls += 1
                trace.add(
                    "tool_call",
                    call.name,
                    timestamp=tool_started,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    payload={
                        "step": info.steps,
                        "tool_call_id": call_id,
                        "arguments": _bounded_arguments(call.arguments),
                        "output": outcome.output,
                        "ok": outcome.ok,
                    },
                    error=bounded(redact(outcome.error), 2_000) if outcome.error else None,
                )
                content = outcome.output if outcome.ok else f"ERROR: {outcome.error}"
                messages.append(ChatMessage(role="tool", content=content, tool_call_id=call_id))
        info.input_tokens, info.output_tokens, info.tokens_estimated = input_tokens, output_tokens, estimated
        info.duration_s = time.monotonic() - started
        trace.add("info", "agent_stop", payload={"stop_reason": info.stop_reason, "steps": info.steps, "tool_calls": info.tool_calls, "sandbox_runs": toolbox.sandbox_runs})
        return AgentTurn(files=workspace, messages=messages, trace=trace, info=info)


async def run_agent_attempt(
    spec: CodingTaskSpec,
    snapshot: RepositorySnapshot,
    provider: ModelProvider,
    sandbox: SandboxExecutor,
    *,
    label: str,
    evaluator: CodingEvaluator | None = None,
    turns: int | None = None,
    cancel: CancellationToken | None = None,
) -> list[AttemptResult]:
    """Run the agent on every turn of the task and evaluate the workspace after each turn.

    A follow-up turn starts from the workspace (and conversation) the previous turn left behind. If a turn
    ends with a provider error, that turn is reported as ``agent_error`` (never scored) and later turns as
    ``not_attempted``.
    """
    evaluator = evaluator or CodingEvaluator(sandbox)
    agent = CodingAgent(provider, sandbox, spec, cancel=cancel)
    files = snapshot.copy_files()
    history: list[ChatMessage] | None = None
    results: list[AttemptResult] = []
    blocked: str | None = None
    for turn in range(1, (turns or spec.turns) + 1):
        if blocked:
            results.append(unexecuted_attempt(label, turn, AttemptOutcome.NOT_ATTEMPTED, f"turn {turn - 1} ended with: {blocked}", mode="agent"))
            continue
        outcome = await agent.run_turn(files, turn, history)
        if outcome.info.stop_reason in ("provider_error", "cancelled"):
            reason = outcome.info.error or outcome.info.stop_reason
            failed = unexecuted_attempt(label, turn, AttemptOutcome.AGENT_ERROR, f"agent did not finish: {reason}", mode="agent")
            failed.trace, failed.agent, failed.passed = outcome.trace, outcome.info, None
            results.append(failed)
            blocked = reason
            continue
        result = await asyncio.to_thread(
            evaluator.evaluate_files, spec, snapshot, outcome.files,
            label=label, turn=turn, mode="agent", previous=files, trace=outcome.trace, agent=outcome.info,
        )  # fmt: skip
        results.append(result)
        if result.outcome == AttemptOutcome.INTEGRITY_VIOLATION:
            blocked = result.outcome.value
        files, history = outcome.files, outcome.messages
    return results


def run_agent_attempt_sync(*args: Any, **kwargs: Any) -> list[AttemptResult]:
    """Blocking wrapper for callers without an event loop (CLI, background jobs)."""
    return asyncio.run(run_agent_attempt(*args, **kwargs))
