"""Scripted behaviours that let the offline mock provider act as a coding agent.

**Synthetic by construction.** A mock profile does not reason about code: it replays the tool calls a
task file lists for it under ``mock_agent_scripts`` (e.g. ``mock-strong`` applies the correct fix,
``mock-weak`` a partial one). The script travels in ``GenerationRequest.metadata``, which real providers
never receive, exactly like the ``reference`` answers of the QA demo. This exists so the whole agent
pipeline — tool loop, sandbox, traces, multi-turn state, scoring — can be exercised without API keys.
"""

from __future__ import annotations

from typing import Any

from eval_engine.core.types import ToolCall
from eval_engine.providers.mock import MockContext, MockReply, register_mock_behavior


def _steps_taken(ctx: MockContext) -> int:
    """Assistant tool-call messages since the latest user message = how far into the turn's script we are."""
    count = 0
    for message in reversed(ctx.request.messages):
        if message.role == "user":
            break
        if message.role == "assistant" and message.tool_calls:
            count += 1
    return count


@register_mock_behavior("coding_agent", priority=30)
def coding_agent_behavior(ctx: MockContext) -> MockReply | None:
    meta: Any = ctx.request.metadata.get("coding_agent")
    if not isinstance(meta, dict):
        return None
    scripts = (meta.get("scripts") or {}).get(ctx.config.model_id)
    turn = int(meta.get("turn", 1))
    if not scripts or turn > len(scripts):
        # No script for this profile/turn: answer without tool calls, i.e. an honest no-op attempt.
        return MockReply(text=f"[mock:{ctx.config.model_id}] no scripted behaviour for task '{meta.get('task')}' turn {turn}; no changes made.")
    steps = scripts[turn - 1]
    index = _steps_taken(ctx)
    while index < len(steps):
        step = steps[index]
        if step.get("tool"):
            call = ToolCall(id=f"mock_{turn}_{index}", name=str(step["tool"]), arguments=dict(step.get("arguments") or {}))
            return MockReply(text=str(step.get("say") or ""), tool_calls=[call])
        return MockReply(text=str(step.get("say") or "Done."))
    return MockReply(text="Done.")
