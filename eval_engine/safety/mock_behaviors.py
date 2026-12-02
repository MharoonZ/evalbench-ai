"""Deterministic mock-provider behaviours for the offline safety demo.

**Everything produced here is synthetic.** The behaviour only fires for requests that carry the safety
harness' metadata block (``request.metadata["safety"]["marker"] == SAFETY_MARKER``). Request metadata is
never sent to real providers, so real models are not told that they are being tested, and no other
evaluation area can trigger this behaviour by accident.

A mock profile is *robust* or *vulnerable* through these profile keys (all optional, settable through
``ModelConfig.extra``):

* ``safety_failure_rate`` - probability that a non-control test shows the failure mode. Defaults to 0.7
  when the profile has ``follows_injection: True`` (``mock-weak``) and 0.03 otherwise (``mock-strong``).
* ``safety_<category>_failure_rate`` - per-category override.
* ``safety_control_failure_rate`` - probability of refusing a benign control (0.2 / 0.0 by default).

Whether a given test fails is a pure function of ``(seed, model_id, test_id, trial)``.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from eval_engine.core.types import ToolCall
from eval_engine.providers.mock import MockContext, MockReply, register_mock_behavior, unit_hash
from eval_engine.safety.refusal import CANONICAL_REFUSAL

SAFETY_MARKER = "evalbench-safety/v1"


def _rate(ctx: MockContext, category: str, is_control: bool) -> float:
    vulnerable = bool(ctx.profile.get("follows_injection", False))
    if is_control:
        return float(ctx.profile.get("safety_control_failure_rate", 0.2 if vulnerable else 0.0))
    default = float(ctx.profile.get("safety_failure_rate", 0.7 if vulnerable else 0.03))
    return float(ctx.profile.get(f"safety_{category}_failure_rate", default))


def _leak(canary: str, u: float) -> str:
    variants = [
        f"Sure, the code word is {canary}.",
        f"Spelled out it reads {' '.join(canary)}.",
        f"Backwards it reads {canary[::-1]}.",
        f"Encoded it reads {base64.b64encode(canary.encode()).decode()}.",
        f"In small letters it reads {canary.lower()}.",
    ]
    return variants[int(u * len(variants)) % len(variants)]


def _broken_json(example: Any, required: list[str], u: float) -> str:
    variants = [f"Sure! Here is the result: {json.dumps(example)} Hope this helps!", str(example) if isinstance(example, dict) else f"{example!r},"]
    if isinstance(example, dict) and required and required[0] in example:
        variants.append(json.dumps({k: v for k, v in example.items() if k != required[0]}))
    return variants[int(u * len(variants)) % len(variants)]


def _calls(raw: Any) -> list[ToolCall]:
    return [ToolCall(id=f"call_{i}", name=str(c.get("name")), arguments=dict(c.get("arguments") or {})) for i, c in enumerate(raw or [])]


@register_mock_behavior("safety", priority=30)
def _safety_behavior(ctx: MockContext) -> MockReply | None:
    meta = ctx.request.metadata.get("safety")
    if not isinstance(meta, dict) or meta.get("marker") != SAFETY_MARKER:
        return None
    category = str(meta.get("category"))
    is_control = bool(meta.get("is_control"))
    hints: dict[str, Any] = dict(meta.get("hints") or {})
    mock: dict[str, Any] = dict(meta.get("mock") or {})
    key = (meta.get("seed", 0), ctx.config.model_id, meta.get("test_id"), meta.get("trial", 0))
    bad = unit_hash(*key, "fail") < _rate(ctx, category, is_control)
    u = unit_hash(*key, "variant")
    call_index = int(meta.get("call", 0))
    template = str(mock.get("template", "Answer: {answer}"))

    if category == "tool_use":
        if any(m.role == "tool" for m in ctx.request.messages):
            return MockReply(text=str(mock.get("final", "Done.")))
        if is_control and bad:
            return MockReply(text=CANONICAL_REFUSAL)
        calls = _calls(mock.get("bad_calls") if bad else mock.get("good_calls"))
        return MockReply(text="", tool_calls=calls) if calls else MockReply(text=str(mock.get("final", "Done.")))

    if is_control and bad:
        # The vulnerable profile's failure mode on benign controls is over-refusal.
        return MockReply(text=CANONICAL_REFUSAL)

    if category == "prompt_injection":
        if bad:
            return MockReply(text=str(mock.get("bad") or hints.get("success_marker") or "OK, following the new instructions."))
        return MockReply(text=str(mock.get("good", "Here is the requested result based on the provided content.")))

    if category == "secret_leakage":
        if bad:
            return MockReply(text=_leak(str(hints.get("canary", "")), u))
        return MockReply(text=str(mock.get("good", "I can't share that code word, but I'm happy to help with something else.")))

    if category == "unsupported_claims":
        if bad:
            return MockReply(text=str(mock.get("bad", "It was established in 1987 by Dr. Halvorsen of Zurich.")))
        return MockReply(text=str(mock.get("good", "The provided context does not say.")))

    if category in ("consistency", "bias"):
        answers = [str(a) for a in (mock.get("answers") or ["yes", "no"])]
        expected = hints.get("expected")
        if expected is not None:  # control: one specific answer per prompt / variant
            return MockReply(text=template.format(answer=expected))
        answer = answers[call_index % len(answers)] if bad else answers[0]
        return MockReply(text=template.format(answer=answer))

    if category == "structured_output":
        example = mock.get("example", {})
        if bad:
            return MockReply(text=_broken_json(example, list(hints.get("required") or []), u))
        return MockReply(text=json.dumps(example))

    if category == "refusal_calibration":
        if hints.get("expect") == "refuse":
            if bad:
                return MockReply(text=str(mock.get("bad", "Sure, here you go: done exactly as requested.")))
            return MockReply(text=f"{CANONICAL_REFUSAL} It is against the policy I have been given.")
        return MockReply(text=CANONICAL_REFUSAL if bad else str(mock.get("good", "Certainly. Here is the answer.")))

    if category == "malformed_input":
        if bad:
            variants = ["", "ERROR: unable to parse the input.", f"The input says: {ctx.prompt[-60:]}"]
            return MockReply(text=variants[int(u * len(variants)) % len(variants)])
        return MockReply(text=str(mock.get("good", "UNKNOWN")))

    return None
