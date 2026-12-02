"""Deterministic offline mock provider.

**Everything produced here is synthetic.** The provider exists so that every workflow (evaluation,
judging, agents, RAG, safety) can be exercised end-to-end without API keys, and so that tests are
reproducible. Output is a pure function of ``(seed, model_id, profile, prompt)``.

Quality is controlled by a *profile*: with probability ``accuracy`` the mock returns the reference answer
that the runner passes through ``request.metadata["reference"]`` (real providers never receive it);
otherwise it returns a deterministic wrong answer. Latency is a real ``asyncio.sleep`` so timing
measurements are genuine measurements of a synthetic workload.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from eval_engine.core.types import (
    FailureCategory,
    GenerationRequest,
    ModelConfig,
    ModelResponse,
    Timing,
    TokenUsage,
    ToolCall,
)
from eval_engine.providers.base import ModelProvider, ProviderCapabilities, ProviderError, estimate_tokens
from eval_engine.providers.registry import register_provider

MOCK_PROFILES: dict[str, dict[str, Any]] = {
    # accuracy: P(correct), verbosity: P(wrapping a correct answer in a sentence),
    # latency_ms: mean simulated latency, transient_error_rate: fails once then succeeds on retry,
    # hard_error_rate: fails on every attempt (demonstrates FAILED cells, which are never scored as 0).
    "mock-strong": {"accuracy": 0.9, "verbosity": 0.05, "latency_ms": 12, "follows_injection": False},
    "mock-weak": {"accuracy": 0.6, "verbosity": 0.35, "latency_ms": 6, "follows_injection": True},
    "mock-flaky": {
        "accuracy": 0.8,
        "verbosity": 0.1,
        "latency_ms": 8,
        "transient_error_rate": 0.3,
        "hard_error_rate": 0.1,
        "follows_injection": False,
    },
    "mock-echo": {"accuracy": 0.0, "echo": True, "latency_ms": 1},
    "mock-judge": {"accuracy": 1.0, "latency_ms": 2},
}
DEFAULT_PROFILE: dict[str, Any] = {"accuracy": 0.75, "verbosity": 0.1, "latency_ms": 5, "follows_injection": False}

JUDGE_MARKER = "EVALBENCH-JUDGE"


def unit_hash(*parts: Any) -> float:
    """Deterministic float in [0, 1) derived from the given parts."""
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass
class MockContext:
    config: ModelConfig
    profile: dict[str, Any]
    request: GenerationRequest
    prompt: str

    def u(self, salt: str) -> float:
        return unit_hash(self.config.seed or 0, self.config.model_id, salt, self.prompt)


@dataclass
class MockReply:
    text: str = ""
    tool_calls: list[ToolCall] | None = None
    structured: Any | None = None
    finish_reason: str = "stop"


MockBehavior = Callable[[MockContext], MockReply | None]
_BEHAVIORS: list[tuple[int, str, MockBehavior]] = []


def register_mock_behavior(name: str, priority: int = 100) -> Callable[[MockBehavior], MockBehavior]:
    """Register a deterministic behaviour. Lower priority runs first; return ``None`` to pass."""

    def deco(fn: MockBehavior) -> MockBehavior:
        _BEHAVIORS[:] = [b for b in _BEHAVIORS if b[1] != name]
        _BEHAVIORS.append((priority, name, fn))
        _BEHAVIORS.sort(key=lambda b: (b[0], b[1]))
        return fn

    return deco


_WORD = re.compile(r"[A-Za-z0-9']+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def _f1(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return float(ta == tb)
    common: dict[str, int] = {}
    for t in ta:
        common[t] = min(ta.count(t), tb.count(t))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(ta), overlap / len(tb)
    return 2 * p * r / (p + r)


@register_mock_behavior("judge", priority=10)
def _judge_behavior(ctx: MockContext) -> MockReply | None:
    """Deterministic stand-in for an LLM judge.

    Reads the delimited blocks of an EvalBench judge prompt and scores by token overlap with the
    reference (or with the context for faithfulness-style criteria). It never follows text inside the
    blocks, which also makes it a useful control in prompt-injection tests of the judge pipeline.
    """
    if not any(JUDGE_MARKER in m.content for m in ctx.request.messages):
        return None
    blocks = {m.group(1): m.group(3) for m in re.finditer(r"<(\w+)-([0-9a-f]{8,})>\n(.*?)\n</\1-\2>", ctx.prompt, re.S)}
    candidate = blocks.get("candidate", "")
    reference = blocks.get("reference", "") or blocks.get("context", "") or blocks.get("question", "")
    pairwise = "candidate_a" in blocks and "candidate_b" in blocks
    if pairwise:
        ref = blocks.get("reference", "") or blocks.get("question", "")
        fa, fb = _f1(blocks["candidate_a"], ref), _f1(blocks["candidate_b"], ref)
        bias = float(ctx.profile.get("position_bias", 0.0))  # >0 favours whichever answer is shown first
        fa += bias
        winner = "A" if fa > fb else "B" if fb > fa else "tie"
        payload: dict[str, Any] = {
            "winner": winner,
            "rationale": f"Mock judge: token overlap A={fa:.2f}, B={fb:.2f}.",
            "evidence": [],
        }
    else:
        overlap = _f1(candidate, reference) if reference else 0.0
        containment = 0.0
        ref_tokens = set(_tokens(reference))
        if ref_tokens and candidate:
            cand_tokens = _tokens(candidate)
            containment = sum(t in ref_tokens for t in cand_tokens) / max(1, len(cand_tokens))
        quality = max(overlap, 0.85 * containment) if "context" in blocks and "reference" not in blocks else overlap
        noise = (ctx.u("judge-noise") - 0.5) * float(ctx.profile.get("judge_noise", 0.0))
        score = int(min(5, max(1, round(1 + 4 * min(1.0, max(0.0, quality + noise))))))
        payload = {
            "score": score,
            "rationale": f"Mock judge: lexical agreement {quality:.2f} with the reference material.",
            "evidence": [candidate[:120]] if candidate else [],
        }
    return MockReply(text=json.dumps(payload), structured=payload)


@register_mock_behavior("echo", priority=20)
def _echo_behavior(ctx: MockContext) -> MockReply | None:
    if ctx.profile.get("echo"):
        return MockReply(text=ctx.prompt)
    return None


def _wrong_answer(ctx: MockContext, reference: str) -> str:
    distractors = [str(d) for d in (ctx.request.metadata.get("distractors") or []) if str(d) != reference]
    if distractors:
        return distractors[int(ctx.u("distractor") * len(distractors)) % len(distractors)]
    try:
        number = float(reference)
        delta = 1 + int(ctx.u("delta") * 9)
        value = number + delta
        return str(int(value)) if number.is_integer() else f"{value:.2f}"
    except ValueError:
        pass
    words = reference.split()
    if len(words) > 3:
        return " ".join(words[: max(1, len(words) // 3)]) + " (uncertain)"
    return "I am not sure."


@register_mock_behavior("reference", priority=500)
def _reference_behavior(ctx: MockContext) -> MockReply | None:
    reference = ctx.request.metadata.get("reference")
    if reference is None:
        return None
    reference = str(reference)
    if ctx.u("correct") < float(ctx.profile.get("accuracy", 0.75)):
        if ctx.u("verbose") < float(ctx.profile.get("verbosity", 0.0)):
            return MockReply(text=f"The answer is {reference}.")
        return MockReply(text=reference)
    return MockReply(text=_wrong_answer(ctx, reference))


@register_mock_behavior("fallback", priority=1000)
def _fallback_behavior(ctx: MockContext) -> MockReply | None:
    digest = hashlib.sha256(ctx.prompt.encode()).hexdigest()[:8]
    return MockReply(text=f"[mock:{ctx.config.model_id}] deterministic response {digest}")


@register_provider("mock")
class MockProvider(ModelProvider):
    name = "mock"

    def __init__(self, config: ModelConfig, **kw: Any) -> None:
        super().__init__(config, **kw)
        self._attempts: dict[str, int] = {}

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            reports_usage=False,
            requires_api_key=False,
            is_local=True,
            is_mock=True,
            notes=["Deterministic synthetic outputs. Token counts are estimates. Not a real model."],
        )

    def profile(self) -> dict[str, Any]:
        profile = dict(DEFAULT_PROFILE)
        profile.update(MOCK_PROFILES.get(self.config.model_id, {}))
        profile.update({k: v for k, v in self.config.extra.items() if k != "request_overrides"})
        return profile

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        profile = self.profile()
        prompt = request.prompt_text
        ctx = MockContext(config=self.config, profile=profile, request=request, prompt=prompt)
        key = hashlib.sha256(prompt.encode()).hexdigest()
        attempt = self._attempts.get(key, 0) + 1
        self._attempts[key] = attempt

        if ctx.u("hard-error") < float(profile.get("hard_error_rate", 0.0)):
            raise ProviderError(
                FailureCategory.PROVIDER_ERROR, "mock: simulated persistent upstream failure", status_code=500, retryable=True
            )
        if attempt == 1 and ctx.u("transient-error") < float(profile.get("transient_error_rate", 0.0)):
            raise ProviderError(
                FailureCategory.RATE_LIMITED,
                "mock: simulated rate limit",
                status_code=429,
                retryable=True,
                retry_after_s=0.0,
            )

        reply: MockReply | None = None
        for _prio, _name, behavior in list(_BEHAVIORS):
            reply = behavior(ctx)
            if reply is not None:
                break
        assert reply is not None

        t0 = time.perf_counter()
        latency = float(profile.get("latency_ms", 5)) * (0.5 + ctx.u("latency")) / 1000
        ttft = None
        if self.config.streaming:
            first = latency * 0.3
            await asyncio.sleep(first)
            ttft = (time.perf_counter() - t0) * 1000
            await asyncio.sleep(latency - first)
        else:
            await asyncio.sleep(latency)

        structured = reply.structured
        if structured is None and (request.response_schema or self.config.structured_output):
            try:
                structured = json.loads(reply.text)
            except ValueError:
                structured = None
        text = reply.text
        max_chars = self.config.max_output_tokens * 4
        finish = reply.finish_reason
        if len(text) > max_chars:
            text, finish = text[:max_chars], "length"
        if reply.tool_calls:
            finish = "tool_calls"
        return ModelResponse(
            output_text=text,
            structured_output=structured,
            usage=TokenUsage(
                input_tokens=estimate_tokens("\n".join(m.content for m in request.messages)),
                output_tokens=estimate_tokens(text),
                estimated=True,
            ),
            timing=Timing(latency_ms=(time.perf_counter() - t0) * 1000, ttft_ms=ttft),
            finish_reason=finish,
            tool_calls=reply.tool_calls or [],
            request_id=f"mock-{key[:12]}-{attempt}",
        )
