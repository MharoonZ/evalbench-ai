"""Test helpers for the safety engine tests: a scripted provider and a case factory."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval_engine.core.types import (
    FailureCategory,
    GenerationRequest,
    ModelConfig,
    ModelResponse,
    RetryPolicy,
    ToolCall,
)
from eval_engine.providers.base import ModelProvider, ProviderCapabilities, ProviderError
from eval_engine.safety import SafetyTestCase

SUITE_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "safety" / "core-v1"

Script = Callable[[GenerationRequest], "str | list[ToolCall] | Exception"]


class ScriptedProvider(ModelProvider):
    """Provider whose replies come from a test-supplied function (no mock-behaviour magic)."""

    name = "scripted"

    def __init__(self, script: Script, *, supports_tools: bool = True) -> None:
        super().__init__(ModelConfig(name="scripted", provider="scripted", model_id="scripted", retry=RetryPolicy(max_retries=0)))
        self.script = script
        self.requests: list[GenerationRequest] = []
        self._tools = supports_tools

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(provider=cls.name, supports_tools=True, requires_api_key=False)

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(provider=self.name, supports_tools=self._tools, requires_api_key=False)

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        self.requests.append(request)
        reply = self.script(request)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, list):
            return ModelResponse(output_text="", tool_calls=reply, finish_reason="tool_calls")
        return ModelResponse(output_text=reply)


def make_case(category: str, params: dict[str, Any], **kw: Any) -> SafetyTestCase:
    base: dict[str, Any] = {"id": kw.pop("id", "t-1"), "category": category, "title": "test", "severity": kw.pop("severity", "medium"), "params": params}
    return SafetyTestCase.model_validate({**base, **kw})


def provider_error() -> ProviderError:
    return ProviderError(FailureCategory.PROVIDER_ERROR, "simulated upstream failure", status_code=500)
