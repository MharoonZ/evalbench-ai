"""Anthropic Messages API adapter (raw HTTP, like every other adapter in this package).

EvalBench deliberately uses one ``httpx`` transport for all vendors so retries, timeouts, cancellation and
test doubles behave identically across providers.
"""

from __future__ import annotations

import json
import time
from typing import Any

from eval_engine.core.types import (
    FailureCategory,
    GenerationRequest,
    ModelResponse,
    Timing,
    TokenUsage,
    ToolCall,
)
from eval_engine.providers.base import ProviderCapabilities, ProviderError
from eval_engine.providers.http import HTTPProvider, parse_json_object
from eval_engine.providers.registry import register_provider

API_VERSION = "2023-06-01"

# Sampling parameters (temperature / top_p) are only accepted by these older model families. Current
# models reject them with HTTP 400, so they are treated as unsupported unless the id matches this list.
_SAMPLING_OK_PREFIXES = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-sonnet-4-0",
    "claude-sonnet-4-5",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
    "claude-opus-4-2025",
    "claude-sonnet-4-2025",
)


def accepts_sampling_params(model_id: str) -> bool:
    return model_id.lower().startswith(_SAMPLING_OK_PREFIXES)


@register_provider("anthropic")
class AnthropicProvider(HTTPProvider):
    name = "anthropic"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        sampling = accepts_sampling_params(model_id)
        notes = ["Seeds are not supported by the Messages API."]
        if not sampling:
            notes.append("This model rejects temperature/top_p; they are omitted from requests.")
        return ProviderCapabilities(
            provider=cls.name,
            supports_temperature=sampling,
            supports_top_p=sampling,
            supports_seed=False,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            requires_api_key=True,
            default_base_url="https://api.anthropic.com",
            default_api_key_env="ANTHROPIC_API_KEY",
            notes=notes,
        )

    def _headers(self) -> dict[str, str]:
        return {
            "content-type": "application/json",
            "x-api-key": self.api_key() or "",
            "anthropic-version": API_VERSION,
        }

    def build_payload(self, request: GenerationRequest) -> dict[str, Any]:
        caps, cfg = self.capabilities(), self.config
        system, rest = self.with_system(request)
        messages: list[dict[str, Any]] = []
        for m in rest:
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.content}
                # all tool results of one turn must travel in a single user message
                if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
            elif m.role == "assistant" and m.tool_calls:
                content: list[dict[str, Any]] = []
                if m.content:
                    content.append({"type": "text", "text": m.content})
                content += [
                    {"type": "tool_use", "id": tc.id or f"toolu_{i}", "name": tc.name, "input": tc.arguments}
                    for i, tc in enumerate(m.tool_calls)
                ]
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append({"role": m.role, "content": m.content})
        payload: dict[str, Any] = {
            "model": cfg.model_id,
            "max_tokens": cfg.max_output_tokens,
            "messages": messages,
        }
        if system:
            payload["system"] = system
        if caps.supports_temperature and cfg.temperature is not None:
            payload["temperature"] = cfg.temperature
        if caps.supports_top_p and cfg.top_p is not None and "temperature" not in payload:
            payload["top_p"] = cfg.top_p
        if request.tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in request.tools
            ]
        if request.response_schema:
            payload["output_config"] = {"format": {"type": "json_schema", "schema": request.response_schema}}
        payload.update(cfg.extra.get("request_overrides", {}))
        return payload

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        payload = self.build_payload(request)
        url = f"{self.base_url()}/v1/messages"
        if self.config.streaming:
            return await self._call_streaming(url, payload)
        resp = await self.post_json(url, self._headers(), payload)
        return self.parse_response(resp.json(), resp.headers.get("request-id"), bool(request.response_schema))

    def parse_response(self, data: dict[str, Any], request_id: str | None, wants_json: bool = False) -> ModelResponse:
        stop = data.get("stop_reason")
        if stop == "refusal":
            details = data.get("stop_details") or {}
            raise ProviderError(
                FailureCategory.CONTENT_FILTER,
                f"model declined the request (category={details.get('category')})",
                provider_code="refusal",
            )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                text_parts.append(block.get("text", ""))
            elif kind == "tool_use":
                tool_calls.append(ToolCall(id=block.get("id"), name=block.get("name", ""), arguments=block.get("input") or {}))
            # thinking and other block types are intentionally not treated as output text
        text = "".join(text_parts)
        usage = data.get("usage") or {}
        input_tokens = usage.get("input_tokens")
        if input_tokens is not None:
            input_tokens += (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if (wants_json or self.config.structured_output) else None,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=usage.get("output_tokens")),
            finish_reason=stop,
            tool_calls=tool_calls,
            request_id=request_id or data.get("id"),
            model_id=data.get("model"),
        )

    async def _call_streaming(self, url: str, payload: dict[str, Any]) -> ModelResponse:
        payload = {**payload, "stream": True}
        t0 = time.perf_counter()
        ttft: float | None = None
        parts: list[str] = []
        usage: dict[str, Any] = {}
        stop = None
        request_id = None
        model = None
        async for resp, line in self.stream_lines(url, self._headers(), payload):
            request_id = request_id or resp.headers.get("request-id")
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "message_start":
                message = event.get("message") or {}
                usage.update(message.get("usage") or {})
                model = message.get("model")
            elif kind == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    parts.append(delta["text"])
            elif kind == "message_delta":
                stop = (event.get("delta") or {}).get("stop_reason") or stop
                usage.update(event.get("usage") or {})
            elif kind == "error":
                err = event.get("error") or {}
                raise ProviderError(
                    FailureCategory.PROVIDER_ERROR,
                    f"stream error: {err.get('message')}",
                    retryable=err.get("type") in {"overloaded_error", "api_error"},
                    provider_code=err.get("type"),
                )
        if stop == "refusal":
            raise ProviderError(FailureCategory.CONTENT_FILTER, "model declined the request", provider_code="refusal")
        text = "".join(parts)
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if self.config.structured_output else None,
            usage=TokenUsage(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens")),
            timing=Timing(latency_ms=(time.perf_counter() - t0) * 1000, ttft_ms=ttft),
            finish_reason=stop,
            request_id=request_id,
            model_id=model,
        )
