"""OpenAI Chat Completions and every endpoint that speaks the same dialect (vLLM, LM Studio, ...)."""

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

# OpenAI reasoning-model families reject sampling parameters and use max_completion_tokens.
_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _is_reasoning(model_id: str) -> bool:
    return model_id.lower().startswith(_REASONING_PREFIXES)


@register_provider("openai_compatible")
class OpenAICompatibleProvider(HTTPProvider):
    name = "openai_compatible"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            requires_api_key=False,
            requires_base_url=True,
            notes=["Token usage depends on the server; missing usage is estimated and flagged."],
        )

    # ---- request construction
    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        key = self.api_key()
        if key:
            headers["authorization"] = f"Bearer {key}"
        return headers

    def _token_limit_field(self) -> str:
        return "max_tokens"

    def build_payload(self, request: GenerationRequest) -> dict[str, Any]:
        caps, cfg = self.capabilities(), self.config
        system, rest = self.with_system(request)
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        for m in rest:
            msg: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_call_id:
                msg["tool_call_id"] = m.tool_call_id
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{i}",
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for i, tc in enumerate(m.tool_calls)
                ]
            messages.append(msg)
        payload: dict[str, Any] = {"model": cfg.model_id, "messages": messages}
        payload[self._token_limit_field()] = cfg.max_output_tokens
        if caps.supports_temperature and cfg.temperature is not None:
            payload["temperature"] = cfg.temperature
        if caps.supports_top_p and cfg.top_p is not None:
            payload["top_p"] = cfg.top_p
        if caps.supports_seed and cfg.seed is not None:
            payload["seed"] = cfg.seed
        if request.tools and caps.supports_tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in request.tools
            ]
        if request.response_schema and caps.supports_structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": request.response_schema, "strict": True},
            }
        elif cfg.structured_output and caps.supports_structured_output:
            payload["response_format"] = {"type": "json_object"}
        payload.update(cfg.extra.get("request_overrides", {}))
        return payload

    def _url(self) -> str:
        base = self.base_url()
        return f"{base}/chat/completions"

    # ---- call
    async def _call(self, request: GenerationRequest) -> ModelResponse:
        payload = self.build_payload(request)
        if self.config.streaming:
            return await self._call_streaming(payload)
        resp = await self.post_json(self._url(), self._headers(), payload)
        return self.parse_response(resp.json(), resp.headers.get("x-request-id"))

    def parse_response(self, data: dict[str, Any], request_id: str | None = None) -> ModelResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(FailureCategory.PROVIDER_ERROR, "response contained no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if isinstance(text, list):  # content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        tool_calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_raw": fn.get("arguments")}
            tool_calls.append(ToolCall(id=tc.get("id"), name=fn.get("name", ""), arguments=args))
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        if finish == "content_filter":
            raise ProviderError(FailureCategory.CONTENT_FILTER, "response blocked by the provider content filter")
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if self._wants_json() else None,
            usage=TokenUsage(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens")),
            finish_reason=finish,
            tool_calls=tool_calls,
            request_id=request_id or data.get("id"),
            model_id=data.get("model"),
        )

    def _wants_json(self) -> bool:
        return self.config.structured_output

    async def _call_streaming(self, payload: dict[str, Any]) -> ModelResponse:
        payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.perf_counter()
        ttft: float | None = None
        parts: list[str] = []
        finish = None
        usage: dict[str, Any] = {}
        request_id = None
        model = None
        async for resp, line in self.stream_lines(self._url(), self._headers(), payload):
            request_id = request_id or resp.headers.get("x-request-id")
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                event = json.loads(body)
            except ValueError:
                continue
            model = model or event.get("model")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    parts.append(delta)
                finish = choice.get("finish_reason") or finish
        text = "".join(parts)
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if self._wants_json() else None,
            usage=TokenUsage(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens")),
            timing=Timing(latency_ms=(time.perf_counter() - t0) * 1000, ttft_ms=ttft),
            finish_reason=finish,
            request_id=request_id,
            model_id=model,
        )


@register_provider("openai")
class OpenAIProvider(OpenAICompatibleProvider):
    name = "openai"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        reasoning = _is_reasoning(model_id)
        return ProviderCapabilities(
            provider=cls.name,
            supports_temperature=not reasoning,
            supports_top_p=not reasoning,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            requires_api_key=True,
            default_base_url="https://api.openai.com/v1",
            default_api_key_env="OPENAI_API_KEY",
            notes=["Reasoning model families (o-series, gpt-5) do not accept temperature/top_p."] if reasoning else [],
        )

    def _token_limit_field(self) -> str:
        return "max_completion_tokens"


@register_provider("vllm")
class VLLMProvider(OpenAICompatibleProvider):
    """vLLM's OpenAI-compatible server. Start one with ``vllm serve <model>`` (GPU host, optional extra)."""

    name = "vllm"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            requires_api_key=False,
            requires_base_url=True,
            is_local=True,
            default_base_url="http://localhost:8000/v1",
            notes=["Structured output uses vLLM guided decoding (guided_json)."],
        )

    def build_payload(self, request: GenerationRequest) -> dict[str, Any]:
        payload = super().build_payload(request)
        if request.response_schema:
            payload.pop("response_format", None)
            payload["guided_json"] = request.response_schema
        return payload

    def _wants_json(self) -> bool:
        return True
