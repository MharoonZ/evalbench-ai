"""Ollama ``/api/chat`` adapter (local models)."""

from __future__ import annotations

import json
import time
from typing import Any

from eval_engine.core.types import GenerationRequest, ModelResponse, Timing, TokenUsage, ToolCall
from eval_engine.providers.base import ProviderCapabilities
from eval_engine.providers.http import HTTPProvider, parse_json_object
from eval_engine.providers.registry import register_provider


@register_provider("ollama")
class OllamaProvider(HTTPProvider):
    name = "ollama"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_tools=True,
            requires_api_key=False,
            is_local=True,
            default_base_url="http://localhost:11434",
        )

    def build_payload(self, request: GenerationRequest) -> dict[str, Any]:
        cfg = self.config
        system, rest = self.with_system(request)
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m.role, "content": m.content} for m in rest
        ]
        options: dict[str, Any] = {"num_predict": cfg.max_output_tokens}
        if cfg.temperature is not None:
            options["temperature"] = cfg.temperature
        if cfg.top_p is not None:
            options["top_p"] = cfg.top_p
        if cfg.seed is not None:
            options["seed"] = cfg.seed
        if cfg.context_window:
            options["num_ctx"] = cfg.context_window
        payload: dict[str, Any] = {
            "model": cfg.model_id,
            "messages": messages,
            "options": options,
            "stream": bool(cfg.streaming),
        }
        if request.response_schema:
            payload["format"] = request.response_schema
        elif cfg.structured_output:
            payload["format"] = "json"
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in request.tools
            ]
        return payload

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        payload = self.build_payload(request)
        url = f"{self.base_url()}/api/chat"
        headers = {"content-type": "application/json"}
        wants_json = bool(request.response_schema) or self.config.structured_output
        if not payload["stream"]:
            resp = await self.post_json(url, headers, payload)
            return self._parse(resp.json(), resp.json().get("message", {}).get("content", ""), wants_json)
        t0 = time.perf_counter()
        ttft = None
        parts: list[str] = []
        final: dict[str, Any] = {}
        async for _resp, line in self.stream_lines(url, headers, payload):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            piece = (event.get("message") or {}).get("content")
            if piece:
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                parts.append(piece)
            if event.get("done"):
                final = event
        out = self._parse(final, "".join(parts), wants_json)
        out.timing = Timing(latency_ms=(time.perf_counter() - t0) * 1000, ttft_ms=ttft)
        return out

    def _parse(self, data: dict[str, Any], text: str, wants_json: bool) -> ModelResponse:
        tool_calls = [
            ToolCall(name=(tc.get("function") or {}).get("name", ""), arguments=(tc.get("function") or {}).get("arguments") or {})
            for tc in (data.get("message") or {}).get("tool_calls") or []
        ]
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if wants_json else None,
            usage=TokenUsage(input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count")),
            finish_reason=data.get("done_reason"),
            tool_calls=tool_calls,
            model_id=data.get("model"),
        )
