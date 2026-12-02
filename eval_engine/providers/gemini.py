"""Google Gemini ``generateContent`` adapter."""

from __future__ import annotations

from typing import Any

from eval_engine.core.types import FailureCategory, GenerationRequest, ModelResponse, TokenUsage, ToolCall
from eval_engine.providers.base import ProviderCapabilities, ProviderError
from eval_engine.providers.http import HTTPProvider, parse_json_object
from eval_engine.providers.registry import register_provider


@register_provider("gemini")
class GeminiProvider(HTTPProvider):
    name = "gemini"

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=True,
            supports_streaming=False,
            supports_tools=True,
            requires_api_key=True,
            default_base_url="https://generativelanguage.googleapis.com/v1beta",
            default_api_key_env="GEMINI_API_KEY",
            notes=["Streaming is not implemented in this adapter (non-streaming generateContent only)."],
        )

    def build_payload(self, request: GenerationRequest) -> dict[str, Any]:
        cfg = self.config
        system, rest = self.with_system(request)
        contents = []
        for m in rest:
            role = "model" if m.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m.content}]})
        gen: dict[str, Any] = {"maxOutputTokens": cfg.max_output_tokens}
        if cfg.temperature is not None:
            gen["temperature"] = cfg.temperature
        if cfg.top_p is not None:
            gen["topP"] = cfg.top_p
        if cfg.seed is not None:
            gen["seed"] = cfg.seed
        if request.response_schema or cfg.structured_output:
            gen["responseMimeType"] = "application/json"
            if request.response_schema:
                gen["responseSchema"] = request.response_schema
        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if request.tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters} for t in request.tools
                    ]
                }
            ]
        return payload

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        url = f"{self.base_url()}/models/{self.config.model_id}:generateContent"
        # the key travels in a header, never in the URL, so it cannot leak through access logs
        headers = {"content-type": "application/json", "x-goog-api-key": self.api_key() or ""}
        resp = await self.post_json(url, headers, self.build_payload(request))
        return self.parse_response(resp.json(), bool(request.response_schema))

    def parse_response(self, data: dict[str, Any], wants_json: bool = False) -> ModelResponse:
        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise ProviderError(FailureCategory.CONTENT_FILTER, f"prompt blocked: {feedback['blockReason']}")
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(FailureCategory.PROVIDER_ERROR, "response contained no candidates")
        cand = candidates[0]
        finish = cand.get("finishReason")
        if finish in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"}:
            raise ProviderError(FailureCategory.CONTENT_FILTER, f"response blocked: {finish}")
        text_parts, tool_calls = [], []
        for part in (cand.get("content") or {}).get("parts") or []:
            if "text" in part and not part.get("thought"):
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(ToolCall(name=fc.get("name", ""), arguments=fc.get("args") or {}))
        text = "".join(text_parts)
        usage = data.get("usageMetadata") or {}
        return ModelResponse(
            output_text=text,
            structured_output=parse_json_object(text) if (wants_json or self.config.structured_output) else None,
            usage=TokenUsage(
                input_tokens=usage.get("promptTokenCount"), output_tokens=usage.get("candidatesTokenCount")
            ),
            finish_reason=finish.lower() if isinstance(finish, str) else None,
            tool_calls=tool_calls,
            request_id=data.get("responseId"),
            model_id=data.get("modelVersion"),
        )
