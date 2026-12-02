"""Local Hugging Face ``transformers`` models (optional ``training`` extra)."""

from __future__ import annotations

import asyncio
from typing import Any

from eval_engine.core.types import FailureCategory, GenerationRequest, ModelConfig, ModelResponse, TokenUsage
from eval_engine.providers.base import ConfigIssue, ModelProvider, ProviderCapabilities, ProviderError
from eval_engine.providers.registry import register_provider

_MODEL_CACHE: dict[tuple[str, str | None], tuple[Any, Any]] = {}


@register_provider("huggingface_local")
class HuggingFaceLocalProvider(ModelProvider):
    """Runs a causal LM in-process. ``model_id`` may be a Hub id or a local directory.

    Nothing is downloaded unless you configure a Hub id; local directories work fully offline.
    """

    name = "huggingface_local"

    def __init__(self, config: ModelConfig, **kw: Any) -> None:
        super().__init__(config, **kw)

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider=cls.name,
            supports_seed=True,
            supports_structured_output=False,
            supports_streaming=False,
            supports_tools=False,
            requires_api_key=False,
            is_local=True,
            notes=["Requires the optional `training` extra (torch + transformers). Token counts are exact."],
        )

    def validate(self) -> list[ConfigIssue]:
        issues = super().validate()
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            issues.append(
                ConfigIssue(level="error", field="provider", message="install the `training` extra: uv sync --extra training")
            )
        return issues

    def _load(self) -> tuple[Any, Any]:
        key = (self.config.model_id, self.config.revision)
        if key not in _MODEL_CACHE:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ProviderError(FailureCategory.INVALID_REQUEST, "transformers is not installed") from exc
            tok = AutoTokenizer.from_pretrained(self.config.model_id, revision=self.config.revision)
            model = AutoModelForCausalLM.from_pretrained(self.config.model_id, revision=self.config.revision)
            model.eval()
            _MODEL_CACHE[key] = (tok, model)
        return _MODEL_CACHE[key]

    def _generate_sync(self, request: GenerationRequest) -> ModelResponse:
        import torch

        tok, model = self._load()
        system, rest = self.with_system(request)
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m.role, "content": m.content} for m in rest
        ]
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(m["content"] for m in messages)
        inputs = tok(prompt, return_tensors="pt")
        cfg = self.config
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
        sample = bool(cfg.temperature and cfg.temperature > 0)
        kwargs: dict[str, Any] = {"max_new_tokens": cfg.max_output_tokens, "do_sample": sample}
        if sample:
            kwargs["temperature"] = cfg.temperature
            if cfg.top_p is not None:
                kwargs["top_p"] = cfg.top_p
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            kwargs["pad_token_id"] = tok.eos_token_id
        with torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        n_in = int(inputs["input_ids"].shape[1])
        new_tokens = out[0][n_in:]
        text = tok.decode(new_tokens, skip_special_tokens=True)
        return ModelResponse(
            output_text=text,
            usage=TokenUsage(input_tokens=n_in, output_tokens=int(new_tokens.shape[0])),
            finish_reason="length" if int(new_tokens.shape[0]) >= cfg.max_output_tokens else "stop",
        )

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        return await asyncio.to_thread(self._generate_sync, request)
