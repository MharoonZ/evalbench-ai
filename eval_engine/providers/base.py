"""Unified provider interface: capabilities, validation, retries, timeouts and cancellation."""

from __future__ import annotations

import asyncio
import os
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from eval_engine.core.cancel import CancellationToken, CancelledError
from eval_engine.core.types import (
    ErrorDetail,
    FailureCategory,
    GenerationRequest,
    ModelConfig,
    ModelResponse,
    Timing,
    TokenUsage,
    utcnow,
)
from eval_engine.providers.redaction import redact


class ProviderCapabilities(BaseModel):
    provider: str
    supports_temperature: bool = True
    supports_top_p: bool = True
    supports_seed: bool = False
    supports_system_prompt: bool = True
    supports_structured_output: bool = False
    supports_streaming: bool = False
    supports_tools: bool = False
    reports_usage: bool = True
    requires_api_key: bool = True
    requires_base_url: bool = False
    is_local: bool = False
    is_mock: bool = False
    default_base_url: str | None = None
    default_api_key_env: str | None = None
    notes: list[str] = Field(default_factory=list)


class ConfigIssue(BaseModel):
    level: Literal["error", "warning"]
    field: str
    message: str


class ProviderError(Exception):
    """A normalized provider failure."""

    def __init__(
        self,
        category: FailureCategory,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_s: float | None = None,
        provider_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.provider_code = provider_code

    def to_detail(self) -> ErrorDetail:
        return ErrorDetail(
            category=self.category,
            message=redact(self.message)[:2000],
            status_code=self.status_code,
            retryable=self.retryable,
            provider_code=self.provider_code,
        )


def backoff_delay(
    attempt: int,
    *,
    base: float,
    cap: float,
    jitter: bool = True,
    retry_after: float | None = None,
    rng: random.Random | None = None,
) -> float:
    """Exponential backoff with *full jitter* (AWS architecture blog variant).

    ``attempt`` is the 1-based index of the attempt that just failed. A server supplied ``Retry-After``
    acts as a lower bound, but the result never exceeds ``cap``.
    """
    exp = min(cap, base * (2 ** (attempt - 1)))
    delay = (rng or random).uniform(0, exp) if jitter else exp
    if retry_after is not None:
        delay = max(delay, retry_after)
    return max(0.0, min(delay, cap))


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token). Always reported with ``estimated=True``."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


SleepFn = Callable[[float], Awaitable[None]]


class ModelProvider(ABC):
    """Base class for every provider adapter.

    Subclasses implement :meth:`_call`, raising :class:`ProviderError` on failure. :meth:`generate` wraps
    that with bounded retries, per-attempt timeouts and cooperative cancellation and **never raises** for
    provider failures – it returns a :class:`ModelResponse` whose ``error`` is populated instead.
    """

    name: ClassVar[str] = "base"

    def __init__(
        self,
        config: ModelConfig,
        *,
        env: Mapping[str, str] | None = None,
        sleep: SleepFn | None = None,
        rng: random.Random | None = None,
        **_: Any,
    ) -> None:
        self.config = config
        self._env = env if env is not None else os.environ
        self._sleep: SleepFn = sleep or asyncio.sleep
        self._rng = rng or random.Random()  # jitter only; never used for evaluation randomness

    # ------------------------------------------------------------------ capabilities / validation
    @classmethod
    @abstractmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities: ...

    def capabilities(self) -> ProviderCapabilities:
        return self.capabilities_for(self.config.model_id)

    def validate(self) -> list[ConfigIssue]:
        """Check the configuration against what this provider can actually do."""
        caps, cfg = self.capabilities(), self.config
        issues: list[ConfigIssue] = []

        def warn(field: str, msg: str) -> None:
            issues.append(ConfigIssue(level="warning", field=field, message=msg))

        def err(field: str, msg: str) -> None:
            issues.append(ConfigIssue(level="error", field=field, message=msg))

        if caps.requires_api_key:
            env_name = cfg.api_key_env or caps.default_api_key_env
            if not env_name:
                err("api_key_env", "this provider needs an API key environment variable name")
            elif not self._env.get(env_name):
                err("api_key_env", f"environment variable {env_name} is not set")
        if caps.requires_base_url and not (cfg.base_url or caps.default_base_url):
            err("base_url", "this provider needs an endpoint URL")
        if cfg.base_url and not cfg.base_url.startswith(("http://", "https://")):
            err("base_url", "endpoint must start with http:// or https://")
        if cfg.temperature not in (None, 0.0) and not caps.supports_temperature:
            warn("temperature", "temperature is not accepted by this model and will not be sent")
        if cfg.top_p is not None and not caps.supports_top_p:
            warn("top_p", "top_p is not accepted by this model and will not be sent")
        if cfg.seed is not None and not caps.supports_seed:
            warn("seed", "this provider ignores seeds; outputs may not be reproducible")
        if cfg.structured_output and not caps.supports_structured_output:
            err("structured_output", "structured output is not supported by this provider adapter")
        if cfg.streaming and not caps.supports_streaming:
            err("streaming", "streaming is not supported by this provider adapter")
        if cfg.system_prompt and not caps.supports_system_prompt:
            warn("system_prompt", "system prompts are folded into the first user message")
        if cfg.context_window and cfg.max_output_tokens > cfg.context_window:
            err("max_output_tokens", "max_output_tokens exceeds the context window")
        return issues

    # ------------------------------------------------------------------ helpers
    def api_key(self) -> str | None:
        env_name = self.config.api_key_env or self.capabilities().default_api_key_env
        return self._env.get(env_name) if env_name else None

    def base_url(self) -> str:
        url = self.config.base_url or self.capabilities().default_base_url or ""
        return url.rstrip("/")

    def with_system(self, request: GenerationRequest) -> tuple[str | None, list[Any]]:
        """Split system prompt (config + request) from the remaining messages."""
        systems = [m.content for m in request.messages if m.role == "system"]
        if self.config.system_prompt:
            systems.insert(0, self.config.system_prompt)
        rest = [m for m in request.messages if m.role != "system"]
        return ("\n\n".join(systems) if systems else None), rest

    # ------------------------------------------------------------------ generation
    @abstractmethod
    async def _call(self, request: GenerationRequest) -> ModelResponse: ...

    async def generate(
        self, request: GenerationRequest, cancel: CancellationToken | None = None
    ) -> ModelResponse:
        policy = self.config.retry
        started = utcnow()
        t0 = time.perf_counter()
        attempt = 0
        last: ProviderError | None = None
        while True:
            attempt += 1
            if cancel is not None and cancel.cancelled:
                last = ProviderError(FailureCategory.CANCELLED, "cancelled before the request was sent")
                break
            try:
                call_t0 = time.perf_counter()
                response = await asyncio.wait_for(self._call(request), timeout=self.config.timeout_s)
                if response.timing.latency_ms is None:
                    response.timing.latency_ms = (time.perf_counter() - call_t0) * 1000
                response.timing.started_at = started
                response.attempts = attempt
                response.provider = self.name
                response.model_id = response.model_id or self.config.model_id
                self._fill_usage(request, response)
                return response
            except TimeoutError:
                last = ProviderError(
                    FailureCategory.TIMEOUT,
                    f"request exceeded timeout of {self.config.timeout_s}s",
                    retryable=True,
                )
            except ProviderError as exc:
                last = exc
            except CancelledError:
                last = ProviderError(FailureCategory.CANCELLED, "cancelled")
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # adapter bug or malformed payload - never crash the run
                last = ProviderError(FailureCategory.PROVIDER_ERROR, f"{type(exc).__name__}: {exc}")

            if not last.retryable or attempt > policy.max_retries:
                break
            delay = backoff_delay(
                attempt,
                base=policy.base_delay_s,
                cap=policy.max_delay_s,
                jitter=policy.jitter,
                retry_after=last.retry_after_s,
                rng=self._rng,
            )
            try:
                await self._cancellable_sleep(delay, cancel)
            except CancelledError:
                last = ProviderError(FailureCategory.CANCELLED, "cancelled while waiting to retry")
                break

        assert last is not None
        return ModelResponse(
            error=last.to_detail(),
            timing=Timing(started_at=started, latency_ms=(time.perf_counter() - t0) * 1000),
            attempts=attempt,
            provider=self.name,
            model_id=self.config.model_id,
            finish_reason="error",
        )

    async def _cancellable_sleep(self, delay: float, cancel: CancellationToken | None) -> None:
        if cancel is None:
            await self._sleep(delay)
            return
        remaining = delay
        while remaining > 0:
            cancel.raise_if_cancelled()
            step = min(0.25, remaining)
            await self._sleep(step)
            remaining -= step
        cancel.raise_if_cancelled()

    def _fill_usage(self, request: GenerationRequest, response: ModelResponse) -> None:
        usage = response.usage
        if usage.input_tokens is None or usage.output_tokens is None:
            response.usage = TokenUsage(
                input_tokens=usage.input_tokens
                if usage.input_tokens is not None
                else estimate_tokens("\n".join(m.content for m in request.messages)),
                output_tokens=usage.output_tokens
                if usage.output_tokens is not None
                else estimate_tokens(response.output_text),
                estimated=True,
            )

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
