"""Shared HTTP plumbing for remote providers."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from eval_engine.core.types import FailureCategory, ModelConfig
from eval_engine.providers.base import ModelProvider, ProviderError
from eval_engine.providers.redaction import redact


def _retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            try:
                return max(0.0, float(ms) / 1000)
            except ValueError:
                return None
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None  # HTTP-date form: fall back to computed backoff


def error_from_status(status: int, body: str, headers: httpx.Headers) -> ProviderError:
    message = f"HTTP {status}: {redact(body)[:500]}"
    code = None
    try:
        parsed = json.loads(body)
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("type") or "") or None
            if err.get("message"):
                message = f"HTTP {status}: {redact(str(err['message']))[:500]}"
    except (ValueError, AttributeError):
        pass
    if status in (401, 403):
        return ProviderError(FailureCategory.AUTH, message, status_code=status, provider_code=code)
    if status == 429:
        return ProviderError(
            FailureCategory.RATE_LIMITED,
            message,
            status_code=status,
            retryable=True,
            retry_after_s=_retry_after(headers),
            provider_code=code,
        )
    if status in (408, 409, 425) or status >= 500:
        return ProviderError(
            FailureCategory.TIMEOUT if status == 408 else FailureCategory.PROVIDER_ERROR,
            message,
            status_code=status,
            retryable=True,
            retry_after_s=_retry_after(headers),
            provider_code=code,
        )
    return ProviderError(FailureCategory.INVALID_REQUEST, message, status_code=status, provider_code=code)


class HTTPProvider(ModelProvider):
    """Base class for providers reached over HTTP."""

    def __init__(
        self, config: ModelConfig, *, transport: httpx.AsyncBaseTransport | None = None, **kw: Any
    ) -> None:
        super().__init__(config, **kw)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self.config.timeout_s, connect=min(10.0, self.config.timeout_s)),
                trust_env=self._transport is None,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> httpx.Response:
        try:
            resp = await self.client().post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(FailureCategory.TIMEOUT, f"timeout: {exc}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                FailureCategory.PROVIDER_ERROR, f"connection error: {type(exc).__name__}: {exc}", retryable=True
            ) from exc
        if resp.status_code >= 400:
            raise error_from_status(resp.status_code, resp.text, resp.headers)
        return resp

    async def stream_lines(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> AsyncIterator[tuple[httpx.Response, str]]:
        """POST and yield ``(response, line)`` for every non-empty line of the streamed body."""
        try:
            async with self.client().stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise error_from_status(resp.status_code, body, resp.headers)
                async for line in resp.aiter_lines():
                    if line.strip():
                        yield resp, line
        except httpx.TimeoutException as exc:
            raise ProviderError(FailureCategory.TIMEOUT, f"timeout: {exc}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                FailureCategory.PROVIDER_ERROR, f"connection error: {type(exc).__name__}: {exc}", retryable=True
            ) from exc


def parse_json_object(text: str) -> Any | None:
    """Best-effort extraction of a JSON value from model output (handles ```json fences)."""
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    try:
        return json.loads(candidate)
    except ValueError:
        pass
    start = min((i for i in (candidate.find("{"), candidate.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(candidate[start:])
        return value
    except ValueError:
        return None
