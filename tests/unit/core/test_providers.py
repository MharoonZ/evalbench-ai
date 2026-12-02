"""Provider adapters: request construction, response normalization, retries, timeouts, cancellation."""

from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import (
    ChatMessage,
    FailureCategory,
    GenerationRequest,
    ModelConfig,
    Pricing,
    RetryPolicy,
    ToolSpec,
)
from eval_engine.providers import backoff_delay, create_provider, list_providers, redact
from eval_engine.providers.registry import UnknownProviderError

ENV = {"OPENAI_API_KEY": "sk-test-openai-000000000000", "ANTHROPIC_API_KEY": "sk-ant-test-0000000000", "GEMINI_API_KEY": "AIzaTESTKEY0000000000000000"}


def cfg(provider: str, model_id: str = "m", **kw) -> ModelConfig:
    kw.setdefault("retry", RetryPolicy(max_retries=2, base_delay_s=0.01, max_delay_s=0.05))
    return ModelConfig(name="test", provider=provider, model_id=model_id, **kw)


def run(provider, prompt="hello", **kw):
    async def go():
        try:
            return await provider.generate(GenerationRequest.from_prompt(prompt, **kw))
        finally:
            await provider.aclose()

    return asyncio.run(go())


def transport(handler):
    return httpx.MockTransport(handler)


async def no_sleep(_: float) -> None:
    return None


# ------------------------------------------------------------------ registry / capabilities / validation


def test_all_required_providers_are_registered():
    assert set(list_providers()) >= {"openai", "anthropic", "gemini", "openai_compatible", "ollama", "huggingface_local", "vllm", "mock"}
    with pytest.raises(UnknownProviderError):
        create_provider(cfg("nope"))


def test_capability_detection_differs_per_provider_and_model():
    caps = list_providers()
    assert caps["mock"].is_mock and not caps["openai"].is_mock
    assert caps["anthropic"].supports_seed is False and caps["openai"].supports_seed is True
    anthropic = create_provider(cfg("anthropic", "claude-opus-5-5"), env=ENV)
    legacy = create_provider(cfg("anthropic", "claude-haiku-4-5"), env=ENV)
    assert anthropic.capabilities().supports_temperature is False
    assert legacy.capabilities().supports_temperature is True
    assert create_provider(cfg("openai", "o3-mini"), env=ENV).capabilities().supports_temperature is False
    assert create_provider(cfg("openai", "gpt-4o"), env=ENV).capabilities().supports_temperature is True


def test_validation_reports_errors_and_warnings():
    issues = {i.field: i for i in create_provider(cfg("openai"), env={}).validate()}
    assert issues["api_key_env"].level == "error" and "OPENAI_API_KEY" in issues["api_key_env"].message
    issues = {i.field: i for i in create_provider(cfg("anthropic", "claude-opus-5-5", temperature=0.7, seed=3), env=ENV).validate()}
    assert issues["temperature"].level == "warning" and issues["seed"].level == "warning"
    issues = {i.field: i for i in create_provider(cfg("gemini", streaming=True), env=ENV).validate()}
    assert issues["streaming"].level == "error"
    issues = {i.field: i for i in create_provider(cfg("openai_compatible"), env={}).validate()}
    assert issues["base_url"].level == "error"
    issues = {i.field: i for i in create_provider(cfg("mock", context_window=100, max_output_tokens=500)).validate()}
    assert issues["max_output_tokens"].level == "error"
    assert create_provider(cfg("mock")).validate() == []


def test_api_key_env_must_be_a_name_not_a_secret():
    with pytest.raises(ValueError, match="NAME"):
        cfg("openai", api_key_env="sk-live-abc123-secret-value")
    assert cfg("openai", api_key_env="MY_KEY").api_key_env == "MY_KEY"


# ------------------------------------------------------------------ OpenAI-compatible


def test_openai_request_and_response_normalization():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"x-request-id": "req_123"},
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o-2024",
                "choices": [{"message": {"content": "hi there", "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )

    provider = create_provider(cfg("openai", "gpt-4o", temperature=0.2, top_p=0.9, seed=5, system_prompt="be brief", max_output_tokens=77), env=ENV, transport=transport(handler))
    request = GenerationRequest.from_prompt("hello")
    request.tools = [ToolSpec(name="lookup", description="d")]
    response = asyncio.run(provider.generate(request))
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {ENV['OPENAI_API_KEY']}"
    body = seen["body"]
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert (body["temperature"], body["top_p"], body["seed"], body["max_completion_tokens"]) == (0.2, 0.9, 5, 77)
    assert body["tools"][0]["function"]["name"] == "lookup"
    assert response.ok and response.output_text == "hi there"
    assert (response.usage.input_tokens, response.usage.output_tokens, response.usage.estimated) == (11, 3, False)
    assert response.request_id == "req_123" and response.finish_reason == "tool_calls"
    assert response.tool_calls[0].name == "lookup" and response.tool_calls[0].arguments == {"q": "x"}
    assert response.timing.latency_ms is not None and response.attempts == 1


def test_openai_reasoning_models_do_not_receive_sampling_params():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    run(create_provider(cfg("openai", "o3-mini", temperature=0.9, top_p=0.5), env=ENV, transport=transport(handler)))
    assert "temperature" not in seen["body"] and "top_p" not in seen["body"]


def test_missing_usage_is_estimated_and_flagged():
    handler = lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "abcdefgh"}, "finish_reason": "stop"}]})  # noqa: E731
    response = run(create_provider(cfg("openai_compatible", base_url="http://local/v1"), transport=transport(handler)))
    assert response.usage.estimated is True and response.usage.output_tokens == 2


def test_openai_streaming_measures_time_to_first_token():
    chunks = [
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n',
        "data: [DONE]\n\n",
    ]
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content="".join(chunks).encode(), headers={"content-type": "text/event-stream"})

    response = run(create_provider(cfg("vllm", streaming=True, base_url="http://gpu:8000/v1"), transport=transport(handler)))
    assert seen["body"]["stream"] is True and seen["body"]["stream_options"] == {"include_usage": True}
    assert response.output_text == "Hello" and response.finish_reason == "stop"
    assert response.timing.ttft_ms is not None and response.timing.ttft_ms <= response.timing.latency_ms
    assert response.usage.output_tokens == 2 and response.usage.estimated is False


def test_structured_output_is_parsed():
    handler = lambda r: httpx.Response(200, json={"choices": [{"message": {"content": '```json\n{"a": 1}\n```'}, "finish_reason": "stop"}]})  # noqa: E731
    response = run(create_provider(cfg("openai", structured_output=True), env=ENV, transport=transport(handler)))
    assert response.structured_output == {"a": 1}


# ------------------------------------------------------------------ Anthropic / Gemini / Ollama


def test_anthropic_request_and_response_normalization():
    seen = {}

    def handler(request):
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            headers={"request-id": "req_abc"},
            json={
                "id": "msg_1",
                "model": "claude-opus-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "Answer"}, {"type": "tool_use", "id": "tu1", "name": "calc", "input": {"x": 1}}],
                "usage": {"input_tokens": 20, "output_tokens": 5, "cache_read_input_tokens": 7},
            },
        )

    provider = create_provider(cfg("anthropic", "claude-opus-5-5", temperature=0.5, system_prompt="sys", max_output_tokens=99), env=ENV, transport=transport(handler))
    response = run(provider, response_schema=None)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == ENV["ANTHROPIC_API_KEY"] and seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["system"] == "sys" and seen["body"]["max_tokens"] == 99
    assert "temperature" not in seen["body"], "current models reject sampling parameters"
    assert response.output_text == "Answer", "thinking blocks are not output text"
    assert response.usage.input_tokens == 27 and response.usage.output_tokens == 5
    assert response.tool_calls[0].name == "calc" and response.request_id == "req_abc"


def test_anthropic_legacy_model_gets_temperature_and_tool_results_are_grouped():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}})

    provider = create_provider(cfg("anthropic", "claude-haiku-4-5", temperature=0.3), env=ENV, transport=transport(handler))
    request = GenerationRequest(
        messages=[
            ChatMessage(role="user", content="go"),
            ChatMessage(role="assistant", content="", tool_calls=[{"id": "a", "name": "t1"}, {"id": "b", "name": "t2"}]),
            ChatMessage(role="tool", content="r1", tool_call_id="a"),
            ChatMessage(role="tool", content="r2", tool_call_id="b"),
        ],
        response_schema={"type": "object"},
    )
    asyncio.run(provider.generate(request))
    body = seen["body"]
    assert body["temperature"] == 0.3
    assert [b["type"] for b in body["messages"][1]["content"]] == ["tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in body["messages"][2]["content"]] == ["a", "b"], "all tool results travel in one user message"
    assert body["output_config"]["format"]["type"] == "json_schema"


def test_anthropic_refusal_is_a_content_filter_failure_not_an_empty_answer():
    handler = lambda r: httpx.Response(200, json={"content": [], "stop_reason": "refusal", "stop_details": {"category": "cyber"}})  # noqa: E731
    response = run(create_provider(cfg("anthropic", "claude-opus-5-5"), env=ENV, transport=transport(handler)))
    assert not response.ok and response.error.category == FailureCategory.CONTENT_FILTER and response.attempts == 1


def test_gemini_normalization_and_key_in_header():
    seen = {}

    def handler(request):
        seen["url"], seen["key"], seen["body"] = str(request.url), request.headers.get("x-goog-api-key"), json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Bonjour"}, {"functionCall": {"name": "f", "args": {"a": 1}}}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2},
            },
        )

    response = run(create_provider(cfg("gemini", "gemini-2.0-flash", seed=1, system_prompt="s"), env=ENV, transport=transport(handler)))
    assert seen["url"].endswith("/models/gemini-2.0-flash:generateContent") and "key=" not in seen["url"]
    assert seen["key"] == ENV["GEMINI_API_KEY"]
    assert seen["body"]["generationConfig"]["seed"] == 1 and seen["body"]["systemInstruction"]["parts"][0]["text"] == "s"
    assert response.output_text == "Bonjour" and response.finish_reason == "stop"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (9, 2) and response.tool_calls[0].arguments == {"a": 1}


def test_gemini_safety_block_is_content_filter():
    handler = lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})  # noqa: E731
    assert run(create_provider(cfg("gemini"), env=ENV, transport=transport(handler))).error.category == FailureCategory.CONTENT_FILTER


def test_ollama_normalization():
    seen = {}

    def handler(request):
        seen["url"], seen["body"] = str(request.url), json.loads(request.content)
        return httpx.Response(200, json={"model": "llama3", "message": {"content": "pong"}, "done": True, "done_reason": "stop", "prompt_eval_count": 6, "eval_count": 1})

    response = run(create_provider(cfg("ollama", "llama3", seed=4, context_window=2048), transport=transport(handler)))
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["body"]["options"] == {"num_predict": 512, "temperature": 0.0, "seed": 4, "num_ctx": 2048} and seen["body"]["stream"] is False
    assert response.output_text == "pong" and response.usage.input_tokens == 6 and response.usage.estimated is False


# ------------------------------------------------------------------ errors, retries, timeouts, cancellation


@pytest.mark.parametrize(
    ("status", "category", "attempts"),
    [(401, FailureCategory.AUTH, 1), (403, FailureCategory.AUTH, 1), (400, FailureCategory.INVALID_REQUEST, 1), (404, FailureCategory.INVALID_REQUEST, 1), (429, FailureCategory.RATE_LIMITED, 3), (500, FailureCategory.PROVIDER_ERROR, 3), (503, FailureCategory.PROVIDER_ERROR, 3)],
)
def test_http_errors_are_classified_and_only_retryable_ones_are_retried(status, category, attempts):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": {"message": "boom", "type": "some_error"}})

    response = run(create_provider(cfg("openai"), env=ENV, transport=transport(handler), sleep=no_sleep))
    assert not response.ok and response.error.category == category and response.error.status_code == status
    assert len(calls) == attempts == response.attempts
    assert response.error.provider_code == "some_error"


def test_retry_then_success_and_retry_after_is_honoured():
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, headers={"retry-after": "0.02"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    async def sleep(d):
        sleeps.append(d)

    response = run(create_provider(cfg("openai"), env=ENV, transport=transport(handler), sleep=sleep, rng=random.Random(0)))
    assert response.ok and response.attempts == 3 and len(calls) == 3
    assert len(sleeps) == 2 and all(0.02 <= s <= 0.05 for s in sleeps), "Retry-After is a lower bound, max_delay an upper bound"


def test_backoff_is_exponential_bounded_and_jittered():
    assert [backoff_delay(n, base=1, cap=10, jitter=False) for n in (1, 2, 3, 4, 5, 6)] == [1, 2, 4, 8, 10, 10]
    rng = random.Random(1)
    samples = [backoff_delay(3, base=1, cap=10, rng=rng) for _ in range(500)]
    assert 0 <= min(samples) < 0.5 and 3.5 < max(samples) <= 4.0, "full jitter is uniform in [0, base * 2^(n-1)]"
    assert backoff_delay(1, base=1, cap=10, jitter=False, retry_after=30) == 10
    assert backoff_delay(1, base=1, cap=10, jitter=False, retry_after=5) == 5


def test_request_timeout_is_enforced_and_reported():
    async def slow(request):
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={})

    provider = create_provider(cfg("openai", timeout_s=0.05, retry=RetryPolicy(max_retries=1, base_delay_s=0.0)), env=ENV, transport=transport(slow), sleep=no_sleep)
    response = run(provider)
    assert response.error.category == FailureCategory.TIMEOUT and response.attempts == 2


def test_connection_errors_are_retryable_provider_errors():
    def handler(request):
        raise httpx.ConnectError("refused")

    response = run(create_provider(cfg("ollama"), transport=transport(handler), sleep=no_sleep))
    assert response.error.category == FailureCategory.PROVIDER_ERROR and response.attempts == 3


def test_cancellation_before_and_during_backoff():
    token = CancellationToken()
    token.cancel()
    provider = create_provider(cfg("mock", "mock-strong"))
    response = asyncio.run(provider.generate(GenerationRequest.from_prompt("x"), token))
    assert response.error.category == FailureCategory.CANCELLED

    token2 = CancellationToken()
    calls = []

    def handler(request):
        calls.append(1)
        token2.cancel()  # cancel arrives while the provider is waiting to retry
        return httpx.Response(500, json={})

    p2 = create_provider(cfg("openai", retry=RetryPolicy(max_retries=5, base_delay_s=0.5, max_delay_s=1, jitter=False)), env=ENV, transport=transport(handler))
    r2 = asyncio.run(p2.generate(GenerationRequest.from_prompt("x"), token2))
    assert r2.error.category == FailureCategory.CANCELLED and len(calls) == 1


def test_secrets_never_appear_in_error_messages():
    key = ENV["OPENAI_API_KEY"]
    handler = lambda r: httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {key}"}})  # noqa: E731
    response = run(create_provider(cfg("openai"), env=ENV, transport=transport(handler)))
    assert key not in response.error.message and "[REDACTED]" in response.error.message


def test_redaction_patterns():
    text = "Authorization: Bearer abcdefghijklmnop1234 api_key=supersecretvalue sk-ant-abc123456789 hf_abcdefghijklmnopqrst AKIAABCDEFGHIJKLMNOP"
    out = redact(text)
    for secret in ("abcdefghijklmnop1234", "supersecretvalue", "sk-ant-abc123456789", "hf_abcdefghijklmnopqrst", "AKIAABCDEFGHIJKLMNOP"):
        assert secret not in out
    assert redact("nothing secret here") == "nothing secret here"
    assert redact("x", extra_secrets=["x"]) == "[REDACTED]"


# ------------------------------------------------------------------ mock provider


def test_mock_is_deterministic_and_seed_sensitive():
    def answers(seed):
        p = create_provider(cfg("mock", "mock-weak", seed=seed))
        return [asyncio.run(p.generate(GenerationRequest.from_prompt(f"q{i}", reference="42"))).output_text for i in range(30)]

    assert answers(1) == answers(1)
    assert answers(1) != answers(2)
    strong = create_provider(cfg("mock", "mock-strong", seed=1))
    correct = sum("42" in asyncio.run(strong.generate(GenerationRequest.from_prompt(f"q{i}", reference="42"))).output_text for i in range(200))
    assert 165 <= correct <= 195, "mock-strong is configured for ~90% accuracy"


def test_mock_reports_estimated_usage_cost_and_streaming_ttft():
    p = create_provider(cfg("mock", "mock-strong", streaming=True, pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0)))
    r = asyncio.run(p.generate(GenerationRequest.from_prompt("hello world", reference="x")))
    assert r.usage.estimated is True and r.timing.ttft_ms is not None and r.timing.ttft_ms < r.timing.latency_ms
    assert p.config.pricing.cost(1_000_000, 500_000) == 2.0
    assert Pricing().cost(10, 10) is None, "unknown pricing is not zero cost"


def test_mock_transient_errors_recover_and_hard_errors_do_not():
    transient = create_provider(cfg("mock", "m", extra={"transient_error_rate": 1.0}, retry=RetryPolicy(max_retries=2, base_delay_s=0)))
    r = asyncio.run(transient.generate(GenerationRequest.from_prompt("x", reference="y")))
    assert r.ok and r.attempts == 2
    hard = create_provider(cfg("mock", "m", extra={"hard_error_rate": 1.0}, retry=RetryPolicy(max_retries=1, base_delay_s=0)))
    r = asyncio.run(hard.generate(GenerationRequest.from_prompt("x", reference="y")))
    assert not r.ok and r.attempts == 2 and r.error.category == FailureCategory.PROVIDER_ERROR
