"""The mock server speaks real HTTP/SSE on an ephemeral loopback port."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx
import pytest

from eval_engine.inference import MockLLMServer, MockServerConfig, parse_prometheus

CLIENT = httpx.Client()  # shared: constructing a client per request costs ~30 ms of TLS setup


@pytest.fixture()
def server() -> Iterator[MockLLMServer]:
    with MockLLMServer(MockServerConfig(ttft_ms=5, per_token_delay_ms=1, max_concurrency=2)) as srv:
        yield srv


def chat(server: MockLLMServer, **body: object) -> httpx.Response:
    payload = {"model": "m", "messages": [{"role": "user", "content": "x" * 40}], **body}
    return CLIENT.post(f"{server.base_url}/chat/completions", json=payload, timeout=10)


def test_binds_ephemeral_loopback_port(server: MockLLMServer) -> None:
    assert server.host == "127.0.0.1" and server.port > 0
    health = httpx.get(f"http://127.0.0.1:{server.port}/health").json()
    assert health == {"status": "ok", "mock": True}
    models = httpx.get(f"{server.base_url}/models").json()
    assert models["data"][0]["owned_by"] == "mock"
    cfg = httpx.get(f"http://127.0.0.1:{server.port}/mock/config").json()
    assert cfg["mock"] is True and cfg["config"]["max_concurrency"] == 2
    assert httpx.get(f"http://127.0.0.1:{server.port}/nope").status_code == 404


def test_non_streaming_completion_and_usage(server: MockLLMServer) -> None:
    resp = chat(server, max_tokens=5)
    assert resp.status_code == 200 and resp.headers["x-mock-llm"] == "true"
    data = resp.json()
    assert data["system_fingerprint"] == "mock"
    assert data["choices"][0]["finish_reason"] == "length"
    assert len(data["choices"][0]["message"]["content"]) == 5 * 4  # 4 characters per token
    assert data["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    default = chat(server).json()
    assert default["usage"]["completion_tokens"] == 16 and default["choices"][0]["finish_reason"] == "stop"


def test_sse_stream_protocol(server: MockLLMServer) -> None:
    events = []
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with httpx.stream("POST", f"{server.base_url}/chat/completions", json=payload, timeout=10) as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(line[6:])
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    content = [c["choices"][0]["delta"]["content"] for c in chunks[1:4]]
    assert content == ["t00 ", "t01 ", "t02 "]
    assert chunks[4]["choices"][0]["finish_reason"] == "length"
    assert chunks[5]["choices"] == [] and chunks[5]["usage"]["completion_tokens"] == 3


def test_stream_without_usage_request_has_no_usage_chunk(server: MockLLMServer) -> None:
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True}
    text = httpx.post(f"{server.base_url}/chat/completions", json=payload, timeout=10).text
    assert '"usage"' not in text and text.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b'{"messages": []}',
        b'{"messages": [{"role":"user","content":"x"}], "max_tokens": 0}',
        b"{}",
    ],
)
def test_bad_requests_are_400(server: MockLLMServer, body: bytes) -> None:
    resp = httpx.post(
        f"{server.base_url}/chat/completions", content=body, headers={"content-type": "application/json"}
    )
    assert resp.status_code == 400 and resp.json()["error"]["type"] == "invalid_request_error"


def test_metrics_endpoint(server: MockLLMServer) -> None:
    chat(server, max_tokens=1)
    resp = httpx.get(server.metrics_url)
    assert "MOCK" in resp.text
    metrics = parse_prometheus(resp.text)
    assert metrics["mock_llm_info"] == 1.0
    assert metrics["vllm:num_requests_waiting"] == 0.0 and metrics["vllm:num_requests_running"] == 0.0
    assert metrics["mock_llm_max_requests_running"] == 1.0
    assert metrics["mock_llm_requests_total"] == 1.0


def test_seeded_error_injection_is_reproducible() -> None:
    def statuses(seed: int) -> list[int]:
        with MockLLMServer(
            MockServerConfig(ttft_ms=0, per_token_delay_ms=0, error_rate=0.4, seed=seed)
        ) as srv:
            return [chat(srv, max_tokens=1).status_code for _ in range(30)]

    first, second = statuses(11), statuses(11)
    assert first == second
    assert 500 in first and 200 in first
    assert statuses(12) != first


def test_no_usage_mode() -> None:
    with MockLLMServer(MockServerConfig(ttft_ms=0, per_token_delay_ms=0, report_usage=False)) as srv:
        assert "usage" not in chat(srv, max_tokens=2).json()


def test_stop_releases_the_port() -> None:
    srv = MockLLMServer().start()
    url = f"http://127.0.0.1:{srv.port}/health"
    assert httpx.get(url).status_code == 200
    srv.stop()
    with pytest.raises(httpx.HTTPError):
        httpx.get(url, timeout=1)
