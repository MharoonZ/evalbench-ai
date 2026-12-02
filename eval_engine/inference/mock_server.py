"""Deterministic mock LLM server speaking the OpenAI chat-completions protocol.

Purpose: an offline, CPU-only target with *known* timing behaviour so the load generator and its
statistics can be validated and demonstrated without a model or an API key. It is a synthetic server:
numbers measured against it are genuine measurements of this program and say nothing about any real
model. Everything it emits is labelled (``x-mock-llm: true`` header, ``mock_llm_info`` metric,
``system_fingerprint: "mock"``).

It is a plain ASGI application (no web framework, so ``eval_engine`` stays framework-free) served by
uvicorn. Behaviour:

* A bounded worker pool (``max_concurrency``): requests beyond it wait in a FIFO queue, so queueing is
  real and observable on ``/metrics`` (``vllm:num_requests_waiting`` / ``vllm:num_requests_running``, the
  gauge names vLLM uses, so the client-side parser is exercised unchanged).
* ``ttft_ms`` before the first token, ``per_token_delay_ms`` between tokens, both multiplied by
  ``1 + slowdown_per_active * (running - 1)`` to model contention between concurrent generations.
* Seeded fault injection: the i-th request received draws the i-th number of a seeded generator, so the
  number of injected errors/hangs among the first N requests is reproducible.
* Token accounting uses the same 4-characters-per-token rule as the client heuristic and every generated
  token is exactly 4 characters, so ``usage`` is exact with respect to that rule.

Run standalone with ``python -m eval_engine.inference.mock_server --port 18100``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import socket
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

from eval_engine.inference.tokens import estimate_tokens
from eval_engine.inference.types import MockServerConfig

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]

MOCK_HEADER = (b"x-mock-llm", b"true")
MAX_BODY_BYTES = 8 * 1024 * 1024


def token_text(i: int) -> str:
    """The i-th generated token: always 4 characters, so 4-chars-per-token counting is exact."""
    return f"t{i % 100:02d} "


class MockLLMApp:
    """ASGI application. One instance holds the queue state for one server."""

    def __init__(self, config: MockServerConfig | None = None) -> None:
        self.config = config or MockServerConfig()
        self._rng = random.Random(self.config.seed)
        self._sem: asyncio.Semaphore | None = None
        self.waiting = 0
        self.running = 0
        self.max_waiting = 0
        self.max_running = 0
        self.received = 0
        self.outcomes: dict[str, int] = {"ok": 0, "error": 0, "hang": 0, "disconnected": 0, "bad_request": 0}

    # ------------------------------------------------------------------ ASGI plumbing
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        path, method = scope["path"].rstrip("/") or "/", scope["method"]
        if method == "GET" and path == "/metrics":
            await self._text(send, 200, self.metrics_text(), "text/plain; version=0.0.4")
        elif method == "GET" and path in ("/health", "/"):
            await self._json(send, 200, {"status": "ok", "mock": True})
        elif method == "GET" and path == "/mock/config":
            await self._json(send, 200, {"mock": True, "config": self.config.model_dump()})
        elif method == "GET" and path in ("/v1/models", "/models"):
            await self._json(
                send,
                200,
                {
                    "object": "list",
                    "data": [{"id": self.config.model_name, "object": "model", "owned_by": "mock"}],
                },
            )
        elif method == "POST" and path in ("/v1/chat/completions", "/chat/completions"):
            await self._chat(receive, send)
        else:
            await self._json(
                send, 404, {"error": {"message": f"no route {method} {path}", "type": "not_found"}}
            )

    @staticmethod
    async def _start(
        send: Send, status: int, content_type: str, extra: list[tuple[bytes, bytes]] | None = None
    ) -> None:
        headers = [(b"content-type", content_type.encode()), MOCK_HEADER, *(extra or [])]
        await send({"type": "http.response.start", "status": status, "headers": headers})

    async def _text(self, send: Send, status: int, text: str, content_type: str) -> None:
        body = text.encode()
        await self._start(send, status, content_type, [(b"content-length", str(len(body)).encode())])
        await send({"type": "http.response.body", "body": body})

    async def _json(self, send: Send, status: int, payload: dict[str, Any]) -> None:
        await self._text(send, status, json.dumps(payload), "application/json")

    def metrics_text(self) -> str:
        label = f'{{model_name="{self.config.model_name}"}}'
        lines = [
            "# HELP mock_llm_info Synthetic mock LLM server (not a real model).",
            "# TYPE mock_llm_info gauge",
            "mock_llm_info 1",
            "# HELP vllm:num_requests_waiting Requests waiting for a worker (MOCK server, vLLM-compatible name).",
            "# TYPE vllm:num_requests_waiting gauge",
            f"vllm:num_requests_waiting{label} {float(self.waiting)}",
            "# HELP vllm:num_requests_running Requests being generated (MOCK server, vLLM-compatible name).",
            "# TYPE vllm:num_requests_running gauge",
            f"vllm:num_requests_running{label} {float(self.running)}",
            "# TYPE mock_llm_max_requests_waiting gauge",
            f"mock_llm_max_requests_waiting {float(self.max_waiting)}",
            "# TYPE mock_llm_max_requests_running gauge",
            f"mock_llm_max_requests_running {float(self.max_running)}",
            "# TYPE mock_llm_requests_total counter",
            *(f'mock_llm_requests_total{{outcome="{k}"}} {float(v)}' for k, v in self.outcomes.items()),
        ]
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ chat completions
    async def _chat(self, receive: Receive, send: Send) -> None:
        body = b""
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            if len(body) > MAX_BODY_BYTES:
                self.outcomes["bad_request"] += 1
                await self._json(
                    send,
                    413,
                    {"error": {"message": "request body too large", "type": "invalid_request_error"}},
                )
                return
            if not message.get("more_body"):
                break
        try:
            payload = json.loads(body or b"{}")
            messages = payload["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
            prompt_tokens = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
            limit = payload.get("max_tokens", payload.get("max_completion_tokens"))
            n_tokens = self.config.default_output_tokens if limit is None else int(limit)
            if n_tokens < 1:
                raise ValueError("max_tokens must be >= 1")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.outcomes["bad_request"] += 1
            await self._json(
                send, 400, {"error": {"message": f"invalid request: {exc}", "type": "invalid_request_error"}}
            )
            return

        self.received += 1
        draw = self._rng.random()  # exactly one draw per accepted request keeps injection reproducible
        work = asyncio.ensure_future(
            self._respond(send, payload, prompt_tokens, n_tokens, limit is not None, draw)
        )
        watch = asyncio.ensure_future(self._wait_disconnect(receive))
        try:
            await asyncio.wait({work, watch}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not work.done():  # client went away (e.g. its timeout fired): free the worker slot
                self.outcomes["disconnected"] += 1
                work.cancel()
            watch.cancel()
            await asyncio.gather(work, watch, return_exceptions=True)

    @staticmethod
    async def _wait_disconnect(receive: Receive) -> None:
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return

    async def _sleep(self, base_ms: float) -> None:
        factor = 1.0 + self.config.slowdown_per_active * max(0, self.running - 1)
        await asyncio.sleep(base_ms * factor / 1000.0)

    async def _respond(
        self,
        send: Send,
        payload: dict[str, Any],
        prompt_tokens: int,
        n_tokens: int,
        limited: bool,
        draw: float,
    ) -> None:
        cfg = self.config
        if draw < cfg.error_rate:
            self.outcomes["error"] += 1
            await self._json(
                send, 500, {"error": {"message": "injected mock failure", "type": "mock_injected_error"}}
            )
            return
        if draw < cfg.error_rate + cfg.timeout_rate:
            self.outcomes["hang"] += 1
            await asyncio.sleep(cfg.hang_s)
            await self._json(
                send,
                504,
                {"error": {"message": "injected mock hang elapsed", "type": "mock_injected_timeout"}},
            )
            return

        if self._sem is None:
            self._sem = asyncio.Semaphore(cfg.max_concurrency)
        if self._sem.locked():  # only requests that actually have to wait count as queued
            self.waiting += 1
            self.max_waiting = max(self.max_waiting, self.waiting)
            try:
                await self._sem.acquire()
            finally:
                self.waiting -= 1
        else:
            await self._sem.acquire()
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if payload.get("stream"):
                await self._stream(send, payload, prompt_tokens, n_tokens, limited)
            else:
                await self._sleep(cfg.ttft_ms)
                for _ in range(n_tokens - 1):
                    await self._sleep(cfg.per_token_delay_ms)
                await self._json(send, 200, self._completion(payload, prompt_tokens, n_tokens, limited))
            self.outcomes["ok"] += 1
        finally:
            self.running -= 1
            self._sem.release()

    def _usage(self, prompt_tokens: int, n_tokens: int) -> dict[str, int]:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_tokens,
            "total_tokens": prompt_tokens + n_tokens,
        }

    def _base(self, payload: dict[str, Any], obj: str) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-mock-{self.received}",
            "object": obj,
            "created": int(time.time()),
            "model": str(payload.get("model") or self.config.model_name),
            "system_fingerprint": "mock",
        }

    def _completion(
        self, payload: dict[str, Any], prompt_tokens: int, n_tokens: int, limited: bool
    ) -> dict[str, Any]:
        out = self._base(payload, "chat.completion")
        text = "".join(token_text(i) for i in range(n_tokens))
        out["choices"] = [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length" if limited else "stop",
            }
        ]
        if self.config.report_usage:
            out["usage"] = self._usage(prompt_tokens, n_tokens)
        return out

    async def _stream(
        self, send: Send, payload: dict[str, Any], prompt_tokens: int, n_tokens: int, limited: bool
    ) -> None:
        cfg = self.config
        base = self._base(payload, "chat.completion.chunk")

        async def event(data: dict[str, Any] | str) -> None:
            text = data if isinstance(data, str) else json.dumps({**base, **data})
            await send(
                {"type": "http.response.body", "body": f"data: {text}\n\n".encode(), "more_body": True}
            )

        await self._start(send, 200, "text/event-stream", [(b"cache-control", b"no-cache")])
        await event(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
        )
        for i in range(n_tokens):
            await self._sleep(cfg.ttft_ms if i == 0 else cfg.per_token_delay_ms)
            await event(
                {"choices": [{"index": 0, "delta": {"content": token_text(i)}, "finish_reason": None}]}
            )
        await event(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length" if limited else "stop"}]}
        )
        wants_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        if wants_usage and cfg.report_usage:
            await event({"choices": [], "usage": self._usage(prompt_tokens, n_tokens)})
        await event("[DONE]")
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class MockLLMServer:
    """Runs :class:`MockLLMApp` under uvicorn on a background thread.

    ``port=0`` binds an ephemeral port on ``host`` (default loopback), which is what tests and the API
    job use. Usable as a context manager from synchronous or asynchronous code.
    """

    def __init__(
        self, config: MockServerConfig | None = None, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        self.app = MockLLMApp(config)
        self.host, self.port = host, port
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None

    @property
    def config(self) -> MockServerConfig:
        return self.app.config

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def metrics_url(self) -> str:
        return f"http://{self.host}:{self.port}/metrics"

    def start(self, timeout_s: float = 10.0) -> MockLLMServer:
        import uvicorn

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        self.port = sock.getsockname()[1]
        self._sock = sock
        config = uvicorn.Config(
            self.app, log_level="warning", access_log=False, lifespan="off", timeout_keep_alive=5
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # not the main thread
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [sock]}, name="mock-llm", daemon=True
        )
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                self.stop()
                raise RuntimeError("mock LLM server failed to start")
            time.sleep(0.005)
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():  # connections still draining: do not wait for them
                self._server.force_exit = True
                self._thread.join(timeout=5)
        if self._sock is not None:
            self._sock.close()
        self._server = self._thread = self._sock = None

    def __enter__(self) -> MockLLMServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


def _env(name: str, default: Any) -> Any:
    return os.environ.get(f"MOCK_LLM_{name}", default)


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``python -m eval_engine.inference.mock_server`` / ``scripts/mock_llm_server.py``.

    Every option can also be set through a ``MOCK_LLM_<OPTION>`` environment variable (docker-compose).
    """
    defaults = MockServerConfig()
    p = argparse.ArgumentParser(
        description="Deterministic mock LLM server (OpenAI chat completions, SSE). Synthetic target."
    )
    p.add_argument("--host", default=_env("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(_env("PORT", 18100)))
    p.add_argument("--ttft-ms", type=float, default=float(_env("TTFT_MS", defaults.ttft_ms)))
    p.add_argument(
        "--per-token-delay-ms",
        type=float,
        default=float(_env("PER_TOKEN_DELAY_MS", defaults.per_token_delay_ms)),
    )
    p.add_argument(
        "--max-concurrency", type=int, default=int(_env("MAX_CONCURRENCY", defaults.max_concurrency))
    )
    p.add_argument(
        "--slowdown-per-active",
        type=float,
        default=float(_env("SLOWDOWN_PER_ACTIVE", defaults.slowdown_per_active)),
    )
    p.add_argument(
        "--default-output-tokens",
        type=int,
        default=int(_env("DEFAULT_OUTPUT_TOKENS", defaults.default_output_tokens)),
    )
    p.add_argument("--error-rate", type=float, default=float(_env("ERROR_RATE", defaults.error_rate)))
    p.add_argument("--timeout-rate", type=float, default=float(_env("TIMEOUT_RATE", defaults.timeout_rate)))
    p.add_argument("--hang-s", type=float, default=float(_env("HANG_S", defaults.hang_s)))
    p.add_argument("--seed", type=int, default=int(_env("SEED", defaults.seed)))
    p.add_argument(
        "--no-usage", action="store_true", help="Do not report token usage (forces client-side counting)"
    )
    args = p.parse_args(argv)
    config = MockServerConfig(
        ttft_ms=args.ttft_ms,
        per_token_delay_ms=args.per_token_delay_ms,
        max_concurrency=args.max_concurrency,
        slowdown_per_active=args.slowdown_per_active,
        default_output_tokens=args.default_output_tokens,
        error_rate=args.error_rate,
        timeout_rate=args.timeout_rate,
        hang_s=args.hang_s,
        seed=args.seed,
        report_usage=not args.no_usage,
    )
    serve(config, args.host, args.port)


def serve(config: MockServerConfig, host: str, port: int) -> None:
    """Serve in the foreground until interrupted."""
    import uvicorn

    print(
        f"mock LLM server (synthetic target) listening on http://{host}:{port}/v1  config={config.model_dump()}",
        flush=True,
    )
    uvicorn.run(
        MockLLMApp(config), host=host, port=port, log_level="warning", access_log=False, lifespan="off"
    )


if __name__ == "__main__":
    main()
