"""Asynchronous load generator for OpenAI-compatible chat-completion endpoints.

Two arrival models:

* **closed loop** (``request_rate`` unset): ``concurrency`` virtual users each send a request, wait for
  the response and immediately send the next. Measures the maximum sustainable throughput at that
  concurrency; arrival rate adapts to the server, so latency excludes any waiting the *client* did.
* **open loop** (``request_rate`` set): requests have intended send times fixed in advance (constant or
  seeded Poisson). When the server slows down, arrivals keep coming, as real traffic would.

Coordinated omission: a naive open-loop client that waits for a free connection and starts its stopwatch
when it finally sends silently drops exactly the waiting time that users would experience. Here the
stopwatch for ``latency_ms`` and ``ttft_ms`` starts at the **intended** send time; the time spent waiting
for a concurrency slot is included and also reported separately as ``client_queue_ms``.
``service_latency_ms`` (from the actual send) is kept for comparison.

All clocks are ``time.perf_counter`` (monotonic). Timestamps are taken when the event loop observes an
event, so client-side scheduling delay under heavy concurrency is part of the measurement (as it would be
for any single-process client); see docs/inference-benchmarking.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import ModelConfig
from eval_engine.inference.gpu import GpuSampler, gpu_unavailable
from eval_engine.inference.stats import arrival_schedule, distribution, downsample, summarize
from eval_engine.inference.tokens import TokenCounter, make_counter, synthesize_prompt
from eval_engine.inference.types import (
    BenchmarkProgress,
    BenchmarkResult,
    BenchmarkStatus,
    DepthSample,
    GpuReport,
    LoadConfig,
    MockServerConfig,
    RequestRecord,
    RequestStatus,
    ServerQueueReport,
    ServerQueueSample,
    TokenSource,
)
from eval_engine.providers.redaction import redact

ProgressCallback = Callable[[BenchmarkProgress], None]

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "vllm": "http://localhost:8000/v1",
    "ollama": "http://localhost:11434",
}
DEFAULT_KEY_ENVS = {"openai": "OPENAI_API_KEY"}
#: Gauges that expose the number of requests waiting inside the server, by serving stack.
WAITING_METRICS = ("vllm:num_requests_waiting", "tgi_queue_size")
RUNNING_METRICS = ("vllm:num_requests_running",)
MAX_SERVER_SAMPLES = 2000
MAX_DEPTH_SAMPLES = 20_000
_METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)\s*(\d+)?$")


class EndpointConfigError(ValueError):
    """The model configuration cannot be used as a chat-completions endpoint."""


def chat_completions_url(model: ModelConfig) -> str:
    """Resolve the chat-completions URL. ``base_url`` includes the ``/v1`` prefix, as for the providers;
    Ollama's native base URL has none, so its OpenAI-compatible route lives under ``/v1``."""
    base = (model.base_url or DEFAULT_BASE_URLS.get(model.provider) or "").rstrip("/")
    if not base:
        raise EndpointConfigError(f"model '{model.name}' has no base_url")
    if base.endswith("/chat/completions"):
        return base
    if model.provider == "ollama" and not base.endswith("/v1"):
        base += "/v1"
    return f"{base}/chat/completions"


def default_metrics_url(chat_url: str) -> str:
    """Prometheus metrics live at the server root (``/metrics``) for vLLM, TGI and the mock."""
    parts = urlsplit(chat_url)
    return urlunsplit((parts.scheme, parts.netloc, "/metrics", "", ""))


def parse_prometheus(text: str) -> dict[str, float]:
    """Minimal Prometheus text parser: metric name -> sum over all label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + value
    return out


def build_payload(model: ModelConfig, load: LoadConfig, prompt: str) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if model.system_prompt:
        messages.append({"role": "system", "content": model.system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {"model": model.model_id, "messages": messages, "stream": load.stream}
    # OpenAI's hosted API renamed the limit; self-hosted OpenAI-compatible servers still expect max_tokens.
    payload["max_completion_tokens" if model.provider == "openai" else "max_tokens"] = load.output_tokens
    if model.temperature is not None:
        payload["temperature"] = model.temperature
    if model.top_p is not None:
        payload["top_p"] = model.top_p
    if model.seed is not None:
        payload["seed"] = model.seed
    if load.stream and load.include_usage:
        payload["stream_options"] = {"include_usage": True}
    payload.update(model.extra.get("request_overrides", {}))
    return payload


class _Run:
    """Mutable state of one benchmark execution."""

    def __init__(
        self,
        model: ModelConfig,
        load: LoadConfig,
        clients: list[httpx.AsyncClient],
        counter: TokenCounter,
        cancel: CancellationToken | None,
        progress: ProgressCallback | None,
        env: Mapping[str, str],
    ) -> None:
        self.model, self.load, self.counter = model, load, counter
        # LIFO free-list of single-connection clients: doubles as the in-flight limiter.
        self.clients: asyncio.LifoQueue[httpx.AsyncClient] = asyncio.LifoQueue()
        for c in clients:
            self.clients.put_nowait(c)
        self.cancel, self.progress = cancel, progress
        self.url = chat_completions_url(model)
        self.headers = {"content-type": "application/json"}
        key_env = model.api_key_env or DEFAULT_KEY_ENVS.get(model.provider)
        key = env.get(key_env) if key_env else None
        if key:
            self.headers["authorization"] = f"Bearer {key}"
        self._secrets = [key] if key else []
        self.records: list[RequestRecord] = []
        self.depth: list[DepthSample] = []
        self.in_flight = 0
        self.client_queued = 0
        self.cancelled = False
        self._fixed_prompt = (
            None if load.unique_prompts else synthesize_prompt(load.input_tokens, counter, seed=load.seed)
        )

    def prompt(self, key: int) -> str:
        if self._fixed_prompt is not None:
            return self._fixed_prompt
        return synthesize_prompt(self.load.input_tokens, self.counter, seed=self.load.seed, index=key)

    def is_cancelled(self) -> bool:
        if not self.cancelled and self.cancel is not None and self.cancel.cancelled:
            self.cancelled = True
        return self.cancelled

    # ---------------------------------------------------------------- one request
    async def send(
        self,
        client: httpx.AsyncClient,
        index: int,
        repetition: int,
        warmup: bool,
        t0: float,
        scheduled: float,
        prompt_key: int,
    ) -> RequestRecord:
        """Send one request and measure it. ``scheduled`` is the intended send time (perf_counter)."""
        prompt = self.prompt(prompt_key)
        body = json.dumps(build_payload(self.model, self.load, prompt)).encode()
        rec = RequestRecord(
            index=index,
            repetition=repetition,
            warmup=warmup,
            status=RequestStatus.ERROR,
            scheduled_s=scheduled - t0,
            streamed=self.load.stream,
        )
        sent = time.perf_counter()
        rec.sent_s = sent - t0
        rec.client_queue_ms = (sent - scheduled) * 1000.0
        first: float | None = None
        last_chunk: float | None = None
        text_parts: list[str] = []
        usage: dict[str, Any] | None = None
        self.in_flight += 1
        try:
            async with asyncio.timeout(self.load.timeout_s):
                if self.load.stream:
                    async with client.stream("POST", self.url, content=body, headers=self.headers) as resp:
                        rec.http_status = resp.status_code
                        if resp.status_code >= 400:
                            raise _HTTPFailure(
                                resp.status_code, (await resp.aread()).decode("utf-8", "replace")
                            )
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            choices = chunk.get("choices") or []
                            delta = (choices[0].get("delta") or {}) if choices else {}
                            piece = delta.get("content") or delta.get("reasoning_content") or ""
                            if piece:
                                now = time.perf_counter()
                                if first is None:
                                    first = now
                                elif last_chunk is not None:
                                    rec.inter_token_ms.append((now - last_chunk) * 1000.0)
                                last_chunk = now
                                rec.content_chunks += 1
                                text_parts.append(piece)
                else:
                    resp = await client.post(self.url, content=body, headers=self.headers)
                    rec.http_status = resp.status_code
                    if resp.status_code >= 400:
                        raise _HTTPFailure(resp.status_code, resp.text)
                    data_json = resp.json()
                    usage = data_json.get("usage")
                    choices = data_json.get("choices") or []
                    if choices:
                        text_parts.append(str((choices[0].get("message") or {}).get("content") or ""))
            done = time.perf_counter()
            rec.status = RequestStatus.OK
            rec.finished_s = done - t0
            rec.latency_ms = (done - scheduled) * 1000.0
            rec.service_latency_ms = (done - sent) * 1000.0
            if first is not None:
                rec.ttft_ms = (first - scheduled) * 1000.0
            self._account_tokens(rec, prompt, "".join(text_parts), usage)
            if first is not None and rec.output_tokens and rec.output_tokens > 1:
                rec.time_per_output_token_ms = (done - first) * 1000.0 / (rec.output_tokens - 1)
            rec.cost_usd = self.model.pricing.cost(rec.input_tokens, rec.output_tokens)
        except TimeoutError:
            rec.status = RequestStatus.TIMEOUT
            rec.error = f"no complete response within {self.load.timeout_s:g}s"
        except httpx.TimeoutException as exc:
            rec.status = RequestStatus.TIMEOUT
            rec.error = f"transport timeout ({type(exc).__name__})"
        except asyncio.CancelledError:
            rec.status = RequestStatus.CANCELLED
            rec.error = "cancelled while in flight"
            self._finish(rec, t0)
            raise
        except _HTTPFailure as exc:
            rec.error = redact(f"HTTP {exc.status}: {exc.body[:300]}", self._secrets)
        except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
            rec.error = redact(f"{type(exc).__name__}: {str(exc)[:300]}", self._secrets)
        self._finish(rec, t0)
        return rec

    def _finish(self, rec: RequestRecord, t0: float) -> None:
        self.in_flight -= 1
        if rec.finished_s is None:
            rec.finished_s = time.perf_counter() - t0
        self.records.append(rec)

    def _account_tokens(
        self, rec: RequestRecord, prompt: str, output: str, usage: dict[str, Any] | None
    ) -> None:
        """Provider usage wins; otherwise count client-side and label the source."""
        p, c = (usage or {}).get("prompt_tokens"), (usage or {}).get("completion_tokens")
        if isinstance(p, int) and isinstance(c, int):
            rec.input_tokens, rec.output_tokens, rec.token_source = p, c, TokenSource.PROVIDER
            return
        system = self.model.system_prompt or ""
        rec.input_tokens = self.counter.count(prompt) + (self.counter.count(system) if system else 0)
        rec.output_tokens = self.counter.count(output)
        rec.token_source = self.counter.source

    # ---------------------------------------------------------------- phases
    def _report(self, phase: str, repetition: int, completed: int, total: int, failed: int) -> None:
        if self.progress is not None:
            self.progress(
                BenchmarkProgress(
                    phase=phase, repetition=repetition, completed=completed, total=total, failed=failed
                )
            )

    async def closed_loop(
        self, n: int, concurrency: int, repetition: int, warmup: bool, key_offset: int
    ) -> tuple[float, float]:
        """``concurrency`` workers drain ``n`` requests. Returns (t0, measurement window in seconds)."""
        t0 = time.perf_counter()
        next_index = 0
        completed = failed = 0
        last_done = t0

        async def worker() -> None:
            nonlocal next_index, completed, failed, last_done
            client = self.clients.get_nowait()  # one connection per virtual user for the whole phase
            try:
                while next_index < n and not self.is_cancelled():
                    index = next_index
                    next_index += 1
                    now = time.perf_counter()
                    rec = await self.send(client, index, repetition, warmup, t0, now, key_offset + index)
                    completed += 1
                    failed += rec.status != RequestStatus.OK
                    last_done = time.perf_counter()
                    self._report("warmup" if warmup else "measure", repetition, completed, n, failed)
            finally:
                self.clients.put_nowait(client)

        await self._supervise(
            [asyncio.ensure_future(worker()) for _ in range(min(concurrency, n))],
            t0,
            repetition,
            sample=not warmup,
        )
        return t0, max(last_done - t0, 0.0)

    async def open_loop(self, n: int, repetition: int, key_offset: int) -> tuple[float, float]:
        """Fire requests at their intended times; the client free-list caps in-flight requests."""
        load = self.load
        assert load.request_rate is not None
        offsets = arrival_schedule(n, load.request_rate, load.arrival, load.seed + repetition)
        t0 = time.perf_counter()
        completed = failed = 0
        last_done = t0
        tasks: list[asyncio.Future[None]] = []

        async def one(index: int, scheduled: float) -> None:
            nonlocal completed, failed, last_done
            self.client_queued += 1
            try:
                client = await self.clients.get()
            finally:
                self.client_queued -= 1
            try:
                if self.is_cancelled():
                    return
                rec = await self.send(client, index, repetition, False, t0, scheduled, key_offset + index)
            finally:
                self.clients.put_nowait(client)
            completed += 1
            failed += rec.status != RequestStatus.OK
            last_done = time.perf_counter()
            self._report("measure", repetition, completed, n, failed)

        async def dispatcher() -> None:
            for index, offset in enumerate(offsets):
                delay = t0 + float(offset) - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                if self.is_cancelled():
                    return
                tasks.append(asyncio.ensure_future(one(index, t0 + float(offset))))

        dispatch = asyncio.ensure_future(dispatcher())
        await self._supervise([dispatch], t0, repetition, sample=True, dynamic=tasks)
        return t0, max(last_done - t0, 0.0)

    async def _supervise(
        self,
        tasks: list[asyncio.Future[None]],
        t0: float,
        repetition: int,
        *,
        sample: bool,
        dynamic: list[asyncio.Future[None]] | None = None,
    ) -> None:
        """Wait for the phase while sampling depth and watching for cancellation.

        On cancellation no new request is started and in-flight requests are aborted (recorded as
        ``cancelled``), so a cancelled benchmark stops within about one sampling interval.
        """
        interval = self.load.depth_sample_interval_s
        aborted = False
        while True:
            pending = [t for t in [*tasks, *(dynamic or [])] if not t.done()]
            if not pending and all(t.done() for t in tasks):
                break
            if sample and len(self.depth) < MAX_DEPTH_SAMPLES:
                self.depth.append(
                    DepthSample(
                        t_s=time.perf_counter() - t0,
                        repetition=repetition,
                        in_flight=self.in_flight,
                        client_queued=self.client_queued,
                    )
                )
            if self.is_cancelled() and not aborted:
                aborted = True
                for t in pending:
                    t.cancel()
            await asyncio.wait(pending, timeout=interval)
        for t in [*tasks, *(dynamic or [])]:
            if not t.cancelled() and t.exception() is not None:
                raise t.exception()  # type: ignore[misc]  # a bug in the generator, not a request failure


class _HTTPFailure(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body = status, body


class _ServerMetricsPoller:
    """Polls a Prometheus endpoint for the server-side queue depth, when the server exposes one."""

    def __init__(self, url: str, interval_s: float) -> None:
        self.url, self.interval_s = url, interval_s
        self.metric: str | None = None
        self.running_metric: str | None = None
        self.reason: str | None = None
        self.samples: list[ServerQueueSample] = []
        self._task: asyncio.Future[None] | None = None
        self._client: httpx.AsyncClient | None = None
        self._t0 = 0.0
        self.repetition = 0

    async def _read(self) -> dict[str, float] | None:
        assert self._client is not None
        try:
            resp = await self._client.get(self.url)
        except httpx.HTTPError as exc:
            self.reason = f"{self.url} is not reachable ({type(exc).__name__})"
            return None
        if resp.status_code != 200:
            self.reason = f"{self.url} returned HTTP {resp.status_code}"
            return None
        return parse_prometheus(resp.text)

    async def probe(self) -> bool:
        """One request before the run decides whether polling is worthwhile."""
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(3.0))
        metrics = await self._read()
        if metrics is not None:
            self.metric = next((m for m in WAITING_METRICS if m in metrics), None)
            self.running_metric = next((m for m in RUNNING_METRICS if m in metrics), None)
            if self.metric is None:
                self.reason = f"{self.url} exposes no known queue-depth gauge ({', '.join(WAITING_METRICS)})"
        if self.metric is None:
            await self._client.aclose()
            self._client = None
            return False
        return True

    def mark(self, t0: float, repetition: int) -> None:
        """Set the time origin of a repetition; polling starts with the first measured repetition so
        that a sample is taken right at its beginning (and none during warm-up)."""
        self._t0, self.repetition = t0, repetition
        if self._task is None:
            self._task = asyncio.ensure_future(self._loop())

    async def _loop(self) -> None:
        while True:
            metrics = await self._read()
            if (
                metrics is not None
                and self.metric in metrics
                and self._t0
                and len(self.samples) < MAX_SERVER_SAMPLES * 10
            ):
                running = metrics.get(self.running_metric) if self.running_metric else None
                self.samples.append(
                    ServerQueueSample(
                        t_s=time.perf_counter() - self._t0,
                        repetition=self.repetition,
                        waiting=metrics[self.metric],
                        running=running,
                    )
                )
            await asyncio.sleep(self.interval_s)

    async def stop(self) -> ServerQueueReport:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self._client is not None:
            await self._client.aclose()
        if self.metric is None:
            return ServerQueueReport(available=False, reason=self.reason, url=self.url)
        if not self.samples:
            return ServerQueueReport(
                available=False,
                reason="the run finished before a server metrics sample was taken",
                metric=self.metric,
                url=self.url,
            )
        return ServerQueueReport(
            available=True,
            metric=self.metric,
            url=self.url,
            waiting=distribution(s.waiting for s in self.samples),
            running=distribution(s.running for s in self.samples),
            samples=downsample(self.samples, MAX_SERVER_SAMPLES),
        )


async def run_benchmark(
    model: ModelConfig,
    load: LoadConfig,
    *,
    name: str = "inference-benchmark",
    is_mock_target: bool = False,
    mock: MockServerConfig | None = None,
    cancel: CancellationToken | None = None,
    progress: ProgressCallback | None = None,
    gpu_sampler: GpuSampler | None = None,
    env: Mapping[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> BenchmarkResult:
    """Run one benchmark (warm-up, then ``repetitions`` measured phases) and return all measurements.

    ``model`` supplies the endpoint (``base_url``, ``model_id``, ``api_key_env``, sampling parameters and
    pricing). ``is_mock_target`` must be True when the endpoint is the synthetic mock server so results
    are labelled. Raises :class:`EndpointConfigError` / :class:`TokenizerUnavailable` for unusable
    configuration; request failures never raise, they are recorded per request.
    """
    counter = make_counter(load.tokenizer_path)
    # One single-connection client per concurrency slot. A shared httpx pool re-scans every connection
    # for every queued request (quadratic in concurrency), which at high concurrency costs milliseconds
    # of client CPU per request and would be measured as latency. The TLS context is built once.
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    # The total deadline is enforced with asyncio.timeout; httpx only bounds connection establishment.
    timeout = httpx.Timeout(None, connect=min(load.timeout_s, 30.0))
    client_kwargs: dict[str, Any] = {"limits": limits, "timeout": timeout, "trust_env": False}
    if transport is not None:
        client_kwargs["transport"] = transport
    else:
        client_kwargs["verify"] = httpx.create_ssl_context()
    notes: list[str] = []
    async with contextlib.AsyncExitStack() as stack:
        clients = [
            await stack.enter_async_context(httpx.AsyncClient(**client_kwargs))
            for _ in range(load.concurrency)
        ]
        run = _Run(model, load, clients, counter, cancel, progress, env if env is not None else os.environ)

        poller: _ServerMetricsPoller | None = None
        server_report = ServerQueueReport(available=False, reason="collect_server_metrics is disabled")
        if load.collect_server_metrics:
            poller = _ServerMetricsPoller(
                load.metrics_url or default_metrics_url(run.url), load.server_metrics_interval_s
            )
            await poller.probe()

        gpu_report: GpuReport
        sampler = gpu_sampler
        if not load.gpu_monitoring:
            sampler, gpu_report = None, gpu_unavailable("gpu_monitoring is disabled")
        else:
            sampler = sampler or GpuSampler(load.gpu_sample_interval_s)
            if not sampler.start():
                gpu_report, sampler = gpu_unavailable(sampler.reason or "no GPU available"), None

        durations: list[float] = []
        try:
            if load.warmup_requests and not run.is_cancelled():
                # Warm-up prompts use negative keys so they never collide with measured prompts.
                await run.closed_loop(
                    load.warmup_requests,
                    min(load.concurrency, load.warmup_requests),
                    0,
                    True,
                    -load.warmup_requests - 1,
                )
            for rep in range(load.repetitions):
                if run.is_cancelled():
                    break
                if poller is not None and poller.metric is not None:
                    poller.mark(time.perf_counter(), rep)
                key_offset = rep * load.num_requests
                if load.mode == "open":
                    _, window = await run.open_loop(load.num_requests, rep, key_offset)
                else:
                    _, window = await run.closed_loop(
                        load.num_requests, load.concurrency, rep, False, key_offset
                    )
                durations.append(window)
        finally:
            if poller is not None:
                server_report = await poller.stop()
            if sampler is not None:
                gpu_report = sampler.stop()
                if gpu_report.available:
                    notes.append(
                        "GPU statistics describe the machine running the load generator; they reflect the model server only if it runs on the same host."
                    )

    records = sorted(run.records, key=lambda r: (not r.warmup, r.repetition, r.index))
    if is_mock_target:
        notes.append(
            "Target is the built-in mock LLM server: timings are genuine measurements of a synthetic server, not of a model."
        )
    if load.mode == "open":
        notes.append(
            "Open loop: latency and TTFT are measured from the intended send time (coordinated-omission aware)."
        )
    summary = summarize(
        records,
        load=load,
        durations_s=durations,
        is_mock_target=is_mock_target,
        depth_samples=run.depth,
        server_queue=server_report,
        gpu=gpu_report,
        pricing=model.pricing,
        notes=notes,
    )
    if summary.token_counts_estimated:
        summary.notes.append(
            "Token counts are ESTIMATED (4 characters per token): the server reported no usage and no local tokenizer was configured."
        )

    expected = load.num_requests * load.repetitions
    if run.cancelled:
        status, reason = (
            BenchmarkStatus.CANCELLED,
            f"cancelled after {summary.attempted} of {expected} measured requests",
        )
    elif summary.successful == 0:
        status = BenchmarkStatus.FAILED
        reason = "no request succeeded" + (f": {summary.error_samples[0]}" if summary.error_samples else "")
    elif summary.successful < summary.attempted:
        status, reason = (
            BenchmarkStatus.PARTIALLY_COMPLETED,
            f"{summary.attempted - summary.successful} of {summary.attempted} requests failed",
        )
    else:
        status, reason = BenchmarkStatus.COMPLETED, None
    return BenchmarkResult(
        name=name,
        status=status,
        status_reason=reason,
        is_mock_target=is_mock_target,
        target_url=run.url,
        model_id=model.model_id,
        load=load,
        mock=mock,
        summary=summary,
        requests=records,
        depth_samples=run.depth,
    )


def run_benchmark_sync(model: ModelConfig, load: LoadConfig, **kwargs: Any) -> BenchmarkResult:
    """Blocking wrapper for callers without an event loop (CLI, background jobs)."""
    return asyncio.run(run_benchmark(model, load, **kwargs))
