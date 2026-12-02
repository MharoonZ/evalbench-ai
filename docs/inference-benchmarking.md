# Inference performance benchmarking

This document defines exactly what the inference benchmark measures, how, and what it cannot tell you.
Code: `eval_engine/inference/` (engine), `apps/api/evalbench_api/{routers,services,tasks}/inference.py`
(API), `evalbench/cli/commands/inference.py` (CLI).

## 1. What is being tested

A **load generator** (asyncio + httpx) sends chat-completion requests to an HTTP endpoint that speaks the
OpenAI protocol (`POST {base_url}/chat/completions`, JSON or SSE streaming) and records client-side
timings. Supported targets:

| target | what it is | labelled as |
|---|---|---|
| `endpoint` / registered model | vLLM, Ollama's `/v1`, OpenAI, any OpenAI-compatible gateway | real measurement of that endpoint |
| `mock` | the built-in deterministic mock LLM server (section 9) | `is_mock_target: true`, "synthetic server" |

Only the *client-observable* behaviour of the endpoint is measured. The benchmark knows nothing about the
server's hardware, batching or model unless the server exposes it (section 6).

## 2. Load model: closed loop vs open loop

**Closed loop** (`request_rate` unset). `concurrency` virtual users each send a request, wait for the
complete response, then immediately send the next. The arrival rate adapts to the server: a slower server
receives fewer requests. This answers *"what is the maximum throughput at N concurrent clients, and what
latency do those clients see?"*. It does **not** show what happens when demand exceeds capacity, because
demand can never exceed capacity in a closed loop.

**Open loop** (`request_rate` set). Every request has an *intended send time* fixed before the run:

* `arrival: constant` – exactly `1/rate` apart;
* `arrival: poisson` – i.i.d. exponential gaps with mean `1/rate` from `numpy.random.default_rng(seed + repetition)`
  (a Poisson process, the usual model of independent users; it produces bursts).

Requests are fired at those times regardless of how the server is doing. `concurrency` is only a safety cap
on requests in flight; a request that is due while the cap is reached waits at the client.

### Coordinated omission

A naive client that hits the cap, waits, and starts its stopwatch when it finally sends, silently omits
exactly the delay that real users would experience (the load generator "coordinates" with the slow server).
Reported percentiles then look far better than reality. This engine therefore measures, in open-loop mode,
from the **intended** send time:

```
latency_ms          = t_finish        − t_intended
ttft_ms             = t_first_content − t_intended
client_queue_ms     = t_sent          − t_intended      (time spent waiting for a slot)
service_latency_ms  = t_finish        − t_sent          (what a naive client would have reported)
```

`latency_ms = client_queue_ms + service_latency_ms`. If `client_queue_ms` is not ≈ 0, the offered rate
exceeded what the endpoint served with `concurrency` connections; quote `latency_ms`, not
`service_latency_ms`. In closed-loop mode the intended time *is* the send time, so `client_queue_ms ≈ 0`
(tens of microseconds of scheduling) and the two latencies coincide. A unit test
(`test_open_loop_latency_includes_client_queueing`) demonstrates the difference against the mock server.

## 3. Request lifecycle and per-request measurements

All timestamps are `time.perf_counter()` (monotonic) taken in the event loop, relative to the start of the
repetition. Per request (`RequestRecord`, exported as CSV/JSONL):

| field | definition |
|---|---|
| `scheduled_s`, `sent_s`, `finished_s` | intended send, actual send, completion (seconds since repetition start) |
| `status` | `ok` \| `error` (HTTP ≥ 400, transport or protocol error) \| `timeout` \| `cancelled` |
| `latency_ms` | end-to-end: completion (last byte / `[DONE]`) minus intended send. Successful requests only |
| `ttft_ms` | time to first token, see section 4 |
| `inter_token_ms` (mean/max in the table) | gaps between consecutive *content chunks* of a stream |
| `time_per_output_token_ms` | `(t_finish − t_first_content) / (output_tokens − 1)`; streaming, ≥ 2 output tokens |
| `input_tokens`, `output_tokens`, `token_source` | see section 5 |
| `cost_usd` | `(input_tokens × input_per_mtok + output_tokens × output_per_mtok) / 1e6` from the model's pricing metadata |

A **timeout** is a request with no complete response within `timeout_s` of the actual send (enforced with
`asyncio.timeout`, covering connect, headers and the whole body). It has no latency: only a lower bound
is known. An **error** has no latency either. Neither is ever converted into a number.

**Inter-token latency caveat.** The gaps are between SSE *chunks* as they are read from the socket. A
server may put several tokens into one chunk, and TCP may deliver several chunks in one read (their gap is
then ≈ 0). Inter-chunk latency equals inter-token latency only when the server emits one token per chunk
and the network does not coalesce; `time_per_output_token_ms` (which divides by the token count) is robust
to both effects.

## 4. Time to first token (TTFT)

TTFT is the time from the (intended) send until the first SSE chunk whose `delta.content` (or
`delta.reasoning_content`) is non-empty is read. The initial role-only chunk does not count. It covers:
client queueing (open loop), connection setup when the connection is new, network, server-side queueing,
prompt processing and the first decoding step.

TTFT is **unavailable (`null`)** when:

* the request is not streamed (`stream: false`) – the whole body arrives at once and the first token cannot
  be separated from the rest; `ttft_unavailable_reason` says so;
* a streamed response contained no content chunk (e.g. an empty completion or a tool-call-only reply);
* the request failed or timed out.

It is never approximated from the total latency.

## 5. Token counts and their provenance

Every request carries `token_source`, and every summary carries `token_count_source`
(`provider` | `tokenizer` | `estimated` | `mixed`), `token_source_counts` and `token_counts_estimated`.

1. **`provider`** – the `usage` object of the response (`prompt_tokens`, `completion_tokens`). For streams
   the engine asks for it with `stream_options: {"include_usage": true}` (`include_usage: false` disables
   this for servers that reject the option). Authoritative; includes chat-template tokens.
2. **`tokenizer`** – if the server reported no usage and `tokenizer_path` points at a **local**
   `tokenizer.json` / tokenizer directory (never downloaded), prompt and output text are tokenized
   client-side. Exact for that tokenizer, but chat-template and special tokens added by the server are not
   included, so input counts are slightly low. CLI/SDK only: the API refuses `tokenizer_path` because it is
   a server-side filesystem path.
3. **`estimated`** – otherwise `ceil(characters / 4)`. An order-of-magnitude heuristic for English-like
   text; it can be off by 2× or more for code, non-Latin scripts or unusual tokenizers. Results are flagged
   (`token_counts_estimated: true`, a note in `summary.notes`, "ESTIMATED" in the CLI table), and costs
   derived from them carry `cost.estimated: true`.

**Prompt synthesis.** `input_tokens` is a target. Prompts are built deterministically from a small filler
vocabulary (seeded by `seed` and the request index; `unique_prompts: false` reuses one prompt, which lets
server-side prompt caches hit). With the heuristic counter the prompt is exactly `4 × input_tokens`
characters; with a local tokenizer it is trimmed at a word boundary to the largest length ≤ the target. The
*reported* input token count is still whatever the provider says, so compare `total_input_tokens /
successful` with the target when the difference matters.

## 6. Aggregate metrics (`BenchmarkSummary`)

Warm-up requests and cancelled requests are excluded from everything below.

| metric | definition |
|---|---|
| `attempted` | measured requests that ended as ok, error or timeout |
| `successful`, `errors`, `timeouts` | counts by status (`errors` excludes timeouts) |
| `error_rate` | `(errors + timeouts) / attempted` |
| `timeout_rate` | `timeouts / attempted` (a subset of `error_rate`) |
| `duration_s` | sum over repetitions of *(last completion − start of the repetition)* |
| `requests_per_second` | `successful / duration_s` (successful requests only) |
| `input_tokens_per_second`, `output_tokens_per_second` | tokens of successful requests `/ duration_s` – *system* throughput across all concurrent streams, not per-stream decoding speed (that is `1000 / time_per_output_token_ms`) |
| `latency_ms`, `service_latency_ms`, `client_queue_ms`, `ttft_ms`, `time_per_output_token_ms` | distributions over successful requests |
| `inter_token_ms` | distribution over all inter-chunk gaps of all successful requests (pooled) |
| `in_flight`, `client_queued` | distributions of the client-side depth samples (below) |
| `cost.mean_per_successful_request`, `cost.total` | from per-request `cost_usd`; `available: false` with a reason when the model has no pricing metadata. List-price estimate, not a bill |

A distribution is `n, mean, std (ddof=1), min, p50, p90, p95, p99, max`. Percentiles use NumPy's default
linear interpolation between order statistics (Hyndman–Fan type 7): for sorted `x[0..n-1]`,
`rank = q/100 × (n − 1)` and the result interpolates between `x[floor(rank)]` and `x[ceil(rank)]`. With few
samples the tail percentiles are dominated by the maximum (p99 of 50 requests is essentially the slowest
one); `n` is always reported so this can be judged. A distribution with no samples is `null`, never zeros.
The formulas are verified against hand-computed fixtures in `tests/unit/inference/test_inference_stats.py`.

**Latency covers successful requests only.** A run with a high `timeout_rate` has optimistic latency
percentiles by construction (the slowest requests were cut off). Always read latency together with the
error and timeout rates.

**Client-side depth.** Every `depth_sample_interval_s` (50 ms) the engine records `in_flight` (sent, not
finished) and `client_queued` (past their intended send time, waiting for a slot; always 0 in closed loop).

**Server-side queue depth** exists only if the server publishes it. The engine polls the Prometheus
endpoint at `{scheme}://{host}/metrics` (override: `metrics_url`) every `server_metrics_interval_s` and
reads `vllm:num_requests_waiting` (and `vllm:num_requests_running`) or TGI's `tgi_queue_size`, summed over
label sets. If the URL is unreachable, returns a non-200 status or has no known gauge, `server_queue` is
`{"available": false, "reason": "..."}`; no value is inferred from client-side data. OpenAI and most
gateways expose nothing, so this is normally available only for self-hosted vLLM/TGI and the mock.

**Repetitions.** `repetitions: k` runs the measured phase k times (warm-up once, before the first). Records
are pooled for the distributions; `summary.repetitions[]` gives per-repetition throughput and p50/p95 so
run-to-run variation is visible. Poisson schedules use `seed + repetition`.

**Warm-up.** `warmup_requests` are sent first in closed-loop fashion, flagged `warmup: true` in the request
table and excluded from all statistics. They also open the connections, so with warm-up the measured
requests do not include TCP/TLS handshakes; without it the first request on each connection does.

## 7. GPU metrics

`eval_engine/inference/gpu.py` samples NVML (`pynvml`) on a background thread: per device GPU utilisation
(%) and memory used (MiB) as distributions plus a bounded sample list.

* If `pynvml` is not installed, NVML cannot initialise, or no device exists, the result is
  `{"available": false, "reason": "..."}`. No zeros, no placeholders.
* NVML observes the machine running the **load generator**. For a remote endpoint that is not the machine
  doing inference; the numbers are meaningful only when model server and benchmark share a host (a note is
  attached whenever GPU data is present).
* **Status here:** this repository was developed and tested on a CPU-only host without `pynvml`. The
  CPU-only behaviour is tested for real; the sampling/aggregation path is tested only with a fake NVML
  module. It has **not** been run against a physical GPU.

## 8. Comparison experiments (sweeps)

A sweep varies one parameter; every value is a complete benchmark (own warm-up; for the mock target a
fresh server instance), run sequentially. Output: a comparison table with one row per value (throughput,
latency p50/p95/p99, TTFT p50/p95, inter-token p50, token throughput, error/timeout rate, mean in-flight
depth, mean server queue depth, token source).

| parameter | varies | typical question |
|---|---|---|
| `input_tokens` | prompt length | how does prefill cost scale with context length? |
| `output_tokens` | `max_tokens` | latency vs generation length (output is capped, not forced: a real model may stop earlier) |
| `concurrency` | virtual users (closed loop) / in-flight cap (open loop) | where does throughput saturate? |
| `request_rate` | arrival rate (switches the run to open loop) | at which offered load do queues and tail latency grow? |
| `batch_size` | **not applicable to remote endpoints** | – |

Batch size is a property of the serving backend (how many sequences are decoded together); an HTTP client
cannot set it. For `target: endpoint` the engine returns `NOT_APPLICABLE` and the API rejects the sweep
with that explanation: restart the server with another setting and compare separate benchmarks. For the
in-process mock target `batch_size` maps to the mock's worker-pool size (`max_concurrency`), its closest
analogue, and is labelled as such.

## 9. The mock LLM server and what benchmarking it means

`eval_engine/inference/mock_server.py` is a plain ASGI app served by uvicorn (real sockets, real SSE):

* `POST /v1/chat/completions` (streaming and non-streaming), `GET /v1/models`, `/health`, `/metrics`,
  `/mock/config`;
* a bounded worker pool (`max_concurrency`); excess requests wait FIFO, visible on `/metrics` as
  `vllm:num_requests_waiting` / `vllm:num_requests_running` (vLLM's gauge names, so the same parser is
  exercised; `mock_llm_info 1` identifies the server as a mock);
* `ttft_ms` before the first token and `per_token_delay_ms` between tokens, each multiplied by
  `1 + slowdown_per_active × (running − 1)` (contention between concurrent generations);
* generates exactly `max_tokens` tokens (or `default_output_tokens`), each token 4 characters, and counts
  prompt tokens as `ceil(chars / 4)`, so its `usage` is exact under the estimation rule of section 5;
* seeded fault injection: the i-th accepted request consumes the i-th draw of `random.Random(seed)`; below
  `error_rate` → immediate HTTP 500, below `error_rate + timeout_rate` → the response hangs for `hang_s`.
  Injected failures bypass the worker pool;
* every response carries `x-mock-llm: true` and `system_fingerprint: "mock"`.

**Interpretation.** Numbers measured against the mock are *genuine measurements of a synthetic server*:
real HTTP requests, real queueing, real clocks. They validate the load generator and demonstrate the
methodology. They say nothing about any language model, GPU or provider, and they are labelled
(`is_mock_target`, `is_synthetic`, notes, CLI banner) wherever they appear.

**Reproducibility caveats.** Configuration, prompts, arrival schedules and fault injection are
deterministic. Timings are not: `asyncio.sleep` has roughly millisecond granularity and overshoots under
load, client and server share CPU cores (and, in-process, one GIL), so absolute numbers vary by a few
percent between runs and more on a busy machine. Which *specific* requests receive an injected fault
depends on arrival order under concurrency; the *number* of faults among the first N accepted requests is
fixed by the seed. Expect e.g. measured inter-token latency slightly above the configured delay; that
overhead is the real cost of the Python client and server, not an error.

## 10. Numerical precision experiment

`eval_engine/inference/precision.py` compares precision variants of the **same weights** of a local torch
causal language model.

| variant | what changes | expected effect |
|---|---|---|
| `float32` | baseline | – |
| `float16` (FP16) | weights and activations cast to IEEE half precision (10-bit mantissa, max ≈ 65504) | half the memory; usually faster on GPUs with half-precision kernels (not measured here); risk of overflow to `inf` in large activations |
| `bfloat16` (BF16) | 16 bits with float32's exponent range and a 7-bit mantissa | half the memory; no overflow problem but coarser rounding than FP16 |
| `int8_dynamic` | `torch.ao.quantization.quantize_dynamic` on `nn.Linear`: int8 weights with per-tensor scale, activations quantized at run time; embeddings and LayerNorm stay float32 | ≈ ¼ of the linear-layer memory; CPU-only; larger logit error than half precision |

Measured per variant:

* **Latency / throughput** – median and minimum wall time of `timing_iterations` forward passes over the
  evaluation batch after `timing_warmup` passes; `tokens_per_second = batch × seq_len / median`.
  `torch.cuda.synchronize()` is called on CUDA.
* **Memory** – `parameter_bytes`: Σ `numel × element_size` over parameters and buffers, plus packed int8
  weights and float biases of quantized layers (computed exactly; verified by a hand-computed test);
  `state_dict_bytes`: size of the serialized state dict. GPU peak memory
  (`torch.cuda.max_memory_allocated`) only on CUDA; on CPU it is `null` with a reason.
* **Numerical fidelity vs the float32 baseline** on the same inputs: `max_abs_logit_diff`,
  `mean_abs_logit_diff` (logits upcast to float32), and `top1_agreement` (fraction of positions with the
  same arg-max token).
* **Quality** – `perplexity = exp(mean next-token cross-entropy)` on held-out token ids, computed in
  float64 from the variant's logits; `perplexity_delta` to the baseline. If logits are non-finite the
  perplexity is `null` with a reason.
* **Task-specific quality hook** – `quality_hook(forward, variant_name) -> dict[str, float]` runs any
  downstream evaluation with the variant's `forward(ids) -> logits`. The demo uses greedy next-token
  accuracy on the held-out text. A failing hook is reported without discarding the other measurements.

Logit differences and perplexity are necessary, not sufficient: small average differences can still flip
decisions on long generations (errors compound autoregressively), and perplexity on one text says little
about a specific task. Use the hook with the task's own metric before adopting a reduced-precision
deployment.

A variant that the device cannot execute is reported as `status: "unsupported"` with the exception message
as `reason` and no numbers (`int8_dynamic` on CUDA; half-precision kernels missing on some CPU builds).

**What was executed here.** The built-in demo (`evalbench inference precision`, `POST
/inference/precision`): a tiny character-level transformer built from plain torch modules (default 2
layers, d_model 64, ≈ 0.1 M parameters), randomly initialised and trained for 150 CPU steps on
template-generated synthetic text so that its predictions are peaked (`train_steps: 0` keeps the random
initialisation; perplexity is then ≈ vocabulary size and agreement is fragile). All four variants ran on
CPU with a single intra-op thread (pinned during the experiment and restored afterwards, because thread
oversubscription makes tiny-model timings meaningless). The report is flagged `is_synthetic: true`.

**What was not executed here** (listed in every report as `untested_paths`): `device: "cuda"`, GPU peak
memory, FP16/BF16 speed on GPUs, and any non-built-in quantization backend. On CPU, half-precision kernels
are usually *slower* than float32 and int8 gains depend on matrix size, so the demo's speed column must
not be extrapolated; only the methodology transfers. Requesting `cuda` on a host without it fails with an
explicit "unavailable" error (CLI exit code 5, API 503).

## 11. Limitations

* **Single-process client.** The generator runs in one Python event loop and spends CPU on every
  request (httpx/httpcore, JSON, SSE parsing). As a reference point, on the 4-core development host (shared
  with other workloads) a zero-delay in-process mock was driven at about 400 streamed / 600 non-streamed
  requests per second at concurrency 32, with client and server sharing one interpreter. Near such rates
  the *client* is the bottleneck and the measured latency is mostly client and scheduling time. One
  connection per concurrency slot is used because a shared httpx pool costs time quadratic in concurrency.
  Check that the client CPU is not pegged; for higher rates run several generators or a compiled tool.
* **Timestamps are taken when the event loop observes an event**, so client scheduling delay is included.
* **HTTP/1.1 keep-alive**, one connection per slot; HTTP/2 multiplexing is not exercised.
* **No retries.** Each request is sent once; a failure is a data point.
* **Output length is a cap.** A real model may stop before `max_tokens`; compare `total_output_tokens`.
* **Cost** uses list prices from configuration and ignores caching discounts, batch pricing and minimums.
* **A benchmark is a sample.** Without repetitions there is no estimate of run-to-run variance; a few
  percent difference between two single runs is not evidence of a difference.

## 12. Reproducing

```bash
# offline demo: single benchmark, then a concurrency sweep (mock target started automatically)
uv run evalbench inference benchmark --config examples/inference.yaml --no-sweep
uv run evalbench inference benchmark --config examples/inference.yaml --json --out var/inference

# standalone mock server + benchmark against it
uv run evalbench inference mock-server --port 18100 --max-concurrency 4 &
EVALBENCH_MOCK_LLM_URL=http://127.0.0.1:18100/v1 uv run evalbench inference benchmark -c examples/inference.yaml --no-sweep

# numerical precision demo (CPU, synthetic tiny model)
uv run evalbench inference precision --json

# tests
uv run pytest tests/unit/inference tests/integration/test_inference_api.py -q
```

Through the API every benchmark row stores the configuration, a manifest (package versions, hardware, git
commit, seed, target), the summary, bounded chart series and the complete per-request table as an artifact
(`GET /api/v1/inference/benchmarks/{id}/requests?format=csv|jsonl`).
