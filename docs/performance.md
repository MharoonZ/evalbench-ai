# Performance considerations

## Evaluation runs

* **Concurrency.** A run executes cells under an `asyncio` semaphore (`concurrency`, default 4, capped by
  `EVALBENCH_MAX_CONCURRENCY`). Throughput is normally limited by the provider's rate limits, not by the
  platform: raise concurrency until you see `rate_limited` retries in the traces, then back off.
* **Retries.** Provider calls use exponential backoff with full jitter (`base_delay_s · 2^(n−1)`, capped
  by `max_delay_s`, lower-bounded by `Retry-After`). Worst-case added latency per cell is roughly
  `Σ min(max_delay, base · 2^i)` over `max_retries`; per-sample retries multiply that. Keep both small for
  interactive runs.
* **Persistence.** Each finished cell is one short transaction (result row + metric rows + trace rows).
  Progress counters are updated at most five times per second. On PostgreSQL a run of 10k cells with
  three scorers writes about 60k rows.
* **Resume cost.** Resuming loads the completed cells of the run once and schedules only the missing ones.
* **Aggregation.** Summaries use a vectorized bootstrap (2,000 resamples) per metric and model; this is
  milliseconds for thousands of samples.
* **Workers.** One Celery task executes one run. Scale throughput across runs by adding workers
  (`docker compose up --scale worker=4`); within a run, use `concurrency`.
* **Budgets.** Cost and token budgets are checked before each cell starts, so a run can overshoot by at
  most `concurrency − 1` in-flight cells.

## Database

* Result tables are indexed for the access paths the UI uses: `(run_model_id, status)` on sample
  results, `(run_model_id, scope, metric_key)` on metric results, owner indexes on traces.
* Traces are the largest table. Prune old runs with `DELETE /runs/{id}` (cascades) when they are no
  longer needed, or export `GET /runs/{id}/logs` first.
* `rag_chunks.embedding` is `vector(384)` with an HNSW cosine index, created in the migration.
* SQLite is supported for tests and single-process development only. Use PostgreSQL for anything shared.

## API

* List endpoints are paginated (max 500 per page). Sample tables fetch metrics for the visible page only.
* Report generation rebuilds the run from stored rows; for very large runs prefer `jsonl` / `csv` over
  `html`, which embeds every sample.
* The SSE progress stream polls the database twice per second per connected client. Polling
  `GET /runs/{id}/progress` is equivalent and cheaper behind proxies that buffer responses.

## Sandbox

* Building the sandbox image and task dependency images is the slow part and is cached by content hash.
* Each attempt pays container start-up (well under a second for the slim image) plus test time. Attempts
  are independent and can be evaluated in parallel by several workers.

## Measured in this repository

Numbers produced on the development container (a small shared CPU-only VM, no GPU). They describe the platform overhead
with the deterministic mock provider (5–15 ms simulated latency), not any real model.

* Engine overhead, in memory: 2,000 cells (one mock model with zero simulated latency, two deterministic scorers, concurrency 32) complete in about 1.05 s, i.e. roughly 1,900 cells/s on one core. Real runs are bounded by the model endpoint, not by this.
* Mock inference target: about 47 requests/s at concurrency 4 with 20 ms time-to-first-token and 2 ms per token — a property of the mock server settings, reported only to show the load generator working.

See `IMPLEMENTATION_STATUS.md` for the commands behind these numbers.
