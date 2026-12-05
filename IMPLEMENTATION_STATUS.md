# Implementation Status

Nothing is listed as done unless it was executed. Results below were recorded on the development
container: Linux, Python 3.12.3, Node 22, Docker 29.9 (runc), PostgreSQL 16 + pgvector 0.8, Redis 7,
CPU only (**no GPU**), no access to paid model APIs.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1 | Application starts with documented commands | Met | `docker compose up` (API, worker, PostgreSQL, Redis, sandbox-runner, mock-llm) brought up and seeded; `scripts/dev_api.sh` used throughout. The `web` image was built and smoke-tested on its own (see Known gaps). |
| 2 | Offline demo without API keys or GPU | Met | `scripts/seed_demo.py` completed every section in both the single-process and the Compose deployment |
| 3 | Create and version a dataset | Met | `tests/integration/test_core_api.py`, e2e dataset tests |
| 4 | Compare two model configurations | Met | `test_two_model_comparison_end_to_end`, `/compare` page |
| 5 | Scoring engine calculates and stores results | Met | row counts asserted in `tests/integration/test_runs_api.py` |
| 6 | Inspect individual samples | Met | sample detail endpoint + page with trace |
| 7 | Coding candidates evaluated in isolation | Met | sandbox tests in `tests/security`, seeded comparisons |
| 8 | Human preference annotations created and exported | Met | `tests/integration/test_reviews_api.py`, e2e review test |
| 9 | Retrieval evaluation on a small collection | Met | `tests/unit/rag`, `tests/integration/test_rag_api.py` |
| 10 | Classical ML trains with real metrics | Met | `tests/unit/classical_ml`, seeded experiment groups |
| 11 | Inference benchmarks measure a local endpoint | Met | load generator against the in-process mock server |
| 12 | Reports exported and reproducible | Met | report tests; identical outputs for identical snapshot + seed |
| 13 | Automated tests pass, results documented | Met | below |
| 14 | Unsupported GPU / training features identified | Met | "Not executed" section below, README feature matrix |
| 15 | No credentials or proprietary data | Met | all benchmark data is original and synthetic; keys are referenced by variable name only |

## Test results

| Command | Result |
|---------|--------|
| `uv run ruff check .` | All checks passed |
| `uv run mypy` | Success: no issues found in 176 source files |
| `uv run pytest` (SQLite, Docker available) | **1105 passed, 2 skipped** in 297 s. The 2 skips need `EVALBENCH_TEST_DATABASE_URL` / `EVALBENCH_TEST_REDIS_URL` |
| `EVALBENCH_TEST_DATABASE_URL=postgresql+psycopg://… EVALBENCH_TEST_REDIS_URL=redis://… uv run pytest tests/integration` | **130 passed** in 276 s (PostgreSQL + pgvector, real Celery worker process over Redis) |
| `alembic upgrade head`, `alembic check`, `alembic downgrade base` on PostgreSQL | applied; "No new upgrade operations detected"; downgrade and re-upgrade succeeded |
| `uv run evalbench run -c examples/llm.yaml`, `compare`, `report`, `dataset validate` | completed; exit code 0 |
| `python examples/custom_scorer.py`, `examples/custom_provider.py` | ran |
| Docker Compose stack + `seed` service | every section completed (see demo output below) |

Breakdown of the suite by area (counts from the agents' and my own runs; they sum to the total above
together with the cross-area files): core engine 126 unit; core API 23 + runs/reviews 5 + worker 1;
coding and sandbox 348; RAG 124; inference 108; classical ML 95; fine-tuning 98; safety 179.

### Web dashboard (`apps/web`)

| Command | Result |
|---------|--------|
| `npm run lint` | 0 errors, 0 warnings |
| `npx tsc --noEmit` | clean |
| `npm run build` | compiled |
| `npm test` (Vitest) | 11 passed |
| `npm run e2e` (Playwright, against the live seeded API) | **25 passed** |
| `docker build apps/web` + `curl /` | built (340 MB), HTTP 200 |

The end-to-end tests cover dataset import and editing, the evaluation wizard, live run progress with
cancel and resume, sample inspection with trace, model comparison, blind review as two users with
agreement, adjudication and export, report downloads, and every laboratory (seeded detail views, plus
creating a job through the UI for Safety, ML, Inference and RAG).

Dashboard forms that were built and type-checked but **not exercised** by a test or by hand: starting a
coding evaluation, importing coding results, send-to-review; inference sweep and precision creation; RAG
sweep creation, document upload and index build; ML CSV upload; starting a fine-tuning run; and the
cancel / delete / retry buttons of the labs. The corresponding API endpoints are covered by the backend
tests.

### GitHub Actions

The workflow in `.github/workflows/ci.yml` runs on every push with no API keys and no GPU. All four jobs
pass on a clean runner: Python (ruff, mypy, unit tests, integration tests on SQLite and on PostgreSQL +
pgvector with a real Celery worker over Redis, migrations, sandbox and security tests with Docker, CLI
demo), Web (lint, type-check, build), End-to-end (API + seeded offline demo + built dashboard, 25
Playwright tests) and Docker Compose configuration.

The first runs on GitHub found three problems that local runs had hidden, all fixed: a CLI test that
depended on terminal colour, a RAG collections page that crashed while an index was still building, and
an ambiguous button selector on an empty Datasets page.

### Bugs found by the tests and fixed

* Appending to a run log after a crash mid-write corrupted the next record (file store).
* Bootstrap confidence intervals depended on the order in which results arrived.
* An engine-level validation error surfaced as HTTP 500 and could echo the rejected value.
* `GET /reviews/export` was shadowed by `GET /reviews/{id}`.
* The CORS configuration hid the export count headers from the browser.
* Sweep points sharing a RAG index built it concurrently and one failed on a unique constraint.
* Coding reviews paired turn 1 and turn 2 of one candidate instead of two candidates' final turns.

## Offline demo output (Compose deployment, PostgreSQL + Celery + sandbox-runner service)

```
run 'Strong vs weak (mock)': COMPLETED (68/68 cells, 0 failed)
run 'Failure isolation demo (mock-flaky)': PARTIALLY_COMPLETED (68/68 cells, 4 failed)
run 'Baseline: mock-strong': COMPLETED (34/34 cells, 0 failed)
run 'Candidate vs baseline (regression gate)': COMPLETED (34/34 cells, 0 failed)
review batch 'demo-strong-vs-weak': 20 blind comparisons, 10 with synthetic annotations
coding 'duration-compound' (patches, sandboxed): winner=correct-feature (0.996 vs 0.741)
coding 'slugify-separators' (patches, sandboxed): winner=correct-fix (0.996 vs 0.720)
coding 'top-words-multiturn' (patches, sandboxed): winner=correct-both-turns (0.996 vs 0.742)
coding 'duration-compound' (scripted mock agents): winner=mock-strong
fine-tuning SFT / LoRA / DPO: COMPLETED on cpu
inference benchmark: COMPLETED (60/60 ok, 47.8 req/s against the mock server)
inference concurrency sweep: COMPLETED (5 points); precision experiment: COMPLETED
ml: 6/6 classifiers, 3/3 regressors, 1/1 clustering experiments finished
rag: 14 synthetic documents, 25 labelled questions; sweep 6/6 experiments finished
safety 'mock-strong': 86 pass / 2 fail; 'mock-weak': 33 pass / 55 fail
```

All of these numbers come from deterministic mock models, a mock inference server or tiny synthetic
models. They show the workflows run; they are not measurements of any real model.

## Real local models (Ollama)

Ollama 0.40.21 on a 4-core CPU, `llama3.2:1b` and `qwen2.5:0.5b`, 43-question `general_qa` benchmark,
through the API with inline jobs: 86 of 86 cells completed, 0 failed, about 10 minutes, provider-reported
token counts. Results and interpretation are in the README. Scores were identical across two runs.
The first run exposed that a small judge with a 64-token limit returned valid JSON for only 21 of 43
answers; judges now request schema-constrained output where supported, and the second run (with a
300-token judge limit) produced 43 of 43 valid verdicts.

## Phases

| Phase | Scope | State |
|-------|-------|-------|
| 1 Foundation | Monorepo, schema (32 tables) + migration, API, worker, datasets, registry, mock provider | Done, tested |
| 2 Core evaluation | Runner, scorers, judges, comparison, reports, CLI, SDK | Done, tested |
| 3 Coding + human review | Sandbox runner, patch + agent evaluation, traces, blind review, agreement, export | Done, tested |
| 4 RAG | Ingestion, chunking, retrieval, citations, metrics, attribution, sweeps | Done, tested |
| 5 ML + inference | sklearn pipelines, diagnostics, statistics, MLP, load testing, precision experiment | Done, tested |
| 6 Fine-tuning + safety | SFT / LoRA / DPO on CPU, checkpoints, safety suite | Done, tested on CPU |
| 7 Hardening | Security tests, failure handling, docs, CI workflow | Done; CI is green on GitHub Actions |

## Not executed (implemented, untested here)

* **Hosted providers.** The OpenAI, Anthropic, Gemini and vLLM adapters were exercised only through a
  mock HTTP transport with hand-written protocol payloads. No request was sent to those services.
  (Ollama is verified: see "Real local models" below. Ollama streaming and tool calls were not exercised.)
* **GPU.** CUDA training, QLoRA (bitsandbytes), mixed precision, GPU memory tracking, NVML sampling and
  FP16/BF16 on GPU. On this host they return "unavailable" with the requirement, or `null` with a reason.
* **Model downloads.** Hugging Face Hub ids, the local Hugging Face provider with a real model,
  sentence-transformers embeddings and cross-encoder reranking.
* **Stronger sandbox runtimes.** gVisor / Kata / Firecracker (only the `--runtime` flag is plumbed).
* **Cloning task repositories from remote git hosts** (tested with a local `file://` repository).
* **Optional adapters.** PDF export (WeasyPrint) and the S3 artifact store.
* **Celery execution of lab jobs** other than evaluation runs was exercised through the Compose demo
  (all labs completed there) but the labs' own test files run jobs eagerly.

## Not implemented

* DeepEval, Inspect AI, LangGraph and MLflow integrations: declared as optional dependency groups only.
* Nested / repeated cross-validation and time-series or group-aware splits in the ML lab.
* Per-project access control (roles are deployment-wide).
* Dashboard: standalone task editor; delete actions for runs, datasets and projects.

## Known gaps and caveats

* Image builds in this environment need the optional `extra_ca` build secret because of a TLS-inspecting
  proxy; `docker compose up --build` without it was therefore not run here. The three images were built
  with the secret, and the Compose stack was started from those images (`--no-build`) without the `web`
  service; the web image was built and smoke-tested separately (HTTP 200).
* The API image is about 4.5 GB (CPU PyTorch plus training libraries).
* The full test-suite takes about five minutes; a large share is real containers and real training.
* LoRA on the tiny demo model lowers held-out loss (6.49 → 1.38) but does not reach exact-match
  accuracy; SFT does (0 → 1.00). This is a property of a barely pre-trained 350k-parameter model.
* SQLite returns timestamps without a timezone; PostgreSQL does not have this issue.
* `completed_cells` on a run counts processed cells, including failed ones.
