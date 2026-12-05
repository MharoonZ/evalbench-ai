# EvalBench AI

[![CI](https://github.com/MharoonZ/evalbench-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/MharoonZ/evalbench-ai/actions/workflows/ci.yml)

**A reproducible evaluation platform for LLMs, coding agents, RAG pipelines, inference endpoints and
classical ML models — with a complete offline demo that needs no API keys, no cloud account and no GPU.**

EvalBench AI is an evaluation engine first and a dashboard second. The same engine runs from a Python
SDK, a CLI, and a FastAPI + Celery backend with a Next.js dashboard on top.

![Overview](docs/screenshots/overview.png)

| | |
|---|---|
| ![Run detail](docs/screenshots/run-detail.png) | ![Sample inspection with trace](docs/screenshots/sample-inspection-trace.png) |
| ![Model comparison](docs/screenshots/model-comparison.png) | ![Blind human review](docs/screenshots/human-review-workspace.png) |
| ![Coding comparison](docs/screenshots/coding-comparison.png) | ![RAG retrieval](docs/screenshots/rag-retrieval.png) |
| ![Inference benchmark](docs/screenshots/inference-benchmark.png) | ![ML experiment](docs/screenshots/ml-experiment.png) |

All screenshots show the real application running on the seeded offline demo. Every model in them is the
deterministic **mock** provider and every dataset is **synthetic**; the UI labels both.

## What it does

| Area | What you get | Docs |
|------|--------------|------|
| Model registry | OpenAI, Anthropic, Gemini, OpenAI-compatible, Ollama, vLLM, local Hugging Face and a deterministic mock, behind one interface with capability detection, retries with jittered backoff, timeouts and cancellation | [SDK & CLI](docs/sdk-and-cli.md) |
| Datasets | CSV / JSON / JSONL import and export, validation, duplicate detection, deterministic splits, immutable versions with SHA-256 fingerprints | [Methodology](docs/evaluation-methodology.md) |
| Evaluation engine | Multi-model runs, concurrency, per-sample retries, failure isolation, cancel, resume, cost and token budgets, traces | [Methodology](docs/evaluation-methodology.md) |
| Scoring | 10 deterministic scorers, 9 LLM-judge scorers with versioned prompts, validation, multi-judge agreement, position-bias test and human calibration | [Methodology](docs/evaluation-methodology.md) |
| Comparison & reports | Paired bootstrap, McNemar, regression gates for CI; JSON / JSONL / CSV / Markdown / HTML reports with manifests | [API](docs/api.md) |
| Coding agents | Patch and tool-using agent evaluation in locked-down containers, held-out tests, test-integrity checks, full tool traces | [Coding](docs/coding-agents.md), [Safety of execution](docs/agent-execution-safety.md) |
| Human review | Blind pairwise review on an 8-point scale, rubrics, agreement metrics, adjudication, preference dataset export | [Preference data](docs/human-preference-data.md) |
| RAG laboratory | Ingestion, chunking, BM25 / dense / hybrid retrieval, reranking, citations, retrieval and generation metrics, failure attribution, sweeps | [RAG](docs/rag-evaluation.md) |
| Inference benchmarks | Async load generator, streaming latency metrics, percentiles, sweeps, optional NVML, numerical-precision experiment | [Inference](docs/inference-benchmarking.md) |
| ML laboratory | scikit-learn pipelines without leakage, CV, search, diagnostics, statistical comparison, a PyTorch MLP | [ML](docs/ml-training-and-validation.md) |
| Fine-tuning | SFT, LoRA and DPO workflows with contamination checks, base-vs-tuned evaluation; tiny CPU demo | [Fine-tuning](docs/fine-tuning.md) |
| AI safety | 88 synthetic test cases in nine categories with controls, severity and evidence | [Safety](docs/safety-evaluation.md) |

### Feature matrix — what was actually executed

Honesty about scope matters more than a long feature list. "Verified" means it ran in this repository's
test-suite or demo; details and commands are in [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md).

| Feature | Status |
|---------|--------|
| Engine, scorers, datasets, runner, reports, CLI, SDK | Verified (unit + integration tests) |
| API on PostgreSQL + pgvector, Celery worker over Redis | Verified (integration tests, Docker Compose run) |
| Mock provider and offline demo of every lab | Verified |
| Sandboxed coding evaluation (Docker, runc) | Verified, including isolation tests |
| Web dashboard | Verified (build, lint, type-check, Playwright end-to-end tests) |
| Ollama provider (local models) | Verified against a real Ollama server (Llama 3.2 1B, Qwen 2.5 0.5B, non-streaming) |
| Remote providers (OpenAI, Anthropic, Gemini, vLLM) | Request/response handling verified against hand-written protocol payloads with a mock HTTP transport; **never called against the real services** |
| Local Hugging Face provider, sentence-transformers embeddings, cross-encoder reranking | Implemented; **not executed** (no model downloads here) |
| Fine-tuning on CPU with a tiny randomly initialised model (SFT, LoRA, DPO) | Verified — demonstrates the pipeline, not model quality |
| GPU training, QLoRA, mixed precision, GPU monitoring, FP16/BF16 on GPU | Implemented; **not executed** (no GPU). They report "unavailable" with the requirement |
| gVisor / Kata / Firecracker runtimes | Runtime flag plumbed through; **not executed** |
| PDF reports, S3 artifacts, DeepEval, Inspect AI, LangGraph, MLflow | PDF and S3 are optional adapters, **not executed**. DeepEval / Inspect AI / LangGraph / MLflow are declared as optional extras only: **no integration code exists yet** |

## Architecture

```mermaid
flowchart LR
  WEB[Next.js dashboard] -->|REST + SSE| API[FastAPI /api/v1]
  CLI[evalbench CLI / SDK] --> ENG
  API --> PG[(PostgreSQL + pgvector)]
  API -->|enqueue| RD[(Redis)] --> WRK[Celery workers]
  WRK --> ENG[eval_engine - pure Python]
  WRK --> PG
  WRK -->|HTTP + token| SBX[sandbox-runner] --> C[[one container per attempt:<br/>no network, non-root, read-only]]
  ENG -->|httpx| LLM[(model endpoints / mock)]
```

`eval_engine/` has no web or database imports; `apps/api` is persistence and orchestration around it.
Only `sandbox_runner` talks to Docker. See [`ARCHITECTURE.md`](ARCHITECTURE.md).

```
apps/api/        FastAPI app, SQLAlchemy models, Alembic migration, Celery jobs
apps/web/        Next.js dashboard and Playwright tests
eval_engine/     providers, datasets, scorers, runners, reporting, stats, human, agents, rag,
                 inference, classical_ml, fine_tuning, safety
sandbox_runner/  the only component that executes untrusted code
evalbench/       Python SDK and CLI
benchmarks/      original synthetic benchmarks (llm, coding, rag, safety, ml, finetune)
examples/        YAML configs and extension examples
tests/           unit, integration, security
```

## Technology

Python 3.12 · FastAPI · Pydantic · SQLAlchemy · Alembic · PostgreSQL 16 + pgvector · Redis · Celery ·
NumPy · SciPy · pandas · scikit-learn · PyTorch · Transformers · Tokenizers · PEFT · TRL · Next.js 16 ·
TypeScript · Tailwind CSS · shadcn-style components on Radix · Recharts · TanStack Query · React Hook Form
+ Zod · Playwright · Docker Compose · GitHub Actions · uv · Ruff · mypy · pytest.

## Quick start

### Option A — Docker Compose (full stack)

```bash
cp .env.example .env
docker compose up --build
```

Open http://localhost:3000 (API docs at http://localhost:8000/api/v1/docs). The `seed` service loads the
offline demo once the API is healthy; expect a few minutes on first start because it really trains
models, runs sandboxed tests and benchmarks a mock server. The first image build downloads CPU PyTorch.

The stack publishes ports on `127.0.0.1` only, because the demo runs with authentication disabled. The
`sandbox-runner` service mounts the Docker socket — read [`SECURITY.md`](SECURITY.md) first.

### Option B — single process, no Docker services

```bash
uv sync --extra torch --extra training     # Python 3.12, locked versions
scripts/dev_api.sh                          # SQLite + inline jobs + auth disabled, on :8000
uv run python scripts/seed_demo.py          # in a second terminal
cd apps/web && npm ci && npm run dev        # dashboard on :3000
```

Coding evaluations additionally need a local Docker daemon; without one they report "unavailable" and
the seed imports clearly flagged reference results instead. Nothing is ever executed on the host.

### Option C — just the CLI

```bash
uv sync
uv run evalbench run --config examples/llm.yaml
uv run evalbench report <run_id> --format html
```

## Offline demo

`scripts/seed_demo.py` drives the public HTTP API, so it exercises request validation, database storage
and background jobs exactly as a user would:

1. **LLM comparison** — two mock models on a 34-sample synthetic QA set with deterministic and judge
   scorers; a run with injected provider failures; a baseline/candidate pair with a regression gate.
2. **Coding evaluation** — an original Python library, three tasks, two candidate patches each (one
   correct, one flawed) and scripted mock agents, run in sandbox containers.
3. **Human preference review** — a blind review batch built from the comparison, with simulated
   annotations stored as `synthetic` and mock-judge annotations stored as `automated`.
4. **RAG** — 14 original documents, 25 labelled questions, a retrieval-strategy × chunk-size sweep.
5. **Classical ML** — six classifiers, three regressors and k-means on scikit-learn's bundled datasets.
6. **Inference** — a load test and a concurrency sweep against a local streaming mock server.
7. **Fine-tuning** and **safety** — tiny-model SFT / LoRA / DPO on CPU; the safety suite on two profiles.

Mock outputs are a deterministic function of the seed. They demonstrate the platform; they say nothing
about any real model.

## Real models, no cost: Ollama

The first real (non-mock) evaluation in this repository: two small open models served locally by
[Ollama](https://ollama.com) on a 4-core CPU, compared on `benchmarks/llm/general_qa.jsonl` (43 original
short-answer questions).

```bash
ollama pull llama3.2:1b && ollama pull qwen2.5:0.5b
uv run evalbench run --config examples/ollama.yaml
```

![Real local models](docs/screenshots/real-models-run.png)

| Metric (n = 43) | Llama 3.2 1B | Qwen 2.5 0.5B | Paired 95% CI of the difference |
|---|---|---|---|
| Answer match | 0.721 | 0.791 | [−0.093, +0.256] — not significant |
| Strict exact match | 0.698 | 0.651 | [−0.209, +0.116] — not significant |
| Token F1 | 0.700 | 0.737 | [−0.119, +0.200] — not significant |
| Judge correctness (estimate, judge = Llama 3.2 1B) | 0.558 | 0.593 | [−0.012, +0.081] — not significant |
| Median latency | 1.8 s | 4.8 s | |

What this run does and does not show: with 43 questions neither model is measurably better overall —
the intervals all include zero, which is the honest conclusion. By category, both models answered all six
sentiment questions correctly; Llama got 3 of 10 arithmetic questions right and Qwen 7 of 10. The scores were
identical across two runs (temperature 0, fixed seed). The judge is a 1B-parameter model and a weak judge;
its column is there to show the pipeline working with a real judge.

Running against a real server also improved the platform: judges now request schema-constrained output
where the provider supports it. Before that change (and with a 64-token output limit) the same judge
returned a valid verdict for only 21 of 43 answers per model; the other 22 were recorded as failed
judgements, not as zeros. After it, 43 of 43.

### Pairwise judges are asked in both orders

Pairwise LLM judges tend to prefer whichever answer they see first. When a judge annotates a review
batch, EvalBench asks every comparison twice, once in each order, and records a winner only when the two
verdicts agree. A flip is stored as "insufficient evidence" with both verdicts, never as a win or a tie,
and is excluded from preference exports. (Run-level judge metrics are pointwise — each answer is scored
alone — so they have no order to prefer.)

On the real run above, the 1B Llama judge chose the first-listed answer in **86 of 86 calls**: 0 of 43
comparisons were order-consistent, so it produced no winners at all. That includes pairs where both
models gave the same answer. The result cannot separate "prefers the first position" from "prefers the
label A", but either way a single-order judgement from this model would have been noise presented as a
verdict.

## Example configuration

```yaml
# examples/llm.yaml
name: offline-llm-comparison
seed: 7
dataset: {path: ../benchmarks/llm/synthetic_qa.jsonl}
task:
  name: closed-book-qa
  prompt_template: "{context}\n\n{input}"
  scorers:
    - {name: normalized_exact_match, weight: 2}
    - {name: token_f1}
    - {name: judge_correctness}
  judge: {model: {name: mock-judge, provider: mock, model_id: mock-judge}}
models:
  - {name: mock-strong, provider: mock, model_id: mock-strong}
  - {name: mock-weak, provider: mock, model_id: mock-weak}
```

To evaluate a real model, add an entry such as
`{name: claude, provider: anthropic, model_id: claude-opus-5-5, api_key_env: ANTHROPIC_API_KEY}` —
`api_key_env` is the *name* of an environment variable; keys are never stored.

## Python SDK

```python
from evalbench import run_config, compare_models, render_report

result = run_config("examples/llm.yaml")
print(result.status, result.summaries["mock-strong"].pass_rate)
print(compare_models(result, "mock-weak", "mock-strong").metrics[0].verdict)
open("report.html", "w").write(render_report(result, "html"))
```

Custom scorers and providers are a class and a decorator: see `examples/custom_scorer.py` and
`examples/custom_provider.py`. Full reference: [docs/sdk-and-cli.md](docs/sdk-and-cli.md).

## API

Versioned REST under `/api/v1` with OpenAPI docs, pagination, a consistent error envelope, idempotency
keys, Server-Sent Events for run progress and API-key authentication with roles.
Guide and curl walkthrough: [docs/api.md](docs/api.md).

## Testing

```bash
uv run ruff check . && uv run mypy
uv run pytest                                   # whole offline suite on SQLite
EVALBENCH_TEST_DATABASE_URL=postgresql+psycopg://evalbench:evalbench@localhost:5432/evalbench_test \
EVALBENCH_TEST_REDIS_URL=redis://localhost:6379/1 uv run pytest tests/integration
cd apps/web && npm run lint && npx tsc --noEmit && npm run build && npm run e2e
```

Sandbox tests are skipped automatically without Docker. Recorded results are in
[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md). The same commands run in GitHub Actions on every
push (`.github/workflows/ci.yml`), without API keys or a GPU.

## Security

* Provider keys are referenced by environment-variable name, allowlisted, never stored or returned, and
  redacted from logs and traces.
* Model-generated code runs only in per-attempt containers: no network, non-root, all capabilities
  dropped, read-only root filesystem, resource limits, no host mounts. If Docker is unavailable the
  platform refuses to execute — there is no host fallback.
* **Ordinary Docker isolation is not a sufficient boundary for hostile multi-tenant workloads.** Use
  gVisor, Kata Containers or Firecracker microVMs before exposing code execution to untrusted users.
* The demo configuration disables authentication and must not be exposed to a network.

Details: [`SECURITY.md`](SECURITY.md), [docs/agent-execution-safety.md](docs/agent-execution-safety.md).

## Performance

Engine overhead is small (about 1,900 mock cells per second on one core); real throughput is set by the
model endpoint and its rate limits. Tuning notes: [docs/performance.md](docs/performance.md).

## Known limitations

* Only the Ollama adapter has been run against a real server. The OpenAI, Anthropic, Gemini and vLLM
  adapters have not; expect to adjust details.
* No GPU was available: every GPU path is implemented but unexecuted.
* DeepEval, Inspect AI, LangGraph and MLflow are listed as optional extras but have no integration code.
  The coding agent uses a plain tool loop.
* LLM-judge metrics are estimates. The offline judge is a lexical mock.
* The bundled benchmarks are small and synthetic; confidence intervals on them are wide.
* SQLite is for tests and single-process development; SQLite timestamps are returned without a timezone.
* Authorization is role-based per deployment, not per project: there is no multi-tenant isolation.
* The dashboard has no standalone task editor or delete actions for runs, datasets and projects (the API
  has them).
* The API image is large (about 4.5 GB) because it bundles CPU PyTorch and the training libraries.
* Several dashboard lab forms (listed in `IMPLEMENTATION_STATUS.md`) are built but were not exercised end to end.

## Documentation

[Methodology](docs/evaluation-methodology.md) · [Preference data](docs/human-preference-data.md) ·
[Coding agents](docs/coding-agents.md) · [Execution safety](docs/agent-execution-safety.md) ·
[RAG](docs/rag-evaluation.md) · [Inference & numerical precision](docs/inference-benchmarking.md) ·
[ML training & validation](docs/ml-training-and-validation.md) · [Fine-tuning](docs/fine-tuning.md) ·
[Safety](docs/safety-evaluation.md) · [API](docs/api.md) · [SDK & CLI](docs/sdk-and-cli.md) ·
[Performance](docs/performance.md) · [Developing](docs/DEVELOPING.md) · [Licences](docs/licenses.md)

## Contributing

Read [docs/DEVELOPING.md](docs/DEVELOPING.md). In short: keep `eval_engine` free of web and database
imports; a failure is never a zero; nothing synthetic may look real; add tests with reference values for
numeric code; run `ruff`, `mypy` and `pytest` before opening a pull request. Report vulnerabilities
privately (see [`SECURITY.md`](SECURITY.md)).

## Licence

Apache-2.0. All bundled benchmark data is original and synthetic. Third-party licences:
[docs/licenses.md](docs/licenses.md).
