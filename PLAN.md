# EvalBench AI — Development Plan

Environment inspected on day 0: Python 3.12.3, Node 22, Docker 29 (daemon available), PostgreSQL 16 +
pgvector and Redis 7 via containers, 16 CPU cores, no GPU. Everything below is planned against that
reality: GPU-only features are implemented as optional code paths and are **not** claimed as executed.

## Guiding decisions

| # | Decision | Why |
|---|----------|-----|
| D1 | `eval_engine` is a pure-Python library with no dependency on FastAPI, SQLAlchemy or Celery | Evaluations must run from the SDK/CLI without the web stack; the API is a thin persistence + orchestration layer over it |
| D2 | Provider adapters speak raw HTTP through `httpx` instead of vendor SDKs | One retry/timeout/cancellation implementation, tiny dependency surface, fully testable with `httpx.MockTransport` |
| D3 | A deterministic mock provider is a first-class provider | Mandatory offline demo; makes every workflow testable in CI without keys |
| D4 | SQLAlchemy models use portable types (`Uuid`, `JSON`→`JSONB`, `Vector`→JSON fallback) | Integration tests run on SQLite in seconds and on PostgreSQL+pgvector in CI; production target is PostgreSQL |
| D5 | Work is dispatched through one `dispatch()` seam: Celery in production, inline thread pool for single-process dev, eager in tests | Same task code everywhere, real workers verified separately |
| D6 | Untrusted code only ever runs inside `sandbox_runner`, a separate service that alone talks to Docker | The API and workers never hold the Docker socket and never execute model output |
| D7 | Failures are data: `OK / FAILED / UNSUPPORTED / MISSING_DATA` metric statuses are stored separately from numeric values | A failed call must never look like a score of 0 |
| D8 | Run configuration is snapshotted and checksummed at creation; dataset versions are immutable | Reproducibility and honest historical comparisons |
| D9 | Optional heavy integrations (vLLM, CUDA, DeepEval, Inspect AI, LangGraph, MLflow, S3) live in extras | Core install stays small and CPU-only |

## Phases and acceptance criteria

| Phase | Scope | Acceptance |
|-------|-------|------------|
| 1 Foundation | Monorepo, DB schema + Alembic, API skeleton, worker, dataset management, model registry, mock provider, web shell | API boots, migrations apply on PostgreSQL, dataset import/version/fingerprint tested |
| 2 Core evaluation | Runner, deterministic + judge scorers, aggregation, comparison, reports, CLI | Two mock models compared end-to-end through API+worker and CLI; reports exported in all formats |
| 3 Coding + human review | Sandbox runner, patch evaluation, agent tool loop, traces, blind review, agreement metrics, preference export | Two candidate patches evaluated in locked-down containers; annotations exported as JSONL |
| 4 RAG | Ingestion, chunking, embeddings, keyword/vector/hybrid retrieval, metrics, failure attribution | Bundled corpus evaluated offline; metrics verified against hand-computed fixtures |
| 5 Classical ML + inference | sklearn pipelines, CV, search, statistics, PyTorch MLP, async load tester, mock streaming server | Bundled datasets train on CPU; load test measures a real local endpoint |
| 6 Fine-tuning + safety | Optional HF SFT/LoRA/DPO workflows, tiny CPU workflow, synthetic safety suite | CPU workflow tested; GPU paths documented as unexecuted |
| 7 Hardening | Security tests, failure handling, docs, UI polish, CI | Full offline suite green in CI without keys or GPU |

Priority order is strict: a working Phase 1–3 vertical slice precedes any advanced extension.
`IMPLEMENTATION_STATUS.md` is the source of truth for what is actually done and verified.
