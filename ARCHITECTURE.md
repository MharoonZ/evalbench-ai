# Architecture

```mermaid
flowchart LR
  subgraph Clients
    WEB[Next.js dashboard]
    CLI[evalbench CLI / SDK]
  end
  subgraph Platform
    API[FastAPI /api/v1]
    WRK[Celery workers]
    SBX[sandbox-runner service]
  end
  subgraph Engine[eval_engine - pure Python]
    PROV[providers] --- RUN[runners]
    RUN --- SCO[scorers]
    RUN --- REP[reporting]
    DS[datasets] --- RUN
    RAG[rag] & INF[inference] & ML[classical_ml] & FT[fine_tuning] & SAFE[safety] & AG[agents]
  end
  PG[(PostgreSQL + pgvector)]
  RD[(Redis)]
  ART[(Artifact store: local / S3)]
  DOCKER[[Per-attempt containers<br/>no network, non-root]]

  WEB -->|REST + SSE| API
  CLI --> Engine
  API --> PG
  API -->|enqueue| RD --> WRK
  WRK --> Engine
  WRK --> PG
  WRK --> ART
  WRK -->|HTTP + token| SBX --> DOCKER
  Engine -->|httpx| LLM[(Model endpoints / mock)]
```

## Layers

| Layer | Package | Depends on | Responsibility |
|-------|---------|-----------|----------------|
| Engine | `eval_engine/` | numpy, scipy, sklearn, httpx, pydantic | All evaluation logic. No web or DB imports. |
| SDK / CLI | `evalbench/` | `eval_engine` | YAML configs, file-based run store (`.evalbench/runs`), commands, exit codes. |
| Sandbox | `sandbox_runner/` | Docker CLI | The only component that executes untrusted code. Library + small HTTP service. |
| API | `apps/api/evalbench_api/` | engine, SQLAlchemy, Celery | Persistence, orchestration, access control, reports. |
| Web | `apps/web/` | API | Dashboard. Never talks to providers or Docker directly. |

## Engine abstractions (`eval_engine/core/types.py`)

`ModelConfig → ModelProvider → ModelResponse`, `Dataset → EvaluationSample`, `EvaluationTask (prompt template
+ ScorerSpec[])`, `Scorer → MetricResult`, `SampleResult`, `EvaluationTrace`, `Artifact`, `RunResult`.

A run is the cross product *(models × samples)*. The runner schedules each cell under a semaphore, isolates
failures per cell, persists through a `RunStore` protocol (in-memory, JSONL files for the CLI, SQL for the
API) and consults the store for already-completed cells, which is what makes **resume** and **idempotent
re-delivery** of a Celery task safe.

### Result semantics

| Status | Meaning | Included in the mean? |
|--------|---------|-----------------------|
| `OK` | Scorer produced a value (0.0 is a valid value) | yes |
| `FAILED` | Scorer or model call errored | no — counted separately |
| `UNSUPPORTED` | Metric does not apply (e.g. no judge configured) | no |
| `MISSING_DATA` | Required field absent (e.g. no expected output) | no |

Aggregates always report `n_ok / n_failed / n_unsupported / n_missing` next to the mean and a bootstrap CI.
A weighted composite is only produced from metrics that are normalized to `[0, 1]` and higher-is-better.

### Run state machine

```
PENDING → QUEUED → RUNNING → COMPLETED
                          ↘ PARTIALLY_COMPLETED   (some cells failed, or budget exhausted)
                          ↘ FAILED                (no cell succeeded / infrastructure error)
                          ↘ CANCELLED             (cancel requested; finished cells are kept)
FAILED | PARTIALLY_COMPLETED | CANCELLED → QUEUED  (retry/resume: only missing or failed cells re-run)
```

## Data model

28 core tables (see `apps/api/evalbench_api/models/`), UUID keys, FK constraints, explicit uniqueness:

- **Identity**: `users`, `projects`, `audit_logs`
- **Registry**: `model_configs`, `datasets` → `dataset_versions` → `dataset_samples`, `evaluation_tasks`, `metric_definitions`
- **Runs**: `evaluation_runs` → `run_models` → `sample_results` → `metric_results`, `execution_traces`, `artifacts`
- **Coding**: `coding_tasks` → `repository_snapshots`, `agent_attempts` → `test_results`
- **Human**: `human_reviews` → `preference_annotations`
- **RAG**: `rag_documents` → `rag_chunks`, `rag_experiments` → `rag_query_results` → `retrieval_results`
- **Labs**: `inference_benchmarks`, `ml_experiments`, `training_runs` → `model_checkpoints`, `safety_evaluations` → `safety_findings`

Immutability: dataset versions and their samples are write-once (enforced by an ORM guard); a run stores a
`config_snapshot` + `config_checksum` at creation; model settings are copied into `run_models.model_snapshot`.
Idempotency: `evaluation_runs(project_id, idempotency_key)` and `sample_results(run_model_id, dataset_sample_id)` are unique.

## Execution

`evalbench_api.jobs.dispatch(task, *args)` selects the backend from `EVALBENCH_EXECUTION_MODE`:
`celery` (Redis broker, default in Docker Compose), `inline` (thread pool in the API process, for one-process
development) or `eager` (tests). Progress is persisted on the run row and streamed with Server-Sent Events
(`GET /api/v1/runs/{id}/events`); plain polling of `GET /api/v1/runs/{id}` works too.

## Sandbox

```
worker ──HTTP(token)──▶ sandbox-runner ──docker CLI──▶ container per attempt
                                                      --network none --read-only --cap-drop ALL
                                                      --user 10001 --pids-limit --memory --cpus
                                                      workspace = private volume, tmpfs /tmp
```
Stages: (1) *prepare* — build/cache an image with task dependencies (network allowed, trusted inputs only);
(2) *materialize* — copy the pinned snapshot, apply the candidate patch, inject held-out tests;
(3) *execute* — run allowlisted test + static-analysis commands with network disabled;
(4) *collect* — bounded, redacted logs + JUnit results; (5) *cleanup* — container and volume removed.

## Extension points

- `eval_engine.providers.register_provider(name)` — new provider adapter.
- `eval_engine.scorers.register_scorer(name)` — new scorer (`examples/custom_scorer.py`).
- `eval_engine.providers.mock.register_mock_behavior` — deterministic behaviours for new offline demos.
- `ArtifactStore` protocol — local filesystem (default) or S3-compatible.
- API routers, Celery task modules and CLI command groups are auto-discovered from their packages.
