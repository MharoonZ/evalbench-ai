# REST API guide

Interactive documentation is generated from the code: start the API and open
`http://localhost:8000/api/v1/docs` (OpenAPI document at `/api/v1/openapi.json`).

## Conventions

| Topic | Rule |
|-------|------|
| Base path | `/api/v1` |
| Authentication | `X-API-Key: eb_…` or `Authorization: Bearer eb_…`. Keys are created with `POST /users` (admin), shown once and stored as SHA-256 hashes. `EVALBENCH_AUTH_MODE=disabled` (local demo only) maps requests to a local admin; `X-EvalBench-User: <email>` then selects an existing user. |
| Roles | `viewer` < `reviewer` (annotate) < `editor` (create / run / export) < `admin` (users, audit log, deletes). |
| Lists | `?limit=` (1–500, default 50) and `?offset=` → `{"items", "total", "limit", "offset"}`. |
| Errors | `{"error": {"code", "message", "details"}}` with codes `validation_error` (422), `not_found` (404), `conflict` (409), `unauthorized` (401), `forbidden` (403), `payload_too_large` (413), `unavailable` (503), `internal_error` (500). |
| Unavailable features | `503 unavailable` with an explanation when a capability is missing in this deployment (no sandbox, optional dependency not installed, no GPU). |
| Idempotency | `POST /runs` accepts `Idempotency-Key`; a repeated key returns the original run with `200` and `Idempotent-Replay: true`. |
| Request size | Bodies above `EVALBENCH_MAX_REQUEST_BYTES` (20 MB) are rejected with 413. |
| Tracing | Every response carries `X-Request-ID` (send your own to correlate). |
| Long work | Never done in the request: the resource is created with status `QUEUED` and a background job runs it. |

## Resource map

| Area | Endpoints |
|------|-----------|
| Meta | `GET /health`, `/meta/system`, `/meta/providers`, `/meta/scorers`, `/meta/metric-definitions`, `/audit-logs` |
| Projects, users | `/projects` CRUD, `/users`, `/users/{id}/rotate-key`, `/me` |
| Model registry | `/models` CRUD (delete = archive), `POST /models/validate`, `POST /models/{id}/test` |
| Datasets | `/datasets`, `POST /datasets/import` (multipart), `POST /datasets/validate`, `POST /datasets/{id}/versions`, `…/versions/{v}`, `…/versions/{v}/samples`, `…/versions/{v}/export?format=`, `…/versions/{v}/split`, `GET /datasets/{id}/diff` |
| Tasks | `/tasks` (re-using a name creates the next version), `/tasks/{id}/versions` |
| Runs | `POST /runs`, `GET /runs`, `/runs/{id}`, `/runs/{id}/progress`, `/runs/{id}/events` (SSE), `POST /runs/{id}/cancel`, `POST /runs/{id}/retry`, `/runs/{id}/samples`, `/runs/{id}/samples/{sample_result_id}`, `/runs/{id}/metrics`, `/runs/{id}/compare`, `/runs/{id}/regression`, `GET /compare` |
| Reports | `GET /reports`, `GET /runs/{id}/report?format=html|md|json|jsonl|csv|pdf`, `GET /runs/{id}/logs` |
| Human review | `/reviews`, `/reviews/from-run`, `/reviews/from-coding`, `/reviews/batches`, `/reviews/next`, `/reviews/{id}/blind`, `/reviews/{id}/annotations`, `/reviews/{id}/adjudicate`, `/reviews/stats/agreement`, `/reviews/export/preferences`, `/reviews/auto-annotate` |
| Coding | `/coding/*` — tasks, evaluations, attempts, comparisons, sandbox status |
| RAG | `/rag/*` — collections, documents, index, experiments, sweeps, ad-hoc query |
| Inference | `/inference/*` — benchmarks, sweeps, precision experiments |
| ML | `/ml/*` — datasets, algorithms, experiments, comparison |
| Fine-tuning | `/finetuning/*` — runs, checkpoints, capabilities |
| Safety | `/safety/*` — suites, evaluations, findings, comparison |
| Artifacts | `GET /artifacts`, `/artifacts/{id}`, `/artifacts/{id}/download` |
| Dashboard | `GET /overview` |

## Example: compare two models end to end

```bash
API=http://localhost:8000/api/v1
PROJECT=$(curl -s -X POST $API/projects -H 'content-type: application/json' -d '{"name":"Demo"}' | jq -r .id)

for M in mock-strong mock-weak; do
  curl -s -X POST $API/models -H 'content-type: application/json' \
    -d "{\"project_id\":\"$PROJECT\",\"name\":\"$M\",\"provider\":\"mock\",\"model_id\":\"$M\"}" >/dev/null
done
MODELS=$(curl -s "$API/models?project_id=$PROJECT" | jq -c '[.items[].id]')

DATASET=$(curl -s -X POST $API/datasets/import -F project_id=$PROJECT -F name=qa -F is_synthetic=true \
  -F file=@benchmarks/llm/synthetic_qa.jsonl | jq -r .id)

TASK=$(curl -s -X POST $API/tasks -H 'content-type: application/json' -d "{
  \"project_id\":\"$PROJECT\",\"name\":\"qa\",\"prompt_template\":\"{context}\n\n{input}\",
  \"scorers\":[{\"name\":\"normalized_exact_match\"},{\"name\":\"token_f1\"}]}" | jq -r .id)

RUN=$(curl -s -X POST $API/runs -H 'content-type: application/json' -H 'Idempotency-Key: demo-1' -d "{
  \"project_id\":\"$PROJECT\",\"task_id\":\"$TASK\",\"dataset_id\":\"$DATASET\",
  \"model_config_ids\":$MODELS,\"seed\":7}" | jq -r .id)

curl -N $API/runs/$RUN/events                       # live progress (Server-Sent Events)
curl -s "$API/runs/$RUN/compare?model_a=mock-weak&model_b=mock-strong&include_samples=false" | jq '.metrics[] | {metric, verdict}'
curl -s "$API/runs/$RUN/report?format=html" -o report.html
```

## Run lifecycle

```
POST /runs ──▶ QUEUED ──▶ RUNNING ──▶ COMPLETED | PARTIALLY_COMPLETED | FAILED | CANCELLED
                              ▲                          │
                              └──── POST /runs/{id}/retry ┘   (not for COMPLETED)
```

* `cancel` sets a flag the worker checks between cells; finished cells are kept.
* `retry` re-queues a failed, partially completed, cancelled or stale run. Only cells without a
  `COMPLETED` result run again, with the original configuration snapshot.
* A run that still shows `RUNNING` five minutes after its last update is considered interrupted and may
  be retried.

## Secrets

The API never accepts, stores or returns provider credentials. A model configuration names an
environment variable (`api_key_env`) that must be allowlisted (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`, or any `EVALBENCH_PROVIDER_KEY_*`). Responses expose only
`api_key_present: true|false`.
