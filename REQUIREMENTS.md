# Requirements

## Functional (traceable to the product brief)

| ID | Requirement | Where |
|----|-------------|-------|
| F1 | Model registry with provider adapters, capability detection, normalized responses | `eval_engine/providers`, `/api/v1/models` |
| F2 | Dataset import/export (CSV, JSON, JSONL), validation, immutable versions, SHA-256 fingerprints, splits | `eval_engine/datasets`, `/api/v1/datasets` |
| F3 | Evaluation engine: multi-model, async, concurrency, retries, isolation, cancel, resume, budgets | `eval_engine/runners` |
| F4 | Pluggable scorers: deterministic, model-based judges, aggregation rules | `eval_engine/scorers` |
| F5 | Coding evaluation in isolated containers, patch workflow and tool-using agent loop | `sandbox_runner`, `eval_engine/agents` |
| F6 | Blind human pairwise review, rubrics, agreement metrics, adjudication, JSONL export | `eval_engine/human`, `/api/v1/reviews` |
| F7 | RAG laboratory with retrieval and generation metrics and failure attribution | `eval_engine/rag` |
| F8 | Inference load testing with streaming latency metrics and optional NVML | `eval_engine/inference` |
| F9 | Classical ML laboratory (sklearn pipelines + PyTorch MLP) | `eval_engine/classical_ml` |
| F10 | Optional fine-tuning laboratory (SFT, LoRA, QLoRA, DPO) | `eval_engine/fine_tuning` |
| F11 | Synthetic AI safety suite | `eval_engine/safety` |
| F12 | Reports (JSON, JSONL, CSV, Markdown, HTML, optional PDF), manifests, baseline regression gates | `eval_engine/reporting` |
| F13 | Python SDK + `evalbench` CLI with YAML configs and machine-readable exit codes | `evalbench/` |
| F14 | Offline demonstration with seeded synthetic data | `scripts/seed_demo.py`, `benchmarks/` |
| F15 | Web dashboard covering every area above | `apps/web` |

## Non-functional

- **Offline first**: no API key, cloud account, GPU or model download needed for the demo or the test-suite.
- **Honesty**: mock/synthetic data is labelled in the API (`is_mock`, `is_synthetic`) and in the UI; estimated
  token counts carry `tokens_estimated=true`; GPU metrics are `null` with a reason when no GPU exists.
- **Reproducibility**: seeds, dataset fingerprint, config checksum, package versions, git commit and hardware
  are stored in a manifest for every run.
- **Security**: see `SECURITY.md`. Untrusted code never runs on the host or in the API process.
- **Portability**: Python 3.12; PostgreSQL 16 + pgvector; Redis 7; Node 22.

## Runtime dependencies

Pinned in `uv.lock` (Python) and `apps/web/package-lock.json` (web). Optional groups: `torch`, `training`,
`embeddings`, `gpu`, `vllm`, `evals`, `agents`, `tracking`, `s3`, `pdf`.

## Exit codes (CLI)

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Unexpected error |
| 2 | Invalid configuration or input |
| 3 | Evaluation finished with failures (`FAILED` / `PARTIALLY_COMPLETED`) |
| 4 | Regression threshold violated |
| 5 | Required capability unavailable (e.g. sandbox, optional dependency) |
