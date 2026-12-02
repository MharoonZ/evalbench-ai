# Python SDK and CLI

The `evalbench` package runs evaluations locally with nothing but Python — no API server, database,
Redis or Docker (Docker is only needed for sandboxed coding evaluations).

```bash
uv sync                      # or: pip install -e .
uv run evalbench --help
```

## CLI

| Command | Purpose |
|---------|---------|
| `evalbench models list [--json]` | Provider adapters, capabilities and mock profiles |
| `evalbench models scorers` | Registered scorers |
| `evalbench dataset validate FILE [--strict] [--json]` | Validate CSV / JSON / JSONL and print the fingerprint |
| `evalbench dataset import FILE --out OUT [--api-url URL --project-id ID]` | Convert to canonical form, optionally upload |
| `evalbench run --config examples/llm.yaml [--seed N] [--resume RUN_ID] [--json]` | Run an evaluation; stored under `.evalbench/runs/<run_id>/` |
| `evalbench compare RUN_A [RUN_B] [--models A,B] [--max-drop metric=0.05]` | Paired comparison of two runs or two models |
| `evalbench report RUN_ID --format html|md|json|jsonl|csv|pdf` | Export a report |
| `evalbench runs` | List local runs |
| `evalbench coding run --task examples/coding.yaml` | Sandboxed coding evaluation |
| `evalbench rag evaluate --config examples/rag.yaml` | RAG retrieval / generation evaluation |
| `evalbench inference benchmark --config examples/inference.yaml` | Load test an endpoint (or the local mock server) |
| `evalbench ml train --config examples/ml.yaml` | Classical ML experiment |
| `evalbench finetune run --config examples/finetune.yaml` | Fine-tuning workflow |
| `evalbench safety run --config examples/safety.yaml` | Safety suite |

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Unexpected error |
| 2 | Invalid configuration or input |
| 3 | Evaluation finished with failures (`FAILED` / `PARTIALLY_COMPLETED`), or a failing candidate / safety test |
| 4 | Regression threshold violated |
| 5 | Required capability unavailable (sandbox, optional dependency, GPU) |

`--json` prints one machine-readable JSON document on stdout; human-readable errors go to stderr.

### Run configuration (YAML)

```yaml
name: nightly-qa
seed: 7                       # controls sampling and the mock provider
concurrency: 8
max_sample_retries: 1
sample_limit: null            # evaluate a deterministic subset
budget: {max_cost_usd: 5.0, max_total_tokens: null}

dataset:
  path: ../benchmarks/llm/synthetic_qa.jsonl     # relative to this file
  expected_fingerprint: null  # optional SHA-256 pin: refuse to run on different data

task:
  name: closed-book-qa
  prompt_template: "{context}\n\n{input}"
  primary_metric: normalized_exact_match
  pass_threshold: 0.5
  scorers:
    - {name: normalized_exact_match, weight: 2}
    - {name: token_f1}
    - {name: judge_correctness}
  judge:
    model: {name: judge, provider: mock, model_id: mock-judge}

models:
  - {name: mock-strong, provider: mock, model_id: mock-strong}
  - name: claude
    provider: anthropic
    model_id: claude-opus-5-5
    api_key_env: ANTHROPIC_API_KEY          # NAME of the variable
    max_output_tokens: 1024
    timeout_s: 120
    retry: {max_retries: 3, base_delay_s: 0.5, max_delay_s: 20, jitter: true}
    pricing: {input_per_mtok: 4.0, output_per_mtok: 20.0}

regression:
  baseline: 9fd8b535ac0d            # run id (prefix accepted)
  thresholds:
    - {metric: normalized_exact_match, max_drop: 0.02}
    - {metric: token_f1, min_value: 0.6}
```

Unknown keys are rejected, and every problem is reported with its path
(`models.0.temperature: Input should be less than or equal to 2`).

### CI regression gate

```yaml
- run: uv run evalbench run --config eval/ci.yaml --json > result.json   # exit code 4 fails the job
```

## SDK

```python
from evalbench import (
    Dataset, EvaluationSample, EvaluationTask, ModelConfig, ScorerSpec,
    evaluate, run_config, load_run, compare_models, render_report,
)

# 1. From a YAML file
result = run_config("examples/llm.yaml")

# 2. Programmatically
dataset = Dataset(name="tiny", samples=[EvaluationSample(id="1", input="2+2?", expected_output="4")])
task = EvaluationTask(name="math", scorers=[ScorerSpec(name="numeric_tolerance")])
models = [ModelConfig(name="mock-strong", provider="mock", model_id="mock-strong")]
result = evaluate(dataset, task, models, seed=1, runs_dir=None)       # runs_dir=None keeps it in memory

summary = result.summaries["mock-strong"]
print(result.status, summary.pass_rate, summary.metrics["numeric_tolerance"].mean)
for cell in result.results:
    print(cell.sample_id, cell.status, cell.response.output_text if cell.response else cell.error)

# 3. Reports and comparisons
open("report.html", "w").write(render_report(result, "html"))
stored = load_run("9fd8b535")                                           # by id prefix
print(compare_models(stored, "mock-weak", "mock-strong").metrics[0].verdict)
```

### Extending

* **Scorer** — subclass `Scorer`, implement `async score(inp, ctx)`, register with
  `@register_scorer("name")`. See `examples/custom_scorer.py`.
* **Provider** — subclass `ModelProvider` (or `eval_engine.providers.http.HTTPProvider`), implement
  `capabilities_for` and `_call`, register with `@register_provider("name")`. Retries, timeouts,
  cancellation and usage estimation are inherited. See `examples/custom_provider.py`.
* **Run storage** — implement the four-method `RunStore` protocol (`eval_engine/runners/store.py`).

The engine modules for the laboratories (`eval_engine.rag`, `.inference`, `.classical_ml`,
`.fine_tuning`, `.safety`, `.agents`) are documented in their own files under `docs/`.
