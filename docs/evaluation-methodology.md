# Evaluation methodology

This document explains what EvalBench AI measures, how results are aggregated, and what the numbers do
and do not mean. The implementation lives in `eval_engine/` and is covered by `tests/unit/core`.

## 1. The unit of evaluation

A run is the cross product **models × samples**. Each *cell* goes through three steps:

1. **Render** the task's `prompt_template` with the sample (`{input}`, `{context}`, `{category}`, `{difficulty}`).
2. **Generate** with the model's provider adapter (bounded retries, timeout, cancellation).
3. **Score** the output with every scorer configured on the task.

Each step is recorded in an execution trace (`prompt` → `model_call` → `scorer` events) that is stored with
the cell and shown in the sample inspector.

## 2. Failures are not scores

Two status vocabularies keep failures apart from low scores.

| Level | Statuses | Meaning |
|-------|----------|---------|
| Cell | `COMPLETED`, `FAILED`, `CANCELLED`, `SKIPPED` | Did the model produce an output we could score? `SKIPPED` = not attempted because a budget was exhausted. |
| Metric | `OK`, `FAILED`, `UNSUPPORTED`, `MISSING_DATA` | Did this scorer produce a value? |

* A failed model call has **no** metric results. It is counted in `n_failed` and classified
  (`rate_limited`, `timeout`, `auth`, `invalid_request`, `content_filter`, `provider_error`, …).
* `MISSING_DATA`: the sample lacks something the scorer needs (e.g. no expected output).
* `UNSUPPORTED`: the scorer does not apply (e.g. numeric tolerance on a non-numeric answer, a judge
  metric without a configured judge).
* `FAILED` (metric): the scorer itself errored, or a judge returned invalid output after its retries.

Means are computed over `OK` values only and are always reported with `n_ok / n_failed / n_unsupported /
n_missing`. A model that fails on its hardest samples can therefore show a *higher* mean than a model
that answers them badly — which is why the failure counts are displayed next to every mean and why the
paired comparison (section 6) only uses samples that both models completed.

## 3. Deterministic scorers

Same input, same output, no model involved. All are normalized to `[0, 1]` unless noted.

| Scorer | Definition |
|--------|------------|
| `exact_match` | Output equals the reference after trimming whitespace. |
| `normalized_exact_match` | Equality after NFKC, lowercasing, removing punctuation and the articles *a/an/the*, and collapsing whitespace (SQuAD normalization). `contains=true` also accepts the reference as a whole-word phrase. |
| `keyword_match` | Fraction (or all / any) of required keywords present; any forbidden keyword forces 0. |
| `regex_match` | A regular expression matches (search or full match). |
| `numeric_tolerance` | A number extracted from the output (last / first / any) is within absolute or relative tolerance of the reference number. Handles thousands separators, percentages and scientific notation. |
| `json_schema` | Output parses as JSON and validates against a JSON Schema. |
| `token_f1` | Harmonic mean of token precision and recall over normalized tokens (SQuAD F1). |
| `test_pass_rate` | Passed tests / collected tests (coding evaluations). |
| `classification_metrics` | Per-sample label correctness, plus dataset-level accuracy and macro precision / recall / F1. |
| `regression_metrics` | Per-sample absolute error (not normalized, lower is better), plus MAE, MSE, RMSE and R². |

Limitations: string metrics reward surface agreement. A correct paraphrase scores 0 on exact match and
low on token F1; a wrong answer that copies most of the reference scores high on token F1. Choose the
scorer that matches the answer format the prompt asks for, and state the format in the prompt.

## 4. Model-based scorers (LLM as a judge)

`judge_correctness`, `judge_relevance`, `judge_completeness`, `judge_faithfulness`, `judge_hallucination`,
`judge_instruction_following`, `judge_reasoning_quality`, `judge_consistency`, `judge_rubric`.

A judge model scores each output on a 1–5 scale; the stored value is `(score − 1) / 4`. Every judge
result carries `kind = model_based` and the UI and reports mark it as an **estimate**.

Safeguards implemented:

* **Versioned prompts.** Each score stores the prompt version and a fingerprint of the exact prompt text,
  so results are never silently compared across prompt changes.
* **Structured output with validation.** The judge must return JSON with an integer `score` in range, a
  non-empty `rationale` and optional `evidence` quotes. Anything else is retried (bounded) and then
  recorded as a `FAILED` metric.
* **Untrusted-data handling.** The question, reference, context documents and the candidate answer are
  wrapped in delimiters that carry a nonce derived from the content (so the content cannot close its own
  block), the system prompt declares block contents to be data, and the judge call has no tools and no
  access to configuration or secrets. This reduces — it does not eliminate — prompt injection against the
  judge.
* **Multiple judges.** Scores are averaged, the spread is stored, and `judge_agreement()` reports exact
  agreement and quadratic-weighted kappa between judges.
* **Both-orders pairwise judging.** `JudgeRunner.judge_pair_both_orders()` asks each comparison in both
  presentation orders and returns a winner only when the verdicts agree. Automated review annotations use
  it by default (two judge calls per pair); an order-inconsistent pair is stored as `insufficient_evidence`
  with both verdicts and is excluded from exports. `GET /reviews/stats/agreement?annotator_type=automated`
  reports the consistency rate. `position_bias_test()` gives the same diagnostic for an arbitrary list of
  pairs, with a binomial test of first-position preference.
* **Human calibration.** `calibrate_judge()` compares judge scores with human labels on the same items:
  Pearson / Spearman correlation, mean absolute error, mean bias (leniency) and weighted kappa.

### Known limitations and biases of LLM judges

* *Not ground truth.* A judge can be confidently wrong, especially where it lacks the knowledge the
  task tests. Treat judge metrics as a signal to triage, and validate them against human labels.
* *Self-preference.* Judges tend to rate outputs from their own model family higher. Use a judge from a
  different family than the evaluated models where possible.
* *Position and verbosity bias.* Pairwise judges can favour the first answer or the longer answer.
* *Scale compression.* Scores cluster at 4–5; differences between good models can vanish.
* *Prompt sensitivity and drift.* Small prompt edits and provider-side model updates change scores, hence
  the stored prompt fingerprint and model revision.
* *Injection.* Evaluated text can try to instruct the judge; delimiters and instructions are mitigations,
  not guarantees.

The offline demo uses a deterministic **mock judge** that scores by token overlap with the reference. It
exercises the whole judge pipeline but says nothing about how a real judge would behave.

## 5. Aggregation

* **Per metric:** mean of `OK` values with a 95% percentile-bootstrap confidence interval (2,000 resamples
  over samples, seeded; samples are sorted by id first so identical results always produce identical
  intervals).
* **Pass rate:** share of completed cells whose *primary metric* passed. A metric passes by its own rule
  (e.g. exact match = 1) or, for graded metrics, when its value ≥ the task's `pass_threshold`.
* **Composite score:** weighted mean of metric means, restricted to *compatible* metrics — normalized to
  `[0, 1]` **and** higher-is-better. Incompatible metrics (e.g. absolute error) and metrics without valid
  results are excluded and listed in `composite_note`. Weights come from the task definition. A composite
  mixes different constructs; it is a convenience for ranking, not a measurement.
* **Dataset-level metrics** (macro-F1, RMSE, R², …) are computed once over all completed outputs.

The interval reflects *sampling* uncertainty over the dataset only. It does not include run-to-run
variation of a nondeterministic model; repeat the run with different seeds to estimate that.

## 6. Comparing models

`compare_models` / `compare_runs` use a **paired** design on the samples both sides completed:

* mean difference with a paired bootstrap 95% CI and a two-sided bootstrap p-value;
* McNemar's exact test when the metric is binary;
* a verdict (`a_better`, `b_better`, `no_significant_difference`) — significant only when the CI excludes 0;
* an outcome table (both pass / only A / only B / both fail).

Cells that failed on either side are excluded from the paired statistics and reported in the notes.
Caveats: many metrics × many model pairs inflate false positives (no multiple-comparison correction is
applied); small datasets give wide intervals; statistical significance is not practical significance.

## 7. Regression gates

A run can name a baseline run and thresholds per metric: `max_drop` (largest tolerated worsening) and
`min_value` (absolute floor, or ceiling for lower-is-better metrics). `evalbench run` and
`evalbench compare` exit with code 4 when a threshold is violated, and the API exposes the same check at
`GET /runs/{id}/regression`. A threshold whose metric has no comparable data **fails closed**.

## 8. Dataset hygiene and contamination

* **Versioning.** A dataset version is immutable. Editing creates a new version with its own fingerprint;
  runs keep pointing at the version they used.
* **Fingerprint.** SHA-256 over canonically serialized samples (sorted keys, NFC unicode, no whitespace),
  order-independent, excluding split assignment.
* **Validation.** Duplicate ids (error), duplicate normalized inputs (warning), empty inputs (error),
  missing expected outputs (warning, or error when required), field coverage statistics.
* **Splits.** Deterministic, hash-ordered, exact proportions, optionally stratified by category.
* **Train/test contamination.** `find_contamination()` reports test items whose normalized input also
  appears in the training split; the fine-tuning lab runs it before training.
* **Benchmark contamination.** Public benchmarks may be in a model's training data, which inflates
  scores. Prefer private or freshly written test sets, rotate them, and compare against a perturbed or
  paraphrased variant when a score looks too good. The bundled benchmarks are original and synthetic, so
  no model has seen them — but they are small and only meant to demonstrate the platform.

## 9. Reproducibility

Every run stores an immutable configuration snapshot (task, scorer parameters, judge, model settings,
seed, budgets, dataset name/version/fingerprint) and its SHA-256, plus a manifest with the git commit,
package versions, hardware and timestamps. With the mock provider, the same snapshot and seed reproduce
identical outputs and scores (asserted in the test-suite). With remote models, seeds are best-effort:
providers may ignore them, sampling is nondeterministic, and hosted models change over time — record the
model revision and expect small differences.

Run-level reproducibility guard: the runner refuses to execute when the dataset handed to it does not
match the fingerprint in the run configuration.
