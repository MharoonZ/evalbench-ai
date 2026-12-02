"""Register a custom scorer and use it in an evaluation.

    uv run python examples/custom_scorer.py
"""

from __future__ import annotations

from evalbench import (
    Dataset,
    EvaluationSample,
    EvaluationTask,
    MetricResult,
    ModelConfig,
    ScoreInput,
    Scorer,
    ScorerSpec,
    ScoringContext,
    evaluate,
    register_scorer,
)


@register_scorer("max_words")
class MaxWords(Scorer):
    """1.0 when the answer respects a word limit. Deterministic, normalized, higher is better."""

    description = "Checks that the output has at most `limit` words."
    param_docs = {"limit": "maximum number of words (default 20)"}

    async def score(self, inp: ScoreInput, ctx: ScoringContext) -> MetricResult:
        limit = int(self.params.get("limit", 20))
        words = len(inp.output_text.split())
        # Return `self.missing(...)` / `self.unsupported(...)` when a sample cannot be scored: a metric
        # that could not be computed must never be reported as 0.
        return self.result(float(words <= limit), passed=words <= limit, words=words, limit=limit)


def main() -> None:
    dataset = Dataset(
        name="tiny",
        is_synthetic=True,
        samples=[
            EvaluationSample(id="1", input="Name the capital of Norvale.", expected_output="Estrin"),
            EvaluationSample(id="2", input="Compute 12 + 30.", expected_output="42"),
        ],
    )
    task = EvaluationTask(
        name="concise-qa",
        scorers=[ScorerSpec(name="normalized_exact_match", weight=3), ScorerSpec(name="max_words", params={"limit": 3})],
    )
    models = [ModelConfig(name="mock-strong", provider="mock", model_id="mock-strong")]
    result = evaluate(dataset, task, models, seed=1, runs_dir=None)
    for name, summary in result.summaries.items():
        print(name, {k: v.mean for k, v in summary.metrics.items()}, "composite:", summary.composite_score)


if __name__ == "__main__":
    main()
