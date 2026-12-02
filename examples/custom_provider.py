"""Implement a custom provider adapter.

A provider only implements ``capabilities_for`` and ``_call``. Retries with exponential backoff and
jitter, per-request timeouts, cancellation, usage estimation and error normalization come from the base
class. Raise ``ProviderError`` with a category so failures are classified (and retried when appropriate).

    uv run python examples/custom_provider.py
"""

from __future__ import annotations

from eval_engine.core.types import FailureCategory, GenerationRequest, ModelResponse, TokenUsage
from eval_engine.providers.base import ProviderCapabilities, ProviderError
from evalbench import (
    Dataset,
    EvaluationSample,
    EvaluationTask,
    ModelConfig,
    ModelProvider,
    ScorerSpec,
    evaluate,
    register_provider,
)


@register_provider("rule_based")
class RuleBasedProvider(ModelProvider):
    """A toy 'model' that answers additions. Replace the body of ``_call`` with your own client."""

    @classmethod
    def capabilities_for(cls, model_id: str = "") -> ProviderCapabilities:
        return ProviderCapabilities(
            provider="rule_based",
            supports_temperature=False,  # validate() warns when a config sets parameters we ignore
            supports_top_p=False,
            requires_api_key=False,
            is_local=True,
        )

    async def _call(self, request: GenerationRequest) -> ModelResponse:
        numbers = [int(tok) for tok in request.prompt_text.replace("?", " ").replace(".", " ").split() if tok.isdigit()]
        if len(numbers) < 2:
            # Non-retryable: the request itself is the problem.
            raise ProviderError(FailureCategory.INVALID_REQUEST, "this provider only answers additions")
        answer = str(sum(numbers))
        return ModelResponse(output_text=answer, usage=TokenUsage(input_tokens=len(request.prompt_text.split()), output_tokens=1), finish_reason="stop")


def main() -> None:
    dataset = Dataset(
        name="sums",
        is_synthetic=True,
        samples=[
            EvaluationSample(id="a", input="What is 2 plus 40?", expected_output="42"),
            EvaluationSample(id="b", input="What is 7 plus 8?", expected_output="15"),
            EvaluationSample(id="c", input="Who wrote Lanternlight?", expected_output="unknown"),  # -> FAILED, not 0
        ],
    )
    task = EvaluationTask(name="sums", scorers=[ScorerSpec(name="exact_match")])
    result = evaluate(dataset, task, [ModelConfig(name="rules", provider="rule_based", model_id="v1")], runs_dir=None)
    summary = result.summaries["rules"]
    print(result.status.value, "| completed:", summary.n_completed, "| failed:", summary.n_failed, "| exact_match:", summary.metrics["exact_match"].mean)
    print("failure categories:", summary.failure_categories)


if __name__ == "__main__":
    main()
