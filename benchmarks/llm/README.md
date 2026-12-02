# Synthetic LLM benchmark

`synthetic_qa.jsonl` — 34 **original, synthetic** samples written for EvalBench AI (fictional geography,
arithmetic, unit conversion, reading comprehension over invented passages, sentiment classification).
Nothing is derived from a third-party dataset. Licensed under Apache-2.0 with the rest of the repository.

The `distractors` metadata is only consumed by the deterministic mock provider, which uses it to produce
plausible wrong answers. Real providers never receive it.
