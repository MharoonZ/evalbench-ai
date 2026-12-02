"""Held-out evaluation of a causal LM and the paired base-vs-tuned comparison.

Two kinds of numbers are produced for the *same* test examples:

* teacher-forced loss / perplexity on the reference completion (no sampling involved), and
* task metrics on greedy generations - exact match and token F1 from ``eval_engine.scorers.text``.

Because both models are scored on identical examples, the improvement is reported as a *paired*
difference with a bootstrap confidence interval (``eval_engine.stats.paired_bootstrap``); binary exact
match additionally gets an exact McNemar test.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.fine_tuning.data import (
    ChatExample,
    ChatMessage,
    EncodedExample,
    collate,
    encode_completion,
    encode_prompt,
    tokenize_examples,
)
from eval_engine.scorers.text import normalize_answer, token_f1
from eval_engine.stats import BootstrapResult, bootstrap_ci, mcnemar_test, paired_bootstrap


class ExampleEval(BaseModel):
    id: str
    loss: float | None = None
    n_tokens: int = 0
    reference: str = ""
    prediction: str | None = None
    exact_match: float | None = None
    token_f1: float | None = None


class EvalReport(BaseModel):
    """Stored in ``training_runs.base_eval`` / ``tuned_eval``."""

    kind: str = "instruction"
    label: str
    n_examples: int
    n_tokens: int = 0
    loss: float | None = Field(None, description="Token-weighted mean negative log-likelihood of the reference completions")
    perplexity: float | None = None
    example_loss: BootstrapResult | None = Field(None, description="Mean per-example loss with bootstrap CI")
    exact_match: BootstrapResult | None = None
    token_f1: BootstrapResult | None = None
    generated: bool = False
    max_new_tokens: int | None = None
    duration_s: float = 0.0
    per_example: dict[str, list[Any]] = Field(default_factory=dict, description="Aligned arrays (ids + metric values) for paired analysis")
    examples: list[ExampleEval] = Field(default_factory=list, description="A bounded sample of rows for inspection")
    notes: list[str] = Field(default_factory=list)


class MetricComparison(BaseModel):
    metric: str
    higher_is_better: bool
    n_pairs: int
    base: float | None = None
    tuned: float | None = None
    delta: float | None = Field(None, description="tuned - base")
    ci_low: float | None = None
    ci_high: float | None = None
    confidence: float = 0.95
    p_value: float | None = None
    test: str = "paired_bootstrap"
    improved: bool | None = Field(None, description="True/False when the CI excludes zero, None when inconclusive")
    wins_tuned: int = 0
    wins_base: int = 0
    ties: int = 0


class EvalComparison(BaseModel):
    n_pairs: int
    metrics: list[MetricComparison] = Field(default_factory=list)
    mcnemar: dict[str, float | int | None] | None = Field(None, description="Exact McNemar test on the binary metric named in mcnemar_metric")
    mcnemar_metric: str | None = None
    summary: str = ""
    notes: list[str] = Field(default_factory=list)

    def metric(self, name: str) -> MetricComparison | None:
        return next((m for m in self.metrics if m.metric == name), None)


def example_nll(model: Any, encoded: Sequence[EncodedExample], *, pad_token_id: int, batch_size: int = 32) -> list[tuple[float, int]]:
    """Per example: (summed negative log-likelihood over supervised tokens, number of supervised tokens)."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    out: list[tuple[float, int]] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch = collate(encoded[start : start + batch_size], pad_token_id)
            logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
            labels = batch["labels"].to(device)[:, 1:]
            token_nll = F.cross_entropy(logits[:, :-1].transpose(1, 2).float(), labels, ignore_index=-100, reduction="none")
            counts = (labels != -100).sum(dim=1)
            for total, count in zip(token_nll.sum(dim=1).tolist(), counts.tolist(), strict=True):
                out.append((float(total), int(count)))
    model.train(was_training)
    return out


def mean_loss(model: Any, encoded: Sequence[EncodedExample], *, pad_token_id: int, batch_size: int = 32) -> float | None:
    """Token-weighted mean loss (what the training loss estimates); ``None`` for an empty split."""
    rows = example_nll(model, encoded, pad_token_id=pad_token_id, batch_size=batch_size)
    tokens = sum(n for _, n in rows)
    return sum(v for v, _ in rows) / tokens if tokens else None


def stop_token_ids(tokenizer: Any) -> list[int]:
    """EOS plus the end-of-turn token of the chat template (they differ for e.g. ChatML models)."""
    stops = set()
    if tokenizer.eos_token_id is not None:
        stops.add(int(tokenizer.eos_token_id))
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    # unk / pad / bos can show up in the probe (e.g. an out-of-vocabulary probe word) but never end a turn
    special -= {getattr(tokenizer, f"{name}_token_id", None) for name in ("unk", "pad", "bos")}
    with contextlib.suppress(Exception):  # a template that cannot render the probe contributes no extra stop token
        _, completion_ids, ok = encode_completion(tokenizer, [ChatMessage(role="user", content="x")], "y")
        if ok:
            stops.update(t for t in completion_ids if t in special)
    return sorted(stops)


def generate_completions(
    model: Any, tokenizer: Any, prompts: Sequence[Sequence[ChatMessage]], *, max_new_tokens: int = 32, batch_size: int = 32
) -> list[str]:
    """Greedy completions. Prompts are batched by equal token length so that no padding is needed
    (padding on either side changes absolute position ids for GPT-2-style models)."""
    import torch

    device = next(model.parameters()).device
    stops = stop_token_ids(tokenizer)
    limit = getattr(getattr(model, "config", None), "n_positions", None)
    encoded = [encode_prompt(tokenizer, p) for p in prompts]
    by_length: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(encoded):
        by_length[len(ids)].append(i)
    results = [""] * len(prompts)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for length, members in sorted(by_length.items()):
            budget = max_new_tokens if limit is None else min(max_new_tokens, int(limit) - length)
            if budget <= 0:
                continue  # the prompt already fills the context window: nothing can be generated
            for start in range(0, len(members), batch_size):
                chunk = members[start : start + batch_size]
                input_ids = torch.tensor([encoded[i] for i in chunk], dtype=torch.long, device=device)
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=budget,
                    do_sample=False,
                    eos_token_id=stops or None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row, i in zip(output[:, length:].tolist(), chunk, strict=True):
                    cut = next((k for k, t in enumerate(row) if t in stops), len(row))
                    results[i] = tokenizer.decode(row[:cut], skip_special_tokens=True).strip()
    model.train(was_training)
    return results


def evaluate_model(
    model: Any,
    tokenizer: Any,
    examples: Sequence[ChatExample],
    *,
    label: str,
    max_length: int = 256,
    generate: bool = True,
    max_new_tokens: int = 32,
    batch_size: int = 32,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    keep_examples: int = 50,
    seed: int = 0,
) -> EvalReport:
    """Evaluate one model on held-out examples (loss, perplexity and - optionally - generation metrics)."""
    started = time.perf_counter()
    report = EvalReport(label=label, n_examples=len(examples), generated=generate, max_new_tokens=max_new_tokens if generate else None)
    if not examples:
        report.notes.append("no held-out examples: nothing was evaluated")
        return report
    encoded, stats = tokenize_examples(tokenizer, examples, max_length=max_length)
    if stats.n_dropped:
        report.notes.append(f"{stats.n_dropped} example(s) exceed max_length before the completion starts and have no loss")
    nll = dict(zip((e.id for e in encoded), example_nll(model, encoded, pad_token_id=int(tokenizer.pad_token_id), batch_size=batch_size), strict=True))
    predictions = (
        generate_completions(model, tokenizer, [e.prompt_messages for e in examples], max_new_tokens=max_new_tokens, batch_size=batch_size)
        if generate
        else [None] * len(examples)
    )
    rows = []
    for ex, prediction in zip(examples, predictions, strict=True):
        total, count = nll.get(ex.id, (None, 0))
        row = ExampleEval(id=ex.id, loss=(total / count) if total is not None and count else None, n_tokens=count, reference=ex.completion, prediction=prediction)
        if prediction is not None:
            row.exact_match = float(normalize_answer(prediction) == normalize_answer(ex.completion))
            row.token_f1 = token_f1(prediction, ex.completion)[2]
        rows.append(row)
    report.n_tokens = sum(r.n_tokens for r in rows)
    total_nll = sum(v for v, _ in nll.values())
    if report.n_tokens:
        report.loss = total_nll / report.n_tokens
        report.perplexity = math.exp(min(report.loss, 700.0))
    kwargs: dict[str, Any] = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}
    losses = [r.loss for r in rows if r.loss is not None]
    report.example_loss = bootstrap_ci(losses, **kwargs) if losses else None
    if generate:
        report.exact_match = bootstrap_ci([r.exact_match or 0.0 for r in rows], **kwargs)
        report.token_f1 = bootstrap_ci([r.token_f1 or 0.0 for r in rows], **kwargs)
    report.per_example = {
        "id": [r.id for r in rows],
        "loss": [r.loss for r in rows],
        "exact_match": [r.exact_match for r in rows],
        "token_f1": [r.token_f1 for r in rows],
    }
    report.examples = rows[:keep_examples]
    report.duration_s = round(time.perf_counter() - started, 4)
    return report


def compare_metric(
    name: str,
    base: Sequence[float | None],
    tuned: Sequence[float | None],
    *,
    higher_is_better: bool,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> MetricComparison:
    """Paired bootstrap of ``tuned - base`` over the examples where both values exist."""
    pairs = [(b, t) for b, t in zip(base, tuned, strict=True) if b is not None and t is not None]
    out = MetricComparison(metric=name, higher_is_better=higher_is_better, n_pairs=len(pairs), confidence=confidence)
    if not pairs:
        return out
    cmp = paired_bootstrap([p[0] for p in pairs], [p[1] for p in pairs], confidence=confidence, n_resamples=n_resamples, seed=seed)
    out.base, out.tuned, out.delta = cmp.mean_a, cmp.mean_b, cmp.mean_delta
    out.ci_low, out.ci_high, out.p_value = cmp.ci_low, cmp.ci_high, cmp.p_value
    # a "win" means the better value, so for lower-is-better metrics the direction is flipped
    out.wins_tuned, out.wins_base = (cmp.wins_b, cmp.wins_a) if higher_is_better else (cmp.wins_a, cmp.wins_b)
    out.ties = cmp.ties
    if cmp.ci_low is not None and cmp.ci_high is not None and len(pairs) >= 2:
        good_low, good_high = (cmp.ci_low, cmp.ci_high) if higher_is_better else (-cmp.ci_high, -cmp.ci_low)
        out.improved = True if good_low > 0 else (False if good_high < 0 else None)
    return out


def _align(base: dict[str, list[Any]], tuned: dict[str, list[Any]], metric: str) -> tuple[list[Any], list[Any]]:
    tuned_by_id = dict(zip(tuned.get("id", []), tuned.get(metric, []), strict=False))
    a, b = [], []
    for ident, value in zip(base.get("id", []), base.get(metric, []), strict=False):
        if ident in tuned_by_id:
            a.append(value)
            b.append(tuned_by_id[ident])
    return a, b


def describe(m: MetricComparison) -> str:
    if m.delta is None:
        return f"{m.metric}: not measured"
    verdict = {True: "improved", False: "got worse", None: "no significant change"}[m.improved]
    return (
        f"{m.metric} {m.base:.4f} -> {m.tuned:.4f} (delta {m.delta:+.4f}, {int(m.confidence * 100)}% CI "
        f"[{m.ci_low:+.4f}, {m.ci_high:+.4f}], n={m.n_pairs}): {verdict}"
    )


def compare_evals(
    base: EvalReport, tuned: EvalReport, *, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> EvalComparison:
    """Paired comparison of two reports produced on the same held-out examples."""
    specs = [("loss", False), ("exact_match", True), ("token_f1", True)]
    ids_base, ids_tuned = base.per_example.get("id", []), set(tuned.per_example.get("id", []))
    out = EvalComparison(n_pairs=sum(1 for i in ids_base if i in ids_tuned))
    if out.n_pairs != len(ids_base) or out.n_pairs != len(ids_tuned):
        out.notes.append("the two reports do not cover exactly the same examples; only the intersection is compared")
    for name, higher in specs:
        a, b = _align(base.per_example, tuned.per_example, name)
        if not any(v is not None for v in a) or not any(v is not None for v in b):
            continue
        out.metrics.append(compare_metric(name, a, b, higher_is_better=higher, n_resamples=n_resamples, confidence=confidence, seed=seed))
    a, b = _align(base.per_example, tuned.per_example, "exact_match")
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if pairs:
        out.mcnemar = mcnemar_test([p[0] == 1.0 for p in pairs], [p[1] == 1.0 for p in pairs])
        out.mcnemar_metric = "exact_match"
    if out.n_pairs < 30:
        out.notes.append(f"only {out.n_pairs} paired examples: confidence intervals are wide and bootstrap coverage is approximate")
    out.summary = "; ".join(describe(m) for m in out.metrics) if out.metrics else "no comparable metrics"
    return out
