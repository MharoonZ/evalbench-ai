"""Direct Preference Optimization (Rafailov et al., 2023) on (prompt, chosen, rejected) triples.

Two backends implement the same objective

    L = -log sigmoid( beta * [ (log pi(y_c|x) - log pi_ref(y_c|x)) - (log pi(y_r|x) - log pi_ref(y_r|x)) ] )

* ``trl``    - TRL's ``DPOTrainer`` with a frozen copy of the base model as reference. Logs and
  cancellation are bridged through a ``TrainerCallback``. Intermediate checkpoints, resume and early
  stopping are *not* wired for this backend (one final checkpoint is written by EvalBench).
* ``native`` - the loss below driven by :func:`eval_engine.fine_tuning.trainer.train_loop`, with the
  reference log-probabilities computed once up front (the reference never changes), so no second model
  copy is held in memory and checkpoints / resume / early stopping work exactly as for SFT.

Evaluation is backend-independent: for held-out pairs we measure how often the model assigns a higher
log-probability to the chosen reply than to the rejected one, and the mean log-probability margin.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.core.cancel import CancellationToken
from eval_engine.fine_tuning.config import FineTuneConfig
from eval_engine.fine_tuning.data import PreferenceExample, TruncationStats, _length_stats, encode_completion
from eval_engine.fine_tuning.errors import FineTuningError, FineTuningUnavailable
from eval_engine.fine_tuning.evaluate import EvalComparison, compare_metric, describe
from eval_engine.fine_tuning.trainer import StepPlan, StepRecord, TrainOutcome
from eval_engine.stats import BootstrapResult, bootstrap_ci, mcnemar_test


class EncodedPreference(BaseModel):
    id: str
    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]


class PreferenceEvalReport(BaseModel):
    """Stored in ``training_runs.base_eval`` / ``tuned_eval`` for DPO runs."""

    kind: str = "preference"
    label: str
    n_examples: int
    preference_accuracy: BootstrapResult | None = Field(None, description="Share of pairs with log p(chosen) > log p(rejected)")
    preference_margin: BootstrapResult | None = Field(None, description="Mean of log p(chosen) - log p(rejected), in nats")
    chosen_logprob: float | None = None
    rejected_logprob: float | None = None
    duration_s: float = 0.0
    per_example: dict[str, list[Any]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def encode_preferences(
    tokenizer: Any, examples: Sequence[PreferenceExample], *, max_length: int
) -> tuple[list[EncodedPreference], TruncationStats]:
    """Tokenize preference pairs with the chat template; replies are truncated to fit ``max_length``."""
    kept, lengths = [], []
    stats = TruncationStats(n_examples=len(examples), n_kept=0, max_length=max_length)
    for ex in examples:
        prompt_ids, chosen_ids, _ = encode_completion(tokenizer, ex.prompt_messages, ex.chosen)
        _, rejected_ids, _ = encode_completion(tokenizer, ex.prompt_messages, ex.rejected)
        longest = len(prompt_ids) + max(len(chosen_ids), len(rejected_ids))
        lengths.append(longest)
        stats.completion_tokens_total += len(chosen_ids) + len(rejected_ids)
        room = max_length - len(prompt_ids)
        if room <= 0:
            stats.n_dropped += 1
            stats.completion_tokens_truncated += len(chosen_ids) + len(rejected_ids)
            continue
        if longest > max_length:
            stats.n_truncated += 1
            stats.completion_tokens_truncated += max(0, len(chosen_ids) - room) + max(0, len(rejected_ids) - room)
        kept.append(EncodedPreference(id=ex.id, prompt_ids=prompt_ids, chosen_ids=chosen_ids[:room], rejected_ids=rejected_ids[:room]))
    stats.n_kept = len(kept)
    stats.token_length = _length_stats(lengths)
    return kept, stats


def _batch(prompts: Sequence[list[int]], completions: Sequence[list[int]], pad_token_id: int) -> tuple[Any, Any, Any]:
    import torch

    width = max(len(p) + len(c) for p, c in zip(prompts, completions, strict=True))
    ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(prompts), width), dtype=torch.long)
    completion = torch.zeros((len(prompts), width), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompts, completions, strict=True)):
        ids[i, : len(p) + len(c)] = torch.tensor(p + c, dtype=torch.long)
        attention[i, : len(p) + len(c)] = 1
        completion[i, len(p) : len(p) + len(c)] = True
    return ids, attention, completion


def sequence_logprobs(model: Any, input_ids: Any, attention_mask: Any, completion_mask: Any) -> Any:
    """Sum of log p(token | prefix) over the completion tokens of each row (shape ``[batch]``)."""
    import torch

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1].float()
    targets = input_ids[:, 1:]
    token_logps = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logps * completion_mask[:, 1:].to(token_logps.dtype)).sum(dim=-1)


def completion_logprobs(model: Any, prompts: Sequence[list[int]], completions: Sequence[list[int]], pad_token_id: int) -> Any:
    device = next(model.parameters()).device
    ids, attention, completion = _batch(prompts, completions, pad_token_id)
    return sequence_logprobs(model, ids.to(device), attention.to(device), completion.to(device))


def dpo_loss(policy_chosen: Any, policy_rejected: Any, reference_chosen: Any, reference_rejected: Any, beta: float) -> tuple[Any, dict[str, float]]:
    """The sigmoid DPO loss (mean over the batch) and its usual diagnostics.

    ``reward`` is ``beta * (log pi - log pi_ref)``; ``reward_accuracy`` is the share of pairs whose chosen
    reward exceeds the rejected one. With policy == reference every logit is 0 and the loss is ln 2.
    """
    import torch.nn.functional as F

    logits = (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    loss = -F.logsigmoid(beta * logits).mean()
    detached = logits.detach()
    return loss, {
        "reward_accuracy": float((detached > 0).float().mean()),
        "reward_margin": float(beta * detached.mean()),
    }


def score_preferences(
    model: Any, encoded: Sequence[EncodedPreference], *, pad_token_id: int, batch_size: int = 32
) -> tuple[list[float], list[float]]:
    """(log p(chosen), log p(rejected)) for every pair, without gradients."""
    import torch

    chosen: list[float] = []
    rejected: list[float] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            prompts = [e.prompt_ids for e in chunk]
            chosen += completion_logprobs(model, prompts, [e.chosen_ids for e in chunk], pad_token_id).tolist()
            rejected += completion_logprobs(model, prompts, [e.rejected_ids for e in chunk], pad_token_id).tolist()
    model.train(was_training)
    return chosen, rejected


def evaluate_preferences(
    model: Any,
    encoded: Sequence[EncodedPreference],
    *,
    label: str,
    pad_token_id: int,
    batch_size: int = 32,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PreferenceEvalReport:
    started = time.perf_counter()
    report = PreferenceEvalReport(label=label, n_examples=len(encoded))
    if not encoded:
        report.notes.append("no held-out preference pairs: nothing was evaluated")
        return report
    chosen, rejected = score_preferences(model, encoded, pad_token_id=pad_token_id, batch_size=batch_size)
    margins = [c - r for c, r in zip(chosen, rejected, strict=True)]
    correct = [float(m > 0) for m in margins]
    kwargs: dict[str, Any] = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}
    report.preference_accuracy = bootstrap_ci(correct, **kwargs)
    report.preference_margin = bootstrap_ci(margins, **kwargs)
    report.chosen_logprob = sum(chosen) / len(chosen)
    report.rejected_logprob = sum(rejected) / len(rejected)
    report.per_example = {
        "id": [e.id for e in encoded],
        "preference_margin": margins,
        "preference_accuracy": correct,
        "chosen_logprob": chosen,
        "rejected_logprob": rejected,
    }
    report.notes.append(
        "log-probabilities are summed over reply tokens, so the raw margin also reflects reply length; the paired "
        "tuned-minus-base margin difference cancels that and equals the DPO reward margin divided by beta"
    )
    report.duration_s = round(time.perf_counter() - started, 4)
    return report


def compare_preference_evals(
    base: PreferenceEvalReport, tuned: PreferenceEvalReport, *, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> EvalComparison:
    """Paired comparison on identical held-out pairs (both reports come from the same encoded list)."""
    if base.per_example.get("id") != tuned.per_example.get("id"):
        raise FineTuningError("preference reports must cover the same pairs in the same order")
    out = EvalComparison(n_pairs=len(base.per_example.get("id", [])))
    for name in ("preference_margin", "preference_accuracy"):
        out.metrics.append(
            compare_metric(
                name, base.per_example.get(name, []), tuned.per_example.get(name, []), higher_is_better=True,
                n_resamples=n_resamples, confidence=confidence, seed=seed,
            )  # fmt: skip
        )
    if out.n_pairs:
        out.mcnemar = mcnemar_test([v == 1.0 for v in base.per_example["preference_accuracy"]], [v == 1.0 for v in tuned.per_example["preference_accuracy"]])
        out.mcnemar_metric = "preference_accuracy"
    if out.n_pairs < 30:
        out.notes.append(f"only {out.n_pairs} paired examples: confidence intervals are wide and bootstrap coverage is approximate")
    out.summary = "; ".join(describe(m) for m in out.metrics)
    return out


class NativeDPO:
    """Loss / validation closures for :func:`train_loop`, with cached reference log-probabilities."""

    def __init__(
        self, policy: Any, reference: Any, train: Sequence[EncodedPreference], validation: Sequence[EncodedPreference], *, beta: float,
        pad_token_id: int, eval_batch_size: int = 32,
    ) -> None:  # fmt: skip
        import torch

        self.policy, self.beta, self.pad, self.eval_batch_size = policy, beta, pad_token_id, eval_batch_size
        self.train, self.validation = list(train), list(validation)
        device = next(policy.parameters()).device
        # The reference is frozen, so its log-probabilities are constants of the dataset.
        ref_train = score_preferences(reference, self.train, pad_token_id=pad_token_id, batch_size=eval_batch_size)
        ref_val = score_preferences(reference, self.validation, pad_token_id=pad_token_id, batch_size=eval_batch_size)
        self.ref_train = (torch.tensor(ref_train[0], device=device), torch.tensor(ref_train[1], device=device))
        self.ref_val = (torch.tensor(ref_val[0], device=device), torch.tensor(ref_val[1], device=device))

    def loss(self, indices: list[int]) -> tuple[Any, dict[str, float]]:
        import torch

        chunk = [self.train[i] for i in indices]
        prompts = [e.prompt_ids for e in chunk]
        chosen = completion_logprobs(self.policy, prompts, [e.chosen_ids for e in chunk], self.pad)
        rejected = completion_logprobs(self.policy, prompts, [e.rejected_ids for e in chunk], self.pad)
        index = torch.tensor(indices, device=chosen.device)
        return dpo_loss(chosen, rejected, self.ref_train[0][index], self.ref_train[1][index], self.beta)

    def validation_loss(self) -> float | None:
        import torch

        if not self.validation:
            return None
        chosen, rejected = score_preferences(self.policy, self.validation, pad_token_id=self.pad, batch_size=self.eval_batch_size)
        device = self.ref_val[0].device
        loss, _ = dpo_loss(torch.tensor(chosen, device=device), torch.tensor(rejected, device=device), self.ref_val[0], self.ref_val[1], self.beta)
        return float(loss)


def resolve_backend(cfg: FineTuneConfig) -> tuple[str, str]:
    """Pick the DPO backend and explain the choice (the explanation is stored in the run metrics)."""
    import importlib.util

    has_trl = importlib.util.find_spec("trl") is not None and importlib.util.find_spec("datasets") is not None
    needs_native = [
        name
        for name, wanted in (
            ("resume_from_checkpoint", cfg.training.resume_from_checkpoint is not None),
            ("early_stopping_patience", cfg.training.early_stopping_patience is not None),
        )
        if wanted
    ]
    requested = cfg.dpo.backend
    if requested == "trl":
        if not has_trl:
            raise FineTuningUnavailable(
                "dpo.backend='trl' was requested but TRL is not installed", requirements=["trl and datasets (`uv sync --extra training`)"], missing=["trl"]
            )
        if needs_native:
            raise FineTuningError(f"dpo.backend='trl' does not support {', '.join(needs_native)}; use dpo.backend='native'")
        return "trl", "requested explicitly"
    if requested == "native":
        return "native", "requested explicitly"
    if not has_trl:
        return "native", "TRL is not installed"
    if needs_native:
        return "native", f"{', '.join(needs_native)} is only supported by the native loop"
    return "trl", "TRL is installed"


def _conversational(example: PreferenceExample) -> dict[str, Any]:
    return {
        "prompt": [{"role": m.role, "content": m.content} for m in example.prompt_messages],
        "chosen": [{"role": "assistant", "content": example.chosen}],
        "rejected": [{"role": "assistant", "content": example.rejected}],
    }


def train_dpo_trl(
    policy: Any,
    tokenizer: Any,
    train: Sequence[PreferenceExample],
    validation: Sequence[PreferenceExample],
    cfg: FineTuneConfig,
    plan: StepPlan,
    *,
    device: str,
    work_dir: str,
    on_log: Callable[[StepRecord], None] | None = None,
    cancel: CancellationToken | None = None,
) -> TrainOutcome:
    """Run TRL's ``DPOTrainer`` for ``plan.total_steps`` optimizer steps and translate its logs."""
    from datasets import Dataset
    from datasets.utils import logging as datasets_logging
    from transformers import PrinterCallback, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    t = cfg.training
    outcome = TrainOutcome(plan=plan)
    started = time.perf_counter()

    class Bridge(TrainerCallback):  # type: ignore[misc]
        """Merge TRL's separate train / eval log events into one record per step."""

        def __init__(self) -> None:
            self.pending: StepRecord | None = None

        def flush(self) -> None:
            if self.pending is not None:
                outcome.history.append(self.pending)
                if on_log is not None:
                    on_log(self.pending)
                self.pending = None

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            logs = logs or {}
            if "loss" not in logs and "eval_loss" not in logs:
                return
            step = int(state.global_step)
            if self.pending is not None and self.pending.step != step:
                self.flush()
            if self.pending is None:
                epoch = round(step * t.gradient_accumulation_steps / plan.batches_per_epoch, 4)
                self.pending = StepRecord(step=step, epoch=epoch, elapsed_s=round(time.perf_counter() - started, 4))
            if "loss" in logs:
                self.pending.train_loss = float(logs["loss"])
                self.pending.learning_rate = float(logs["learning_rate"]) if "learning_rate" in logs else None
                for src, dst in (("rewards/accuracies", "reward_accuracy"), ("rewards/margins", "reward_margin")):
                    if src in logs:
                        self.pending.extra[dst] = float(logs[src])
            if "eval_loss" in logs:
                self.pending.eval_loss = float(logs["eval_loss"])
                if outcome.best_eval_loss is None or self.pending.eval_loss < outcome.best_eval_loss:
                    outcome.best_eval_loss, outcome.best_step = self.pending.eval_loss, step

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self.flush()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if cancel is not None and cancel.cancelled:
                control.should_training_stop = True
                outcome.stop_reason = "cancelled"

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self.flush()

    has_validation = bool(validation)
    args = DPOConfig(
        output_dir=work_dir,
        beta=cfg.dpo.beta,
        max_length=cfg.data.max_length,
        max_steps=plan.total_steps,
        per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler,
        warmup_steps=plan.warmup_steps,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm if t.max_grad_norm is not None else 0.0,
        logging_steps=t.logging_steps,
        eval_strategy="steps" if has_validation else "no",
        eval_steps=t.eval_steps if has_validation else None,
        save_strategy="no",
        report_to=[],  # never send metrics to an external tracker
        disable_tqdm=True,
        use_cpu=device == "cpu",
        seed=cfg.seed,
        data_seed=cfg.seed,
        fp16=device == "cuda" and t.mixed_precision == "fp16",
        bf16=device == "cuda" and t.mixed_precision == "bf16",
        dataloader_pin_memory=device == "cuda",
        push_to_hub=False,
    )
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    # TRL / datasets print progress bars and per-step dicts to stdout, which would corrupt `--json` output
    # and worker logs; the same information reaches the caller through the Bridge callback instead.
    bars_were_enabled = datasets_logging.is_progress_bar_enabled()
    datasets_logging.disable_progress_bar()
    try:
        trainer = DPOTrainer(
            model=policy,
            ref_model=reference,
            args=args,
            train_dataset=Dataset.from_list([_conversational(e) for e in train]),
            eval_dataset=Dataset.from_list([_conversational(e) for e in validation]) if has_validation else None,
            processing_class=tokenizer,
            callbacks=[Bridge()],
        )
        trainer.remove_callback(PrinterCallback)
        trainer.train()
    finally:
        if bars_were_enabled:
            datasets_logging.enable_progress_bar()
    policy.eval()
    outcome.final_step = int(trainer.state.global_step)
    outcome.epochs_completed = round(outcome.final_step * t.gradient_accumulation_steps / plan.batches_per_epoch, 4)
    outcome.duration_s = round(time.perf_counter() - started, 4)
    applied = device == "cuda" and t.mixed_precision != "off"
    outcome.mixed_precision = {
        "requested": t.mixed_precision,
        "applied": applied,
        "dtype": {"fp16": "float16", "bf16": "bfloat16"}.get(t.mixed_precision) if applied else None,
        "reason": None if applied else ("not requested" if t.mixed_precision == "off" else "mixed precision is only applied on CUDA; this run executed on CPU in float32"),
    }
    return outcome
