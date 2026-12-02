"""A small, explicit PyTorch training loop shared by SFT, LoRA and native DPO.

Why not ``transformers.Trainer``? The laboratory has to (a) stream per-step loss / learning rate to a
database while training, (b) cancel cooperatively, (c) resume *bit-exactly* from a checkpoint on CPU and
(d) be readable in an afternoon. A loop of ~200 lines with a pluggable loss function does that without
callbacks into a framework, and the same loop drives the DPO objective.

Determinism: the order of examples in epoch ``e`` depends only on ``(seed, e)``, never on the global RNG,
and a checkpoint stores the optimizer, scheduler and torch RNG state. Resuming at step ``s`` therefore
replays exactly the batches an uninterrupted run would have seen.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.core.cancel import CancellationToken
from eval_engine.fine_tuning.config import TrainingConfig
from eval_engine.fine_tuning.errors import FineTuningError

CHECKPOINT_PREFIX = "checkpoint-"
STATE_FILE = "trainer_state.pt"
INFO_FILE = "checkpoint.json"
_NON_WEIGHT_FILES = {STATE_FILE, INFO_FILE}


class StepRecord(BaseModel):
    """One point of the loss curves (stored in ``training_runs.history``)."""

    step: int
    epoch: float
    train_loss: float | None = None
    eval_loss: float | None = None
    learning_rate: float | None = None
    elapsed_s: float = 0.0
    extra: dict[str, float] = Field(default_factory=dict)


class CheckpointInfo(BaseModel):
    step: int
    epoch: float
    path: str
    size_bytes: int
    sha256: str = Field(..., description="sha256 over the weight files (name + bytes), excluding trainer state")
    metrics: dict[str, float | None] = Field(default_factory=dict)
    is_best: bool = False
    created_at: str = ""


class StepPlan(BaseModel):
    n_examples: int
    batches_per_epoch: int
    total_steps: int
    warmup_steps: int
    effective_batch_size: int


class TrainOutcome(BaseModel):
    history: list[StepRecord] = Field(default_factory=list)
    checkpoints: list[CheckpointInfo] = Field(default_factory=list)
    plan: StepPlan
    final_step: int = 0
    epochs_completed: float = 0.0
    best_step: int | None = None
    best_eval_loss: float | None = None
    loaded_best: bool = False
    stopped_early: bool = False
    stop_reason: str = "completed"
    resumed_from: str | None = None
    resumed_at_step: int | None = None
    duration_s: float = 0.0
    mixed_precision: dict[str, Any] = Field(default_factory=dict)

    @property
    def cancelled(self) -> bool:
        return self.stop_reason == "cancelled"


LossFn = Callable[[list[int]], Any]
EvalFn = Callable[[], float | None]


def plan_steps(n_examples: int, cfg: TrainingConfig) -> StepPlan:
    """Translate epochs / batch size / accumulation into optimizer steps.

    Micro-batches form one continuous stream across epochs and the optimizer steps every
    ``gradient_accumulation_steps`` micro-batches, so an accumulation group may straddle an epoch boundary.
    """
    if n_examples <= 0:
        raise FineTuningError("cannot train on an empty dataset")
    batches = math.ceil(n_examples / cfg.batch_size)
    total = cfg.max_steps or max(1, math.ceil(cfg.num_epochs * batches / cfg.gradient_accumulation_steps))
    warmup = cfg.warmup_steps or round(cfg.warmup_ratio * total)
    return StepPlan(
        n_examples=n_examples,
        batches_per_epoch=batches,
        total_steps=total,
        warmup_steps=min(warmup, max(total - 1, 0)),
        effective_batch_size=cfg.batch_size * cfg.gradient_accumulation_steps,
    )


def lr_multiplier(step: int, *, total_steps: int, warmup_steps: int, schedule: str) -> float:
    """Learning-rate factor for 0-based optimizer step ``step`` (linear warm-up, then the schedule)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / (warmup_steps + 1)
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        return 1.0 - progress
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown lr schedule '{schedule}'")


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """Shuffled example indices for one epoch - a pure function of ``(n, seed, epoch)``."""
    import torch

    generator = torch.Generator().manual_seed((seed * 1_000_003 + epoch * 7_919 + 17) % (2**63 - 1))
    return [int(i) for i in torch.randperm(n, generator=generator).tolist()]


def micro_batch(n: int, batch_size: int, seed: int, index: int) -> tuple[list[int], int]:
    """Indices of the ``index``-th micro-batch of the continuous stream, and the epoch it belongs to."""
    per_epoch = math.ceil(n / batch_size)
    epoch, position = divmod(index, per_epoch)
    order = epoch_order(n, seed, epoch)
    return order[position * batch_size : (position + 1) * batch_size], epoch


def directory_digest(path: Path) -> tuple[int, str]:
    """Total size of a checkpoint (weights + trainer state) and a sha256 over its weight files only
    (so identical weights give an identical digest, whatever the timings stored in the trainer state)."""
    digest = hashlib.sha256()
    size = 0
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        if file.name == INFO_FILE:
            continue  # the description of the checkpoint is not part of the checkpoint
        size += file.stat().st_size
        if file.name in _NON_WEIGHT_FILES:
            continue
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return size, digest.hexdigest()


def list_checkpoints(checkpoint_root: Path) -> list[CheckpointInfo]:
    """Checkpoints found on disk (those with a complete ``checkpoint.json``), ordered by step."""
    found = []
    if checkpoint_root.is_dir():
        for child in checkpoint_root.iterdir():
            info = child / INFO_FILE
            if child.is_dir() and re.fullmatch(rf"{CHECKPOINT_PREFIX}\d+", child.name) and info.is_file():
                try:
                    found.append(CheckpointInfo.model_validate_json(info.read_text(encoding="utf-8")))
                except ValueError:
                    continue  # half-written checkpoint from a crashed run: ignore rather than resume from it
    return sorted(found, key=lambda c: c.step)


def resolve_resume(checkpoint_root: Path, requested: str | None) -> Path | None:
    if not requested:
        return None
    if requested == "latest":
        existing = list_checkpoints(checkpoint_root)
        return Path(existing[-1].path) if existing else None
    path = Path(requested)
    if not (path / STATE_FILE).is_file():
        raise FineTuningError(f"cannot resume: '{requested}' is not a checkpoint directory (no {STATE_FILE})")
    return path


def _mixed_precision(cfg: TrainingConfig, device: str) -> dict[str, Any]:
    if cfg.mixed_precision == "off":
        return {"requested": "off", "applied": False, "dtype": None, "reason": "not requested"}
    if device != "cuda":
        return {
            "requested": cfg.mixed_precision,
            "applied": False,
            "dtype": None,
            "reason": "mixed precision is only applied on CUDA; this run executed on CPU in float32",
        }
    return {"requested": cfg.mixed_precision, "applied": True, "dtype": "float16" if cfg.mixed_precision == "fp16" else "bfloat16", "reason": None}


def train_loop(
    model: Any,
    *,
    n_examples: int,
    loss_fn: LossFn,
    eval_fn: EvalFn | None,
    cfg: TrainingConfig,
    checkpoint_root: Path,
    save_weights: Callable[[Path], None],
    load_weights: Callable[[Path], None],
    seed: int = 0,
    device: str = "cpu",
    on_log: Callable[[StepRecord], None] | None = None,
    on_checkpoint: Callable[[CheckpointInfo], None] | None = None,
    cancel: CancellationToken | None = None,
) -> TrainOutcome:
    """Optimise the parameters of ``model`` that require gradients.

    ``loss_fn(indices)`` returns the mean loss of the given training examples (a tensor, or
    ``(tensor, {"metric": float})``); ``eval_fn()`` returns the validation loss or ``None``.
    """
    import torch

    plan = plan_steps(n_examples, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise FineTuningError("the model has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_multiplier(s, total_steps=plan.total_steps, warmup_steps=plan.warmup_steps, schedule=cfg.lr_scheduler)
    )
    amp = _mixed_precision(cfg, device)
    amp_dtype = getattr(torch, amp["dtype"]) if amp["applied"] else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp["dtype"] == "float16") if amp["applied"] else None

    outcome = TrainOutcome(plan=plan, mixed_precision=amp)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    step = 0
    evals_without_improvement = 0
    checkpoints: dict[int, CheckpointInfo] = {}

    resume_path = resolve_resume(checkpoint_root, cfg.resume_from_checkpoint)
    if resume_path is not None:
        state = torch.load(resume_path / STATE_FILE, map_location="cpu", weights_only=True)
        if int(state["total_steps"]) != plan.total_steps or int(state["n_examples"]) != n_examples:
            raise FineTuningError(
                "cannot resume: the checkpoint was written for a different schedule "
                f"({state['total_steps']} steps over {state['n_examples']} examples, now {plan.total_steps} over {n_examples})"
            )
        load_weights(resume_path)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        step = int(state["step"])
        evals_without_improvement = int(state["evals_without_improvement"])
        outcome.best_eval_loss, outcome.best_step = state["best_eval_loss"], state["best_step"]
        outcome.history = [StepRecord.model_validate(r) for r in json.loads(state["history"])]
        outcome.resumed_from, outcome.resumed_at_step = str(resume_path), step
        # Only checkpoints up to the resume point are still valid descriptions of this run.
        for info in list_checkpoints(checkpoint_root):
            if info.step <= step:
                checkpoints[info.step] = info
            else:
                shutil.rmtree(info.path, ignore_errors=True)

    def save(record: StepRecord) -> None:
        path = checkpoint_root / f"{CHECKPOINT_PREFIX}{record.step}"
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        save_weights(path)
        torch.save(
            {
                "step": record.step,
                "total_steps": plan.total_steps,
                "n_examples": n_examples,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "best_eval_loss": outcome.best_eval_loss,
                "best_step": outcome.best_step,
                "evals_without_improvement": evals_without_improvement,
                "history": json.dumps([r.model_dump() for r in outcome.history]),
            },
            path / STATE_FILE,
        )
        size, sha = directory_digest(path)
        info = CheckpointInfo(
            step=record.step,
            epoch=record.epoch,
            path=str(path),
            size_bytes=size,
            sha256=sha,
            metrics={"train_loss": record.train_loss, "eval_loss": record.eval_loss, "learning_rate": record.learning_rate},
            is_best=outcome.best_step == record.step,
            created_at=datetime.now(UTC).isoformat(),
        )
        checkpoints[record.step] = info
        for other in checkpoints.values():
            other.is_best = other.step == outcome.best_step
        # Retention: the K newest plus the best one. Everything else is deleted from disk.
        keep = set(sorted(checkpoints)[-cfg.keep_last_k :])
        if outcome.best_step is not None:
            keep.add(outcome.best_step)
        for old in [s for s in checkpoints if s not in keep]:
            shutil.rmtree(checkpoints.pop(old).path, ignore_errors=True)
        for kept in checkpoints.values():
            Path(kept.path, INFO_FILE).write_text(kept.model_dump_json(indent=2), encoding="utf-8")
        if on_checkpoint is not None:
            on_checkpoint(info)

    started = time.perf_counter()
    elapsed_before = outcome.history[-1].elapsed_s if outcome.history else 0.0
    accumulation = cfg.gradient_accumulation_steps
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < plan.total_steps:
        if cancel is not None and cancel.cancelled:
            outcome.stop_reason = "cancelled"
            break
        loss_sum = 0.0
        extras: dict[str, float] = {}
        for k in range(accumulation):
            indices, _ = micro_batch(n_examples, cfg.batch_size, seed, step * accumulation + k)
            if amp_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    result = loss_fn(indices)
            else:
                result = loss_fn(indices)
            loss, extra = result if isinstance(result, tuple) else (result, {})
            if not bool(torch.isfinite(loss)):
                raise FineTuningError(f"the training loss became non-finite at step {step + 1}; lower the learning rate")
            scaled = loss / accumulation
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            loss_sum += float(loss.detach())
            for name, value in extra.items():
                extras[name] = extras.get(name, 0.0) + float(value) / accumulation
        if scaler is not None:
            scaler.unscale_(optimizer)
        if cfg.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        lr_used = float(optimizer.param_groups[0]["lr"])
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        is_last = step == plan.total_steps
        record = StepRecord(
            step=step,
            epoch=round(step * accumulation / plan.batches_per_epoch, 4),
            train_loss=loss_sum / accumulation,
            learning_rate=lr_used,
            elapsed_s=round(elapsed_before + time.perf_counter() - started, 4),
            extra=extras,
        )
        improved = False
        if eval_fn is not None and (step % cfg.eval_steps == 0 or is_last):
            model.eval()
            record.eval_loss = eval_fn()
            model.train()
            if record.eval_loss is not None:
                if outcome.best_eval_loss is None or record.eval_loss < outcome.best_eval_loss - cfg.early_stopping_min_delta:
                    outcome.best_eval_loss, outcome.best_step = record.eval_loss, step
                    evals_without_improvement, improved = 0, True
                else:
                    evals_without_improvement += 1
        logged = step % cfg.logging_steps == 0 or record.eval_loss is not None or is_last
        if logged:
            outcome.history.append(record)
        stop_early = (
            cfg.early_stopping_patience is not None and record.eval_loss is not None and evals_without_improvement >= cfg.early_stopping_patience
        )
        scheduled = cfg.save_steps is not None and step % cfg.save_steps == 0
        if scheduled or is_last or stop_early or (improved and cfg.save_best):
            save(record)
        if logged and on_log is not None:
            on_log(record)
        if stop_early and not is_last:
            outcome.stopped_early = True
            outcome.stop_reason = f"early stopping: validation loss did not improve for {evals_without_improvement} evaluation(s)"
            break

    model.eval()
    outcome.final_step = step
    outcome.epochs_completed = round(step * accumulation / plan.batches_per_epoch, 4)
    outcome.duration_s = round(elapsed_before + time.perf_counter() - started, 4)
    outcome.checkpoints = [checkpoints[s] for s in sorted(checkpoints)]
    best = checkpoints.get(outcome.best_step) if outcome.best_step is not None else None
    if cfg.load_best_at_end and best is not None and best.step != step and not outcome.cancelled:
        load_weights(Path(best.path))
        outcome.loaded_best = True
    return outcome
