"""End-to-end fine-tuning run: data hygiene -> base evaluation -> training -> tuned evaluation -> comparison.

The same function serves the tiny offline demonstration and real Hub / local models; only
``config.model`` differs. Every artifact is written below ``config.output_dir`` - nothing is uploaded.
"""

from __future__ import annotations

import random
import shutil
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.core.cancel import CancellationToken
from eval_engine.fine_tuning import dpo as dpo_mod
from eval_engine.fine_tuning.capabilities import Capabilities, detect_capabilities, ensure_method_available
from eval_engine.fine_tuning.config import FineTuneConfig, benchmark_dir
from eval_engine.fine_tuning.data import (
    ChatExample,
    ChatMessage,
    DataReport,
    collate,
    load_chat_file,
    load_preference_file,
    prepare_splits,
    tokenize_examples,
    validate_chat_template,
)
from eval_engine.fine_tuning.errors import DataValidationError
from eval_engine.fine_tuning.evaluate import EvalComparison, compare_evals, evaluate_model, mean_loss
from eval_engine.fine_tuning.modeling import (
    LoadedModel,
    apply_lora,
    base_weights_fingerprint,
    count_parameters,
    load_base_model,
    load_model_weights,
    resolve_device,
    save_model_weights,
)
from eval_engine.fine_tuning.tiny import DISCLAIMER
from eval_engine.fine_tuning.trainer import (
    CHECKPOINT_PREFIX,
    INFO_FILE,
    CheckpointInfo,
    StepRecord,
    TrainOutcome,
    directory_digest,
    plan_steps,
    train_loop,
)
from eval_engine.reporting.manifest import hardware_info

StageCallback = Callable[[str, dict[str, Any]], None]


class FineTuneResult(BaseModel):
    status: str = Field("completed", description="completed | cancelled")
    method: str
    base_model: str
    is_synthetic_demo: bool
    disclaimer: str | None = None
    executed_on: str = Field(..., description="'cpu' or 'cuda' - the device the training actually ran on")
    hardware: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    history: list[StepRecord] = Field(default_factory=list)
    checkpoints: list[CheckpointInfo] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    data_report: DataReport
    base_eval: dict[str, Any] = Field(default_factory=dict)
    tuned_eval: dict[str, Any] = Field(default_factory=dict)
    comparison: EvalComparison | None = None
    artifacts: dict[str, str | None] = Field(default_factory=dict)
    config: FineTuneConfig


def memory_snapshot(device: str) -> dict[str, Any]:
    """Peak resident set size of this process and, on CUDA only, peak GPU memory.

    RSS is a process-wide high-water mark: it includes the Python runtime and, inside the API, whatever
    else the worker process did before. GPU memory is ``None`` with a reason when there is no GPU.
    """
    out: dict[str, Any] = {"peak_rss_mb": None, "rss_reason": None, "gpu_peak_memory_mb": None, "gpu_memory_reason": None}
    try:
        import resource  # not available on Windows

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, kilobytes on Linux
        out["peak_rss_mb"] = round(peak / 2**20 if sys.platform == "darwin" else peak / 1024, 1)
    except ImportError:
        out["rss_reason"] = "the 'resource' module is not available on this platform"
    if device == "cuda":
        import torch

        out["gpu_peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    else:
        out["gpu_memory_reason"] = "no CUDA device: the run executed on CPU, so there is no GPU memory to measure"
    return out


def run_hardware(device: str) -> dict[str, Any]:
    import torch

    info = hardware_info()
    info.update({"device": device, "torch_version": str(torch.__version__), "torch_num_threads": torch.get_num_threads(), "cuda_device": None})
    if device == "cuda":
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _write_final_checkpoint(root: Path, model: Any, outcome: TrainOutcome) -> CheckpointInfo:
    """Checkpoint for backends that do not use ``train_loop`` (weights only - it cannot be resumed)."""
    path = root / f"{CHECKPOINT_PREFIX}{outcome.final_step}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    save_model_weights(model, path)
    size, sha = directory_digest(path)
    last = outcome.history[-1] if outcome.history else None
    info = CheckpointInfo(
        step=outcome.final_step,
        epoch=outcome.epochs_completed,
        path=str(path),
        size_bytes=size,
        sha256=sha,
        metrics={"train_loss": last.train_loss if last else None, "eval_loss": last.eval_loss if last else None},
        is_best=False,
        created_at=datetime.now(UTC).isoformat(),
    )
    (path / INFO_FILE).write_text(info.model_dump_json(indent=2), encoding="utf-8")
    return info


def _eval_kwargs(cfg: FineTuneConfig) -> dict[str, Any]:
    e = cfg.evaluation
    return {"n_resamples": e.n_resamples, "confidence": e.confidence, "seed": cfg.seed}


def _check_template(loaded: LoadedModel, examples: list[ChatExample], report: DataReport) -> None:
    report.template = validate_chat_template(loaded.tokenizer, examples)
    if not report.template.ok:
        raise DataValidationError("chat template validation failed: " + "; ".join(report.template.errors), errors=report.template.errors)
    report.warnings.extend(report.template.warnings)


def run_finetune(
    config: FineTuneConfig,
    *,
    on_log: Callable[[StepRecord], None] | None = None,
    on_checkpoint: Callable[[CheckpointInfo], None] | None = None,
    on_stage: StageCallback | None = None,
    cancel: CancellationToken | None = None,
    capabilities: Capabilities | None = None,
) -> FineTuneResult:
    """Execute one fine-tuning run and return everything that should be recorded about it.

    Raises :class:`FineTuningUnavailable` when the method / device / model cannot run here,
    :class:`DataValidationError` for malformed data and :class:`DataContaminationError` when leakage is
    found and ``data.on_contamination == 'fail'``.
    """
    import torch

    threads = config.num_threads or (1 if config.model.kind == "tiny" else None)
    previous_threads = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)  # process-wide in PyTorch; restored below
    try:
        return _run(config, on_log=on_log, on_checkpoint=on_checkpoint, on_stage=on_stage, cancel=cancel, capabilities=capabilities)
    finally:
        if threads is not None:
            torch.set_num_threads(previous_threads)


def _run(
    config: FineTuneConfig,
    *,
    on_log: Callable[[StepRecord], None] | None,
    on_checkpoint: Callable[[CheckpointInfo], None] | None,
    on_stage: StageCallback | None,
    cancel: CancellationToken | None,
    capabilities: Capabilities | None,
) -> FineTuneResult:
    import torch

    started = time.perf_counter()
    cfg = config.model_copy(deep=True)
    ensure_method_available(cfg.method, capabilities or detect_capabilities())
    device = resolve_device(cfg.device)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root = output_dir / "checkpoints"
    stage = on_stage or (lambda name, payload: None)
    _seed_everything(cfg.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    loaded = load_base_model(cfg, device, output_dir)
    model, tokenizer = loaded.model, loaded.tokenizer
    pad = int(tokenizer.pad_token_id)
    base_counts = count_parameters(model)
    hardware = run_hardware(device)
    stage("model_loaded", {"hardware": hardware, "executed_on": device, "base_parameters": base_counts.total, "model": loaded.info})

    result = FineTuneResult(
        method=cfg.method,
        base_model=cfg.model.label,
        is_synthetic_demo=cfg.is_synthetic_demo,
        disclaimer=DISCLAIMER if cfg.model.kind == "tiny" else None,
        executed_on=device,
        hardware=hardware,
        data_report=DataReport(),
        config=cfg,
    )
    t, e = cfg.training, cfg.evaluation
    lora_fingerprint_before: str | None = None
    dpo_backend: dict[str, str] | None = None

    if cfg.method == "dpo":
        default = cfg.dpo.preferences_train_path is None
        train_path = cfg.dpo.preferences_train_path or str(benchmark_dir() / "preferences_train.jsonl")
        test_path = cfg.dpo.preferences_test_path or (str(benchmark_dir() / "preferences_test.jsonl") if default else None)
        splits, report = prepare_splits(
            load_preference_file(train_path), None, load_preference_file(test_path) if test_path else None, cfg.data, seed=cfg.seed, kind="preference"
        )
        report.is_synthetic = default
        report.sources = {"train": train_path, "test": test_path}
        _check_template(loaded, [ChatExample(id=p.id, messages=[*p.prompt_messages, ChatMessage(role="assistant", content=p.chosen)]) for p in splits["train"]], report)
        encoded = {}
        for name in ("train", "validation", "test"):
            encoded[name], report.tokenization[name] = dpo_mod.encode_preferences(tokenizer, splits[name], max_length=cfg.data.max_length)
        if not encoded["train"]:
            raise DataValidationError("no preference pair fits into data.max_length")
        kept_ids = {p.id for p in encoded["train"]}
        train_prefs = [p for p in splits["train"] if p.id in kept_ids]
        result.data_report = report
        stage("data_prepared", {"data_report": report.model_dump(mode="json")})

        pref_base = dpo_mod.evaluate_preferences(model, encoded["test"], label="base", pad_token_id=pad, batch_size=t.eval_batch_size, **_eval_kwargs(cfg))
        result.base_eval = pref_base.model_dump(mode="json")
        stage("pref_baseuated", {"base_eval": result.base_eval})

        backend, why = dpo_mod.resolve_backend(cfg)
        dpo_backend = {"backend": backend, "reason": why}
        if cfg.dpo.use_lora:
            ensure_method_available("lora", capabilities)
            lora_fingerprint_before = base_weights_fingerprint(model)
            model = apply_lora(model, cfg.lora)
        else:
            for p in model.parameters():
                p.requires_grad_(True)
        counts = count_parameters(model)
        plan = plan_steps(len(encoded["train"]), t)
        stage("training_started", {"plan": plan.model_dump(), "parameters": counts.model_dump(), "dpo_backend": dpo_backend})
        torch.manual_seed(cfg.seed + 1)
        if backend == "trl":
            outcome = dpo_mod.train_dpo_trl(
                model, tokenizer, train_prefs, splits["validation"], cfg, plan, device=device, work_dir=str(output_dir / "trl"), on_log=on_log, cancel=cancel
            )
            if not outcome.cancelled:
                info = _write_final_checkpoint(checkpoint_root, model, outcome)
                outcome.checkpoints = [info]
                if on_checkpoint is not None:
                    on_checkpoint(info)
        else:
            native = dpo_mod.NativeDPO(model, model, encoded["train"], encoded["validation"], beta=cfg.dpo.beta, pad_token_id=pad, eval_batch_size=t.eval_batch_size)
            outcome = train_loop(
                model, n_examples=len(encoded["train"]), loss_fn=native.loss, eval_fn=native.validation_loss if encoded["validation"] else None, cfg=t,
                checkpoint_root=checkpoint_root, save_weights=lambda p: save_model_weights(model, p), load_weights=lambda p: load_model_weights(model, p),
                seed=cfg.seed, device=device, on_log=on_log, on_checkpoint=on_checkpoint, cancel=cancel,
            )  # fmt: skip
        if not outcome.cancelled:
            pref_tuned = dpo_mod.evaluate_preferences(model, encoded["test"], label="tuned", pad_token_id=pad, batch_size=t.eval_batch_size, **_eval_kwargs(cfg))
            result.tuned_eval = pref_tuned.model_dump(mode="json")
            if encoded["test"]:
                result.comparison = dpo_mod.compare_preference_evals(pref_base, pref_tuned, **_eval_kwargs(cfg))
    else:
        default = cfg.data.train_path is None
        train_path = cfg.data.train_path or str(benchmark_dir() / "instruct_train.jsonl")
        test_path = cfg.data.test_path or (str(benchmark_dir() / "instruct_test.jsonl") if default else None)
        splits, report = prepare_splits(
            load_chat_file(train_path),
            load_chat_file(cfg.data.validation_path) if cfg.data.validation_path else None,
            load_chat_file(test_path) if test_path else None,
            cfg.data,
            seed=cfg.seed,
        )
        report.is_synthetic = default
        report.sources = {"train": train_path, "validation": cfg.data.validation_path, "test": test_path}
        _check_template(loaded, splits["train"], report)
        train_enc, report.tokenization["train"] = tokenize_examples(tokenizer, splits["train"], max_length=cfg.data.max_length, train_on_prompt=cfg.data.train_on_prompt)
        val_enc, report.tokenization["validation"] = tokenize_examples(tokenizer, splits["validation"], max_length=cfg.data.max_length)
        _, report.tokenization["test"] = tokenize_examples(tokenizer, splits["test"], max_length=cfg.data.max_length)
        if not train_enc:
            raise DataValidationError("no training example fits into data.max_length (every completion is truncated away)")
        for name, stats in report.tokenization.items():
            if stats.n_truncated or stats.n_dropped:
                report.warnings.append(f"{name}: {stats.n_truncated} example(s) truncated and {stats.n_dropped} dropped at max_length={stats.max_length}")
        result.data_report = report
        stage("data_prepared", {"data_report": report.model_dump(mode="json")})

        eval_kwargs = {
            "max_length": cfg.data.max_length, "generate": e.generate, "max_new_tokens": e.max_new_tokens, "batch_size": t.eval_batch_size,
            "keep_examples": e.keep_examples, **_eval_kwargs(cfg),
        }  # fmt: skip
        base_eval = evaluate_model(model, tokenizer, splits["test"], label="base", **eval_kwargs)
        result.base_eval = base_eval.model_dump(mode="json")
        stage("base_evaluated", {"base_eval": result.base_eval})

        if cfg.method in ("lora", "qlora"):
            lora_fingerprint_before = base_weights_fingerprint(model)
            model = apply_lora(model, cfg.lora)
        else:
            for p in model.parameters():
                p.requires_grad_(True)
        counts = count_parameters(model)
        plan = plan_steps(len(train_enc), t)
        stage("training_started", {"plan": plan.model_dump(), "parameters": counts.model_dump()})

        def loss_fn(indices: list[int]) -> Any:
            batch = collate([train_enc[i] for i in indices], pad)
            return model(**{k: v.to(device) for k, v in batch.items()}).loss

        torch.manual_seed(cfg.seed + 1)
        outcome = train_loop(
            model, n_examples=len(train_enc), loss_fn=loss_fn,
            eval_fn=(lambda: mean_loss(model, val_enc, pad_token_id=pad, batch_size=t.eval_batch_size)) if val_enc else None,
            cfg=t, checkpoint_root=checkpoint_root, save_weights=lambda p: save_model_weights(model, p),
            load_weights=lambda p: load_model_weights(model, p), seed=cfg.seed, device=device, on_log=on_log, on_checkpoint=on_checkpoint, cancel=cancel,
        )  # fmt: skip
        if not outcome.cancelled:
            tuned_eval = evaluate_model(model, tokenizer, splits["test"], label="tuned", **eval_kwargs)
            result.tuned_eval = tuned_eval.model_dump(mode="json")
            if splits["test"]:
                result.comparison = compare_evals(base_eval, tuned_eval, **_eval_kwargs(cfg))

    final_dir: Path | None = None
    if not outcome.cancelled:
        final_dir = output_dir / "final"
        if final_dir.exists():
            shutil.rmtree(final_dir)
        final_dir.mkdir(parents=True)
        save_model_weights(model, final_dir)
        tokenizer.save_pretrained(str(final_dir))

    uses_adapter = lora_fingerprint_before is not None or cfg.method in ("lora", "qlora")
    fingerprint_after = base_weights_fingerprint(model) if uses_adapter else None
    result.status = "cancelled" if outcome.cancelled else "completed"
    result.history = outcome.history
    result.checkpoints = outcome.checkpoints
    result.parameters = {
        "total": counts.total,
        "trainable": counts.trainable,
        "trainable_percent": round(counts.trainable_percent, 4),
        "base_total": base_counts.total,
        "adapter": counts.total - base_counts.total if uses_adapter else 0,
    }
    last_train = next((r.train_loss for r in reversed(outcome.history) if r.train_loss is not None), None)
    first_train = next((r.train_loss for r in outcome.history if r.train_loss is not None), None)
    result.metrics = {
        "steps": outcome.final_step,
        "planned_steps": outcome.plan.total_steps,
        "epochs": outcome.epochs_completed,
        "effective_batch_size": outcome.plan.effective_batch_size,
        "warmup_steps": outcome.plan.warmup_steps,
        "first_train_loss": first_train,
        "final_train_loss": last_train,
        "best_eval_loss": outcome.best_eval_loss,
        "best_step": outcome.best_step,
        "loaded_best_checkpoint": outcome.loaded_best,
        "stopped_early": outcome.stopped_early,
        "stop_reason": outcome.stop_reason,
        "resumed_from": outcome.resumed_from,
        "resumed_at_step": outcome.resumed_at_step,
        "train_duration_s": outcome.duration_s,
        "total_duration_s": round(time.perf_counter() - started, 4),
        "mixed_precision": outcome.mixed_precision,
        "memory": memory_snapshot(device),
        "model": loaded.info,
        "dpo": dpo_backend,
        "lora_base_weights_unchanged": (
            None if not uses_adapter or lora_fingerprint_before is None or fingerprint_after is None else lora_fingerprint_before == fingerprint_after
        ),
    }
    result.artifacts = {
        "output_dir": str(output_dir),
        "checkpoints_dir": str(checkpoint_root),
        "final_model_dir": str(final_dir) if final_dir else None,
        "base_model_dir": loaded.info.get("base_model_dir"),
    }
    return result

