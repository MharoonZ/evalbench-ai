"""Truthful detection of what the fine-tuning laboratory can run on this machine.

Nothing here is aspirational: a method is reported ``runnable`` only when every import it needs succeeds
and the hardware it needs is present *now*. The API and CLI use the same function to refuse work
(``FineTuningUnavailable``) instead of silently degrading, e.g. running "QLoRA" without quantization.
"""

from __future__ import annotations

import importlib.util
from importlib import metadata
from typing import Any

from pydantic import BaseModel, Field

from eval_engine.fine_tuning.errors import FineTuningUnavailable

METHODS = ("sft", "lora", "qlora", "dpo")

_REQUIREMENTS: dict[str, list[str]] = {
    "sft": ["torch", "transformers", "tokenizers"],
    "lora": ["torch", "transformers", "tokenizers", "peft"],
    "qlora": ["torch", "transformers", "tokenizers", "peft", "bitsandbytes", "cuda"],
    "dpo": ["torch", "transformers", "tokenizers"],
}
_REQUIREMENT_TEXT = {
    "torch": "PyTorch (`uv sync --extra torch`)",
    "transformers": "transformers (`uv sync --extra training`)",
    "tokenizers": "tokenizers (`uv sync --extra training`)",
    "peft": "peft (`uv sync --extra training`)",
    "bitsandbytes": "bitsandbytes (`pip install bitsandbytes`; Linux + NVIDIA only)",
    "cuda": "a CUDA-capable NVIDIA GPU visible to PyTorch (4-bit quantized training does not run on CPU)",
}
_DESCRIPTIONS = {
    "sft": "Full supervised fine-tuning: every weight is updated.",
    "lora": "LoRA (PEFT): base weights frozen, low-rank adapter matrices are trained.",
    "qlora": "QLoRA: LoRA on a 4-bit quantized base model (bitsandbytes, CUDA only).",
    "dpo": "Direct Preference Optimization on (prompt, chosen, rejected) triples against a frozen reference "
    "model. Implemented as a native PyTorch loop (TRL's DPOTrainer is not used).",
}


class MethodAvailability(BaseModel):
    method: str
    runnable: bool
    description: str
    requirements: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    reason: str | None = Field(None, description="Why the method cannot run here; None when runnable")
    tested_here: bool = Field(False, description="Covered by this repository's CPU test-suite")


class Capabilities(BaseModel):
    torch: bool
    torch_version: str | None
    cuda: bool
    cuda_device_count: int = 0
    mps: bool = False
    transformers: bool
    tokenizers: bool
    peft: bool
    trl: bool
    bitsandbytes: bool
    accelerate: bool
    versions: dict[str, str | None] = Field(default_factory=dict)
    gpu: dict[str, Any] = Field(default_factory=dict)
    device: str = Field("cpu", description="Device a run started now would execute on")
    mixed_precision: dict[str, Any] = Field(default_factory=dict)
    methods: dict[str, MethodAvailability] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def gpu_details() -> dict[str, Any]:
    """GPU facts from PyTorch itself. Absent hardware is reported as absent, with the reason."""
    if not _has("torch"):
        return {"available": False, "devices": [], "reason": "PyTorch is not installed"}
    import torch

    if not torch.cuda.is_available():
        return {"available": False, "devices": [], "reason": "torch.cuda.is_available() is False (CPU-only build or no NVIDIA GPU)"}
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        devices.append({"index": i, "name": props.name, "memory_total_mb": props.total_memory // 2**20})
    return {"available": True, "devices": devices}


def detect_capabilities() -> Capabilities:
    present = {name: _has(name) for name in ("torch", "transformers", "tokenizers", "peft", "trl", "bitsandbytes", "accelerate")}
    cuda, n_cuda, mps, torch_version = False, 0, False, None
    if present["torch"]:
        import torch

        torch_version = str(torch.__version__)
        cuda = bool(torch.cuda.is_available())
        n_cuda = int(torch.cuda.device_count()) if cuda else 0
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    have = {**present, "cuda": cuda}
    methods = {}
    for method in METHODS:
        missing = [r for r in _REQUIREMENTS[method] if not have.get(r, False)]
        methods[method] = MethodAvailability(
            method=method,
            runnable=not missing,
            description=_DESCRIPTIONS[method],
            requirements=[_REQUIREMENT_TEXT[r] for r in _REQUIREMENTS[method]],
            missing=missing,
            reason=None if not missing else "missing: " + "; ".join(_REQUIREMENT_TEXT[m] for m in missing),
            tested_here=method != "qlora",
        )
    notes = [
        "The bundled demo trains a randomly initialised ~300k-parameter GPT-2-style model on synthetic data. "
        "It demonstrates that the pipeline works, not model quality.",
        "DPO uses EvalBench's native PyTorch implementation of the DPO objective; TRL's DPOTrainer is not invoked.",
    ]
    if not cuda:
        notes.append("No CUDA device: every run executes on CPU and is recorded with executed_on='cpu'. No GPU fine-tuning has been run.")
    return Capabilities(
        torch=present["torch"],
        torch_version=torch_version,
        cuda=cuda,
        cuda_device_count=n_cuda,
        mps=mps,
        transformers=present["transformers"],
        tokenizers=present["tokenizers"],
        peft=present["peft"],
        trl=present["trl"],
        bitsandbytes=present["bitsandbytes"],
        accelerate=present["accelerate"],
        versions={d: _version(d) for d in ("torch", "transformers", "tokenizers", "peft", "trl", "bitsandbytes", "accelerate", "datasets")},
        gpu=gpu_details(),
        device="cuda" if cuda else "cpu",
        mixed_precision={
            "supported": cuda,
            "reason": None if cuda else "automatic mixed precision is only applied on CUDA; on CPU training runs in float32",
        },
        methods=methods,
        notes=notes,
    )


def ensure_method_available(method: str, capabilities: Capabilities | None = None) -> None:
    """Raise :class:`FineTuningUnavailable` (with the requirement list) unless ``method`` can run here."""
    caps = capabilities or detect_capabilities()
    info = caps.methods.get(method)
    if info is None:
        raise FineTuningUnavailable(f"unknown fine-tuning method '{method}' (supported: {', '.join(METHODS)})")
    if not info.runnable:
        raise FineTuningUnavailable(
            f"fine-tuning method '{method}' is unavailable in this deployment - {info.reason}",
            requirements=info.requirements,
            missing=info.missing,
        )
