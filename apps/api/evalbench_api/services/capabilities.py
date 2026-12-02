"""Honest reporting of which optional capabilities exist in this deployment."""

from __future__ import annotations

import importlib.util
import shutil
from typing import Any

from eval_engine.reporting.manifest import gpu_info


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def optional_capabilities() -> dict[str, Any]:
    gpu = gpu_info()
    torch_cuda = False
    if _has("torch"):
        try:
            import torch

            torch_cuda = bool(torch.cuda.is_available())
        except Exception:
            torch_cuda = False
    return {
        "torch": _has("torch"),
        "cuda": torch_cuda,
        "gpu": gpu,
        "transformers": _has("transformers"),
        "peft": _has("peft"),
        "trl": _has("trl"),
        "bitsandbytes": _has("bitsandbytes"),
        "sentence_transformers": _has("sentence_transformers"),
        "vllm": _has("vllm"),
        "deepeval": _has("deepeval"),
        "inspect_ai": _has("inspect_ai"),
        "langgraph": _has("langgraph"),
        "mlflow": _has("mlflow"),
        "boto3": _has("boto3"),
        "weasyprint": _has("weasyprint"),
        "docker_cli": shutil.which("docker") is not None,
    }
