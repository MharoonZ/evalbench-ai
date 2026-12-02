"""Experiment manifest: everything needed to explain and reproduce a run."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from eval_engine.core.types import RunSpec, utcnow

TRACKED_PACKAGES = (
    "evalbench", "numpy", "scipy", "pandas", "scikit-learn", "pydantic", "httpx", "torch",
    "transformers", "tokenizers", "peft", "trl", "fastapi", "sqlalchemy", "celery",
)  # fmt: skip


def git_commit(cwd: str | Path | None = None) -> dict[str, Any]:
    git = shutil.which("git")
    if git is None:
        return {"commit": None, "dirty": None, "reason": "git not available"}
    try:
        commit = subprocess.run([git, "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        dirty = bool(subprocess.run([git, "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=5, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.SubprocessError, OSError):
        return {"commit": None, "dirty": None, "reason": "not a git repository"}


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu_info() -> dict[str, Any]:
    """GPU details via NVML when present. Never fabricated: absent hardware is reported as such."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            devices = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                devices.append({"index": i, "name": name.decode() if isinstance(name, bytes) else name, "memory_total_mb": mem.total // 2**20})
            return {"available": bool(devices), "devices": devices}
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        return {"available": False, "devices": [], "reason": f"NVML unavailable ({type(exc).__name__})"}


def hardware_info() -> dict[str, Any]:
    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "memory_gb": mem_gb,
        "python": sys.version.split()[0],
        "gpu": gpu_info(),
    }


def build_manifest(spec: RunSpec | None = None, **extra: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "created_at": utcnow().isoformat(),
        "git": git_commit(),
        "packages": package_versions(),
        "hardware": hardware_info(),
    }
    if spec is not None:
        manifest.update(
            {
                "run_id": spec.run_id,
                "seed": spec.seed,
                "dataset": {"name": spec.dataset_name, "version": spec.dataset_version, "sha256": spec.dataset_fingerprint},
                "config_sha256": spec.config_checksum(),
                "models": [
                    {"name": m.name, "provider": m.provider, "model_id": m.model_id, "revision": m.revision, "config_sha256": m.checksum()}
                    for m in spec.models
                ],
            }
        )
    manifest.update(extra)
    return manifest
