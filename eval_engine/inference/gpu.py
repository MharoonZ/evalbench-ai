"""Optional NVIDIA GPU monitoring through NVML.

The sampler only reports what NVML returned. On a host without ``pynvml``, without an NVIDIA driver or
without devices it reports ``available=False`` and the reason; it never substitutes zeros.

NVML observes the *local* machine. When the benchmark targets a remote endpoint the GPUs doing the work
are elsewhere, so local readings say nothing about the server; callers are told so through ``scope_note``.
The NVML code path is exercised in tests with a fake module only: it has not been run against real
hardware in this repository's CI environment.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import defaultdict
from typing import Any

from eval_engine.inference.stats import distribution, downsample
from eval_engine.inference.types import GpuDeviceStats, GpuReport, GpuSample

MAX_GPU_SAMPLES = 2000


def load_nvml() -> tuple[Any | None, str | None]:
    """Import and initialise NVML. Returns ``(module, None)`` or ``(None, reason)``."""
    try:
        import pynvml
    except ImportError:
        return None, "pynvml is not installed (install nvidia-ml-py on a host with an NVIDIA GPU)"
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return (
            None,
            f"NVML could not be initialised ({type(exc).__name__}: {exc}); no NVIDIA driver/GPU on this host",
        )
    return pynvml, None


class GpuSampler:
    """Samples utilisation and memory of every NVML device on a background thread.

    A thread (not an asyncio task) is used so that sampling keeps its cadence while the event loop is
    saturated by the load generator. ``nvml`` may be injected for testing; when it is ``None`` the real
    module is loaded lazily.
    """

    def __init__(self, interval_s: float = 0.5, nvml: Any | None = None) -> None:
        self.interval_s = interval_s
        self._nvml = nvml
        self._owns_nvml = nvml is None
        self.reason: str | None = None
        self._handles: list[tuple[int, str, float, Any]] = []
        self._samples: list[GpuSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self.read_failures = 0

    @property
    def available(self) -> bool:
        return bool(self._handles)

    def start(self) -> bool:
        """Begin sampling. Returns False (with ``reason`` set) when no GPU can be monitored."""
        if self._nvml is None:
            self._nvml, self.reason = load_nvml()
            if self._nvml is None:
                return False
        nvml = self._nvml
        try:
            for i in range(int(nvml.nvmlDeviceGetCount())):
                handle = nvml.nvmlDeviceGetHandleByIndex(i)
                name = nvml.nvmlDeviceGetName(handle)
                total = float(nvml.nvmlDeviceGetMemoryInfo(handle).total) / 2**20
                self._handles.append(
                    (i, name.decode() if isinstance(name, bytes) else str(name), total, handle)
                )
        except Exception as exc:
            self._handles = []
            self.reason = f"NVML device enumeration failed ({type(exc).__name__}: {exc})"
            return False
        if not self._handles:
            self.reason = "NVML is available but reports no GPU devices"
            return False
        self._t0 = time.perf_counter()
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self._thread.start()
        return True

    def _sample_once(self) -> None:
        nvml: Any = self._nvml
        t = time.perf_counter() - self._t0
        for index, _name, _total, handle in self._handles:
            try:
                util = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                used = float(nvml.nvmlDeviceGetMemoryInfo(handle).used) / 2**20
            except Exception:  # a failed read is a missing sample, not a zero
                self.read_failures += 1
                continue
            self._samples.append(GpuSample(t_s=t, index=index, utilization_pct=util, memory_used_mb=used))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def stop(self) -> GpuReport:
        """Stop sampling and return the report."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._sample_once()
        report = self.report()
        if self._owns_nvml and self._nvml is not None:
            with contextlib.suppress(Exception):  # shutdown failure cannot affect collected samples
                self._nvml.nvmlShutdown()
        return report

    def report(self) -> GpuReport:
        if not self._handles:
            return GpuReport(available=False, reason=self.reason or "GPU sampler was not started")
        by_device: dict[int, list[GpuSample]] = defaultdict(list)
        for s in self._samples:
            by_device[s.index].append(s)
        devices = []
        for index, name, total, _handle in self._handles:
            util = distribution(s.utilization_pct for s in by_device[index])
            mem = distribution(s.memory_used_mb for s in by_device[index])
            if util is None or mem is None:
                continue
            devices.append(
                GpuDeviceStats(
                    index=index, name=name, memory_total_mb=total, utilization_pct=util, memory_used_mb=mem
                )
            )
        if not devices:
            return GpuReport(available=False, reason="NVML devices were found but no sample could be read")
        return GpuReport(available=True, devices=devices, samples=downsample(self._samples, MAX_GPU_SAMPLES))


def gpu_unavailable(reason: str) -> GpuReport:
    return GpuReport(available=False, reason=reason)
