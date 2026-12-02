"""Test doubles shared by the inference unit tests."""

from __future__ import annotations

from types import SimpleNamespace


class FakeNvml:
    """Stand-in for pynvml to exercise the sampling code path (NOT real hardware)."""

    def __init__(self, count: int = 1, fail_init: bool = False) -> None:
        self.count, self.calls = count, 0

    def nvmlDeviceGetCount(self) -> int:
        return self.count

    def nvmlDeviceGetHandleByIndex(self, i: int) -> int:
        return i

    def nvmlDeviceGetName(self, _h: int) -> bytes:
        return b"Fake GPU"

    def nvmlDeviceGetMemoryInfo(self, _h: int) -> SimpleNamespace:
        return SimpleNamespace(total=8 * 2**30, used=(1 + self.calls % 2) * 2**30)

    def nvmlDeviceGetUtilizationRates(self, _h: int) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(gpu=40.0 if self.calls % 2 else 60.0)
