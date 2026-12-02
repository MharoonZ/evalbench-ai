"""Run persistence protocol. The runner only ever talks to this interface."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol

from eval_engine.core.types import RunSpec, RunStatus, SampleResult, SampleStatus


class RunStore(Protocol):
    def load_results(self, run_id: str) -> list[SampleResult]: ...

    def save_result(self, run_id: str, result: SampleResult) -> None: ...

    def set_status(self, run_id: str, status: RunStatus, **info: Any) -> None: ...

    def progress(self, run_id: str, done: int, total: int, failed: int) -> None: ...


class InMemoryRunStore:
    def __init__(self) -> None:
        self.results: dict[str, dict[tuple[str, str], SampleResult]] = {}
        self.status: dict[str, RunStatus] = {}
        self.info: dict[str, dict[str, Any]] = {}
        self.progress_events: list[tuple[int, int, int]] = []
        self._lock = threading.Lock()

    def load_results(self, run_id: str) -> list[SampleResult]:
        return list(self.results.get(run_id, {}).values())

    def save_result(self, run_id: str, result: SampleResult) -> None:
        with self._lock:
            self.results.setdefault(run_id, {})[(result.model_name, result.sample_id)] = result

    def set_status(self, run_id: str, status: RunStatus, **info: Any) -> None:
        self.status[run_id] = status
        self.info.setdefault(run_id, {}).update(info)

    def progress(self, run_id: str, done: int, total: int, failed: int) -> None:
        self.progress_events.append((done, total, failed))


class FileRunStore:
    """Append-only JSONL store used by the CLI (``.evalbench/runs/<run_id>/``).

    Later lines for the same (model, sample) supersede earlier ones, which gives resume semantics with a
    crash-safe append-only log.
    """

    def __init__(self, root: str | Path = ".evalbench/runs") -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def run_dir(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise ValueError(f"invalid run id '{run_id}'")
        return self.root / run_id

    def create(self, spec: RunSpec) -> Path:
        d = self.run_dir(spec.run_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        return d

    def load_spec(self, run_id: str) -> RunSpec:
        return RunSpec.model_validate_json((self.run_dir(run_id) / "spec.json").read_text(encoding="utf-8"))

    def load_results(self, run_id: str) -> list[SampleResult]:
        path = self.run_dir(run_id) / "results.jsonl"
        if not path.exists():
            return []
        latest: dict[tuple[str, str], SampleResult] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = SampleResult.model_validate_json(line)
            except ValueError:
                continue  # torn final line after a crash
            latest[(r.model_name, r.sample_id)] = r
        return list(latest.values())

    def save_result(self, run_id: str, result: SampleResult) -> None:
        path = self.run_dir(run_id) / "results.jsonl"
        with self._lock:
            # A crash can leave a torn final line without a newline; never append onto it.
            torn = False
            if path.exists() and path.stat().st_size:
                with path.open("rb") as rb:
                    rb.seek(-1, 2)
                    torn = rb.read(1) != b"\n"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(("\n" if torn else "") + result.model_dump_json() + "\n")

    def set_status(self, run_id: str, status: RunStatus, **info: Any) -> None:
        path = self.run_dir(run_id) / "status.json"
        current: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
        current.update({"status": status.value, **{k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in info.items()}})
        path.write_text(json.dumps(current, indent=2, default=str), encoding="utf-8")

    def load_status(self, run_id: str) -> dict[str, Any]:
        path = self.run_dir(run_id) / "status.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def progress(self, run_id: str, done: int, total: int, failed: int) -> None:
        return None

    def list_runs(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "spec.json").exists())


def completed_keys(results: list[SampleResult]) -> set[tuple[str, str]]:
    return {(r.model_name, r.sample_id) for r in results if r.status == SampleStatus.COMPLETED}
