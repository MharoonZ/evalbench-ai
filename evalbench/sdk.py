"""High-level Python SDK. Everything here runs locally without the API server.

Example::

    from evalbench import run_config, render_report
    result = run_config("examples/llm.yaml")
    print(result.summaries["mock-strong"].pass_rate)
    open("report.html", "w").write(render_report(result, "html"))
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import Dataset, EvaluationTask, ModelConfig, RunResult, RunSpec, RunStatus
from eval_engine.datasets import load_dataset, validate_samples
from eval_engine.reporting import build_manifest
from eval_engine.runners import EvaluationRunner, FileRunStore
from eval_engine.runners.runner import select_samples
from eval_engine.scorers.aggregation import summarize_run
from evalbench.config import ConfigError, RunConfigFile, load_run_config

DEFAULT_RUNS_DIR = ".evalbench/runs"


def evaluate(
    dataset: Dataset,
    task: EvaluationTask,
    models: list[ModelConfig],
    *,
    name: str = "",
    seed: int = 0,
    concurrency: int = 4,
    runs_dir: str | Path | None = DEFAULT_RUNS_DIR,
    run_id: str | None = None,
    on_progress: Any = None,
    cancel: CancellationToken | None = None,
    **spec_kwargs: Any,
) -> RunResult:
    """Run an evaluation. With ``runs_dir`` the run is persisted and can be resumed with ``run_id``."""
    report = validate_samples(dataset.samples)
    if not report.ok:
        raise ConfigError("dataset validation failed", [i.message for i in report.errors])
    store = FileRunStore(runs_dir) if runs_dir is not None else None
    if run_id and store is not None and (store.run_dir(run_id) / "spec.json").exists():
        spec = store.load_spec(run_id)
    else:
        extra = {"run_id": run_id} if run_id else {}
        spec = RunSpec(
            name=name, task=task, models=models, dataset_name=dataset.name, dataset_version=dataset.version,
            dataset_fingerprint=dataset.fingerprint(), seed=seed, concurrency=concurrency, **extra, **spec_kwargs,
        )  # fmt: skip
        if store is not None:
            store.create(spec)
    runner = EvaluationRunner(store=store, on_progress=on_progress)
    result = runner.run_sync(spec, dataset, cancel)
    result.manifest = build_manifest(spec)
    if store is not None:
        (store.run_dir(spec.run_id) / "manifest.json").write_text(__import__("json").dumps(result.manifest, indent=2), encoding="utf-8")
    return result


def run_config(path: str | Path, *, seed: int | None = None, runs_dir: str | Path | None = DEFAULT_RUNS_DIR, **kw: Any) -> RunResult:
    """Run the evaluation described by a YAML file (see ``examples/llm.yaml``)."""
    cfg: RunConfigFile = load_run_config(path)
    dataset = load_dataset(cfg.dataset.path, cfg.dataset.name)
    if cfg.dataset.expected_fingerprint and dataset.fingerprint() != cfg.dataset.expected_fingerprint:
        raise ConfigError(
            f"dataset fingerprint mismatch: expected {cfg.dataset.expected_fingerprint}, file has {dataset.fingerprint()}"
        )
    return evaluate(
        dataset, cfg.task, cfg.models, name=cfg.name, seed=cfg.seed if seed is None else seed, concurrency=cfg.concurrency,
        runs_dir=runs_dir, max_sample_retries=cfg.max_sample_retries, sample_limit=cfg.sample_limit, budget=cfg.budget, **kw,
    )  # fmt: skip


def load_run(run_id: str, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> RunResult:
    """Load a run previously stored by :func:`evaluate` / the CLI."""
    store = FileRunStore(runs_dir)
    if not (store.run_dir(run_id) / "spec.json").exists():
        matches = [r for r in store.list_runs() if r.startswith(run_id)]
        if len(matches) != 1:
            raise FileNotFoundError(f"run '{run_id}' not found in {runs_dir}" + (f" (ambiguous prefix: {matches})" if matches else ""))
        run_id = matches[0]
    spec = store.load_spec(run_id)
    results = sorted(store.load_results(run_id), key=lambda r: (r.model_name, r.sample_id))
    status = store.load_status(run_id)
    manifest_path = store.run_dir(run_id) / "manifest.json"
    import json
    from datetime import datetime

    def _ts(key: str) -> datetime | None:
        return datetime.fromisoformat(status[key]) if status.get(key) else None

    return RunResult(
        spec=spec,
        status=RunStatus(status.get("status", "PENDING")),
        started_at=_ts("started_at"),
        finished_at=_ts("finished_at"),
        results=results,
        summaries=summarize_run(spec, results),
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {},
        status_reason=status.get("status_reason"),
    )


__all__ = ["DEFAULT_RUNS_DIR", "evaluate", "load_run", "run_config", "select_samples"]
