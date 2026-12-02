"""Core commands: models, dataset, run, compare, report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from eval_engine.core.types import RunResult, RunStatus
from eval_engine.datasets import DatasetParseError, export_samples, load_dataset, validate_samples
from eval_engine.providers import list_providers
from eval_engine.providers.mock import MOCK_PROFILES
from eval_engine.reporting import (
    FORMATS,
    ReportUnavailable,
    check_regressions,
    compare_models,
    compare_runs,
    render_report,
)
from eval_engine.scorers import list_scorers
from evalbench.cli.common import config_error, console, emit_json, fail
from evalbench.config import ConfigError, load_run_config
from evalbench.exit_codes import ExitCode
from evalbench.sdk import DEFAULT_RUNS_DIR, load_run, run_config

models_app = typer.Typer(help="Model providers.", no_args_is_help=True)
dataset_app = typer.Typer(help="Dataset validation and import.", no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]
RunsDir = Annotated[Path, typer.Option("--runs-dir", help="Directory holding local runs")]


@models_app.command("list")
def models_list(as_json: JsonOpt = False) -> None:
    """List provider adapters, their capabilities and the built-in mock profiles."""
    providers = list_providers()
    if as_json:
        emit_json({"providers": {k: v.model_dump() for k, v in providers.items()}, "mock_profiles": MOCK_PROFILES})
        return
    table = Table(title="Providers")
    for col in ("provider", "api key", "streaming", "structured", "tools", "seed", "local", "notes"):
        table.add_column(col)
    for name, c in providers.items():
        yn = lambda b: "yes" if b else "no"  # noqa: E731
        table.add_row(name, c.default_api_key_env or ("required" if c.requires_api_key else "—"), yn(c.supports_streaming), yn(c.supports_structured_output), yn(c.supports_tools), yn(c.supports_seed), yn(c.is_local), "; ".join(c.notes)[:70])
    console.print(table)
    console.print("Mock profiles (offline, deterministic): " + ", ".join(MOCK_PROFILES))


@models_app.command("scorers")
def scorers_list(as_json: JsonOpt = False) -> None:
    """List registered scorers."""
    infos = list_scorers()
    if as_json:
        emit_json([i.model_dump(mode="json") for i in infos])
        return
    table = Table(title="Scorers")
    for col in ("name", "kind", "requires", "description"):
        table.add_column(col)
    for i in infos:
        table.add_row(i.name, i.kind.value, ", ".join(i.requires) or "—", i.description[:90])
    console.print(table)


@dataset_app.command("validate")
def dataset_validate(path: Path, strict: Annotated[bool, typer.Option(help="Treat warnings as errors")] = False, as_json: JsonOpt = False) -> None:
    """Validate a CSV / JSON / JSONL dataset and print its fingerprint."""
    try:
        ds = load_dataset(path)
    except DatasetParseError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, [f"row {e['row']}: {'; '.join(e['errors'])}" for e in exc.errors[:50]], as_json)
    except OSError as exc:
        fail(f"cannot read {path}: {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)
    report = validate_samples(ds.samples)
    ok = report.ok and not (strict and report.issues)
    if as_json:
        emit_json({"ok": ok, "fingerprint": ds.fingerprint(), "report": report.model_dump()})
    else:
        console.print(f"[bold]{path}[/bold]: {len(ds)} samples, sha256 {ds.fingerprint()}")
        for issue in report.issues:
            color = "red" if issue.level == "error" else "yellow"
            console.print(f"  [{color}]{issue.level}[/{color}] {issue.code}: {issue.message}")
        console.print("[green]valid[/green]" if ok else "[red]invalid[/red]")
    if not ok:
        raise typer.Exit(int(ExitCode.INVALID_CONFIG))


@dataset_app.command("import")
def dataset_import(
    path: Path,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output file (.jsonl, .json or .csv)")],
    api_url: Annotated[str | None, typer.Option(help="Also upload to a running API (e.g. http://localhost:8000)")] = None,
    project_id: Annotated[str | None, typer.Option(help="Project id for --api-url")] = None,
    api_key: Annotated[str | None, typer.Option(envvar="EVALBENCH_API_KEY")] = None,
) -> None:
    """Validate a dataset and convert it to the canonical format (optionally upload it to the API)."""
    try:
        ds = load_dataset(path)
    except (DatasetParseError, OSError) as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG)
    report = validate_samples(ds.samples)
    if not report.ok:
        fail("dataset validation failed", ExitCode.INVALID_CONFIG, [i.message for i in report.errors])
    fmt = out.suffix.lstrip(".").lower()
    if fmt not in ("jsonl", "json", "csv"):
        fail("output file must end in .jsonl, .json or .csv", ExitCode.INVALID_CONFIG)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export_samples(ds.samples, fmt), encoding="utf-8")
    console.print(f"wrote {len(ds)} samples to {out} (sha256 {ds.fingerprint()})")
    if api_url:
        import httpx

        if not project_id:
            fail("--project-id is required with --api-url", ExitCode.INVALID_CONFIG)
        headers = {"X-API-Key": api_key} if api_key else {}
        with path.open("rb") as fh:
            resp = httpx.post(f"{api_url.rstrip('/')}/api/v1/datasets/import", data={"project_id": project_id, "name": ds.name}, files={"file": (path.name, fh)}, headers=headers, timeout=60)
        if resp.status_code >= 400:
            fail(f"upload failed: HTTP {resp.status_code} {resp.text[:300]}")
        console.print(f"uploaded as dataset {resp.json()['id']} v{resp.json()['latest_version']}")


def _summary_table(result: RunResult) -> Table:
    keys = [s.key for s in result.spec.task.scorers]
    table = Table(title=f"Run {result.spec.run_id} — {result.status.value}")
    for col in ("model", "completed", "failed", "pass rate", "composite", *keys, "p50 ms"):
        table.add_column(col)
    f = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    for name, s in result.summaries.items():
        cells = []
        for k in keys:
            agg = s.metrics.get(k)
            cells.append("n/a" if agg is None or agg.mean is None else f"{agg.mean:.3f} (n={agg.n_ok})")
        table.add_row(name, f"{s.n_completed}/{s.n_samples}", str(s.n_failed), f(s.pass_rate), f(s.composite_score), *cells, f(s.latency_ms_p50, 1))
    return table


def register(root: typer.Typer) -> None:
    root.add_typer(models_app, name="models")
    root.add_typer(dataset_app, name="dataset")

    @root.command("run")
    def run(
        config: Annotated[Path, typer.Option("--config", "-c", help="YAML run configuration")],
        seed: Annotated[int | None, typer.Option(help="Override the seed in the config")] = None,
        runs_dir: RunsDir = Path(DEFAULT_RUNS_DIR),
        resume: Annotated[str | None, typer.Option(help="Resume an interrupted run by id")] = None,
        as_json: JsonOpt = False,
    ) -> None:
        """Run an evaluation from a YAML config and store it under --runs-dir."""
        try:
            cfg = load_run_config(config)
            result = run_config(config, seed=seed, runs_dir=runs_dir, run_id=resume)
        except ConfigError as exc:
            config_error(exc, as_json)
        except (DatasetParseError, FileNotFoundError) as exc:
            fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)

        gate = None
        if cfg.regression.baseline and cfg.regression.thresholds:
            try:
                baseline = load_run(cfg.regression.baseline, runs_dir)
            except FileNotFoundError as exc:
                fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
            gate = check_regressions(compare_runs(baseline, result, include_samples=False), cfg.regression.thresholds)

        code = ExitCode.OK
        if result.status != RunStatus.COMPLETED:
            code = ExitCode.EVALUATION_FAILED
        if gate is not None and not gate.passed:
            code = ExitCode.REGRESSION
        if as_json:
            emit_json(
                {
                    "ok": code == ExitCode.OK,
                    "exit_code": int(code),
                    "run_id": result.spec.run_id,
                    "status": result.status.value,
                    "status_reason": result.status_reason,
                    "config_sha256": result.spec.config_checksum(),
                    "dataset_sha256": result.spec.dataset_fingerprint,
                    "summaries": {k: v.model_dump(mode="json") for k, v in result.summaries.items()},
                    "regression": gate.model_dump() if gate else None,
                }
            )
        else:
            console.print(_summary_table(result))
            if result.status_reason:
                console.print(f"[yellow]{result.status_reason}[/yellow]")
            if gate is not None:
                for v in gate.violations:
                    console.print(f"[red]regression:[/red] {v.message}")
                console.print("[green]regression gate passed[/green]" if gate.passed else "[red]regression gate FAILED[/red]")
            console.print(f"run id: {result.spec.run_id}  (stored in {runs_dir})")
        raise typer.Exit(int(code))

    @root.command("compare")
    def compare(
        run_a: str,
        run_b: Annotated[str | None, typer.Argument(help="Second run. Omit to compare two models inside RUN_A")] = None,
        models: Annotated[str | None, typer.Option(help="'A,B' model names for a within-run comparison")] = None,
        max_drop: Annotated[list[str] | None, typer.Option(help="Regression rule 'metric=0.05' (repeatable)")] = None,
        runs_dir: RunsDir = Path(DEFAULT_RUNS_DIR),
        as_json: JsonOpt = False,
    ) -> None:
        """Compare two runs (baseline RUN_A vs candidate RUN_B) or two models of one run."""
        from eval_engine.reporting import RegressionThreshold

        try:
            a = load_run(run_a, runs_dir)
            if run_b:
                cmp = compare_runs(a, load_run(run_b, runs_dir), include_samples=False)
            else:
                names = models.split(",") if models else [m.name for m in a.spec.models[:2]]
                if len(names) != 2:
                    fail("need exactly two models: --models A,B", ExitCode.INVALID_CONFIG, as_json=as_json)
                cmp = compare_models(a, names[0], names[1], include_samples=False)
        except (FileNotFoundError, KeyError) as exc:
            fail(str(exc).strip("'\""), ExitCode.INVALID_CONFIG, as_json=as_json)
        thresholds = []
        for rule in max_drop or []:
            metric, _, value = rule.partition("=")
            try:
                thresholds.append(RegressionThreshold(metric=metric, max_drop=float(value)))
            except ValueError:
                fail(f"invalid --max-drop '{rule}', expected metric=number", ExitCode.INVALID_CONFIG, as_json=as_json)
        gate = check_regressions(cmp, thresholds) if thresholds else None
        if as_json:
            emit_json({"ok": gate is None or gate.passed, "comparison": cmp.model_dump(mode="json"), "regression": gate.model_dump() if gate else None})
        else:
            table = Table(title=f"{cmp.label_a}  vs  {cmp.label_b}   (n common = {cmp.n_common}, delta = B − A)")
            for col in ("metric", "A", "B", "delta", "95% CI", "p", "verdict"):
                table.add_column(col)
            for m in cmp.metrics:
                c = m.comparison
                table.add_row(m.metric, f"{c.mean_a:.3f}", f"{c.mean_b:.3f}", f"{c.mean_delta:+.3f}", f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}]", "n/a" if c.p_value is None else f"{c.p_value:.4f}", m.verdict)
            console.print(table)
            for note in cmp.notes:
                console.print(f"[yellow]note:[/yellow] {note}")
            if gate:
                for v in gate.violations:
                    console.print(f"[red]regression:[/red] {v.message}")
        if gate is not None and not gate.passed:
            raise typer.Exit(int(ExitCode.REGRESSION))

    @root.command("report")
    def report(
        run_id: str,
        format: Annotated[str, typer.Option("--format", "-f", help=f"One of: {', '.join(FORMATS)}")] = "html",
        output: Annotated[Path | None, typer.Option("--output", "-o", help="Write to this file instead of the run directory")] = None,
        runs_dir: RunsDir = Path(DEFAULT_RUNS_DIR),
    ) -> None:
        """Export a report for a stored run."""
        try:
            result = load_run(run_id, runs_dir)
            body = render_report(result, format)
        except FileNotFoundError as exc:
            fail(str(exc), ExitCode.INVALID_CONFIG)
        except ValueError as exc:
            fail(str(exc), ExitCode.INVALID_CONFIG)
        except ReportUnavailable as exc:
            fail(str(exc), ExitCode.UNAVAILABLE)
        ext = {"markdown": "md"}.get(format.lower(), format.lower())
        target = output or (runs_dir / result.spec.run_id / f"report.{ext}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(body, bytes):
            target.write_bytes(body)
        else:
            target.write_text(body, encoding="utf-8")
        console.print(f"wrote {target}")

    @root.command("runs")
    def runs(runs_dir: RunsDir = Path(DEFAULT_RUNS_DIR), as_json: JsonOpt = False) -> None:
        """List locally stored runs."""
        from eval_engine.runners import FileRunStore

        store = FileRunStore(runs_dir)
        rows = [{"run_id": r, **store.load_status(r)} for r in store.list_runs()]
        if as_json:
            emit_json(rows)
            return
        for row in rows:
            console.print(f"{row['run_id']}  {row.get('status', '?')}  {row.get('finished_at', '')}")


_ = json  # keep import for downstream command modules that re-export
