"""Inference benchmarking commands: load tests, the mock LLM server and the precision experiment."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from eval_engine.inference import (
    BenchmarkResult,
    EndpointConfigError,
    InferenceConfigError,
    MockServerConfig,
    SweepResult,
    TokenizerUnavailable,
    load_benchmark_config,
    requests_csv,
    run_configured,
    run_sweep,
)
from eval_engine.inference.series import build_series
from evalbench.cli.common import console, emit_json, fail
from evalbench.exit_codes import ExitCode

NAME = "inference"
HELP = "LLM inference performance benchmarking."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]


def _f(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _result_table(result: BenchmarkResult) -> Table:
    s = result.summary
    label = " [yellow](MOCK TARGET - synthetic server)[/yellow]" if result.is_mock_target else ""
    table = Table(title=f"{result.name} - {result.status.value}{label}")
    table.add_column("metric")
    table.add_column("value")
    rows: list[tuple[str, str]] = [
        ("target", result.target_url),
        (
            "mode",
            f"{s.mode} loop"
            + (
                f" @ {s.target_request_rate:g} req/s ({result.load.arrival})"
                if s.target_request_rate
                else f", concurrency {result.load.concurrency}"
            ),
        ),
        (
            "requests ok / attempted",
            f"{s.successful} / {s.attempted} (+{s.warmup_requests} warm-up excluded)",
        ),
        ("error rate / timeout rate", f"{_f(s.error_rate, 4)} / {_f(s.timeout_rate, 4)}"),
        ("successful requests / s", _f(s.requests_per_second, 2)),
        ("output tokens / s", _f(s.output_tokens_per_second, 1)),
        ("input tokens / s", _f(s.input_tokens_per_second, 1)),
        (
            "token count source",
            f"{s.token_count_source or 'n/a'}" + (" (ESTIMATED)" if s.token_counts_estimated else ""),
        ),
    ]
    for title, dist in (
        ("latency ms", s.latency_ms),
        ("TTFT ms", s.ttft_ms),
        ("inter-token ms", s.inter_token_ms),
        ("time/output token ms", s.time_per_output_token_ms),
    ):
        if dist is None:
            reason = (
                s.ttft_unavailable_reason
                if title.startswith("TTFT")
                else ("requires streaming" if not s.streaming else "not measured")
            )
            rows.append((f"{title} p50/p95/p99", f"n/a ({reason})"))
        else:
            rows.append(
                (
                    f"{title} p50/p95/p99",
                    f"{dist.p50:.1f} / {dist.p95:.1f} / {dist.p99:.1f}  (mean {dist.mean:.1f}, max {dist.max:.1f})",
                )
            )
    rows.append(
        (
            "in-flight mean / max",
            f"{_f(s.in_flight.mean if s.in_flight else None)} / {_f(s.in_flight.max if s.in_flight else None, 0)}",
        )
    )
    sq = s.server_queue
    rows.append(
        (
            "server queue depth mean / max",
            f"{sq.waiting.mean:.1f} / {sq.waiting.max:.0f} ({sq.metric})"
            if sq.available and sq.waiting
            else f"n/a ({sq.reason})",
        )
    )
    rows.append(
        ("GPU", f"{len(s.gpu.devices)} device(s) sampled" if s.gpu.available else f"n/a ({s.gpu.reason})")
    )
    cost = s.cost
    rows.append(
        (
            "cost / successful request",
            f"{cost.mean_per_successful_request:.6f} {cost.currency}"
            + (" (estimated tokens)" if cost.estimated else "")
            if cost.available
            else f"n/a ({cost.reason})",
        )
    )
    for metric, value in rows:
        table.add_row(metric, value)
    return table


def _sweep_table(sweep: SweepResult) -> Table:
    label = " (MOCK TARGET - synthetic server)" if sweep.is_mock_target else ""
    table = Table(title=f"{sweep.name}: sweep over {sweep.parameter}{label}")
    cols = (
        "value",
        "status",
        "requests_per_second",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "ttft_p50_ms",
        "output_tokens_per_second",
        "error_rate",
        "mean_in_flight",
    )
    for col in cols:
        table.add_column(col.replace("_", " "))
    for row in sweep.table:
        cells = []
        for col in cols:
            v = row.get(col)
            cells.append(
                "n/a"
                if v is None
                else (f"{v:g}" if col == "value" else (f"{v:.2f}" if isinstance(v, float) else str(v)))
            )
        table.add_row(*cells)
    return table


def _write_outputs(out: Path, name: str, result: BenchmarkResult) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:80]
    (out / f"{stem}.requests.csv").write_text(requests_csv(result.requests), encoding="utf-8")
    payload = {
        "result": result.model_dump(mode="json", exclude={"requests", "depth_samples"}),
        "series": build_series(result),
    }
    (out / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.command("benchmark")
def benchmark(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML benchmark configuration")],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Directory for the summary JSON and the per-request CSV"),
    ] = None,
    mock_url: Annotated[
        str | None,
        typer.Option(
            help="Use an already running mock server (base URL incl. /v1) instead of starting one",
            envvar="EVALBENCH_MOCK_LLM_URL",
        ),
    ] = None,
    no_sweep: Annotated[
        bool,
        typer.Option("--no-sweep", help="Ignore the `sweep` section and run the base configuration once"),
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Run a load test (or a sweep, when the config has a `sweep` section).

    With `target: mock` a local deterministic mock LLM server is started automatically; its numbers are
    genuine measurements of a synthetic server and are labelled as such.
    """
    try:
        cfg = load_benchmark_config(config)
    except InferenceConfigError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors if exc.errors != [str(exc)] else None, as_json)
    try:
        if cfg.sweep is not None and not no_sweep:
            sweep = asyncio.run(run_sweep(cfg, mock_url=mock_url))
            if out is not None:
                for point in sweep.points:
                    if point.result is not None:
                        _write_outputs(out, point.result.name, point.result)
            if as_json:
                emit_json(
                    {
                        "ok": True,
                        "kind": "sweep",
                        "is_mock_target": sweep.is_mock_target,
                        "parameter": sweep.parameter,
                        "table": sweep.table,
                        "notes": sweep.notes,
                    }
                )
            else:
                console.print(_sweep_table(sweep))
                for note in sweep.notes:
                    console.print(f"[dim]note: {note}[/dim]")
            if not any(p.status in ("COMPLETED", "PARTIALLY_COMPLETED") for p in sweep.points):
                raise typer.Exit(int(ExitCode.EVALUATION_FAILED))
            return
        result = asyncio.run(run_configured(cfg, mock_url=mock_url))
    except (EndpointConfigError, TokenizerUnavailable) as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
    if out is not None:
        _write_outputs(out, result.name, result)
    if as_json:
        payload: dict[str, Any] = {"ok": result.status.value != "FAILED", "kind": "benchmark"}
        payload.update(result.model_dump(mode="json", exclude={"requests", "depth_samples"}))
        payload["summary"]["server_queue"].pop("samples", None)
        payload["summary"]["gpu"].pop("samples", None)
        emit_json(payload)
    else:
        console.print(_result_table(result))
        if result.status_reason:
            console.print(f"[yellow]{result.status_reason}[/yellow]")
        for note in result.summary.notes:
            console.print(f"[dim]note: {note}[/dim]")
    if result.status.value == "FAILED":
        raise typer.Exit(int(ExitCode.EVALUATION_FAILED))


@app.command("mock-server")
def mock_server(
    port: Annotated[int, typer.Option(help="TCP port")] = 18100,
    host: Annotated[str, typer.Option(help="Bind address (use 0.0.0.0 inside a container)")] = "127.0.0.1",
    ttft_ms: Annotated[float, typer.Option(help="Delay before the first token")] = 20.0,
    per_token_delay_ms: Annotated[float, typer.Option(help="Delay between tokens")] = 2.0,
    max_concurrency: Annotated[int, typer.Option(help="Worker pool size (further requests queue)")] = 8,
    slowdown_per_active: Annotated[
        float, typer.Option(help="Extra delay factor per additional active request")
    ] = 0.0,
    error_rate: Annotated[float, typer.Option(help="Probability of an injected HTTP 500")] = 0.0,
    timeout_rate: Annotated[float, typer.Option(help="Probability of an injected hang")] = 0.0,
    seed: Annotated[int, typer.Option(help="Seed of the fault injector")] = 0,
) -> None:
    """Run the deterministic mock LLM server (OpenAI chat completions + SSE, /metrics). Synthetic target."""
    from eval_engine.inference.mock_server import serve

    try:
        cfg = MockServerConfig(
            ttft_ms=ttft_ms, per_token_delay_ms=per_token_delay_ms, max_concurrency=max_concurrency, slowdown_per_active=slowdown_per_active,
            error_rate=error_rate, timeout_rate=timeout_rate, seed=seed,
        )  # fmt: skip
    except ValueError as exc:
        fail(f"invalid mock server options: {exc}", ExitCode.INVALID_CONFIG)
    serve(cfg, host, port)


@app.command("precision")
def precision(
    seed: Annotated[int, typer.Option(help="Seed for model initialisation and training")] = 0,
    train_steps: Annotated[
        int, typer.Option(help="CPU training steps on synthetic text (0 = untrained)")
    ] = 150,
    device: Annotated[str, typer.Option(help="cpu or cuda (cuda is untested)")] = "cpu",
    as_json: JsonOpt = False,
) -> None:
    """Numerical precision experiment (FP32 vs BF16 / FP16 / int8) on a tiny local synthetic model."""
    try:
        from eval_engine.inference.precision import (
            PrecisionConfig,
            PrecisionUnavailable,
            run_precision_experiment,
        )
    except ImportError:
        fail(
            "the precision experiment needs the optional torch extra (uv sync --extra torch)",
            ExitCode.UNAVAILABLE,
            as_json=as_json,
        )
    try:
        cfg = PrecisionConfig(seed=seed, train_steps=train_steps, device=device)
    except ValueError as exc:
        fail(f"invalid options: {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)
    try:
        report = run_precision_experiment(cfg)
    except PrecisionUnavailable as exc:
        fail(str(exc), ExitCode.UNAVAILABLE, as_json=as_json)
    if as_json:
        emit_json({"ok": True, **report.model_dump(mode="json")})
        return
    title = f"Numerical precision - {report.device}" + (
        " - SYNTHETIC tiny model" if report.is_synthetic else ""
    )
    table = Table(title=title)  # one column per variant keeps the table readable in narrow terminals
    table.add_column("metric")
    for v in report.variants:
        table.add_column(v.name)
    metrics: list[tuple[str, Any]] = [
        ("status", lambda v: v.status if v.status == "ok" else f"[yellow]{v.status}[/yellow]"),
        ("latency ms (median)", lambda v: _f(v.latency_ms_median, 2)),
        ("tokens / s", lambda v: _f(v.tokens_per_second, 0)),
        ("speedup vs float32", lambda v: _f(v.speedup_vs_baseline, 2, "x")),
        (
            "parameter bytes",
            lambda v: (
                "n/a"
                if v.parameter_bytes is None
                else f"{v.parameter_bytes} ({_f(v.parameter_bytes_ratio, 2, 'x')})"
            ),
        ),
        ("max |logit diff|", lambda v: _f(v.max_abs_logit_diff, 4)),
        ("mean |logit diff|", lambda v: _f(v.mean_abs_logit_diff, 5)),
        ("top-1 agreement", lambda v: _f(v.top1_agreement, 4)),
        ("perplexity (held-out)", lambda v: _f(v.perplexity, 4)),
        (
            "task quality",
            lambda v: ", ".join(f"{k}={x:.4f}" for k, x in (v.task_quality or {}).items()) or "n/a",
        ),
        ("reason", lambda v: v.reason or ""),
    ]
    for label, fn in metrics:
        table.add_row(label, *[fn(v) for v in report.variants])
    console.print(table)
    console.print(f"[dim]{report.model_description}[/dim]")
    for note in report.notes:
        console.print(f"[dim]note: {note}[/dim]")
    console.print("[dim]not executed here: " + "; ".join(report.untested_paths) + "[/dim]")
