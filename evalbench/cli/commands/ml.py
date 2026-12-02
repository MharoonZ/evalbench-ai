"""Classical ML commands: ``evalbench ml train`` and ``evalbench ml datasets``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from eval_engine.classical_ml import (
    ComparisonResult,
    ExperimentResult,
    MLConfigError,
    MLError,
    MLUnavailableError,
    compare_experiments,
    eda_summary,
    list_algorithms,
    list_bundled_datasets,
    load_bundled_dataset,
    load_dataset,
    load_experiment_config,
    save_experiment,
    train_experiment,
)
from evalbench.cli.common import console, emit_json, fail
from evalbench.exit_codes import ExitCode

NAME = "ml"
HELP = "Classical machine learning: train, validate and compare models on tabular data (CPU)."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]


def _fmt(value: Any) -> str:
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def _summary_table(comparison: ComparisonResult, results: list[ExperimentResult]) -> Table:
    clustering = comparison.task_type == "clustering"
    if comparison.task_type == "classification":
        columns = ["accuracy", "f1_macro", "roc_auc", "log_loss"]
    elif comparison.task_type == "regression":
        columns = ["mae", "rmse", "r2"]
    else:
        columns = ["silhouette", "davies_bouldin", "inertia"]
    table = Table(
        title=f"{comparison.task_type} on {results[0].dataset.name} — {'all rows' if clustering else 'test split'}"
    )
    table.add_column("rank")
    table.add_column("experiment")
    for col in columns:
        table.add_column(col, justify="right")
    if not clustering:
        table.add_column(f"95% CI ({comparison.primary_metric})", justify="right")
    cv_key = "f1_macro" if comparison.task_type == "classification" else "rmse"
    if not clustering:
        table.add_column(f"CV {cv_key}", justify="right")
    for row in sorted(comparison.rows, key=lambda r: r.rank or 10**6):
        cells = [_fmt(row.rank), row.name.split("/")[-1], *(_fmt(row.metrics.get(c)) for c in columns)]
        if not clustering:
            ci = row.confidence_intervals.get(comparison.primary_metric)
            cells.append(f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "—")
            mean, std = row.cv_mean.get(cv_key), row.cv_std.get(cv_key)
            cells.append(f"{_fmt(mean)} ± {_fmt(std)}" if mean is not None else "—")
        table.add_row(*cells)
    return table


@app.command("train")
def train(
    config: Annotated[
        Path, typer.Option("--config", "-c", help="YAML experiment (group) config, e.g. examples/ml.yaml")
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir", "-o", help="Write model.joblib, its sidecar and result.json per experiment"
        ),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Train every algorithm of the config on the same split and compare them on the test set."""
    try:
        group = load_experiment_config(config)
    except MLConfigError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors if exc.errors != [str(exc)] else None, as_json)
    results: list[ExperimentResult] = []
    written: dict[str, dict[str, str]] = {}
    try:
        dataset = load_dataset(group.dataset)
        for cfg in group.expand():
            if not as_json:
                console.print(f"training [bold]{cfg.name}[/bold] ...")
            trained = train_experiment(cfg, dataset)
            if output_dir is not None:
                paths = save_experiment(trained, output_dir / cfg.name.split("/")[-1])
                written[cfg.name] = {k: str(v) for k, v in paths.items()}
            results.append(trained.result)
        comparison = compare_experiments(results)
    except MLUnavailableError as exc:
        fail(str(exc), ExitCode.UNAVAILABLE, as_json=as_json)
    except MLConfigError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
    except MLError as exc:
        fail(str(exc), ExitCode.EVALUATION_FAILED, as_json=as_json)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "comparison.json").write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
    if as_json:
        emit_json(
            {
                "ok": True,
                "name": group.name,
                "seed": group.seed,
                "output_dir": str(output_dir) if output_dir else None,
                "files": written,
                "experiments": [r.model_dump(mode="json") for r in results],
                "comparison": comparison.model_dump(mode="json"),
            }
        )
        return
    console.print(_summary_table(comparison, results))
    for pair in comparison.pairwise:
        if pair.test_set is None or pair.p_value is None:
            continue
        a, b = pair.a.split("/")[-1], pair.b.split("/")[-1]
        verdict = "significant" if pair.significant else "not significant"
        console.print(
            f"  {b} vs {a}: Δ{pair.test_set.loss} = {pair.test_set.mean_delta:+.4f} "
            f"[{_fmt(pair.test_set.ci_low)}, {_fmt(pair.test_set.ci_high)}], {pair.primary_test} p = {pair.p_value:.4f} "
            f"(Holm {_fmt(pair.p_value_holm)}; {verdict})"
        )
    for result in results:
        for warning in result.warnings:
            console.print(f"  [yellow]warning[/yellow] {result.name.split('/')[-1]}: {warning}")
    if results[0].dataset.is_synthetic:
        console.print("[dim]dataset is synthetic (generated, not real-world data)[/dim]")
    if output_dir is not None:
        console.print(f"wrote models, results and comparison.json to {output_dir}")


@app.command("datasets")
def datasets(
    as_json: JsonOpt = False,
    eda: Annotated[
        bool, typer.Option("--eda", help="Include the exploratory summary of each dataset (JSON only)")
    ] = False,
) -> None:
    """List the bundled datasets (scikit-learn toy data and the original synthetic churn table)."""
    infos = list_bundled_datasets()
    if as_json:
        payload = []
        for info in infos:
            entry = info.model_dump()
            if eda:
                entry["eda"] = eda_summary(load_bundled_dataset(info.name)).model_dump(mode="json")
            payload.append(entry)
        emit_json({"datasets": payload})
        return
    table = Table(title="Bundled ML datasets")
    for col in ("name", "task", "rows", "features", "target", "source", "synthetic"):
        table.add_column(col)
    for info in infos:
        table.add_row(
            info.name, info.task_type, str(info.n_rows), str(info.n_features), info.target or "—", info.source,
            "yes" if info.is_synthetic else "no",
        )  # fmt: skip
    console.print(table)
    for info in infos:
        console.print(
            f"  [bold]{info.name}[/bold]: {info.description} [dim]({info.provenance}; {info.license})[/dim]"
        )
    console.print("Use a CSV instead with `dataset: {path: data.csv, target: <column>}` in the config.")


@app.command("algorithms")
def algorithms(as_json: JsonOpt = False) -> None:
    """List the available algorithms and their tunable hyperparameters."""
    infos = list_algorithms()
    if as_json:
        emit_json({"algorithms": [i.model_dump() for i in infos]})
        return
    table = Table(title="Algorithms")
    for col in ("name", "tasks", "available", "hyperparameters (default)"):
        table.add_column(col)
    for info in infos:
        params = ", ".join(f"{h.name}={h.default}" for h in info.hyperparameters)
        table.add_row(
            info.name,
            ", ".join(info.task_types),
            "yes" if info.available else f"no ({info.unavailable_reason})",
            params,
        )
    console.print(table)
