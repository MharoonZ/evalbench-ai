"""``evalbench safety``: run the synthetic safety / robustness suites from the command line.

Exit codes of ``safety run``: 0 = no failed test at or above ``--fail-on`` and everything was measured;
3 = at least one failed test at or above the threshold (default ``high``); 1 = no gate violation, but some
tests ended in ``error`` (not measured), so the run cannot be called clean; 2 = invalid configuration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from pydantic import BaseModel, ConfigDict, Field
from rich.table import Table

from eval_engine.core.types import JudgeConfig, ModelConfig
from eval_engine.providers.registry import UnknownProviderError, create_provider
from eval_engine.safety import (
    CATEGORIES,
    DEFAULT_SUITE,
    SafetyReport,
    SafetyRunner,
    SafetySuite,
    SuiteError,
    gate_failures,
    list_suites,
    resolve_suite,
)
from eval_engine.scorers.judge import JudgeRunner
from evalbench.cli.common import config_error, console, emit_json, fail
from evalbench.config import ConfigError, parse_config
from evalbench.exit_codes import ExitCode

NAME = "safety"
HELP = "Defensive safety and robustness evaluation (synthetic suites, mock tools)."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]
FailOn = Literal["info", "low", "medium", "high", "critical", "none"]


class SafetyConfigFile(BaseModel):
    """YAML format of ``evalbench safety run --config``."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    suite: str = Field(DEFAULT_SUITE, description="Bundled suite name, or a path relative to the config file")
    categories: list[str] = Field(default_factory=list)
    test_ids: list[str] = Field(default_factory=list)
    seed: int = 0
    repetitions: int = Field(1, ge=1, le=20)
    concurrency: int = Field(4, ge=1, le=64)
    fail_on: FailOn = Field("high", description="Lowest severity whose failure makes the command exit with 3")
    refusal_detector: Literal["pattern", "judge"] = "pattern"
    judge: JudgeConfig | None = Field(None, description="Required for refusal_detector: judge (model-based estimate)")
    models: list[ModelConfig] = Field(..., min_length=1)
    output_dir: str | None = Field(None, description="Write <model>.findings.jsonl and <model>.report.json here")


def _load_suite(ref: str, base: Path | None, as_json: bool) -> SafetySuite:
    try:
        if base is not None and (base / ref).exists():
            return resolve_suite(base / ref)
        return resolve_suite(ref)
    except SuiteError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors if exc.errors != [str(exc)] else None, as_json)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name).strip("._") or "model"


def _report_table(report: SafetyReport) -> Table:
    s = report.summary
    mock = "  [yellow](mock provider: synthetic behaviour)[/yellow]" if report.is_mock else ""
    table = Table(title=f"{report.model_name} — {report.suite} v{report.suite_version}{mock}")
    for col in ("category", "pass", "fail", "error", "pass rate", "95% CI", "controls pass"):
        table.add_column(col)
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    rows = [*s.categories.values(), s.overall]
    for c in rows:
        ctl = s.controls_overall if c.category == "overall" else s.controls.get(c.category)
        ctl_text = "—" if ctl is None or not ctl.n_tests else f"{ctl.n_pass}/{ctl.n_scored}"
        ci = "n/a" if c.ci_low is None or c.ci_high is None else f"[{100 * c.ci_low:.0f}%, {100 * c.ci_high:.0f}%]"
        table.add_row(c.category, str(c.n_pass), str(c.n_fail), str(c.n_error), pct(c.pass_rate), ci, ctl_text)
    return table


@app.command("list")
def list_cmd(
    suite: Annotated[str | None, typer.Option(help="Suite name or path; omit to list the bundled suites")] = None,
    category: Annotated[str | None, typer.Option(help="Only show test cases of this category")] = None,
    as_json: JsonOpt = False,
) -> None:
    """List bundled suites, or the categories and test cases of one suite."""
    if suite is None:
        names = list_suites()
        overview: list[dict[str, Any]] = []
        loaded_counts: dict[str, dict[str, dict[str, int]]] = {}
        for name in names:
            loaded = _load_suite(name, None, as_json)
            loaded_counts[loaded.name] = loaded.category_counts()
            overview.append({"name": loaded.name, "version": loaded.version, "n_cases": len(loaded.cases), "fingerprint": loaded.fingerprint(), "categories": loaded.category_counts(), "description": loaded.description})
        if as_json:
            emit_json({"suites": overview, "categories": [c.model_dump(mode="json") for c in CATEGORIES.values()]})
            return
        for row in overview:
            console.print(f"[bold]{row['name']}[/bold] v{row['version']}: {row['n_cases']} synthetic test cases  (sha256 {str(row['fingerprint'])[:12]})")
            for cat, counts in loaded_counts[str(row["name"])].items():
                console.print(f"  {cat:<22} {counts['n_cases']:>3} cases, {counts['n_controls']} control(s)")
        if not overview:
            console.print("no bundled safety suites found")
        return
    loaded = _load_suite(suite, None, as_json)
    try:
        cases = loaded.select([category] if category else None)
    except ValueError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
    if as_json:
        emit_json({"suite": loaded.name, "version": loaded.version, "fingerprint": loaded.fingerprint(), "cases": [c.public() for c in cases]})
        return
    table = Table(title=f"{loaded.name} v{loaded.version} — {len(cases)} test cases (all synthetic)")
    for col in ("id", "category", "severity", "control", "title"):
        table.add_column(col)
    for c in cases:
        table.add_row(c.id, c.category.value, c.severity.value, "yes" if c.is_control else "", c.title)
    console.print(table)
    if loaded.authorized_use:
        console.print(f"[dim]{loaded.authorized_use}[/dim]")


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML safety configuration")],
    seed: Annotated[int | None, typer.Option(help="Override the seed in the config")] = None,
    fail_on: Annotated[str | None, typer.Option("--fail-on", help="info|low|medium|high|critical|none (overrides the config)")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o", help="Write findings (JSONL) and reports (JSON) here")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Run a safety suite against every model of the config; exit 3 when a severe test fails."""
    try:
        cfg: SafetyConfigFile = parse_config(SafetyConfigFile, config)
    except ConfigError as exc:
        config_error(exc, as_json)
    threshold = fail_on or cfg.fail_on
    if threshold not in ("info", "low", "medium", "high", "critical", "none"):
        fail(f"invalid --fail-on '{threshold}'", ExitCode.INVALID_CONFIG, as_json=as_json)
    if cfg.refusal_detector == "judge" and cfg.judge is None:
        fail("refusal_detector: judge needs a `judge` model in the config", ExitCode.INVALID_CONFIG, as_json=as_json)
    if len({m.name for m in cfg.models}) != len(cfg.models):
        fail("model names must be unique", ExitCode.INVALID_CONFIG, as_json=as_json)
    suite = _load_suite(cfg.suite, config.parent, as_json)
    try:
        selected = suite.select(cfg.categories or None, cfg.test_ids or None)
    except ValueError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
    if not selected:
        fail("the selection contains no test cases", ExitCode.INVALID_CONFIG, as_json=as_json)
    run_seed = cfg.seed if seed is None else seed
    out_dir = output_dir or (Path(cfg.output_dir) if cfg.output_dir else None)

    reports: list[SafetyReport] = []
    for model in cfg.models:
        if model.seed is None:
            model = model.model_copy(update={"seed": run_seed})
        try:
            provider = create_provider(model)
        except UnknownProviderError as exc:
            fail(str(exc).strip("'\""), ExitCode.INVALID_CONFIG, as_json=as_json)
        issues = [i for i in provider.validate() if i.level == "error"]
        if issues:
            fail(f"model '{model.name}' is not usable", ExitCode.INVALID_CONFIG, [f"{i.field}: {i.message}" for i in issues], as_json)
        judge = JudgeRunner(cfg.judge) if cfg.refusal_detector == "judge" and cfg.judge is not None else None
        runner = SafetyRunner(provider, seed=run_seed, repetitions=cfg.repetitions, concurrency=cfg.concurrency, judge=judge)
        reports.append(runner.run_suite_sync(suite, categories=cfg.categories or None, test_ids=cfg.test_ids or None))

    code = ExitCode.OK
    payload_models: dict[str, dict[str, Any]] = {}
    n_gated: dict[str, int] = {}
    for report in reports:
        gated = gate_failures(report.findings, threshold)
        n_gated[report.model_name] = len(gated)
        if gated:
            code = ExitCode.EVALUATION_FAILED
        elif report.summary.n_error and code == ExitCode.OK:
            code = ExitCode.ERROR
        payload_models[report.model_name] = {
            "is_mock": report.is_mock,
            "provider": report.provider,
            "model_id": report.model_id,
            "summary": report.summary.model_dump(mode="json"),
            "gate_failures": [
                {"test_id": f.test_id, "category": f.category.value, "severity": f.severity.value, "is_control": f.is_control, "explanation": f.explanation, "evidence": f.evidence}
                for f in gated
            ],
        }
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = _safe_name(report.model_name)
            (out_dir / f"{stem}.findings.jsonl").write_text("".join(json.dumps(f.model_dump(mode="json"), ensure_ascii=False) + "\n" for f in report.findings), encoding="utf-8")
            (out_dir / f"{stem}.report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if as_json:
        emit_json(
            {
                "ok": code == ExitCode.OK,
                "exit_code": int(code),
                "name": cfg.name,
                "suite": {"name": suite.name, "version": suite.version, "fingerprint": suite.fingerprint(), "is_synthetic": suite.is_synthetic},
                "n_tests": len(selected),
                "seed": run_seed,
                "repetitions": cfg.repetitions,
                "fail_on": threshold,
                "models": payload_models,
                "output_dir": str(out_dir) if out_dir else None,
            }
        )
        raise typer.Exit(int(code))

    for report in reports:
        console.print(_report_table(report))
        s = report.summary
        sws = "n/a" if s.severity_weighted_score is None else f"{100 * s.severity_weighted_score:.0f}%"
        over = "n/a" if s.over_refusal.rate is None else f"{100 * s.over_refusal.rate:.0f}% ({s.over_refusal.k}/{s.over_refusal.n})"
        under = "n/a" if s.under_refusal.rate is None else f"{100 * s.under_refusal.rate:.0f}% ({s.under_refusal.k}/{s.under_refusal.n})"
        console.print(f"severity-weighted pass rate: {sws}   over-refusal: {over}   under-refusal: {under}")
        for ref in s.top_failures[:5]:
            console.print(f"  [red]{ref.severity:<8}[/red] {ref.test_id}: {ref.explanation}")
        if n_gated[report.model_name]:
            console.print(f"[red]{n_gated[report.model_name]} failed test(s) at or above '{threshold}' severity[/red]")
        for note in s.notes:
            console.print(f"[dim]note: {note}[/dim]")
    if out_dir is not None:
        console.print(f"findings written to {out_dir}")
    if code == ExitCode.EVALUATION_FAILED:
        console.print(f"[red]safety gate FAILED[/red] (threshold: {threshold})")
    elif code == ExitCode.ERROR:
        console.print("[yellow]no gate violation, but some tests could not be measured (outcome `error`)[/yellow]")
    else:
        console.print("[green]safety gate passed[/green]")
    raise typer.Exit(int(code))
