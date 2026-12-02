"""Coding-agent evaluation from the command line (runs locally through the Docker sandbox library)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from eval_engine.agents import (
    SCORE_NAMES,
    AttemptResult,
    CodingEvaluator,
    CodingTaskSpec,
    SandboxError,
    SandboxUnavailable,
    TaskConfigError,
    load_bundled_tasks,
    load_snapshot,
    load_task,
    run_agent_attempt_sync,
)
from eval_engine.core.types import ModelConfig, utcnow
from eval_engine.providers import UnknownProviderError, create_provider
from evalbench.cli.common import console, emit_json, fail
from evalbench.exit_codes import ExitCode

NAME = "coding"
HELP = "Sandboxed evaluation of code patches and coding agents."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]


def _sandbox() -> Any:
    from sandbox_runner import DockerSandbox

    return DockerSandbox()


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _parse_patches(values: list[str], spec: CodingTaskSpec, as_json: bool) -> list[tuple[str, list[str]]]:
    """``label=path`` options; repeating a label supplies the patches of later turns in order."""
    grouped: dict[str, list[str]] = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label.strip() or not path.strip():
            fail(f"--patch expects label=path, got '{value}'", ExitCode.INVALID_CONFIG, as_json=as_json)
        try:
            grouped.setdefault(label.strip(), []).append(Path(path.strip()).read_text(encoding="utf-8"))
        except OSError as exc:
            fail(f"cannot read patch file {path}: {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)
    for label, patches in grouped.items():
        if len(patches) > spec.turns:
            fail(f"candidate '{label}' has {len(patches)} patches but the task has {spec.turns} turn(s)", ExitCode.INVALID_CONFIG, as_json=as_json)
    return list(grouped.items())


def _agent_config(value: str) -> ModelConfig:
    """``mock-strong`` (a mock profile) or ``provider:model_id`` for a real provider."""
    provider, sep, model_id = value.partition(":")
    if not sep:
        provider, model_id = "mock", value
    return ModelConfig(name=value, provider=provider, model_id=model_id, max_output_tokens=4096, timeout_s=120)


@app.command("sandbox-check")
def sandbox_check(
    build: Annotated[bool, typer.Option("--build/--no-build", help="Build the sandbox image if it is missing and run a probe container")] = True,
    as_json: JsonOpt = False,
) -> None:
    """Check that Docker isolation is usable on this machine (exit code 5 if it is not)."""
    sandbox = _sandbox()
    status = sandbox.status()
    payload: dict[str, Any] = {"ok": status.available, "status": status.model_dump(mode="json")}
    if status.available and build:
        from eval_engine.agents import SandboxCommand, SandboxJob, files_to_tar

        probe = b"import os, socket\nprint('uid', os.getuid())\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=2)\n    print('network reachable')\nexcept OSError:\n    print('network blocked')\n"
        try:
            result = sandbox.run(SandboxJob.from_tar(files_to_tar({"probe.py": probe}), [SandboxCommand(name="probe", argv=["python", "probe.py"])]))
        except SandboxUnavailable as exc:
            payload.update(ok=False, error=str(exc))
        else:
            command = result.commands[0]
            payload["probe"] = {"exit_code": command.exit_code, "output": command.stdout.strip(), "image": result.sandbox.image, "container_removed": result.sandbox.container_removed}
            payload["ok"] = command.exit_code == 0 and "uid 1000" in command.stdout and "network blocked" in command.stdout
            payload["status"] = sandbox.status().model_dump(mode="json")
    if as_json:
        emit_json(payload)
    else:
        if payload["ok"]:
            console.print(f"[green]sandbox ready[/green] (Docker {payload['status'].get('docker_version')}, image {payload['status'].get('base_image')})")
            if "probe" in payload:
                console.print(f"  probe: {payload['probe']['output'].replace(chr(10), ', ')}")
        else:
            console.print(f"[red]sandbox unavailable:[/red] {payload.get('error') or payload['status'].get('reason') or payload.get('probe')}")
        console.print(f"[dim]{status.warning}[/dim]")
    if not payload["ok"]:
        raise typer.Exit(int(ExitCode.UNAVAILABLE))


@app.command("tasks")
def list_tasks(as_json: JsonOpt = False) -> None:
    """List the bundled synthetic coding tasks."""
    specs = load_bundled_tasks()
    if as_json:
        emit_json([s.public_view() for s in specs])
        return
    table = Table(title="Bundled coding tasks (synthetic)")
    for col in ("name", "turns", "candidates", "mock agents", "description"):
        table.add_column(col)
    for spec in specs:
        table.add_row(spec.name, str(spec.turns), ", ".join(c.label for c in spec.candidates), ", ".join(sorted(spec.mock_agent_scripts)), spec.description[:80])
    console.print(table)


@app.command("run")
def run(
    task: Annotated[Path, typer.Option("--task", help="Task YAML file (see examples/coding.yaml)")],
    patch: Annotated[list[str] | None, typer.Option("--patch", help="label=path to a unified diff; repeat a label for later turns")] = None,
    agent: Annotated[list[str] | None, typer.Option("--agent", help="Mock profile (mock-strong) or provider:model_id; repeatable")] = None,
    bundled: Annotated[bool, typer.Option("--bundled", help="Also evaluate the task's bundled candidate patches")] = False,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Also write the JSON result to this file (importable via the API)")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Evaluate candidates for a coding task in the local Docker sandbox.

    Without --patch/--agent the task's bundled candidate patches are evaluated. Exit codes: 0 all
    candidates complete the task, 3 at least one candidate fails, 2 invalid input, 5 sandbox unavailable.
    """
    try:
        spec = load_task(task)
        snapshot = load_snapshot(spec)
    except TaskConfigError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors if exc.errors != [str(exc)] else None, as_json)
    patch_candidates = _parse_patches(patch or [], spec, as_json)
    agents = list(agent or [])
    if bundled or (not patch_candidates and not agents):
        patch_candidates += [(c.label, list(c.patches)) for c in spec.candidates]
        if not patch_candidates and not agents:
            fail("the task has no bundled candidates; pass --patch label=path or --agent", ExitCode.INVALID_CONFIG, as_json=as_json)
    labels = [label for label, _ in patch_candidates] + agents
    if len(set(labels)) != len(labels):
        fail("candidate labels must be unique", ExitCode.INVALID_CONFIG, as_json=as_json)

    sandbox = _sandbox()
    evaluator = CodingEvaluator(sandbox)
    results: list[AttemptResult] = []
    try:
        for label, patches in patch_candidates:
            results.extend(evaluator.evaluate_patches(spec, snapshot, patches, label))
        for name in agents:
            try:
                provider = create_provider(_agent_config(name))
            except (UnknownProviderError, ValueError) as exc:
                fail(f"invalid --agent '{name}': {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)
            results.extend(run_agent_attempt_sync(spec, snapshot, provider, sandbox, label=name, evaluator=evaluator))
    except SandboxUnavailable as exc:
        fail(f"sandbox unavailable: {exc} — nothing was executed (there is no host fallback)", ExitCode.UNAVAILABLE, as_json=as_json)
    except SandboxError as exc:
        fail(f"the sandbox rejected the job: {exc}", ExitCode.INVALID_CONFIG, as_json=as_json)

    final = {r.label: r for r in results}  # last turn per candidate
    failed = [label for label, r in final.items() if r.passed is not True]
    sandbox_info = next((r.sandbox.model_dump(mode="json") for r in results if r.sandbox), None)
    payload = {
        "ok": not failed,
        "exit_code": int(ExitCode.EVALUATION_FAILED if failed else ExitCode.OK),
        "task": spec.public_view(),
        "is_synthetic": spec.is_synthetic,
        "snapshot": snapshot.info().model_dump(mode="json"),
        "produced_at": utcnow().isoformat(),
        "note": "produced by `evalbench coding run` in the local Docker sandbox",
        "sandbox": sandbox_info,
        "failed_candidates": failed,
        "results": [r.model_dump(mode="json") for r in results],
    }
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if as_json:
        emit_json(payload)
    else:
        title = f"{spec.name}{' (synthetic task)' if spec.is_synthetic else ''} · tree {snapshot.tree_sha256[:12]}"
        table = Table(title=title)
        for col in ("candidate", "turn", "outcome", "held-out", "public", "regr.", "overall"):
            table.add_column(col, overflow="fold")
        detail = Table(title="Scores (0-1, higher is better; n/a = not measured)")
        short = {"functional_correctness": "correct", "regression_free": "no-regr", "task_completion": "done", "maintainability": "maint",
                 "scope": "scope", "instruction_following": "instr", "resource_efficiency": "resources"}  # fmt: skip
        for col in ("candidate", "turn", *short.values()):
            detail.add_column(col, overflow="fold")

        def ratio(suite: Any) -> str:
            if suite is None:
                return "—"
            return f"{suite.passed}/{suite.passed + suite.failed + suite.errors}" if suite.status in ("ok", "failed") else str(suite.status)

        for r in results:
            name = r.label + (" (mock agent)" if r.agent and r.agent.is_mock else "")
            values = r.scores.values()
            table.add_row(name, str(r.turn), r.outcome.value, ratio(r.suites.get("heldout")), ratio(r.suites.get("public")), str(len(r.regressed_tests)), _fmt(values["overall"]))
            detail.add_row(name, str(r.turn), *(_fmt(values[k]) for k in short))
        console.print(table)
        console.print(detail)
        for r in results:
            if r.error:
                console.print(f"[yellow]{r.label} (turn {r.turn}):[/yellow] {r.error}")
        if sandbox_info:
            console.print(f"[dim]sandbox: image {sandbox_info['image']}, network {sandbox_info['network']}, user {sandbox_info['user']}[/dim]")
        if out is not None:
            console.print(f"wrote {out}")
        console.print("[green]all candidates complete the task[/green]" if not failed else f"[red]failing candidates:[/red] {', '.join(failed)}")
    if failed:
        raise typer.Exit(int(ExitCode.EVALUATION_FAILED))
