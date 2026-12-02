"""Shared CLI helpers."""

from __future__ import annotations

import json
import sys
from typing import Any, NoReturn

import typer
from rich.console import Console

from evalbench.config import ConfigError
from evalbench.exit_codes import ExitCode

console = Console()
err_console = Console(stderr=True)


def fail(message: str, code: ExitCode = ExitCode.ERROR, errors: list[str] | None = None, as_json: bool = False) -> NoReturn:
    if as_json:
        sys.stdout.write(json.dumps({"ok": False, "exit_code": int(code), "error": message, "errors": errors or []}) + "\n")
    else:
        err_console.print(f"[bold red]error:[/bold red] {message}")
        for e in errors or []:
            err_console.print(f"  • {e}")
    raise typer.Exit(int(code))


def config_error(exc: ConfigError, as_json: bool = False) -> NoReturn:
    fail(str(exc), ExitCode.INVALID_CONFIG, exc.errors if exc.errors != [str(exc)] else None, as_json)


def emit_json(payload: Any) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, default=str) + "\n")
