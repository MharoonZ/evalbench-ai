"""``evalbench`` command line interface.

Command groups live in ``evalbench/cli/commands/<name>.py`` and are discovered automatically. A module
exposes ``app`` (a ``typer.Typer``) and optionally ``NAME`` / ``HELP``; or ``register(root_app)``.
"""

from __future__ import annotations

import importlib
import pkgutil

import typer

import evalbench.cli.commands as commands_pkg

app = typer.Typer(
    name="evalbench",
    help="EvalBench AI - reproducible evaluation of LLMs, coding agents, RAG, inference and classical ML.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

for _mod in sorted(pkgutil.iter_modules(commands_pkg.__path__), key=lambda m: m.name):
    _module = importlib.import_module(f"{commands_pkg.__name__}.{_mod.name}")
    if hasattr(_module, "register"):
        _module.register(app)
    elif hasattr(_module, "app"):
        app.add_typer(_module.app, name=getattr(_module, "NAME", _mod.name), help=getattr(_module, "HELP", None))


@app.command("version")
def version() -> None:
    """Print the installed version."""
    from evalbench import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
