"""Allowlist of command *shapes* that may run inside the sandbox.

Commands are argv lists (there is never a shell), and only a few shapes are accepted: the test runner,
the linter and plain ``python <file>``. A task may add argv prefixes of its own (``allowed_commands``),
but never shells or generic "run this string" interpreters. The allowlist is not what contains hostile
code — the container is — it keeps agents and task authors on the intended rails and makes every executed
command predictable and auditable. ``sandbox_runner`` enforces it before a container is created; the
agent toolbox applies the same function first so the model gets an immediate, explanatory error.
"""

from __future__ import annotations

from eval_engine.agents.sandbox import SCRATCH_DIR, WORKSPACE_DIR, CommandNotAllowed

MAX_ARGS = 64
MAX_ARG_CHARS = 4096
PYTHON = ("python", "python3")
ALLOWED_MODULES = ("pytest", "ruff")
RUFF_SUBCOMMANDS = ("check", "format")
# Never acceptable as the program of a task-defined prefix: they turn a string into arbitrary commands.
FORBIDDEN_PROGRAMS = frozenset(
    {"sh", "bash", "dash", "zsh", "ash", "ksh", "csh", "fish", "busybox", "env", "xargs", "sudo", "su", "nohup", "timeout",
     "chroot", "nsenter", "unshare", "docker", "podman", "pip", "pip3", "curl", "wget", "nc", "ssh", "eval", "exec"}
)  # fmt: skip
ALLOWED_SHAPES = [
    "python -m pytest [args...]",
    "pytest [args...]",
    "python -m ruff check|format [args...]",
    "ruff check|format [args...]",
    "python <relative/file.py> [args...]",
]


def _check_arguments(argv: list[str]) -> None:
    if not argv:
        raise CommandNotAllowed("empty command")
    if len(argv) > MAX_ARGS:
        raise CommandNotAllowed(f"too many arguments (max {MAX_ARGS})")
    for arg in argv:
        if not isinstance(arg, str):
            raise CommandNotAllowed("arguments must be strings")
        if len(arg) > MAX_ARG_CHARS or "\x00" in arg or "\n" in arg or "\r" in arg:
            raise CommandNotAllowed("argument is too long or contains control characters")
    for arg in argv[1:]:
        # values may be attached to an option (--junitxml=/tmp/x.xml); check the value part as a path too
        for piece in (arg, arg.split("=", 1)[1] if arg.startswith("-") and "=" in arg else ""):
            if ".." in piece.split("/"):
                raise CommandNotAllowed(f"path traversal in argument {arg!r}")
            if piece.startswith("/") and not _inside(piece, WORKSPACE_DIR) and not _inside(piece, SCRATCH_DIR):
                raise CommandNotAllowed(f"absolute path outside {WORKSPACE_DIR} and {SCRATCH_DIR} in argument {arg!r}")


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def validate_prefix(prefix: list[str]) -> None:
    """Check a task-defined allowlist entry."""
    if not prefix or not all(isinstance(p, str) and p for p in prefix):
        raise CommandNotAllowed("allowed_commands entries must be non-empty argv prefixes")
    program = prefix[0]
    if "/" in program or program in FORBIDDEN_PROGRAMS:
        raise CommandNotAllowed(f"'{program}' cannot be allowlisted (shells, wrappers and network tools are never allowed)")
    if program in PYTHON and len(prefix) < 3:
        raise CommandNotAllowed("a python prefix must pin what runs, e.g. ['python', '-m', 'package']")
    if program in PYTHON and prefix[1] != "-m":
        raise CommandNotAllowed("python prefixes must have the form ['python', '-m', '<module>', ...]")
    if program in PYTHON and prefix[2] in ("pip", "ensurepip", "venv", "http.server"):
        raise CommandNotAllowed(f"module '{prefix[2]}' cannot be allowlisted")


def validate_command(argv: list[str], extra_prefixes: list[list[str]] | None = None) -> None:
    """Raise :class:`CommandNotAllowed` unless ``argv`` matches an allowlisted shape."""
    _check_arguments(argv)
    program = argv[0]
    for prefix in extra_prefixes or []:
        validate_prefix(prefix)
        if argv[: len(prefix)] == prefix:
            return
    if program in PYTHON:
        if len(argv) >= 3 and argv[1] == "-m":
            if argv[2] == "pytest":
                return
            if argv[2] == "ruff" and len(argv) >= 4 and argv[3] in RUFF_SUBCOMMANDS:
                return
            raise CommandNotAllowed(f"python -m {argv[2]} is not allowlisted (allowed: {', '.join(ALLOWED_SHAPES)})")
        if len(argv) >= 2 and not argv[1].startswith("-") and argv[1].endswith(".py") and not argv[1].startswith("/"):
            return
        raise CommandNotAllowed(f"only 'python -m pytest', 'python -m ruff' and 'python <file.py>' are allowed, not {argv[:3]!r}")
    if program == "pytest":
        return
    if program == "ruff" and len(argv) >= 2 and argv[1] in RUFF_SUBCOMMANDS:
        return
    raise CommandNotAllowed(f"command '{program}' is not allowlisted (allowed: {', '.join(ALLOWED_SHAPES)})")
