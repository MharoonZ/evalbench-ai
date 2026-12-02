"""Tools available to an autonomous coding agent.

File tools (`list_files`, `read_file`, `search_files`, `write_file`, `modify_file`, `apply_patch`) operate
on the in-memory workspace and never execute anything. Tools that execute (`run_command`, `run_tests`)
serialize the current workspace and run it in a fresh sandbox container; the container's filesystem is
discarded afterwards, so only the file tools can change the workspace.

The model controls every argument, so each tool validates its input and reports problems as a tool error
(text the model can react to) instead of raising. The one exception is :class:`SandboxUnavailable`, which
propagates: without isolation the attempt cannot continue.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from eval_engine.agents.patching import (
    Files,
    PatchError,
    UnsafePathError,
    apply_patch,
    matches_any,
    normalize_relpath,
    parse_patch,
    validate_patch,
)
from eval_engine.agents.policy import validate_command
from eval_engine.agents.sandbox import (
    CommandNotAllowed,
    ResourceLimits,
    SandboxCommand,
    SandboxError,
    SandboxExecutor,
    SandboxJob,
)
from eval_engine.agents.snapshot import files_to_tar
from eval_engine.agents.spec import DEFAULT_TEST_ARGV, CodingTaskSpec
from eval_engine.core.types import ToolSpec
from eval_engine.providers.redaction import bounded, redact

MAX_FILE_BYTES = 1_000_000
MAX_WORKSPACE_FILES = 5_000
MAX_SEARCH_MATCHES = 100
MAX_LISTED = 500


class ToolOutcome(BaseModel):
    output: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class ToolError(Exception):
    """A problem to report back to the model."""


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


_STR = {"type": "string"}
TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(name="list_files", description="List files in the workspace, optionally below a directory.", parameters=_schema({"path": _STR}, [])),
    ToolSpec(
        name="read_file",
        description="Read a text file. Optional 1-based start_line / end_line select a range.",
        parameters=_schema({"path": _STR, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, ["path"]),
    ),
    ToolSpec(
        name="search_files",
        description="Find lines containing a literal string (not a regex). `glob` filters file paths, e.g. '*.py'.",
        parameters=_schema({"query": _STR, "glob": _STR, "ignore_case": {"type": "boolean"}}, ["query"]),
    ),
    ToolSpec(name="write_file", description="Create or overwrite a file with the given content.", parameters=_schema({"path": _STR, "content": _STR}, ["path", "content"])),
    ToolSpec(
        name="modify_file",
        description="Replace an exact string in a file. `old` must occur exactly once unless replace_all is true.",
        parameters=_schema({"path": _STR, "old": _STR, "new": _STR, "replace_all": {"type": "boolean"}}, ["path", "old", "new"]),
    ),
    ToolSpec(name="apply_patch", description="Apply a unified diff to the workspace (all or nothing).", parameters=_schema({"patch": _STR}, ["patch"])),
    ToolSpec(
        name="run_command",
        description="Run an allowlisted command (argv list, no shell) in an isolated sandbox without network access, "
        "e.g. ['python', '-m', 'pytest', '-q'] or ['python', 'script.py']. Changes made by the command are discarded.",
        parameters=_schema({"argv": {"type": "array", "items": _STR}}, ["argv"]),
    ),
    ToolSpec(
        name="run_tests",
        description="Run the task's public tests in the sandbox. `paths` may narrow the run to some of them.",
        parameters=_schema({"paths": {"type": "array", "items": _STR}}, []),
    ),
]


class AgentToolbox:
    """Executes tool calls against one workspace. ``files`` is mutated in place by the file tools."""

    def __init__(
        self,
        spec: CodingTaskSpec,
        files: Files,
        sandbox: SandboxExecutor,
        *,
        max_output_chars: int = 8_000,
        time_left: Callable[[], float] | None = None,
    ) -> None:
        self.spec = spec
        self.files = files
        self.sandbox = sandbox
        self.max_output_chars = max_output_chars
        self._time_left = time_left
        self._protected = spec.effective_protected_paths()
        self.sandbox_runs = 0
        self._handlers: dict[str, Callable[..., str]] = {
            "list_files": self._list_files,
            "read_file": self._read_file,
            "search_files": self._search_files,
            "write_file": self._write_file,
            "modify_file": self._modify_file,
            "apply_patch": self._apply_patch,
            "run_command": self._run_command,
            "run_tests": self._run_tests,
        }

    def specs(self) -> list[ToolSpec]:
        return list(TOOL_SPECS)

    def call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolOutcome(error=f"unknown tool '{name}'. Available: {', '.join(self._handlers)}")
        if not isinstance(arguments, dict):
            return ToolOutcome(error="tool arguments must be an object")
        try:
            output = handler(**arguments)
        except ToolError as exc:
            return ToolOutcome(error=str(exc))
        except (UnsafePathError, PatchError, CommandNotAllowed) as exc:
            return ToolOutcome(error=f"{type(exc).__name__}: {exc}")
        except SandboxError as exc:
            return ToolOutcome(error=f"sandbox rejected the request: {exc}")
        except TypeError as exc:  # wrong / missing argument names supplied by the model
            return ToolOutcome(error=f"invalid arguments for {name}: {exc}")
        return ToolOutcome(output=bounded(redact(output), self.max_output_chars))

    # ------------------------------------------------------------------ helpers
    def _path(self, path: Any) -> str:
        if not isinstance(path, str):
            raise ToolError("path must be a string")
        return normalize_relpath(path)

    def _writable(self, path: str) -> None:
        if matches_any(path, self._protected):
            raise ToolError(f"{path} is protected (tests and harness files may not be created or modified)")

    def _text(self, path: str) -> str:
        if path not in self.files:
            raise ToolError(f"no such file: {path}")
        try:
            return self.files[path].decode("utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"{path} is not a UTF-8 text file") from None

    # ------------------------------------------------------------------ file tools
    def _list_files(self, path: str = "") -> str:
        prefix = "" if path in ("", ".", "./") else self._path(path).rstrip("/") + "/"
        names = sorted(p for p in self.files if p.startswith(prefix))
        if not names:
            raise ToolError(f"no files under '{path}'")
        listed = names[:MAX_LISTED]
        more = f"\n... and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else ""
        return "\n".join(listed) + more

    def _read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        text = self._text(self._path(path))
        if start_line is None and end_line is None:
            return text
        lines = text.splitlines()
        start = max(1, int(start_line or 1))
        end = min(len(lines), int(end_line or len(lines)))
        if start > end:
            raise ToolError(f"empty line range {start}-{end} (file has {len(lines)} lines)")
        return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))

    def _search_files(self, query: str, glob: str | None = None, ignore_case: bool = False) -> str:
        if not isinstance(query, str) or not query:
            raise ToolError("query must be a non-empty string")
        needle = query.lower() if ignore_case else query
        matches: list[str] = []
        for path in sorted(self.files):
            if glob and not (fnmatch.fnmatchcase(path, glob) or fnmatch.fnmatchcase(path.rsplit("/", 1)[-1], glob)):
                continue
            try:
                text = self.files[path].decode("utf-8")
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if needle in (line.lower() if ignore_case else line):
                    matches.append(f"{path}:{number}: {line.strip()[:200]}")
                    if len(matches) >= MAX_SEARCH_MATCHES:
                        return "\n".join(matches) + f"\n... stopped after {MAX_SEARCH_MATCHES} matches"
        return "\n".join(matches) if matches else "no matches"

    def _write_file(self, path: str, content: str) -> str:
        rel = self._path(path)
        self._writable(rel)
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ToolError(f"file is larger than {MAX_FILE_BYTES} bytes")
        if rel not in self.files and len(self.files) >= MAX_WORKSPACE_FILES:
            raise ToolError("workspace file limit reached")
        if any(p.startswith(rel + "/") for p in self.files) or any(rel.startswith(p + "/") for p in self.files):
            raise ToolError(f"{rel} conflicts with an existing file or directory")
        created = rel not in self.files
        self.files[rel] = data
        return f"{'created' if created else 'updated'} {rel} ({len(data)} bytes)"

    def _modify_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        rel = self._path(path)
        self._writable(rel)
        text = self._text(rel)
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            raise ToolError("old and new must be strings and old must not be empty")
        count = text.count(old)
        if count == 0:
            raise ToolError(f"the text to replace was not found in {rel}")
        if count > 1 and not replace_all:
            raise ToolError(f"the text to replace occurs {count} times in {rel}; add context or set replace_all")
        updated = text.replace(old, new)
        if len(updated.encode("utf-8")) > MAX_FILE_BYTES:
            raise ToolError(f"file would be larger than {MAX_FILE_BYTES} bytes")
        self.files[rel] = updated.encode("utf-8")
        return f"replaced {count} occurrence{'s' if count != 1 else ''} in {rel}"

    def _apply_patch(self, patch: str) -> str:
        if not isinstance(patch, str):
            raise ToolError("patch must be a string")
        parsed = parse_patch(patch)
        violations = validate_patch(parsed, self._protected)
        if violations:
            raise ToolError("patch rejected: " + "; ".join(f"{v.path}: {v.message}" for v in violations))
        updated = apply_patch(self.files, parsed)  # works on a copy: all or nothing
        if len(updated) > MAX_WORKSPACE_FILES:
            raise ToolError("workspace file limit reached")
        touched = sorted(p for p in set(updated) | set(self.files) if updated.get(p) != self.files.get(p))
        self.files.clear()
        self.files.update(updated)
        return "patch applied: " + (", ".join(touched) or "no changes")

    # ------------------------------------------------------------------ executing tools
    def _limits(self) -> ResourceLimits:
        limits = self.spec.limits
        if self._time_left is None:
            return limits
        remaining = self._time_left()
        if remaining <= 1:
            raise ToolError("time budget exhausted; no further commands can be run")
        return limits.model_copy(update={"timeout_s": min(limits.timeout_s, remaining)})

    def _execute(self, argv: list[str]) -> str:
        validate_command(argv, self.spec.allowed_commands)
        job = SandboxJob.from_tar(
            files_to_tar(self.files),
            [SandboxCommand(name="command", argv=argv)],
            packages=list(self.spec.setup.packages),
            allowed_commands=[list(c) for c in self.spec.allowed_commands],
            limits=self._limits(),
        )
        self.sandbox_runs += 1
        result = self.sandbox.run(job)
        command = result.command("command")
        if command is None:
            raise ToolError(f"the sandbox did not run the command: {result.error or result.status}")
        if command.timed_out:
            status = "timed out and was killed"
        elif command.skipped_reason:
            status = f"not run: {command.skipped_reason}"
        else:
            status = f"exit code {command.exit_code}"
        parts = [f"[{status}]"]
        if command.stdout.strip():
            parts.append(command.stdout.rstrip())
        if command.stderr.strip():
            parts.append("--- stderr ---\n" + command.stderr.rstrip())
        return "\n".join(parts)

    def _run_command(self, argv: list[str]) -> str:
        if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
            raise ToolError("argv must be a list of strings (there is no shell)")
        return self._execute(list(argv))

    def _run_tests(self, paths: list[str] | None = None) -> str:
        public = self.spec.public_tests
        if not public:
            raise ToolError("this task has no public tests")
        selected = public
        if paths:
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ToolError("paths must be a list of strings")
            selected = []
            for raw in paths:
                rel = self._path(raw.split("::", 1)[0])
                if not matches_any(rel, public):
                    raise ToolError(f"{rel} is not one of the public tests ({', '.join(public)})")
                selected.append(rel + raw[len(raw.split("::", 1)[0]) :])
        return self._execute([*DEFAULT_TEST_ARGV, *selected])
