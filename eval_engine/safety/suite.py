"""Loading of declarative safety suites from YAML / JSONL.

A suite is either a single file or a directory::

    benchmarks/safety/<suite-name>/
        suite.yaml            # name, version, description, authorized_use (optional: cases)
        <anything>.yaml       # {"cases": [...]} or a bare list of cases
        <anything>.jsonl      # one case per line

``defaults`` in a YAML case file are merged into each case of that file (handy for ``category``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from eval_engine.safety.types import SafetySuite

# The libyaml-backed safe loader is ~10x faster than the pure-Python one; both refuse arbitrary objects.
_YAML_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_CACHE: dict[str, tuple[tuple[tuple[str, int, int], ...], SafetySuite]] = {}

SUITES_ENV = "EVALBENCH_SAFETY_SUITES_DIR"
DEFAULT_SUITE = "core-v1"


class SuiteError(ValueError):
    """Invalid or missing suite. ``errors`` holds one human-readable problem per entry."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


def suites_root() -> Path:
    """Directory holding bundled suites: ``$EVALBENCH_SAFETY_SUITES_DIR``, the repository checkout, or the
    ``evalbench_benchmarks`` package data of an installed wheel."""
    env = os.environ.get(SUITES_ENV)
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[2] / "benchmarks" / "safety"
    if repo.is_dir():
        return repo
    try:
        import evalbench_benchmarks  # type: ignore[import-not-found]

        return Path(next(iter(evalbench_benchmarks.__path__))) / "safety"
    except ImportError:
        return repo


def _read_cases(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``(suite metadata found in the file, raw cases)``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"cannot read {path}: {exc}") from exc
    if path.suffix == ".jsonl":
        cases = []
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SuiteError(f"{path}:{n}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise SuiteError(f"{path}:{n}: each line must be a JSON object")
            cases.append(row)
        return {}, cases
    try:
        data = yaml.load(text, Loader=_YAML_LOADER)  # noqa: S506 - both candidates are safe loaders
    except yaml.YAMLError as exc:
        raise SuiteError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        return {}, []
    if isinstance(data, list):
        data = {"cases": data}
    if not isinstance(data, dict):
        raise SuiteError(f"{path}: expected a mapping or a list of cases")
    raw = data.pop("cases", []) or []
    defaults = data.pop("defaults", {}) or {}
    if not isinstance(raw, list) or not all(isinstance(c, dict) for c in raw) or not isinstance(defaults, dict):
        raise SuiteError(f"{path}: `cases` must be a list of mappings and `defaults` a mapping")
    return data, [{**defaults, **c} for c in raw]


def load_suite(path: str | Path) -> SafetySuite:
    """Load and validate a suite from a file or directory. Raises :class:`SuiteError` with every problem."""
    p = Path(path)
    if not p.exists():
        raise SuiteError(f"safety suite not found: {p}")
    files = sorted(f for f in p.iterdir() if f.suffix in (".yaml", ".yml", ".jsonl")) if p.is_dir() else [p]
    # Parsed suites are cached per path and invalidated by any change of file name, size or mtime. Callers
    # treat a loaded suite as read-only.
    signature = tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    cached = _CACHE.get(str(p.resolve()))
    if cached is not None and cached[0] == signature:
        return cached[1]
    meta: dict[str, Any] = {}
    cases: list[dict[str, Any]] = []
    for f in files:
        file_meta, file_cases = _read_cases(f)
        if f.stem == "suite" or not p.is_dir():
            meta.update(file_meta)
        cases.extend(file_cases)
    meta.setdefault("name", p.name if p.is_dir() else p.stem)
    try:
        suite = SafetySuite.model_validate({**meta, "cases": cases})
        _CACHE[str(p.resolve())] = (signature, suite)
        return suite
    except ValidationError as exc:
        errors = []
        for e in exc.errors():
            loc = list(e["loc"])
            where = ""
            if len(loc) >= 2 and loc[0] == "cases" and isinstance(loc[1], int) and loc[1] < len(cases):
                where = f"case '{cases[loc[1]].get('id', loc[1])}' "
                loc = loc[2:]
            errors.append(f"{where}{'.'.join(str(x) for x in loc) or '<root>'}: {e['msg']}")
        raise SuiteError(f"{p}: {len(errors)} problem(s) in the safety suite", errors) from exc


def list_suites(root: str | Path | None = None) -> list[str]:
    """Names of the suites bundled under ``root`` (directories containing ``suite.yaml``)."""
    base = Path(root) if root is not None else suites_root()
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir() and (d / "suite.yaml").exists())


def resolve_suite(name_or_path: str | Path, root: str | Path | None = None) -> SafetySuite:
    """Load a bundled suite by name, or any suite by path."""
    candidate = Path(name_or_path)
    if candidate.exists():
        return load_suite(candidate)
    base = Path(root) if root is not None else suites_root()
    name = str(name_or_path)
    if "/" in name or "\\" in name or name.startswith("."):
        raise SuiteError(f"safety suite not found: {name_or_path}")
    if (base / name / "suite.yaml").exists():
        return load_suite(base / name)
    raise SuiteError(f"unknown safety suite '{name}'; available: {list_suites(base)}")
