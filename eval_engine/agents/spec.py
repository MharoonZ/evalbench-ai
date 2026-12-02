"""Coding task definitions and their YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from eval_engine.agents.patching import path_problem
from eval_engine.agents.sandbox import ResourceLimits
from eval_engine.agents.snapshot import (
    RepositorySnapshot,
    SnapshotError,
    clone_at_commit,
    snapshot_directory,
    snapshot_from_text_files,
)
from eval_engine.core.types import checksum

# Files that steer the test harness itself. A candidate that could create or edit them could make any
# test "pass" (plugins, collection hooks, import-time patches), so they are always protected.
DEFAULT_PROTECTED_PATHS = [
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "sitecustomize.py",
    "usercustomize.py",
    "*.pth",
]

DEFAULT_TEST_ARGV = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
DEFAULT_STATIC_ARGV = ["python", "-m", "ruff", "check", "--isolated", "--no-cache", "--exit-zero", "--output-format", "json"]


class TaskConfigError(ValueError):
    """A task file is missing, malformed or fails validation."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [message]


class RepoSpec(BaseModel):
    """Where the repository comes from: a local directory, a git URL pinned to a commit, or inline files."""

    path: str | None = None
    url: str | None = None
    commit: str | None = Field(None, description="Pinned commit; required with `url`")
    files: dict[str, str] | None = Field(None, description="Small inline text repository")

    @model_validator(mode="after")
    def _one_source(self) -> RepoSpec:
        sources = [s for s in (self.path, self.url, self.files) if s]
        if len(sources) != 1:
            raise ValueError("repo needs exactly one of: path, url (+commit), files")
        if self.url and not self.commit:
            raise ValueError("repo.url requires a pinned repo.commit")
        return self


class SetupSpec(BaseModel):
    packages: list[str] = Field(default_factory=list, max_length=50, description="Extra pip packages (preparation stage only)")


class ConstraintCheck(BaseModel):
    """A machine-checkable constraint. Free-text constraints have no check and are reported as such."""

    type: Literal["max_changed_files", "max_changed_lines", "forbidden_pattern", "required_pattern", "forbidden_paths", "no_new_files"]
    value: int | str | list[str] | None = None

    @model_validator(mode="after")
    def _value_type(self) -> ConstraintCheck:
        if self.type in ("max_changed_files", "max_changed_lines") and not (isinstance(self.value, int) and self.value >= 0):
            raise ValueError(f"{self.type} needs a non-negative integer value")
        if self.type in ("forbidden_pattern", "required_pattern"):
            if not isinstance(self.value, str) or not self.value:
                raise ValueError(f"{self.type} needs a regular expression")
            import re

            try:
                re.compile(self.value)
            except re.error as exc:
                raise ValueError(f"invalid regular expression: {exc}") from exc
        if self.type == "forbidden_paths" and not (isinstance(self.value, list) and self.value):
            raise ValueError("forbidden_paths needs a list of path patterns")
        return self


class Constraint(BaseModel):
    description: str = Field(..., min_length=1)
    check: ConstraintCheck | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        return {"description": value} if isinstance(value, str) else value


class ScoreWeights(BaseModel):
    functional_correctness: float = Field(0.40, ge=0)
    regression_free: float = Field(0.20, ge=0)
    task_completion: float = Field(0.10, ge=0)
    maintainability: float = Field(0.10, ge=0)
    scope: float = Field(0.05, ge=0)
    instruction_following: float = Field(0.10, ge=0)
    resource_efficiency: float = Field(0.05, ge=0)

    @model_validator(mode="after")
    def _positive_total(self) -> ScoreWeights:
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("at least one score weight must be positive")
        return self


class EvaluationCriteria(BaseModel):
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    expected_files: list[str] = Field(default_factory=list, description="Path patterns the change is expected to stay within")
    diff_line_budget: int = Field(60, ge=1, description="Changed lines (insertions + deletions) considered proportionate")
    static_analysis: bool = True


class FollowUp(BaseModel):
    """A later turn of a multi-turn task; it continues from the previous turn's workspace."""

    requirement: str = Field(..., min_length=1)
    expected_behavior: str = ""
    heldout_tests: dict[str, str] = Field(default_factory=dict)
    expected_files: list[str] = Field(default_factory=list)


class CandidatePatch(BaseModel):
    """A bundled candidate solution (one patch per turn) used by the offline demo."""

    label: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    patches: list[str] = Field(..., min_length=1)


class MockScriptStep(BaseModel):
    """One scripted step of a mock agent: a tool call, or a final message when ``tool`` is omitted."""

    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    say: str = ""


class AgentBudget(BaseModel):
    max_steps: int = Field(20, ge=1, le=200, description="Model calls per turn")
    max_seconds: float = Field(300.0, gt=0, le=7200, description="Wall clock per turn")
    max_tool_output_chars: int = Field(8_000, ge=200, le=100_000)


class CodingTaskSpec(BaseModel):
    """Everything needed to evaluate candidate solutions for one coding task."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    is_synthetic: bool = False
    repo: RepoSpec
    problem_statement: str = Field(..., min_length=1)
    expected_behavior: str = ""
    constraints: list[Constraint] = Field(default_factory=list)
    setup: SetupSpec = Field(default_factory=SetupSpec)
    test_commands: dict[str, list[str]] = Field(
        default_factory=dict, description="Optional argv overrides for the keys `public`, `heldout` and `static`"
    )
    public_tests: list[str] = Field(default_factory=list, description="Repository test paths the candidate may see and run")
    heldout_tests: dict[str, str] = Field(default_factory=dict, description="path -> content; injected after the patch")
    protected_paths: list[str] = Field(default_factory=list)
    evaluation: EvaluationCriteria = Field(default_factory=EvaluationCriteria)
    limits: ResourceLimits = Field(default_factory=ResourceLimits)
    allowed_commands: list[list[str]] = Field(default_factory=list, description="Extra allowlisted argv prefixes")
    follow_ups: list[FollowUp] = Field(default_factory=list)
    agent: AgentBudget = Field(default_factory=AgentBudget)
    candidates: list[CandidatePatch] = Field(default_factory=list)
    mock_agent_scripts: dict[str, list[list[MockScriptStep]]] = Field(
        default_factory=dict,
        description="Offline demo only: scripted tool calls per mock profile and turn. Never sent to real providers.",
    )

    @field_validator("test_commands")
    @classmethod
    def _command_keys(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        unknown = set(v) - {"public", "heldout", "static"}
        if unknown:
            raise ValueError(f"unknown test_commands keys: {sorted(unknown)}")
        if any(not argv for argv in v.values()):
            raise ValueError("test_commands entries must be non-empty argv lists")
        return v

    @model_validator(mode="after")
    def _paths_safe(self) -> CodingTaskSpec:
        paths = [*self.public_tests, *self.heldout_tests, *(p for f in self.follow_ups for p in f.heldout_tests)]
        for path in paths:
            problem = path_problem(path.rstrip("/"))
            if problem:
                raise ValueError(f"unsafe test path {path!r}: {problem}")
        labels = [c.label for c in self.candidates]
        if len(set(labels)) != len(labels):
            raise ValueError("candidate labels must be unique")
        for cand in self.candidates:
            if len(cand.patches) > self.turns:
                raise ValueError(f"candidate '{cand.label}' has more patches than the task has turns ({self.turns})")
        return self

    # ------------------------------------------------------------------ derived views
    @property
    def turns(self) -> int:
        return 1 + len(self.follow_ups)

    def heldout_for_turn(self, turn: int) -> dict[str, str]:
        """Held-out tests are cumulative: a follow-up must not break what earlier turns delivered."""
        tests = dict(self.heldout_tests)
        for follow_up in self.follow_ups[: max(0, turn - 1)]:
            tests.update(follow_up.heldout_tests)
        return tests

    def all_heldout_paths(self) -> list[str]:
        return sorted(self.heldout_for_turn(self.turns))

    def effective_protected_paths(self) -> list[str]:
        """Task-defined paths + harness files + public tests + every held-out test location."""
        return list(dict.fromkeys([*self.protected_paths, *DEFAULT_PROTECTED_PATHS, *self.public_tests, *self.all_heldout_paths()]))

    def expected_files_for_turn(self, turn: int) -> list[str]:
        if turn <= 1:
            return list(self.evaluation.expected_files)
        return list(self.follow_ups[turn - 2].expected_files or self.evaluation.expected_files)

    def instruction_for_turn(self, turn: int) -> str:
        if turn <= 1:
            return self.problem_statement
        return self.follow_ups[turn - 2].requirement

    def public_view(self) -> dict[str, Any]:
        """What an agent or an API consumer may see: no held-out test contents, patches or scripts."""
        data = self.model_dump(mode="json", exclude={"heldout_tests", "candidates", "mock_agent_scripts", "follow_ups", "repo"})
        data["repo"] = {"path": self.repo.path, "url": self.repo.url, "commit": self.repo.commit, "inline": bool(self.repo.files)}
        data["heldout_test_paths"] = sorted(self.heldout_tests)
        data["follow_ups"] = [
            {"requirement": f.requirement, "expected_behavior": f.expected_behavior, "heldout_test_paths": sorted(f.heldout_tests)}
            for f in self.follow_ups
        ]
        data["candidates"] = [{"label": c.label, "description": c.description, "turns": len(c.patches)} for c in self.candidates]
        data["mock_agent_profiles"] = sorted(self.mock_agent_scripts)
        data["turns"] = self.turns
        return data

    def checksum(self) -> str:
        return checksum(self.model_dump(mode="json"))


# ------------------------------------------------------------------------------------------ loading


def _resolve_refs(value: Any, base: Path) -> Any:
    """Replace ``{file: relative/path}`` mappings with the text of that file (confined to ``base``)."""
    if isinstance(value, dict):
        if set(value) == {"file"} and isinstance(value["file"], str):
            target = (base / value["file"]).resolve()
            if not target.is_relative_to(base.resolve()):
                raise TaskConfigError(f"file reference escapes the task directory: {value['file']}")
            try:
                return target.read_text(encoding="utf-8")
            except OSError as exc:
                raise TaskConfigError(f"cannot read referenced file {value['file']}: {exc}") from exc
        return {k: _resolve_refs(v, base) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_refs(v, base) for v in value]
    return value


def _load_raw(path: Path, depth: int = 0) -> dict[str, Any]:
    if depth > 3:
        raise TaskConfigError("`extends` chain is too deep")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TaskConfigError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise TaskConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TaskConfigError(f"{path}: a task file must be a YAML mapping")
    base = path.parent
    parent: dict[str, Any] = {}
    extends = raw.pop("extends", None)
    if extends is not None:
        if not isinstance(extends, str):
            raise TaskConfigError("`extends` must be a path to another task file")
        parent = _load_raw((base / extends).resolve(), depth + 1)
    raw = _resolve_refs(raw, base)
    repo = raw.get("repo")
    if isinstance(repo, dict) and isinstance(repo.get("path"), str):
        repo["path"] = str((base / repo["path"]).resolve())
    return {**parent, **raw}


def load_task(path: str | Path) -> CodingTaskSpec:
    """Load a task YAML file.

    Relative ``repo.path`` values are resolved against the file; ``{file: path}`` values are replaced by
    the referenced file's text (held-out tests, patches); ``extends: other.yaml`` inherits another task.
    """
    raw = _load_raw(Path(path).resolve())
    try:
        return CodingTaskSpec.model_validate(raw)
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise TaskConfigError(f"invalid coding task {path}", errors) from exc


def bundled_tasks_dir() -> Path | None:
    """Location of the bundled synthetic benchmark (repository checkout or installed wheel)."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[2] / "benchmarks" / "coding", here.parents[1] / "evalbench_benchmarks" / "coding"):
        if (candidate / "tasks").is_dir():
            return candidate
    return None


def load_bundled_tasks() -> list[CodingTaskSpec]:
    root = bundled_tasks_dir()
    if root is None:
        return []
    return [load_task(p) for p in sorted((root / "tasks").glob("*/task.yaml"))]


def load_snapshot(spec: CodingTaskSpec) -> RepositorySnapshot:
    """Materialize the repository of a task. Git URLs need network access (see ``clone_at_commit``)."""
    repo = spec.repo
    try:
        if repo.files:
            return snapshot_from_text_files(repo.files)
        if repo.path:
            return snapshot_directory(repo.path, commit_sha=repo.commit)
        assert repo.url and repo.commit
        return clone_at_commit(repo.url, repo.commit)
    except SnapshotError as exc:
        raise TaskConfigError(f"cannot load repository for task '{spec.name}': {exc}") from exc
