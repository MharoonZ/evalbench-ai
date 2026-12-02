"""The sandbox contract: job/result models and the small protocol the coding engine depends on.

The engine never executes candidate code itself. Everything that runs goes through a
:class:`SandboxExecutor` — implemented by ``sandbox_runner.DockerSandbox`` (in-process library), by
``sandbox_runner.SandboxClient`` (HTTP) and by scripted fakes in unit tests. Keeping the contract here, as
plain pydantic models, means ``eval_engine`` has no dependency on Docker and ``sandbox_runner`` depends on
the engine in one direction only.
"""

from __future__ import annotations

import base64
import uuid
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

WORKSPACE_DIR = "/workspace"
SCRATCH_DIR = "/tmp"  # noqa: S108 - a path *inside* the sandbox container (size-limited tmpfs)


class SandboxUnavailable(RuntimeError):
    """The sandbox cannot run anything (no Docker, no image, service unreachable, bad token).

    This is the fail-closed signal: callers must surface it as "unavailable" and must never fall back to
    executing candidate code anywhere else.
    """


class SandboxError(RuntimeError):
    """The job itself is invalid (unsafe archive, patch does not apply, oversized input)."""


class CommandNotAllowed(SandboxError):
    """A command does not match any allowlisted shape."""


class ResourceLimits(BaseModel):
    """Hard limits enforced by the container runtime, not by the candidate's cooperation."""

    timeout_s: float = Field(120.0, gt=0, le=3600, description="Wall clock for the whole job; the container is killed")
    command_timeout_s: float | None = Field(None, gt=0, le=3600, description="Per command; defaults to timeout_s")
    memory_mb: int = Field(512, ge=64, le=16384, description="Memory limit; swap is disabled (memory-swap == memory)")
    cpus: float = Field(1.0, gt=0, le=16)
    pids: int = Field(128, ge=16, le=4096)
    tmp_mb: int = Field(64, ge=1, le=4096, description="Size of the /tmp tmpfs")
    workspace_mb: int = Field(128, ge=1, le=4096, description="Size of the /workspace tmpfs")
    max_output_bytes: int = Field(200_000, ge=1_000, le=5_000_000, description="Per stream, per command")


class SandboxCommand(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    argv: list[str] = Field(..., min_length=1, max_length=64)
    timeout_s: float | None = Field(None, gt=0, le=3600)


class SandboxJob(BaseModel):
    """One isolated execution: a workspace, an optional patch, files injected afterwards, commands."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    workspace_tar_b64: str = Field(..., description="Base64 tar archive of regular files and directories only")
    patch: str | None = Field(None, description="Unified diff applied (in pure Python) before anything runs")
    overlay_files: dict[str, str] = Field(default_factory=dict, description="Written after the patch (held-out tests)")
    commands: list[SandboxCommand] = Field(..., min_length=1, max_length=32)
    packages: list[str] = Field(default_factory=list, max_length=50, description="Installed in the preparation stage only")
    allowed_commands: list[list[str]] = Field(default_factory=list, max_length=20, description="Extra argv prefixes")
    env: dict[str, str] = Field(default_factory=dict, description="Explicit extra environment; never the host's")
    output_files: list[str] = Field(default_factory=list, max_length=16, description="Files read back after execution")
    limits: ResourceLimits = Field(default_factory=ResourceLimits)

    @field_validator("env")
    @classmethod
    def _env_names(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 32:
            raise ValueError("too many environment variables")
        for name, value in v.items():
            if not name.replace("_", "").isalnum() or not (name[0].isalpha() or name[0] == "_"):
                raise ValueError(f"invalid environment variable name: {name!r}")
            if "\x00" in value or len(value) > 4096:
                raise ValueError(f"invalid value for environment variable {name}")
        return v

    @classmethod
    def from_tar(cls, tar_bytes: bytes, commands: list[SandboxCommand], **kw: Any) -> SandboxJob:
        return cls(workspace_tar_b64=base64.b64encode(tar_bytes).decode("ascii"), commands=commands, **kw)

    def workspace_bytes(self) -> bytes:
        try:
            return base64.b64decode(self.workspace_tar_b64, validate=True)
        except ValueError as exc:
            raise SandboxError("workspace_tar_b64 is not valid base64") from exc


class CommandResult(BaseModel):
    name: str
    argv: list[str]
    exit_code: int | None = Field(None, description="None when the command did not finish (timeout / not run)")
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_s: float | None = None
    timed_out: bool = False
    skipped_reason: str | None = None


class ResourceUsage(BaseModel):
    """Measured usage. ``None`` means "could not be measured" and ``notes`` says why — never zero."""

    wall_time_s: float | None = None
    cpu_time_s: float | None = None
    peak_memory_bytes: int | None = None
    memory_limit_bytes: int | None = None
    oom_killed: bool | None = None
    notes: list[str] = Field(default_factory=list)


class SandboxInfo(BaseModel):
    """What actually isolated the run; stored with every attempt for auditability."""

    runner: str = "docker"
    runner_version: str = ""
    docker_version: str | None = None
    image: str | None = None
    base_image: str | None = None
    runtime: str | None = Field(None, description="OCI runtime override (e.g. runsc for gVisor); None = daemon default")
    network: str = "none"
    user: str = ""
    flags: list[str] = Field(default_factory=list, description="The exact `docker run` flags used")
    container_removed: bool | None = None
    is_fake: bool = Field(False, description="True for scripted test doubles; never for real executions")


class SandboxResult(BaseModel):
    job_id: str
    status: Literal["completed", "timeout", "error"]
    commands: list[CommandResult] = Field(default_factory=list)
    output_files: dict[str, str | None] = Field(default_factory=dict)
    usage: ResourceUsage = Field(default_factory=ResourceUsage)
    sandbox: SandboxInfo = Field(default_factory=SandboxInfo)
    error: str | None = None
    prepare_time_s: float | None = None

    def command(self, name: str) -> CommandResult | None:
        return next((c for c in self.commands if c.name == name), None)


class SandboxStatus(BaseModel):
    available: bool
    reason: str | None = None
    mode: Literal["local", "remote", "disabled"] = "local"
    docker_version: str | None = None
    base_image: str | None = None
    base_image_present: bool | None = None
    runtime: str | None = None
    isolation: list[str] = Field(default_factory=list)
    warning: str = (
        "Ordinary Docker isolation shares the host kernel and is not a sufficient boundary for hostile "
        "multi-tenant workloads; use gVisor, Kata Containers or Firecracker microVMs for those."
    )


@runtime_checkable
class SandboxExecutor(Protocol):
    """Anything that can run a :class:`SandboxJob` in isolation. Must raise :class:`SandboxUnavailable`
    rather than degrade when isolation cannot be provided."""

    def run(self, job: SandboxJob) -> SandboxResult: ...

    def status(self) -> SandboxStatus: ...
