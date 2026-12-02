"""Sandboxed execution of untrusted code (model-generated patches and agent commands).

``DockerSandbox`` is the in-process library, ``sandbox_runner.service`` its HTTP front-end and
``SandboxClient`` the matching client. All three fail closed with ``SandboxUnavailable``.
"""

from sandbox_runner.client import SandboxClient
from sandbox_runner.models import (
    CommandNotAllowed,
    CommandResult,
    ResourceLimits,
    ResourceUsage,
    SandboxCommand,
    SandboxError,
    SandboxExecutor,
    SandboxInfo,
    SandboxJob,
    SandboxResult,
    SandboxStatus,
    SandboxUnavailable,
)
from sandbox_runner.runner import SANDBOX_GID, SANDBOX_UID, DockerSandbox, container_flags, validate_packages

__all__ = [
    "SANDBOX_GID",
    "SANDBOX_UID",
    "CommandNotAllowed",
    "CommandResult",
    "DockerSandbox",
    "ResourceLimits",
    "ResourceUsage",
    "SandboxClient",
    "SandboxCommand",
    "SandboxError",
    "SandboxExecutor",
    "SandboxInfo",
    "SandboxJob",
    "SandboxResult",
    "SandboxStatus",
    "SandboxUnavailable",
    "container_flags",
    "validate_packages",
]
