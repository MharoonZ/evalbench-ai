"""Job and result models of the sandbox contract.

The canonical definitions live in :mod:`eval_engine.agents.sandbox` so the evaluation engine can describe
jobs without importing anything Docker-related; they are re-exported here for users of the runner.
"""

from eval_engine.agents.sandbox import (
    SCRATCH_DIR,
    WORKSPACE_DIR,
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

__all__ = [
    "SCRATCH_DIR",
    "WORKSPACE_DIR",
    "CommandNotAllowed",
    "CommandResult",
    "ResourceLimits",
    "ResourceUsage",
    "SandboxCommand",
    "SandboxError",
    "SandboxExecutor",
    "SandboxInfo",
    "SandboxJob",
    "SandboxResult",
    "SandboxStatus",
    "SandboxUnavailable",
]
