"""Machine-readable CLI exit codes."""

from enum import IntEnum


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    INVALID_CONFIG = 2
    EVALUATION_FAILED = 3
    REGRESSION = 4
    UNAVAILABLE = 5
