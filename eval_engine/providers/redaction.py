"""Secret redaction for anything that may end up in logs, traces, reports or API responses."""

from __future__ import annotations

import os
import re

REDACTED = "[REDACTED]"

_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)(bearer)\s+[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)\b(api[_-]?key|x-api-key|authorization|password|secret|token)\b(\s*[=:]\s*)([^\s'\",;&]{6,})"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
]

_SECRET_ENV_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _env_secret_values() -> list[str]:
    values = []
    for name, value in os.environ.items():
        if len(value) >= 8 and any(h in name.upper() for h in _SECRET_ENV_HINTS):
            values.append(value)
    return sorted(values, key=len, reverse=True)


def redact(text: str, extra_secrets: list[str] | None = None) -> str:
    """Replace key-shaped strings and the values of secret-looking environment variables."""
    if not text:
        return text
    for value in [*(extra_secrets or []), *_env_secret_values()]:
        if value and value in text:
            text = text.replace(value, REDACTED)
    for pat in _PATTERNS:
        if pat.groups == 3:
            text = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
        elif pat.groups == 1:
            text = pat.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
        else:
            text = pat.sub(REDACTED, text)
    return text


def bounded(text: str, limit: int = 20_000) -> str:
    """Truncate long output in the middle, keeping head and tail."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} characters truncated] ...\n{text[-half:]}"
