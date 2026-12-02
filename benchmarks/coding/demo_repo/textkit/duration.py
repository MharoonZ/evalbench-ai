"""Human-friendly durations."""

from __future__ import annotations

UNITS = {"s": 1, "m": 60, "h": 3600}


def parse_duration(text: str) -> int:
    """Parse a duration such as ``"90s"``, ``"5m"`` or ``"2h"`` into seconds.

    A bare integer string (``"45"``) is taken as seconds.
    """
    value = text.strip().lower()
    if value.isdigit():
        return int(value)
    number, unit = value[:-1], value[-1:]
    if unit not in UNITS or not number.isdigit():
        raise ValueError(f"invalid duration: {text!r}")
    return int(number) * UNITS[unit]


def format_duration(seconds: int) -> str:
    """Format seconds as a compact string, e.g. ``3725`` -> ``"1h2m5s"``."""
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return "".join(parts)
