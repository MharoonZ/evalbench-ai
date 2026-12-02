"""Word statistics."""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z0-9']+")


def words(text: str) -> list[str]:
    """Split ``text`` into lowercase words."""
    return [w.lower() for w in _WORD.findall(text)]


def word_counts(text: str) -> dict[str, int]:
    """Count how often each word occurs (case-insensitive)."""
    counts: dict[str, int] = {}
    for word in words(text):
        counts[word] = counts.get(word, 0) + 1
    return counts
