"""Deterministic splits and sampling."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from eval_engine.core.types import EvaluationSample

DEFAULT_RATIOS = {"train": 0.7, "validation": 0.15, "test": 0.15}


def _rank(sample_id: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[:8], "big")


def assign_splits(
    samples: list[EvaluationSample],
    ratios: dict[str, float] | None = None,
    *,
    seed: int = 0,
    stratify_by_category: bool = False,
) -> list[EvaluationSample]:
    """Return copies of ``samples`` with ``split`` assigned.

    The assignment depends only on ``(seed, sample id)`` ordering, so it is stable across machines and
    independent of the input order. Exact proportions are honoured per stratum (largest remainder).
    """
    ratios = ratios or DEFAULT_RATIOS
    total = sum(ratios.values())
    if total <= 0 or any(r < 0 for r in ratios.values()):
        raise ValueError("split ratios must be non-negative and sum to a positive number")
    names = list(ratios)
    groups: dict[str, list[EvaluationSample]] = defaultdict(list)
    for s in samples:
        groups[(s.category or "") if stratify_by_category else ""].append(s)

    assignment: dict[str, str] = {}
    for group in groups.values():
        ordered = sorted(group, key=lambda s: (_rank(s.id, seed), s.id))
        n = len(ordered)
        exact = [n * ratios[name] / total for name in names]
        counts = [int(e) for e in exact]
        remainders = sorted(range(len(names)), key=lambda i: (exact[i] - counts[i], -i), reverse=True)
        for i in remainders[: n - sum(counts)]:
            counts[i] += 1
        cursor = 0
        for name, count in zip(names, counts, strict=True):
            for s in ordered[cursor : cursor + count]:
                assignment[s.id] = name
            cursor += count
    return [s.model_copy(update={"split": assignment[s.id]}) for s in samples]


def deterministic_sample(samples: list[EvaluationSample], n: int, *, seed: int = 0) -> list[EvaluationSample]:
    """Pick ``n`` samples reproducibly; a larger ``n`` always returns a superset of a smaller one."""
    if n < 0:
        raise ValueError("n must be non-negative")
    ordered = sorted(samples, key=lambda s: (_rank(s.id, seed), s.id))
    chosen = {s.id for s in ordered[:n]}
    return [s for s in samples if s.id in chosen]
