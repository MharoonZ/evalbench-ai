"""Inter-rater agreement: percent agreement, Cohen's kappa, weighted kappa, Krippendorff's alpha."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Literal

import numpy as np


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    if len(a) != len(b):
        raise ValueError("rating sequences must have the same length")
    if not a:
        return None
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def _confusion(a: Sequence[Hashable], b: Sequence[Hashable], labels: Sequence[Hashable] | None) -> tuple[np.ndarray, list[Hashable]]:
    if len(a) != len(b):
        raise ValueError("rating sequences must have the same length")
    cats = list(labels) if labels is not None else sorted(set(a) | set(b), key=lambda v: (str(type(v)), v))  # type: ignore[arg-type,return-value]
    index = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)), dtype=float)
    for x, y in zip(a, b, strict=True):
        m[index[x], index[y]] += 1
    return m, cats


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable], labels: Sequence[Hashable] | None = None) -> float | None:
    """Cohen's kappa for two raters on nominal labels. ``None`` when undefined (no items)."""
    return weighted_kappa(a, b, weights="none", labels=labels)


def weighted_kappa(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    *,
    weights: Literal["none", "linear", "quadratic"] = "quadratic",
    labels: Sequence[Hashable] | None = None,
) -> float | None:
    """Weighted kappa for ordinal ratings. ``labels`` fixes the category order (required for ordinal use)."""
    if len(a) == 0:
        return None
    m, cats = _confusion(a, b, labels)
    k = len(cats)
    n = m.sum()
    if k == 1:
        return 1.0
    i, j = np.indices((k, k))
    if weights == "none":
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / (k - 1)
    elif weights == "quadratic":
        w = ((i - j) / (k - 1)) ** 2
    else:
        raise ValueError(f"unknown weights '{weights}'")
    expected = np.outer(m.sum(axis=1), m.sum(axis=0)) / n
    denom = float((w * expected).sum())
    if denom == 0:
        return 1.0  # both raters used a single identical category: perfect agreement by convention
    return float(1 - (w * m).sum() / denom)


def krippendorff_alpha(
    ratings: Sequence[Sequence[float | None]],
    *,
    level: Literal["nominal", "ordinal", "interval"] = "ordinal",
) -> float | None:
    """Krippendorff's alpha.

    ``ratings`` is a raters x units matrix; ``None`` marks a missing rating. Values must be numeric
    (encode nominal categories as integers). Returns ``None`` if fewer than two pairable values exist.
    """
    columns = list(zip(*ratings, strict=True)) if ratings else []
    units = [[v for v in column if v is not None] for column in columns]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    values = sorted({v for u in units for v in u})
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    if k == 1:
        return 1.0
    # coincidence matrix
    o = np.zeros((k, k), dtype=float)
    for u in units:
        m = len(u)
        for a_i, va in enumerate(u):
            for b_i, vb in enumerate(u):
                if a_i != b_i:
                    o[idx[va], idx[vb]] += 1 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return None
    vals = np.asarray(values, dtype=float)
    if level == "nominal":
        delta = (np.arange(k)[:, None] != np.arange(k)[None, :]).astype(float)
    elif level == "interval":
        delta = (vals[:, None] - vals[None, :]) ** 2
    elif level == "ordinal":
        delta = np.zeros((k, k))
        for c in range(k):
            for d in range(k):
                lo, hi = min(c, d), max(c, d)
                delta[c, d] = (n_c[lo : hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    else:
        raise ValueError(f"unknown level '{level}'")
    d_o = float((o * delta).sum() / n)
    d_e = float((np.outer(n_c, n_c) * delta).sum() / (n * (n - 1)))
    if d_e == 0:
        return 1.0
    return 1 - d_o / d_e
