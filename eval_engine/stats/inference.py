"""Statistical helpers: bootstrap confidence intervals and paired model comparisons (NumPy / SciPy)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from pydantic import BaseModel
from scipy import stats as sps


class BootstrapResult(BaseModel):
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    confidence: float = 0.95
    n_resamples: int = 0


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (``q`` in [0, 100]); ``None`` for empty input."""
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap confidence interval for a statistic of one sample (default: the mean)."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return BootstrapResult(estimate=None, ci_low=None, ci_high=None, n=0, confidence=confidence)
    stat = statistic or (lambda a: float(np.mean(a)))
    estimate = float(stat(arr))
    if n == 1 or np.all(arr == arr[0]):
        return BootstrapResult(estimate=estimate, ci_low=estimate, ci_high=estimate, n=n, confidence=confidence)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    if statistic is None:
        boots = arr[idx].mean(axis=1)
    else:
        boots = np.array([stat(arr[row]) for row in idx])
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    return BootstrapResult(
        estimate=estimate, ci_low=float(low), ci_high=float(high), n=n, confidence=confidence, n_resamples=n_resamples
    )


class PairedComparison(BaseModel):
    """Result of comparing model B against model A on the same samples (delta = B - A)."""

    n_pairs: int
    mean_a: float | None = None
    mean_b: float | None = None
    mean_delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    test: str = ""
    significant: bool | None = None
    wins_b: int = 0
    wins_a: int = 0
    ties: int = 0


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, confidence: float = 0.95, n_resamples: int = 5000, seed: int = 0
) -> PairedComparison:
    """Paired bootstrap of the mean difference with a two-sided bootstrap p-value."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired comparison needs equally sized samples")
    n = int(xa.size)
    if n == 0:
        return PairedComparison(n_pairs=0, test="paired_bootstrap")
    delta = xb - xa
    out = PairedComparison(
        n_pairs=n,
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        mean_delta=float(delta.mean()),
        test="paired_bootstrap",
        wins_b=int((delta > 0).sum()),
        wins_a=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
    )
    if n < 2 or np.all(delta == delta[0]):
        out.ci_low = out.ci_high = out.mean_delta
        out.p_value = 1.0 if out.mean_delta == 0 else None
        out.significant = None if out.p_value is None else False
        return out
    rng = np.random.default_rng(seed)
    boots = delta[rng.integers(0, n, size=(n_resamples, n))].mean(axis=1)
    alpha = (1 - confidence) / 2
    out.ci_low, out.ci_high = (float(v) for v in np.quantile(boots, [alpha, 1 - alpha]))
    # two-sided p-value: how often the centred bootstrap distribution is at least as extreme as observed
    centred = boots - boots.mean()
    out.p_value = float((np.sum(np.abs(centred) >= abs(delta.mean())) + 1) / (n_resamples + 1))
    out.significant = bool(out.ci_low > 0 or out.ci_high < 0)
    return out


def paired_permutation_test(a: Sequence[float], b: Sequence[float], *, n_resamples: int = 10000, seed: int = 0) -> float | None:
    """Two-sided sign-flip permutation test on paired differences."""
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if delta.size == 0:
        return None
    observed = abs(delta.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, delta.size))
    perm = np.abs((signs * delta).mean(axis=1))
    return float((np.sum(perm >= observed - 1e-12) + 1) / (n_resamples + 1))


def mcnemar_test(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float | int | None]:
    """Exact McNemar test for paired binary outcomes (binomial on discordant pairs)."""
    xa, xb = np.asarray(a_correct, dtype=bool), np.asarray(b_correct, dtype=bool)
    if xa.shape != xb.shape:
        raise ValueError("paired comparison needs equally sized samples")
    only_a = int(np.sum(xa & ~xb))
    only_b = int(np.sum(~xa & xb))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(sps.binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "discordant": n, "p_value": p}


def sign_test(a: Sequence[float], b: Sequence[float]) -> float | None:
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    pos, neg = int((delta > 0).sum()), int((delta < 0).sum())
    if pos + neg == 0:
        return None
    return float(sps.binomtest(min(pos, neg), pos + neg, 0.5).pvalue)
