"""Statistics verified against scikit-learn, SciPy and published reference values."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps
from sklearn.metrics import cohen_kappa_score

from eval_engine.stats import (
    bootstrap_ci,
    cohen_kappa,
    krippendorff_alpha,
    mcnemar_test,
    paired_bootstrap,
    paired_permutation_test,
    percent_agreement,
    percentile,
    sign_test,
    weighted_kappa,
)


@pytest.fixture()
def ratings():
    rng = np.random.default_rng(42)
    a = rng.integers(1, 9, 300).tolist()
    b = [x if rng.random() < 0.6 else int(rng.integers(1, 9)) for x in a]
    return a, b


def test_kappa_matches_sklearn(ratings):
    a, b = ratings
    labels = list(range(1, 9))
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    assert weighted_kappa(a, b, weights="linear", labels=labels) == pytest.approx(cohen_kappa_score(a, b, weights="linear", labels=labels))
    assert weighted_kappa(a, b, weights="quadratic", labels=labels) == pytest.approx(cohen_kappa_score(a, b, weights="quadratic", labels=labels))


def test_kappa_textbook_example():
    # 2x2 table [[20, 5], [10, 15]]: po = 0.7, pe = 0.5 -> kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert percent_agreement(a, b) == 0.7


def test_kappa_edge_cases():
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert percent_agreement([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 2])


def test_krippendorff_reference_example():
    # Krippendorff (2011) worked example with missing data: nominal alpha = 0.691, interval alpha = 0.811
    a = [None, None, None, None, None, 3, 4, 1, 2, 1, 1, 3, 3, None, 3]
    b = [1, None, 2, 1, 3, 3, 4, 3, None, None, None, None, None, None, None]
    c = [None, None, 2, 1, 3, 4, 4, None, 2, 1, 1, 3, 3, None, 4]
    assert krippendorff_alpha([a, b, c], level="nominal") == pytest.approx(0.691, abs=1e-3)
    assert krippendorff_alpha([a, b, c], level="interval") == pytest.approx(0.811, abs=1e-3)
    ordinal = krippendorff_alpha([a, b, c], level="ordinal")
    assert ordinal is not None and 0.7 < ordinal < 0.9


def test_krippendorff_edge_cases():
    assert krippendorff_alpha([[1, 2, 3], [1, 2, 3]], level="nominal") == 1.0
    assert krippendorff_alpha([[1, None], [None, 2]]) is None
    assert krippendorff_alpha([]) is None


def test_bootstrap_ci_properties():
    rng = np.random.default_rng(0)
    values = rng.normal(10, 2, 400)
    r = bootstrap_ci(values, seed=1)
    se = values.std(ddof=1) / np.sqrt(len(values))
    assert r.estimate == pytest.approx(values.mean())
    assert r.ci_low == pytest.approx(values.mean() - 1.96 * se, abs=0.05)
    assert r.ci_high == pytest.approx(values.mean() + 1.96 * se, abs=0.05)
    assert bootstrap_ci(values, seed=1) == r  # deterministic
    assert bootstrap_ci([]).estimate is None
    one = bootstrap_ci([3.0])
    assert (one.ci_low, one.ci_high) == (3.0, 3.0)
    median = bootstrap_ci([1, 2, 3, 4, 100], statistic=lambda a: float(np.median(a)))
    assert median.estimate == 3.0


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 99) == 10.0
    assert percentile([], 50) is None
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_paired_bootstrap_detects_real_difference():
    rng = np.random.default_rng(3)
    a = rng.normal(0.5, 0.1, 200)
    b = a + 0.05 + rng.normal(0, 0.02, 200)
    r = paired_bootstrap(a, b, seed=0)
    assert r.mean_delta == pytest.approx(0.05, abs=0.01)
    assert r.significant and r.ci_low > 0
    same = paired_bootstrap(a, a)
    assert same.mean_delta == 0 and same.significant is False and same.ties == 200
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])
    assert paired_bootstrap([], []).n_pairs == 0


def test_mcnemar_matches_scipy_binomial():
    a = [True] * 30 + [True] * 12 + [False] * 3 + [False] * 5
    b = [True] * 30 + [False] * 12 + [True] * 3 + [False] * 5
    result = mcnemar_test(a, b)
    assert (result["only_a_correct"], result["only_b_correct"]) == (12, 3)
    assert result["p_value"] == pytest.approx(sps.binomtest(3, 15, 0.5).pvalue)
    assert mcnemar_test([True], [True])["p_value"] == 1.0


def test_permutation_and_sign_tests():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 100)
    assert paired_permutation_test(a, a + 1.0) < 0.001
    assert paired_permutation_test(a, a + rng.normal(0, 1, 100) * 1e-9) > 0.01
    assert sign_test([1, 1, 1], [1, 1, 1]) is None
    assert sign_test([0] * 10, [1] * 10) == pytest.approx(sps.binomtest(0, 10, 0.5).pvalue)
