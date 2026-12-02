"""Diagnostics and statistics against hand-computed values and SciPy / scikit-learn references."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sklearn import metrics as skm

from eval_engine.classical_ml import (
    bootstrap_metric_ci,
    calibration_curve,
    compare_on_test_set,
    corrected_resampled_ttest,
    error_slice_analysis,
    expected_calibration_error,
    holm_adjust,
    residual_analysis,
    roc_pr_curves,
)
from eval_engine.classical_ml.diagnostics import downsample_indices, wilson_interval
from eval_engine.classical_ml.stats import classification_cis, fast_binary_auc, fast_macro_f1, regression_cis

P_POS = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.45, 0.7, 0.8, 0.9, 0.55])
Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])


def test_expected_calibration_error_hand_computed() -> None:
    # top-label confidences: .9 .8 .7 .6 .6 .55 .7 .8 .9 .55 ; correct: 1 1 1 0 0 0 1 1 1 1
    #   (0.5,0.6]: n=4, conf=.575, acc=.25 -> gap .325
    #   (0.6,0.7]: n=2, conf=.7, acc=1 -> gap .3 ; (0.7,0.8]: gap .2 ; (0.8,0.9]: gap .1
    #   ECE = .4*.325 + .2*.3 + .2*.2 + .2*.1 = 0.25
    confidence = np.maximum(P_POS, 1 - P_POS)
    correct = (P_POS >= 0.5).astype(int) == Y_TRUE
    curve = calibration_curve(confidence, correct, n_bins=10)
    assert curve.ece == pytest.approx(0.25)
    assert curve.mce == pytest.approx(0.325)
    assert [b.count for b in curve.bins] == [0, 0, 0, 0, 0, 4, 2, 2, 2, 0]
    assert curve.bins[5].mean_confidence == pytest.approx(0.575)
    assert curve.bins[5].observed_frequency == pytest.approx(0.25)
    assert curve.bins[0].mean_confidence is None  # empty bins are null, not zero
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.25)


def test_perfectly_calibrated_and_maximally_wrong_predictions() -> None:
    assert expected_calibration_error([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert expected_calibration_error([1.0, 1.0], [0, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        calibration_curve([], [])


def test_roc_pr_curves_binary_and_downsampling() -> None:
    proba = np.column_stack([1 - P_POS, P_POS])
    roc, pr = roc_pr_curves(Y_TRUE, proba, ["neg", "pos"])
    assert len(roc) == len(pr) == 1 and roc[0].label == "pos"
    assert (roc[0].x[0], roc[0].y[0]) == (0.0, 0.0) and (roc[0].x[-1], roc[0].y[-1]) == (1.0, 1.0)
    assert roc[0].area == pytest.approx(21 / 24)
    assert float(np.trapezoid(roc[0].y, roc[0].x)) == pytest.approx(
        21 / 24
    )  # the points integrate to the AUC
    assert pr[0].area == pytest.approx((3 + 4 / 5 + 5 / 6 + 6 / 7) / 6)
    assert pr[0].thresholds[-1] is None  # the (recall=0, precision=1) anchor has no threshold

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    score = np.clip(y * 0.3 + rng.normal(0.4, 0.2, 2000), 0, 1)
    big_roc, big_pr = roc_pr_curves(y, np.column_stack([1 - score, score]), ["a", "b"], max_points=50)
    assert len(big_roc[0].x) <= 50 and len(big_pr[0].x) <= 50
    assert big_roc[0].n_points_original > 50
    assert big_roc[0].area == pytest.approx(
        skm.roc_auc_score(y, score)
    )  # area is exact, not from the thinned points


def test_roc_curves_multiclass_skip_absent_classes() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.4, 0.5, 0.1]])
    roc, _ = roc_pr_curves(y, proba, ["a", "b", "c"])
    assert [c.label for c in roc] == ["a", "b"]


def test_downsample_indices_keeps_endpoints() -> None:
    idx = downsample_indices(1000, 20)
    assert idx[0] == 0 and idx[-1] == 999 and len(idx) <= 20
    assert list(downsample_indices(5, 20)) == [0, 1, 2, 3, 4]


def test_residual_analysis_statistics() -> None:
    rng = np.random.default_rng(1)
    y_pred = rng.uniform(0, 10, 400)
    noise = rng.normal(0, 1, 400)
    r = residual_analysis(y_pred + noise, y_pred, max_points=100)
    assert r.n == 400
    assert r.mean == pytest.approx(float(noise.mean()))
    assert r.std == pytest.approx(float(noise.std(ddof=1)))
    assert r.skewness == pytest.approx(float(sps.skew(noise)))
    assert r.excess_kurtosis == pytest.approx(float(sps.kurtosis(noise)))
    assert r.normality.test == "shapiro_wilk"
    assert r.normality.p_value == pytest.approx(float(sps.shapiro(noise).pvalue))
    assert r.normality.normal_at_5pct is True
    assert len(r.predicted) == len(r.residuals) <= 100
    assert r.predicted == sorted(r.predicted)
    assert sum(r.histogram_counts) == 400 and len(r.histogram_edges) == len(r.histogram_counts) + 1
    assert len(r.qq_theoretical) == len(r.qq_observed) <= 100

    skewed = residual_analysis(y_pred + rng.exponential(2.0, 400), y_pred)
    assert skewed.normality.normal_at_5pct is False and skewed.skewness > 1

    # residual spread grows with the prediction -> positive rank correlation of |residual| with prediction
    hetero = residual_analysis(y_pred + noise * y_pred, y_pred)
    assert hetero.heteroscedasticity_spearman > 0.3 and hetero.heteroscedasticity_p_value < 0.001


def test_residual_analysis_degenerate_inputs() -> None:
    perfect = residual_analysis([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert perfect.normality.test is None and "constant" in perfect.normality.reason
    assert perfect.skewness is None and perfect.heteroscedasticity_spearman is None
    with pytest.raises(ValueError):
        residual_analysis([], [])


def test_wilson_interval_reference_value() -> None:
    # Wilson 95% interval for 2 successes out of 10 (Brown, Cai & DasGupta 2001 give 0.057-0.510)
    low, high = wilson_interval(2, 10)
    assert low == pytest.approx(0.05668, abs=1e-4)
    assert high == pytest.approx(0.50984, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_error_slices_surface_the_bad_segment_and_respect_min_support() -> None:
    n = 200
    frame = pd.DataFrame(
        {
            "x": np.arange(n, dtype=float),
            "segment": np.array(["a"] * 150 + ["b"] * 45 + ["rare"] * 5, dtype=object),
            "with_missing": np.where(np.arange(n) % 10 == 0, np.nan, 1.0 + np.arange(n) % 3),
        }
    )
    losses = np.zeros(n)
    losses[150:195] = 1.0  # every row of segment "b" is wrong
    losses[195:] = 1.0  # ... and of the tiny "rare" segment
    out = error_slice_analysis(
        frame, losses, metric="error_rate", numeric_features=["x", "with_missing"], categorical_features=["segment"],
        n_bins=4, min_support=10,
    )  # fmt: skip
    assert out.overall == pytest.approx(50 / 200)
    # two slices are 100% wrong: the top quartile of x (rows 150-199) and segment "b"; larger support first
    assert [(s.feature, s.support) for s in out.worst[:2]] == [("x", 50), ("segment", 45)]
    worst = out.worst[1]
    assert worst.slice == "b"
    assert worst.metric == pytest.approx(1.0) and worst.gap == pytest.approx(0.75)
    assert worst.ci_low == pytest.approx(wilson_interval(45, 45)[0])
    # "rare" has 5 rows < min_support: counted, never reported
    assert all(s.slice != "rare" for slices in out.by_feature.values() for s in slices)
    assert out.n_slices_below_support >= 1
    assert all(s.support >= 10 and s.gap > 0 for s in out.worst)
    # numeric quantile bins cover every row exactly once
    assert sum(s.support for s in out.by_feature["x"]) == n
    assert [s.support for s in out.by_feature["x"]] == [50, 50, 50, 50]
    assert out.by_feature["x"][-1].metric == pytest.approx(1.0)  # rows 150-199
    # missing values form their own slice
    missing = [s for s in out.by_feature["with_missing"] if s.kind == "missing"]
    assert len(missing) == 1 and missing[0].support == 20

    with pytest.raises(ValueError):
        error_slice_analysis(
            frame, losses[:10], metric="mae", numeric_features=["x"], categorical_features=[]
        )


def test_error_slices_mae_metric() -> None:
    frame = pd.DataFrame({"g": np.array(["lo"] * 20 + ["hi"] * 20, dtype=object)})
    losses = np.array([1.0] * 20 + [3.0] * 20)
    out = error_slice_analysis(
        frame, losses, metric="mae", numeric_features=[], categorical_features=["g"], min_support=5
    )
    assert out.overall == pytest.approx(2.0)
    assert [(s.slice, s.metric) for s in out.worst] == [("hi", 3.0)]
    assert out.worst[0].ci_low == pytest.approx(3.0) == pytest.approx(out.worst[0].ci_high)  # zero variance


# ------------------------------------------------------------------------------------------- statistics


def test_fast_metric_kernels_agree_with_references() -> None:
    assert fast_binary_auc(Y_TRUE == 1, P_POS) == pytest.approx(21 / 24)
    assert math.isnan(fast_binary_auc(np.array([True, True]), np.array([0.2, 0.3])))
    rng = np.random.default_rng(3)
    y, pred = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
    assert fast_macro_f1(y, pred, 4) == pytest.approx(skm.f1_score(y, pred, average="macro"))
    score = rng.random(300).round(1)  # heavy ties
    assert fast_binary_auc(y == 0, score) == pytest.approx(skm.roc_auc_score(y == 0, score))
    # hand: confusion [[3,1],[2,4]] -> F1 = 2/3 and 8/11
    assert fast_macro_f1(Y_TRUE, (P_POS >= 0.5).astype(int), 2) == pytest.approx((2 / 3 + 8 / 11) / 2)


def test_bootstrap_cis_are_deterministic_and_bracket_the_estimate() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 150)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 150), 0.01, 0.99)
    proba = np.column_stack([1 - p, p])
    pred = (p >= 0.5).astype(int)
    a = classification_cis(y, pred, proba, 2, n_resamples=300, seed=11)
    b = classification_cis(y, pred, proba, 2, n_resamples=300, seed=11)
    c = classification_cis(y, pred, proba, 2, n_resamples=300, seed=12)
    assert a == b and a != c  # same seed => same intervals; another seed => other resamples
    assert set(a) == {"accuracy", "f1_macro", "roc_auc"}
    assert a["accuracy"].estimate == pytest.approx(float(np.mean(pred == y)))
    assert a["roc_auc"].estimate == pytest.approx(skm.roc_auc_score(y, p))
    for ci in a.values():
        assert ci.ci_low <= ci.estimate <= ci.ci_high and ci.n == 150
    # normal-approximation sanity check for the accuracy interval width
    acc = a["accuracy"].estimate
    expected_half = 1.96 * math.sqrt(acc * (1 - acc) / 150)
    assert (a["accuracy"].ci_high - a["accuracy"].ci_low) / 2 == pytest.approx(expected_half, rel=0.25)
    assert classification_cis(y, pred, proba, 2, n_resamples=0) == {}


def test_regression_cis_and_degenerate_bootstrap() -> None:
    rng = np.random.default_rng(6)
    y = rng.normal(0, 2, 120)
    pred = y + rng.normal(0, 1, 120)
    cis = regression_cis(y, pred, n_resamples=300, seed=1)
    assert cis["mae"].estimate == pytest.approx(skm.mean_absolute_error(y, pred))
    assert cis["rmse"].estimate == pytest.approx(math.sqrt(skm.mean_squared_error(y, pred)))
    assert cis["r2"].estimate == pytest.approx(skm.r2_score(y, pred))
    assert all(ci.ci_low < ci.estimate < ci.ci_high for ci in cis.values())

    assert bootstrap_metric_ci(lambda idx: 1.0, 0).estimate is None
    always_nan = bootstrap_metric_ci(lambda idx: float("nan"), 10, n_resamples=50)
    assert always_nan.estimate is None and always_nan.ci_low is None
    # a statistic that is undefined on most resamples gets no interval instead of a misleading one
    flaky = bootstrap_metric_ci(lambda idx: 1.0 if idx[0] == 0 else float("nan"), 10, n_resamples=100)
    assert flaky.estimate == 1.0 and flaky.ci_low is None


def test_corrected_resampled_ttest_reference() -> None:
    a = [0.80, 0.82, 0.78, 0.81, 0.79]
    b = [0.82, 0.83, 0.81, 0.81, 0.83]
    # d = .02 .01 .03 .00 .04 -> mean .02, s^2 = .001/4 = .00025
    # t = .02 / sqrt((1/5 + 20/80) * .00025) = .02 / sqrt(.0001125) = 1.885618
    out = corrected_resampled_ttest(a, b, n_train=80, n_test=20)
    assert out.mean_delta == pytest.approx(0.02)
    assert out.t_statistic == pytest.approx(0.02 / math.sqrt(0.45 * 0.00025))
    assert out.t_statistic == pytest.approx(1.885618, abs=1e-5)
    assert out.df == 4
    assert out.p_value == pytest.approx(2 * sps.t.sf(1.885618083, 4))
    # relation to SciPy's ordinary paired t-test: t_corrected = t_paired * sqrt((1/k) / (1/k + n_test/n_train))
    paired = sps.ttest_rel(b, a)
    assert out.t_statistic == pytest.approx(paired.statistic * math.sqrt(0.2 / 0.45))
    assert out.p_value > paired.pvalue  # the correction is conservative


def test_corrected_ttest_edge_cases() -> None:
    same = corrected_resampled_ttest([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], n_train=10, n_test=5)
    assert same.p_value == 1.0 and same.t_statistic is None
    constant_shift = corrected_resampled_ttest([0.5, 0.6], [0.6, 0.7], n_train=10, n_test=5)
    assert constant_shift.p_value is None and "zero variance" in constant_shift.reason
    assert corrected_resampled_ttest([0.5], [0.6], n_train=10, n_test=5).reason == "needs at least 2 folds"
    with pytest.raises(ValueError):
        corrected_resampled_ttest([0.5, 0.6], [0.6], n_train=10, n_test=5)
    with pytest.raises(ValueError):
        corrected_resampled_ttest([0.5, 0.6], [0.6, 0.7], n_train=0, n_test=5)


def test_holm_adjustment_hand_computed() -> None:
    # sorted: .01*3=.03, .03*2=.06, .04*1=.04 -> monotone: .03, .06, .06
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5, None, 0.9]) == [1.0, None, 1.0]
    assert holm_adjust([]) == []


def test_paired_test_set_comparison_classification() -> None:
    # A wrong on rows 0-11, B wrong on rows 0-1 only: 10 discordant pairs, all in favour of B
    loss_a = np.zeros(60)
    loss_a[:12] = 1
    loss_b = np.zeros(60)
    loss_b[:2] = 1
    out = compare_on_test_set(
        loss_a, loss_b, loss="zero_one_error", classification=True, n_resamples=2000, seed=0
    )
    assert out.mean_loss_a == pytest.approx(0.2) and out.mean_loss_b == pytest.approx(2 / 60)
    assert out.mean_delta == pytest.approx(-10 / 60)
    assert (out.b_better, out.a_better, out.ties) == (10, 0, 50)
    assert out.mcnemar["discordant"] == 10 and out.mcnemar["only_b_correct"] == 10
    assert out.mcnemar["p_value"] == pytest.approx(2 * 0.5**10)  # exact binomial, two-sided
    assert out.ci_high < 0 and out.p_value_permutation < 0.01

    regression = compare_on_test_set(
        [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], loss="absolute_error", classification=False
    )
    assert regression.mcnemar is None and regression.mean_delta == 0.0 and regression.ties == 3
