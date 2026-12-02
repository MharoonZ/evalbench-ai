"""Metrics are pinned to hand-computed fixtures (the arithmetic is written out in the comments)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eval_engine.classical_ml import (
    brier_score,
    classification_metrics,
    clustering_metrics,
    regression_metrics,
)

# Binary fixture: 4 negatives, 6 positives.
#   confusion matrix (rows = truth): [[TN=3, FP=1], [FN=2, TP=4]]
Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
P_POS = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.45, 0.7, 0.8, 0.9, 0.55])
PROBA = np.column_stack([1 - P_POS, P_POS])
Y_PRED = (P_POS >= 0.5).astype(int)


def test_binary_classification_metrics_match_hand_computation() -> None:
    m = classification_metrics(Y_TRUE, Y_PRED, PROBA, ["neg", "pos"])
    assert m.confusion_matrix == [[3, 1], [2, 4]]
    assert m.accuracy == pytest.approx(7 / 10)
    pos, neg = m.per_class[1], m.per_class[0]
    assert (pos.precision, pos.recall, pos.support) == (pytest.approx(4 / 5), pytest.approx(4 / 6), 6)
    assert (neg.precision, neg.recall, neg.support) == (pytest.approx(3 / 5), pytest.approx(3 / 4), 4)
    f1_pos = 2 * (4 / 5) * (4 / 6) / (4 / 5 + 4 / 6)  # 8/11
    f1_neg = 2 * (3 / 5) * (3 / 4) / (3 / 5 + 3 / 4)  # 2/3
    assert pos.f1 == pytest.approx(8 / 11) == pytest.approx(f1_pos)
    assert neg.f1 == pytest.approx(2 / 3) == pytest.approx(f1_neg)
    assert m.f1_macro == pytest.approx((8 / 11 + 2 / 3) / 2)
    assert m.f1_weighted == pytest.approx((6 * 8 / 11 + 4 * 2 / 3) / 10)
    assert m.precision_macro == pytest.approx((0.8 + 0.6) / 2)
    assert m.recall_macro == pytest.approx((4 / 6 + 3 / 4) / 2)
    assert m.precision_weighted == pytest.approx((6 * 0.8 + 4 * 0.6) / 10)
    assert m.recall_weighted == pytest.approx(0.7)  # weighted recall is always the accuracy
    assert m.balanced_accuracy == pytest.approx((4 / 6 + 3 / 4) / 2)
    # ROC-AUC = P(score_pos > score_neg): each positive beats 3,3,4,4,4,3 of the 4 negatives -> 21/24
    assert m.roc_auc == pytest.approx(21 / 24)
    # Average precision: ranking P P P N P P P N N N -> precision at each positive: 1, 1, 1, 4/5, 5/6, 6/7
    assert m.pr_auc == pytest.approx((1 + 1 + 1 + 4 / 5 + 5 / 6 + 6 / 7) / 6)
    # log loss = -mean(log p(true class))
    p_true = [0.9, 0.8, 0.7, 0.4, 0.4, 0.45, 0.7, 0.8, 0.9, 0.55]
    assert m.log_loss == pytest.approx(-sum(math.log(p) for p in p_true) / 10)
    # Brier = mean((p_pos - y)^2) = (0.01+0.04+0.09+0.36 + 0.36+0.3025+0.09+0.04+0.01+0.2025)/10
    assert m.brier_score == pytest.approx(0.1505)
    assert m.unavailable == {}
    assert m.scalars()["accuracy"] == m.accuracy


def test_multiclass_metrics_match_hand_computation() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    proba = np.full((6, 3), 0.1)
    proba[np.arange(6), y_pred] = 0.8
    m = classification_metrics(y_true, y_pred, proba, ["a", "b", "c"])
    assert m.confusion_matrix == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m.accuracy == pytest.approx(4 / 6)
    assert [c.precision for c in m.per_class] == pytest.approx([1 / 2, 2 / 3, 1.0])
    assert [c.recall for c in m.per_class] == pytest.approx([0.5, 1.0, 0.5])
    assert [c.f1 for c in m.per_class] == pytest.approx([0.5, 0.8, 2 / 3])
    assert m.f1_macro == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    # correct rows: (0.2)^2 + 2*(0.1)^2 = 0.06 ; wrong rows: 0.8^2 + 0.9^2 + 0.1^2 = 1.46
    assert m.brier_score == pytest.approx((4 * 0.06 + 2 * 1.46) / 6)
    assert m.log_loss == pytest.approx(-(4 * math.log(0.8) + 2 * math.log(0.1)) / 6)
    # one-vs-rest AUC per class, scores are 0.8 (predicted) or 0.1 (ties count 1/2):
    #   a: positives score {0.8, 0.1}, negatives {0.1,0.1,0.1,0.8} -> (3.5 + 1.5) / 8 = 0.625
    #   b: positives {0.8, 0.8}, negatives {0.1, 0.8, 0.1, 0.1} -> (3.5 + 3.5) / 8 = 0.875
    #   c: positives {0.8, 0.1}, negatives all 0.1 -> (4 + 2) / 8 = 0.75
    assert [c.roc_auc for c in m.per_class] == pytest.approx([0.625, 0.875, 0.75])
    assert m.roc_auc == pytest.approx(0.75)


def test_brier_binary_is_half_of_multiclass_form() -> None:
    onehot = np.eye(2)[Y_TRUE]
    assert brier_score(Y_TRUE, PROBA) == pytest.approx(
        float(np.mean(np.sum((PROBA - onehot) ** 2, axis=1))) / 2
    )


def test_undefined_metrics_are_none_with_a_reason_not_zero() -> None:
    # class "c" never occurs in y_true -> multi-class AUC is undefined
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    proba = np.array([[0.7, 0.2, 0.1], [0.3, 0.6, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]])
    m = classification_metrics(y_true, y_pred, proba, ["a", "b", "c"])
    assert m.roc_auc is None and m.pr_auc is None
    assert "do not occur" in m.unavailable["roc_auc"]
    assert m.per_class[2].support == 0 and m.per_class[2].roc_auc is None
    # macro averages ignore the class that is absent from both truth and predictions
    assert m.recall_macro == pytest.approx((0.5 + 1.0) / 2)
    assert m.log_loss is not None

    no_proba = classification_metrics(y_true, y_pred, None, ["a", "b", "c"])
    assert no_proba.roc_auc is None and no_proba.log_loss is None and no_proba.brier_score is None
    assert "probability" in no_proba.unavailable["log_loss"]
    assert no_proba.accuracy == pytest.approx(0.75)


def test_classification_metrics_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        classification_metrics([], [], None, ["a", "b"])
    with pytest.raises(ValueError, match="shape"):
        classification_metrics([0, 1], [0, 1], np.array([[0.5, 0.5]]), ["a", "b"])


def test_regression_metrics_match_hand_computation() -> None:
    # errors: -0.5, 0.5, 0, 1 -> MAE = 2/4 ; MSE = (0.25+0.25+0+1)/4 = 0.375
    # SS_tot around mean 2.875 = 29.1875 ; R^2 = 1 - 1.5/29.1875
    m = regression_metrics([3, -0.5, 2, 7], [2.5, 0.0, 2, 8])
    assert m.mae == pytest.approx(0.5)
    assert m.mse == pytest.approx(0.375)
    assert m.rmse == pytest.approx(math.sqrt(0.375))
    assert m.r2 == pytest.approx(1 - 1.5 / 29.1875)
    assert m.median_absolute_error == pytest.approx(0.5)
    assert m.n == 4


def test_regression_r2_undefined_for_constant_target() -> None:
    m = regression_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert m.r2 is None and "zero variance" in m.unavailable["r2"]
    assert m.mae == pytest.approx(2 / 3)


def test_clustering_metrics_match_hand_computation() -> None:
    # 1-D points 0,1 | 10,11.
    # silhouette(0) = (b - a)/max = (10.5 - 1)/10.5 ; silhouette(1) = (9.5 - 1)/9.5 ; symmetric for 10, 11
    # Davies-Bouldin: scatter 0.5 each, centroid distance 10 -> (0.5 + 0.5)/10
    features = np.array([[0.0], [1.0], [10.0], [11.0]])
    m = clustering_metrics(features, [0, 0, 1, 1], inertia=1.0, reference_labels=[1, 1, 0, 0])
    assert m.silhouette == pytest.approx((9.5 / 10.5 + 8.5 / 9.5) / 2)
    assert m.davies_bouldin == pytest.approx(0.1)
    assert m.cluster_sizes == [2, 2] and m.n_clusters == 2
    assert m.adjusted_rand_index == pytest.approx(1.0)  # same partition, labels permuted


def test_clustering_metrics_undefined_for_single_cluster() -> None:
    m = clustering_metrics(np.array([[0.0], [1.0], [2.0]]), [0, 0, 0])
    assert m.silhouette is None and m.davies_bouldin is None
    assert "undefined" in m.unavailable["silhouette"]
