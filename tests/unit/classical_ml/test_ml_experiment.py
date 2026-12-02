"""The experiment protocol end to end: reproducibility, search hygiene, persistence, comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval_engine.classical_ml import (
    DatasetError,
    ExperimentCancelled,
    ExperimentConfig,
    ExperimentGroupConfig,
    ExperimentResult,
    MLConfigError,
    MLError,
    ModelLoadError,
    compare_experiments,
    load_bundled_dataset,
    load_csv_dataset,
    load_experiment_config,
    load_model,
    parse_group_config,
    predict_records,
    run_experiment,
    run_group,
    save_model,
    train_experiment,
)
from eval_engine.classical_ml.config import SearchConfig
from eval_engine.classical_ml.experiment import build_search_space

REPO = Path(__file__).resolve().parents[3]


def test_classification_experiment_produces_complete_results(fast_config: Any) -> None:
    config = fast_config(
        "logistic_regression",
        "breast_cancer",
        diagnostics={"learning_curve": True, "learning_curve_points": 3, "permutation_repeats": 2},
    )
    result = run_experiment(config)
    assert result.task_type == "classification" and result.primary_metric == "f1_macro"
    assert (result.split.n_train, result.split.n_validation, result.split.n_test) == (341, 114, 114)
    assert result.split.n_development == 455 and result.split.stratified
    # stratification preserved the 212 / 357 class ratio in every part
    for counts in result.split.class_counts.values():
        assert counts[0] / sum(counts) == pytest.approx(212 / 569, abs=0.01)

    test = result.metrics.test
    assert test.n == 114 and test.accuracy > 0.93 and test.roc_auc > 0.97
    assert sum(sum(row) for row in test.confusion_matrix) == 114
    assert result.metrics.validation.n == 114 and result.metrics.train.n == 455
    assert result.metrics.train.accuracy >= result.metrics.validation.accuracy - 0.05

    assert result.cv.folds == 3 and len(result.cv.fold_results) == 3
    assert sum(f.n_test for f in result.cv.fold_results) == 455  # folds partition the development set
    accs = [f.metrics["accuracy"] for f in result.cv.fold_results]
    assert result.cv.metrics_mean["accuracy"] == pytest.approx(np.mean(accs))
    assert result.cv.metrics_std["accuracy"] == pytest.approx(np.std(accs, ddof=1))
    assert result.cv.selection_bias_note is None  # no search was run

    ci = result.confidence_intervals
    assert set(ci) == {"accuracy", "f1_macro", "roc_auc"}
    assert ci["accuracy"].estimate == pytest.approx(test.accuracy)
    assert ci["accuracy"].ci_low <= test.accuracy <= ci["accuracy"].ci_high

    d = result.diagnostics
    assert len(d.roc_curves) == 1 and d.roc_curves[0].area == pytest.approx(test.roc_auc)
    assert [c.kind for c in d.calibration] == ["top_label", "positive_class"]
    assert 0 <= d.calibration[0].ece <= 1 and sum(b.count for b in d.calibration[0].bins) == 114
    assert (
        d.learning_curve.train_sizes == sorted(d.learning_curve.train_sizes)
        and len(d.learning_curve.validation_mean) == 3
    )
    assert d.error_slices.metric == "error_rate" and d.error_slices.overall == pytest.approx(
        1 - test.accuracy
    )
    assert d.residuals is None

    fi = result.feature_importance
    assert fi.native_kind == "coefficients" and len(fi.native) == 30 and fi.native[0].signed is not None
    assert [n.importance for n in fi.native] == sorted((n.importance for n in fi.native), reverse=True)
    assert len(fi.permutation) == 30 and fi.permutation_scoring == "f1_macro"

    assert result.test_predictions.n == 114 and result.test_predictions.loss_name == "zero_one_error"
    assert np.mean(result.test_predictions.loss) == pytest.approx(1 - test.accuracy)
    assert result.eda.n_rows == 569 and result.model.sklearn_version
    flat = result.flat_metrics()
    assert (
        flat["test_accuracy"] == test.accuracy and "cv_f1_macro_mean" in flat and "validation_roc_auc" in flat
    )
    # the stored payload round-trips and stays small
    payload = result.model_dump_json()
    assert len(payload) < 200_000
    assert ExperimentResult.model_validate_json(payload).metrics.test.accuracy == test.accuracy


def test_same_seed_gives_identical_results_and_another_seed_differs(fast_config: Any) -> None:
    def run(algorithm: str, seed: int, params: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
        config = fast_config(
            algorithm, "synthetic_churn", seed=seed, params=params, search={"method": "random", "n_iter": 2, "param_grid": grid},
        )  # fmt: skip
        return run_experiment(config).deterministic_view()

    forest = (
        "random_forest",
        {"n_estimators": 15},
        {"max_depth": [2, 4, None], "min_samples_leaf": {"low": 1, "high": 8}},
    )
    logistic = ("logistic_regression", {}, {"C": {"low": 0.01, "high": 10.0}})
    for algorithm, params, grid in (forest, logistic):
        first, second = run(algorithm, 11, params, grid), run(algorithm, 11, params, grid)
        assert first == second, f"{algorithm} is not reproducible"
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        assert first["metrics"]["test"]["accuracy"] > 0.6
    other = run(*forest[:1], 12, *forest[1:])
    reference = run(*forest[:1], 11, *forest[1:])
    assert other["split"]["test_fingerprint"] != reference["split"]["test_fingerprint"]
    assert other["metrics"] != reference["metrics"] and other["search"] != reference["search"]


@pytest.mark.torch
def test_mlp_runs_in_the_same_framework_and_is_reproducible(fast_config: Any) -> None:
    pytest.importorskip("torch")
    config = fast_config(
        "mlp",
        "iris",
        cv={"folds": 0},
        params={"hidden_sizes": [16], "max_epochs": 30, "patience": 5, "learning_rate": 0.02},
    )
    first = run_experiment(config)
    second = run_experiment(config)
    assert first.deterministic_view() == second.deterministic_view()
    assert first.metrics.test.accuracy > 0.8
    assert first.training_history and first.training_history[0].epoch == 1
    assert first.training_summary["best_epoch"] <= first.training_summary["epochs_run"] <= 30
    assert any(h.is_best for h in first.training_history)
    assert first.model.torch_version is not None
    assert (
        first.feature_importance.native_kind is None
        and "neither" in first.feature_importance.native_unavailable_reason
    )
    assert len(first.feature_importance.permutation) == 4
    assert any("early stopping" in n for n in first.notes)


def test_regression_experiment(fast_config: Any) -> None:
    result = run_experiment(
        fast_config("ridge", "diabetes", search={"method": "grid", "use_default_grid": True})
    )
    test = result.metrics.test
    assert result.task_type == "regression" and result.primary_metric == "rmse"
    assert 0.3 < test.r2 < 0.7 and test.rmse == pytest.approx(np.sqrt(test.mse))
    assert set(result.confidence_intervals) == {"mae", "rmse", "r2"}
    assert (
        result.confidence_intervals["rmse"].ci_low < test.rmse < result.confidence_intervals["rmse"].ci_high
    )
    assert result.split.stratified is False and result.split.class_counts == {}
    residuals = result.diagnostics.residuals
    assert residuals.n == test.n and residuals.normality.test == "shapiro_wilk"
    assert residuals.mean == pytest.approx(
        np.mean(np.array(result.test_predictions.y_true) - np.array(result.test_predictions.y_pred))
    )
    assert result.diagnostics.roc_curves == [] and result.diagnostics.calibration == []
    assert result.diagnostics.error_slices.metric == "mae"
    assert result.test_predictions.loss_name == "absolute_error"
    assert result.search.scoring == "neg_root_mean_squared_error" and result.search.n_candidates == 5
    assert result.params["alpha"] == result.search.best_params["alpha"]
    assert result.cv.selection_bias_note and "optimistically biased" in result.cv.selection_bias_note
    assert set(result.cv.metrics_mean) == {"mae", "rmse", "r2"}


def test_search_ranks_candidates_and_reports_failures(fast_config: Any) -> None:
    config = fast_config(
        "knn",
        "iris",
        search={"method": "grid", "param_grid": {"n_neighbors": [1, 5, 200], "weights": ["uniform"]}},
    )
    result = run_experiment(config)
    search = result.search
    # n_neighbors=200 exceeds the fold size, so that candidate fails and must be reported as failed, not scored 0
    assert search.n_candidates == 3 and search.n_failed == 1
    failed = [c for c in search.candidates if c.failed]
    assert failed[0].params["n_neighbors"] == 200 and failed[0].mean_score is None and failed[0].rank is None
    ranked = [c for c in search.candidates if not c.failed]
    assert [c.rank for c in ranked] == [1, 2] and ranked[0].mean_score >= ranked[1].mean_score
    assert search.best_params == ranked[0].params and search.best_score == ranked[0].mean_score
    assert result.params["n_neighbors"] == search.best_params["n_neighbors"]


def test_search_space_validation() -> None:
    def space(algorithm: str, **kw: Any) -> dict[str, Any]:
        return build_search_space(algorithm, SearchConfig(**kw))

    assert space("ridge", method="grid", use_default_grid=True)["alpha"] == [0.01, 0.1, 1.0, 10.0, 100.0]
    dist = space(
        "random_forest",
        method="random",
        param_grid={"min_samples_leaf": {"low": 1, "high": 5}, "max_depth": [3, None]},
    )
    assert set(dist["min_samples_leaf"].rvs(size=200, random_state=0)) == {
        1,
        2,
        3,
        4,
        5,
    }  # inclusive integer range
    log = space("logistic_regression", method="random", param_grid={"C": {"low": 0.01, "high": 100}})["C"]
    draws = log.rvs(size=500, random_state=0)
    assert draws.min() >= 0.01 and draws.max() <= 100 and np.median(draws) < 5  # log-uniform, not uniform
    assert space("mlp", method="grid", param_grid={"hidden_sizes": [[8], [16, 8]]})["hidden_sizes"] == [
        (8,),
        (16, 8),
    ]
    for algorithm, kw, message in [
        ("ridge", {"method": "grid"}, "non-empty param_grid"),
        ("ridge", {"method": "grid", "param_grid": {"beta": [1]}}, "unknown hyperparameter"),
        ("ridge", {"method": "grid", "param_grid": {"alpha": []}}, "non-empty list"),
        ("ridge", {"method": "grid", "param_grid": {"alpha": [-1.0]}}, "outside the allowed range"),
        (
            "ridge",
            {"method": "grid", "param_grid": {"alpha": {"low": 1, "high": 2}}},
            "only valid for random search",
        ),
        (
            "ridge",
            {"method": "random", "param_grid": {"alpha": {"low": 2, "high": 1}}},
            "low must be smaller",
        ),
        (
            "knn",
            {"method": "random", "param_grid": {"weights": {"low": 1, "high": 2}}},
            "numeric hyperparameter",
        ),
        (
            "random_forest",
            {
                "method": "grid",
                "param_grid": {
                    "n_estimators": list(range(10, 260)),
                },
            },
            "combinations",
        ),
    ]:
        with pytest.raises(MLConfigError, match=message):
            space(algorithm, **kw)


def test_configuration_errors_are_clear(fast_config: Any) -> None:
    for config, error, message in [
        (fast_config("linear_regression", "iris"), MLConfigError, "does not support classification"),
        (fast_config("logistic_regression", "diabetes"), MLConfigError, "does not support regression"),
        (fast_config("logistic_regression", "iris", params={"C": -1}), MLConfigError, "outside the allowed range"),
        (fast_config("xgboost", "iris"), MLConfigError, "unknown algorithm"),
        (fast_config("logistic_regression", "iris", search={"method": "grid", "param_grid": {"C": [1.0]}, "scoring": "r2"}), MLConfigError, "scoring 'r2' is not supported"),
        (fast_config("logistic_regression", "iris", cv={"folds": 0}, search={"method": "grid", "param_grid": {"C": [1.0]}}), MLConfigError, "needs cross-validation"),
        (
            fast_config("logistic_regression", "iris", split={"val_size": 0.0}, search={"method": "grid", "strategy": "validation", "param_grid": {"C": [1.0]}}),
            MLConfigError, "needs a validation split",
        ),
        (fast_config("kmeans", "iris", search={"method": "grid", "param_grid": {"n_clusters": [2, 3]}}), MLConfigError, "not supported for clustering"),
        (fast_config("knn", "iris", params={"n_neighbors": 0}), MLConfigError, "outside the allowed range"),
    ]:  # fmt: skip
        with pytest.raises(error, match=message):
            run_experiment(config)
    for bad in (
        {"split": {"test_size": 0.5, "val_size": 0.45}},
        {"cv": {"folds": 1}},
        {"seed": -1},
        {"unknown_field": 1},
    ):
        with pytest.raises(ValueError):
            fast_config("knn", "iris", **bad)


def test_supervised_algorithm_on_unlabelled_data_and_small_class_handling(fast_config: Any) -> None:
    rng = np.random.default_rng(0)
    csv = "a,b\n" + "\n".join(f"{x:.3f},{y:.3f}" for x, y in rng.normal(size=(40, 2)))
    unlabelled = load_csv_dataset(csv.encode(), target=None, task_type="clustering")
    with pytest.raises(MLConfigError, match="no target column"):
        train_experiment(fast_config("knn", "iris"), unlabelled)
    assert (
        train_experiment(
            fast_config("kmeans", "iris", params={"n_clusters": 2}), unlabelled
        ).result.metrics.clustering.adjusted_rand_index
        is None
    )

    # 4 samples of the rare class: the 5-fold request is reduced with a warning instead of crashing
    labels = ["rare"] * 4 + ["common"] * 56
    csv = "a,b,label\n" + "\n".join(
        f"{x:.3f},{y:.3f},{lab}" for (x, y), lab in zip(rng.normal(size=(60, 2)), labels, strict=True)
    )
    ds = load_csv_dataset(csv.encode(), target="label")
    result = train_experiment(fast_config("logistic_regression", "iris", cv={"folds": 5}), ds).result
    assert any(w.startswith("cv_folds_reduced") for w in result.warnings)
    assert any(w.startswith("class_imbalance") for w in result.warnings)
    assert result.cv is None or result.cv.folds < 5
    assert result.metrics.test.n == 12


def test_without_validation_split_metrics_are_none_not_zero(fast_config: Any) -> None:
    result = run_experiment(fast_config("knn", "iris", split={"test_size": 0.3, "val_size": 0.0}))
    assert result.metrics.validation is None and result.split.n_validation == 0
    assert result.split.n_train == result.split.n_development == 105
    assert any("No validation split" in n for n in result.notes)
    assert not any(k.startswith("validation_") for k in result.flat_metrics())
    assert result.feature_importance.native_kind is None  # kNN has no native importances


def test_kmeans_clustering_experiment(fast_config: Any) -> None:
    result = run_experiment(fast_config("kmeans", "iris", params={"n_clusters": 3}))
    m = result.metrics.clustering
    assert result.task_type == "clustering" and result.split is None and result.metrics.test is None
    # reference value: k-means (k=3) on standardized iris has silhouette 0.4599
    assert m.silhouette == pytest.approx(0.4599, abs=1e-3)
    assert m.n_clusters == 3 and sum(m.cluster_sizes) == 150 and m.inertia == pytest.approx(139.82, abs=0.01)
    assert 0.5 < m.adjusted_rand_index < 0.8
    scan = result.diagnostics.cluster_scan
    assert [p.n_clusters for p in scan] == list(range(2, 11))
    assert [p.inertia for p in scan] == sorted(
        (p.inertia for p in scan), reverse=True
    )  # inertia falls with k
    assert next(p for p in scan if p.n_clusters == 3).silhouette == pytest.approx(m.silhouette)
    projection = result.diagnostics.cluster_projection
    assert (
        len(projection.x) == len(projection.cluster) == 150 and len(projection.explained_variance_ratio) == 2
    )
    assert any("no train/test split" in n for n in result.notes)
    assert result.flat_metrics()["silhouette"] == m.silhouette
    default_k = run_experiment(fast_config("kmeans", "iris"))
    assert default_k.params["n_clusters"] == 3 and default_k.metrics.clustering.n_clusters == 3


def test_cancellation_between_phases(fast_config: Any) -> None:
    calls = {"n": 0}

    def cancel_on_third_poll() -> bool:
        calls["n"] += 1
        return calls["n"] >= 3

    with pytest.raises(ExperimentCancelled):
        train_experiment(fast_config("logistic_regression", "iris"), should_cancel=cancel_on_third_poll)
    assert calls["n"] == 3


def test_model_round_trip_with_metadata_sidecar(fast_config: Any, tmp_path: Path) -> None:
    config = fast_config("random_forest", "synthetic_churn", params={"n_estimators": 20})
    trained = train_experiment(config)
    model_path, sidecar = save_model(trained.model, trained.metadata, tmp_path / "out" / "model.joblib")
    assert sidecar.name == "model.joblib.meta.json"
    loaded, metadata = load_model(model_path)

    ds = load_bundled_dataset("synthetic_churn")
    np.testing.assert_array_equal(loaded.predict(ds.X), trained.model.predict(ds.X))
    np.testing.assert_array_equal(loaded.predict_proba(ds.X), trained.model.predict_proba(ds.X))

    import hashlib

    import sklearn

    assert metadata.sklearn_version == sklearn.__version__
    assert metadata.feature_names == ds.feature_names and metadata.class_names == ["no", "yes"]
    assert metadata.categorical_features == ds.categorical_features
    assert metadata.config_checksum == config.checksum() == trained.result.config_checksum
    assert len(metadata.config_checksum) == 64
    assert metadata.dataset_fingerprint == ds.fingerprint() and metadata.seed == 7
    assert metadata.model_sha256 == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert metadata.params["n_estimators"] == 20 and metadata.algorithm == "random_forest"

    # predictions from JSON records, with a missing value and class names mapped back
    record = {"tenure_months": 3, "age": None, "monthly_spend": 20.5, "support_tickets": 4, "logins_per_month": 2,
              "plan": "basic", "region": None, "contract": "monthly", "payment_method": "never-seen-before"}  # fmt: skip
    [prediction] = predict_records(loaded, metadata, [record])
    assert prediction.prediction in ("yes", "no") and set(prediction.probabilities) == {"no", "yes"}
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    with pytest.raises(MLError, match="missing feature column"):
        predict_records(loaded, metadata, [{"age": 30}])
    with pytest.raises(MLError, match="must be numeric"):
        predict_records(loaded, metadata, [{**record, "age": "old"}])
    with pytest.raises(MLError, match="at least one record"):
        predict_records(loaded, metadata, [])

    # integrity: a modified model file, a broken sidecar and missing files are all detected
    model_path.write_bytes(model_path.read_bytes() + b"x")
    with pytest.raises(ModelLoadError, match="SHA-256"):
        load_model(model_path)
    sidecar.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="invalid metadata sidecar"):
        load_model(model_path)
    sidecar.unlink()
    with pytest.raises(ModelLoadError, match="sidecar not found"):
        load_model(model_path)
    with pytest.raises(ModelLoadError, match="model file not found"):
        load_model(tmp_path / "nope.joblib")


def test_sklearn_version_mismatch_warns(fast_config: Any, tmp_path: Path) -> None:
    trained = train_experiment(fast_config("knn", "iris"))
    stale = trained.metadata.model_copy(update={"sklearn_version": "0.0.1"})
    model_path, _ = save_model(trained.model, stale, tmp_path / "m.joblib")
    with pytest.warns(UserWarning, match="serialized with scikit-learn 0.0.1"):
        load_model(model_path)


def test_run_experiment_writes_outputs(fast_config: Any, tmp_path: Path) -> None:
    result = run_experiment(fast_config("linear_regression", "diabetes"), output_dir=tmp_path / "run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == [
        "model.joblib",
        "model.joblib.meta.json",
        "result.json",
    ]
    stored = ExperimentResult.model_validate_json((tmp_path / "run" / "result.json").read_text())
    assert stored.metrics.test.rmse == result.metrics.test.rmse
    model, metadata = load_model(tmp_path / "run" / "model.joblib")
    [prediction] = predict_records(model, metadata, [dict.fromkeys(metadata.feature_names, 0.0)])
    assert isinstance(prediction.prediction, float) and prediction.probabilities is None


def _group(**overrides: Any) -> ExperimentGroupConfig:
    data = {
        "name": "g",
        "dataset": {"name": "wine"},
        "seed": 3,
        "cv": {"folds": 3},
        "bootstrap": {"n_resamples": 200},
        "diagnostics": {"learning_curve": False, "permutation_importance": False},
        "experiments": [
            {"algorithm": "logistic_regression"},
            {"algorithm": "knn", "params": {"n_neighbors": 25}},
            {"algorithm": "knn", "params": {"n_neighbors": 3}},
        ],
    }
    data.update(overrides)
    return parse_group_config(data)


def test_group_comparison_with_paired_statistics() -> None:
    group = _group()
    assert [c.name for c in group.expand()] == ["g/logistic_regression", "g/knn", "g/knn-2"]
    results = run_group(group)
    assert (
        len({r.split.test_fingerprint for r in results}) == 1
        and len({r.cv.fingerprint for r in results}) == 1
    )

    comparison = compare_experiments(results)
    assert comparison.task_type == "classification" and comparison.primary_metric == "f1_macro"
    assert [row.key for row in comparison.rows] == ["g/logistic_regression", "g/knn", "g/knn-2"]
    assert sorted(row.rank for row in comparison.rows) == [1, 2, 3]
    best_key = comparison.best["f1_macro"]
    assert next(r for r in comparison.rows if r.key == best_key).rank == 1
    assert (
        comparison.higher_is_better["log_loss"] is False and comparison.higher_is_better["accuracy"] is True
    )
    lowest_loss = min(comparison.rows, key=lambda r: r.metrics["log_loss"])
    assert comparison.best["log_loss"] == lowest_loss.key

    assert len(comparison.pairwise) == 3
    for pair in comparison.pairwise:
        assert pair.same_test_set and pair.same_cv_folds
        assert pair.primary_test == "mcnemar_exact" and pair.p_value == pair.test_set.mcnemar["p_value"]
        assert pair.p_value_holm >= pair.p_value
        assert pair.cv_metric == "f1_macro" and pair.cv_ttest.n_folds == 3 and pair.cv_ttest.df == 2
        a = next(r for r in results if r.name == pair.a)
        b = next(r for r in results if r.name == pair.b)
        # delta of the 0/1 loss is exactly the accuracy difference with the sign flipped
        assert pair.test_set.mean_delta == pytest.approx(a.metrics.test.accuracy - b.metrics.test.accuracy)
        assert pair.test_set.n == 36
        assert pair.cv_ttest.test_train_ratio == pytest.approx(
            0.5, abs=0.02
        )  # 3 folds: n_test / n_train = 1/2
    assert any("Holm" in n for n in comparison.notes)


def test_comparison_refuses_paired_tests_across_different_splits() -> None:
    a = run_group(_group(experiments=[{"algorithm": "logistic_regression"}]))[0]
    b = run_group(_group(seed=4, experiments=[{"algorithm": "knn"}]))[0]
    comparison = compare_experiments([a, b], keys=["a", "b"])
    [pair] = comparison.pairwise
    assert pair.same_test_set is False and pair.same_cv_folds is False
    assert (
        pair.test_set is None and pair.p_value is None and pair.significant is None and pair.cv_ttest is None
    )
    assert any("different test sets" in n for n in pair.notes)
    assert [row.key for row in comparison.rows] == ["a", "b"]  # the metric table is still produced

    regression = run_group(_group(dataset={"name": "diabetes"}, experiments=[{"algorithm": "ridge"}]))[0]
    with pytest.raises(MLError, match="different task types"):
        compare_experiments([a, regression])
    with pytest.raises(MLError, match="at least one"):
        compare_experiments([])
    with pytest.raises(MLError, match="unique"):
        compare_experiments([a, b], keys=["x", "x"])


def test_regression_comparison_detects_a_clearly_worse_model() -> None:
    results = run_group(
        _group(
            dataset={"name": "diabetes"},
            experiments=[{"algorithm": "ridge"}, {"algorithm": "knn", "params": {"n_neighbors": 1}}],
        )
    )
    comparison = compare_experiments(results)
    [pair] = comparison.pairwise
    assert pair.primary_test == "paired_permutation" and pair.test_set.mcnemar is None
    assert (
        pair.test_set.loss == "absolute_error" and pair.test_set.mean_delta > 0
    )  # 1-NN has the larger error
    assert pair.significant is True and pair.better == "g/ridge"
    assert comparison.best["rmse"] == "g/ridge" and comparison.rows[0].rank == 1
    assert pair.cv_metric == "rmse" and pair.cv_ttest.mean_delta > 0


def test_clustering_comparison_has_no_significance_tests() -> None:
    results = run_group(
        _group(
            dataset={"name": "iris"},
            experiments=[
                {"algorithm": "kmeans", "params": {"n_clusters": 2}},
                {"algorithm": "kmeans", "params": {"n_clusters": 3}},
            ],
        )
    )
    comparison = compare_experiments(results)
    assert comparison.pairwise == [] and comparison.primary_metric == "silhouette"
    assert comparison.best["silhouette"] == "g/kmeans"  # k=2 separates setosa cleanly
    assert comparison.best["inertia"] == "g/kmeans-2"


def test_yaml_loader(tmp_path: Path) -> None:
    example = load_experiment_config(REPO / "examples" / "ml.yaml")
    assert example.dataset.name == "synthetic_churn" and len(example.experiments) == 4
    assert {c.algorithm for c in example.expand()} == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "mlp",
    }
    assert len({c.checksum() for c in example.expand()}) == 4

    single = tmp_path / "single.yaml"
    (tmp_path / "data.csv").write_text("a,y\n1,2\n", encoding="utf-8")
    single.write_text(
        "name: one\nalgorithm: ridge\nparams: {alpha: 2.0}\ndataset: {path: data.csv, target: y}\n",
        encoding="utf-8",
    )
    cfg = load_experiment_config(single)
    assert [e.algorithm for e in cfg.experiments] == ["ridge"] and cfg.experiments[0].params == {"alpha": 2.0}
    assert cfg.dataset.path == str((tmp_path / "data.csv").resolve())  # resolved against the config file

    with pytest.raises(MLConfigError, match="not found"):
        load_experiment_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(MLConfigError, match="invalid YAML"):
        load_experiment_config(bad)
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(MLConfigError, match="must be a mapping"):
        load_experiment_config(bad)
    bad.write_text("dataset: {name: iris}\nexperiments: []\nsplit: {test_size: 2}\n", encoding="utf-8")
    with pytest.raises(MLConfigError) as err:
        load_experiment_config(bad)
    assert any(e.startswith("experiments") for e in err.value.errors) and any(
        "split.test_size" in e for e in err.value.errors
    )


def test_missing_csv_path_fails_with_dataset_error(tmp_path: Path) -> None:
    config = ExperimentConfig(dataset={"path": str(tmp_path / "nope.csv"), "target": "y"}, algorithm="ridge")
    with pytest.raises(DatasetError, match="not found"):
        run_experiment(config)
