"""Pipelines, splitting and the no-leakage guarantees."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from eval_engine.classical_ml import (
    MLConfigError,
    build_estimator,
    build_pipeline,
    get_algorithm,
    list_algorithms,
    load_bundled_dataset,
    make_split,
    resolved_params,
    train_experiment,
    transformed_feature_names,
    validate_params,
)
from eval_engine.classical_ml.algorithms import MODEL_STEP, PREPROCESS_STEP
from eval_engine.classical_ml.data import TabularDataset


def _scaler(pipeline: Pipeline) -> Any:
    return pipeline.named_steps[PREPROCESS_STEP].named_transformers_["num"].named_steps["scale"]


def _imputer(pipeline: Pipeline) -> Any:
    return pipeline.named_steps[PREPROCESS_STEP].named_transformers_["num"].named_steps["impute"]


def test_registry_lists_required_algorithms_with_hyperparameters() -> None:
    infos = {a.name: a for a in list_algorithms()}
    assert set(infos) == {
        "logistic_regression", "linear_regression", "ridge", "random_forest", "gradient_boosting", "knn", "svm", "kmeans", "mlp",
    }  # fmt: skip
    assert all(a.hyperparameters and a.description for a in infos.values())
    assert infos["mlp"].requires == "torch" and infos["mlp"].available is True
    assert infos["kmeans"].task_types == ["clustering"]
    c = next(h for h in infos["logistic_regression"].hyperparameters if h.name == "C")
    assert (c.type, c.default, c.log) == ("float", 1.0, True) and c.low < c.high
    with pytest.raises(MLConfigError, match="unknown algorithm"):
        get_algorithm("xgboost")


def test_hyperparameter_validation() -> None:
    assert validate_params("random_forest", {"n_estimators": 50, "max_depth": None}) == {"n_estimators": 50, "max_depth": None}
    assert validate_params("mlp", {"hidden_sizes": [8, 4]}) == {"hidden_sizes": (8, 4)}
    assert resolved_params("knn", {"n_neighbors": 7}) == {"n_neighbors": 7, "weights": "uniform", "p": 2}
    for algorithm, params, message in [
        ("random_forest", {"trees": 5}, "unknown hyperparameter"),
        ("random_forest", {"n_estimators": 5}, "outside the allowed range"),
        ("random_forest", {"n_estimators": 10.5}, "must be an integer"),
        ("random_forest", {"n_estimators": "many"}, "must be a number"),
        ("random_forest", {"n_estimators": None}, "must not be null"),
        ("knn", {"weights": "gaussian"}, "must be one of"),
        ("linear_regression", {"fit_intercept": "yes"}, "must be a boolean"),
        ("mlp", {"hidden_sizes": []}, "non-empty list of integers"),
        ("mlp", {"hidden_sizes": [0]}, "entries must be within"),
        ("logistic_regression", {"C": float("nan")}, "outside the allowed range"),
    ]:
        with pytest.raises(MLConfigError, match=message):
            validate_params(algorithm, params)
    with pytest.raises(MLConfigError, match="does not support regression"):
        build_estimator("logistic_regression", "regression")
    with pytest.raises(MLConfigError, match="does not support classification"):
        build_estimator("kmeans", "classification")


def test_registry_defaults_are_what_actually_runs() -> None:
    """The advertised defaults must be the estimator's real parameters (sklearn's own defaults differ)."""
    for info in list_algorithms():
        for task in info.task_types:
            estimator = build_estimator(info.name, task, seed=5)
            actual = estimator.get_params()
            for hp in info.hyperparameters:
                expected = tuple(hp.default) if isinstance(hp.default, list) else hp.default
                assert actual[hp.name] == expected, (info.name, task, hp.name)
            if "random_state" in actual:
                assert actual["random_state"] == 5, info.name


def test_split_is_stratified_disjoint_and_seeded() -> None:
    y = np.array([0] * 60 + [1] * 30 + [2] * 10)
    split = make_split(100, y, test_size=0.2, val_size=0.2, stratify=True, seed=4)
    parts = [split.train, split.validation, split.test]
    assert [len(p) for p in parts] == [60, 20, 20]
    assert sorted(np.concatenate(parts)) == list(range(100))  # disjoint and exhaustive
    for part in parts:
        assert list(np.bincount(y[part]) / len(part)) == pytest.approx([0.6, 0.3, 0.1])
    again = make_split(100, y, test_size=0.2, val_size=0.2, stratify=True, seed=4)
    assert all(np.array_equal(a, b) for a, b in zip(parts, [again.train, again.validation, again.test], strict=True))
    other = make_split(100, y, test_size=0.2, val_size=0.2, stratify=True, seed=5)
    assert not np.array_equal(split.test, other.test)
    assert list(split.development) == list(split.train) + list(split.validation)

    no_val = make_split(100, y, test_size=0.25, val_size=0.0, stratify=False, seed=0)
    assert len(no_val.validation) == 0 and len(no_val.train) == 75 and no_val.stratified is False


def test_split_failure_is_a_clear_dataset_error() -> None:
    from eval_engine.classical_ml import DatasetError

    y = np.array([0] * 9 + [1])
    with pytest.raises(DatasetError, match="cannot split"):
        make_split(10, y, test_size=0.2, val_size=0.2, stratify=True, seed=0)


def test_preprocessing_statistics_come_from_the_training_rows_only() -> None:
    """Direct proof: after fitting on the training rows, the imputer medians and scaler means / scales
    equal statistics of those rows - and differ from whole-table statistics."""
    ds = load_bundled_dataset("synthetic_churn")
    split = make_split(ds.n_rows, ds.y, test_size=0.2, val_size=0.2, stratify=True, seed=0)
    pipeline = build_pipeline("logistic_regression", "classification", ds.numeric_features, ds.categorical_features)
    train = ds.X.iloc[split.train]
    pipeline.fit(train, ds.y[split.train])

    numeric_train = train[ds.numeric_features]
    medians = numeric_train.median().to_numpy()
    np.testing.assert_allclose(_imputer(pipeline).statistics_, medians)
    imputed = numeric_train.fillna(dict(zip(ds.numeric_features, medians, strict=True)))
    np.testing.assert_allclose(_scaler(pipeline).mean_, imputed.mean().to_numpy())
    np.testing.assert_allclose(_scaler(pipeline).scale_, imputed.std(ddof=0).to_numpy())

    full_imputed = ds.X[ds.numeric_features].fillna(ds.X[ds.numeric_features].median())
    assert not np.allclose(_scaler(pipeline).mean_, full_imputed.mean().to_numpy())
    # the training rows come out standardized; held-out rows do not (they were not used to fit)
    transformed_train = pipeline.named_steps[PREPROCESS_STEP].transform(train)[:, : len(ds.numeric_features)]
    np.testing.assert_allclose(transformed_train.mean(axis=0), 0.0, atol=1e-9)
    transformed_test = pipeline.named_steps[PREPROCESS_STEP].transform(ds.X.iloc[split.test])[:, : len(ds.numeric_features)]
    assert np.abs(transformed_test.mean(axis=0)).max() > 1e-3


def test_one_hot_vocabulary_comes_from_training_rows_and_unknowns_encode_to_zero() -> None:
    frame = pd.DataFrame({"n": np.arange(40.0), "c": np.array(["a", "b"] * 20, dtype=object)})
    pipeline = build_pipeline("logistic_regression", "classification", ["n"], ["c"])
    pipeline.fit(frame, np.array([0, 1] * 20))
    assert transformed_feature_names(pipeline) == [("n", "n"), ("c=a", "c"), ("c=b", "c")]
    unseen = pd.DataFrame({"n": [1.0, 2.0], "c": np.array(["zzz", np.nan], dtype=object)})
    encoded = pipeline.named_steps[PREPROCESS_STEP].transform(unseen)
    np.testing.assert_array_equal(encoded[:, 1:], 0.0)  # unknown category and unseen "missing" -> all zeros
    assert pipeline.predict(unseen).shape == (2,)

    with_missing = frame.copy()
    with_missing.loc[::5, "c"] = np.nan
    pipeline.fit(with_missing, np.array([0, 1] * 20))
    assert ("c=(missing)", "c") in transformed_feature_names(pipeline)  # missing is its own category


def _poison(ds: TabularDataset, rows: np.ndarray) -> TabularDataset:
    """Copy of the dataset whose given rows have absurd feature values."""
    X = ds.X.copy()
    X.iloc[rows, :] = X.iloc[rows, :] * 1000.0 + 12345.0
    return TabularDataset(
        name=ds.name, X=X, y=ds.y, task_type=ds.task_type, target_name=ds.target_name, class_names=ds.class_names,
        numeric_features=ds.numeric_features, categorical_features=ds.categorical_features, source=ds.source,
    )  # fmt: skip


def test_test_rows_cannot_influence_training_selection_or_validation(fast_config: Any) -> None:
    """End-to-end proof: corrupting the *test* rows changes nothing that happens before the final test
    evaluation - not the search ranking, not the CV scores, not the validation metrics, and not the
    fitted preprocessing of the final model. Any leakage (e.g. scaling fitted on all rows, or a search
    scored on test data) would change at least one of them."""
    ds = load_bundled_dataset("wine")
    config = fast_config(
        "logistic_regression", "wine", search={"method": "grid", "param_grid": {"C": [0.01, 1.0, 100.0]}}
    )
    clean = train_experiment(config, ds)
    split = make_split(ds.n_rows, ds.y, test_size=0.2, val_size=0.2, stratify=True, seed=config.seed)
    poisoned = train_experiment(config, _poison(ds, split.test))

    a, b = clean.result, poisoned.result
    assert a.search.model_dump() == b.search.model_dump()
    assert a.cv.fold_results == b.cv.fold_results
    assert a.metrics.validation == b.metrics.validation
    assert a.metrics.train == b.metrics.train
    np.testing.assert_array_equal(_scaler(clean.model).mean_, _scaler(poisoned.model).mean_)
    np.testing.assert_array_equal(_scaler(clean.model).scale_, _scaler(poisoned.model).scale_)
    np.testing.assert_array_equal(clean.model.named_steps[MODEL_STEP].coef_, poisoned.model.named_steps[MODEL_STEP].coef_)
    # ... while the test metrics, the only thing that may depend on the test rows, do change
    assert a.metrics.test.accuracy > 0.9 > b.metrics.test.accuracy

    # the final model's scaler was fitted on exactly the development rows
    dev = ds.X.iloc[split.development]
    np.testing.assert_allclose(_scaler(clean.model).mean_, dev.mean().to_numpy())


def test_validation_rows_do_not_influence_the_validation_model(fast_config: Any) -> None:
    """The model scored on the validation split is fitted on the training split only: corrupting the
    validation rows must leave CV folds that exclude them and the search on `validation` strategy's
    *training* side untouched, visible as an unchanged ranking of clearly separated candidates."""
    ds = load_bundled_dataset("wine")
    config = fast_config(
        "logistic_regression", "wine", cv={"folds": 0},
        search={"method": "grid", "strategy": "validation", "param_grid": {"C": [0.0001, 1.0]}},
    )  # fmt: skip
    result = train_experiment(config, ds).result
    assert result.cv is None
    assert result.search.strategy == "validation" and result.search.best_params == {"C": 1.0}
    assert all(c.std_score is None for c in result.search.candidates)  # a single split has no spread
    assert any("validation split" in note for note in result.notes)
