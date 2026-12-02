"""Datasets: bundled loaders, CSV validation / type inference, EDA and the synthetic generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval_engine.classical_ml import (
    DatasetError,
    DatasetSpec,
    dataset_from_frame,
    eda_summary,
    list_bundled_datasets,
    load_bundled_dataset,
    load_csv_dataset,
    load_dataset,
    validate_csv,
)
from eval_engine.classical_ml.data import synthetic_churn_path
from eval_engine.classical_ml.synthetic import generate_synthetic_churn, synthetic_churn_csv


def _frame(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, n),
            "income": rng.normal(50, 10, n).round(2),
            "city": rng.choice(["x", "y", "z"], n),
            "label": rng.choice(["yes", "no"], n),
        }
    )


@pytest.mark.parametrize(
    ("name", "task", "rows", "classes"),
    [("iris", "classification", 150, 3), ("wine", "classification", 178, 3), ("breast_cancer", "classification", 569, 2),
     ("digits", "classification", 1797, 10), ("diabetes", "regression", 442, 0), ("synthetic_churn", "classification", 600, 2)],
)  # fmt: skip
def test_bundled_datasets_load(name: str, task: str, rows: int, classes: int) -> None:
    ds = load_bundled_dataset(name)
    assert (ds.task_type, ds.n_rows, len(ds.class_names)) == (task, rows, classes)
    assert ds.y is not None and len(ds.y) == rows
    assert ds.fingerprint() == load_bundled_dataset(name).fingerprint()
    info = next(i for i in list_bundled_datasets() if i.name == name)
    assert info.task_type == task and info.n_rows == rows and info.license
    assert info.is_synthetic == (name == "synthetic_churn") == ds.is_synthetic


def test_digits_constant_pixels_are_dropped_with_warnings() -> None:
    ds = load_bundled_dataset("digits")
    dropped = [i.column for i in ds.issues if i.code == "constant_column"]
    assert "pixel_0_0" in dropped and len(ds.feature_names) == 64 - len(dropped)


def test_unknown_bundled_dataset_and_spec_validation() -> None:
    with pytest.raises(DatasetError, match="unknown bundled dataset"):
        load_bundled_dataset("mnist")
    with pytest.raises(ValueError, match="exactly one"):
        DatasetSpec()
    with pytest.raises(ValueError, match="exactly one"):
        DatasetSpec(name="iris", path="x.csv")
    with pytest.raises(DatasetError, match="regression dataset"):
        load_dataset(DatasetSpec(name="diabetes", task_type="classification"))
    with pytest.raises(DatasetError, match="artifact_id"):
        load_dataset(DatasetSpec(artifact_id="abc"))
    clustering = load_dataset(DatasetSpec(name="iris", task_type="clustering"))
    assert clustering.task_type == "clustering" and clustering.y is not None  # reference labels kept
    with pytest.raises(DatasetError, match="drop_columns"):
        load_dataset(DatasetSpec(name="iris", drop_columns=["nope"]))
    assert len(load_dataset(DatasetSpec(name="iris", drop_columns=["sepal width (cm)"])).feature_names) == 3


def test_synthetic_churn_csv_matches_its_generator() -> None:
    path = synthetic_churn_path()
    assert path is not None, "benchmarks/ml/synthetic_churn.csv is missing"
    assert path.read_text(encoding="utf-8") == synthetic_churn_csv()
    frame = generate_synthetic_churn()
    assert frame.equals(generate_synthetic_churn())  # deterministic
    assert not frame.equals(generate_synthetic_churn(seed=1))
    ds = load_bundled_dataset("synthetic_churn")
    assert set(ds.categorical_features) == {"plan", "region", "contract", "payment_method"}
    assert len(ds.numeric_features) == 5
    assert ds.X.isna().sum().sum() > 0 and ds.class_names == ["no", "yes"]


def test_csv_type_inference_and_target_encoding(tmp_path: Path) -> None:
    frame = _frame()
    frame["numeric_as_text"] = [f" {v} " for v in range(len(frame))]
    frame["flag"] = [True, False] * (len(frame) // 2)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    ds = load_csv_dataset(path, target="label")
    assert ds.name == "data" and ds.task_type == "classification" and ds.class_names == ["no", "yes"]
    assert ds.numeric_features == ["age", "income", "numeric_as_text"]
    assert ds.categorical_features == ["city", "flag"]
    assert ds.X["flag"].dtype == object and set(ds.X["flag"]) == {"true", "false"}
    assert ds.X["numeric_as_text"].dtype == float
    assert set(np.unique(ds.y)) == {0, 1}
    assert [ds.class_names[c] for c in ds.y[:5]] == list(frame["label"][:5])
    # bytes input is equivalent
    assert load_csv_dataset(path.read_bytes(), target="label").fingerprint() == ds.fingerprint()


def test_task_type_inference_and_override() -> None:
    frame = _frame(80)
    frame["score"] = np.linspace(0, 1, 80)
    frame["grade"] = np.tile([1, 2, 3, 4], 20)
    assert dataset_from_frame(frame, target="score").task_type == "regression"
    graded = dataset_from_frame(frame, target="grade")
    assert graded.task_type == "classification" and graded.class_names == ["1", "2", "3", "4"]
    assert dataset_from_frame(frame, target="grade", task_type="regression").task_type == "regression"
    with pytest.raises(DatasetError, match="must be numeric for regression"):
        dataset_from_frame(frame, target="label", task_type="regression")
    with pytest.raises(DatasetError, match="classes"):
        dataset_from_frame(
            pd.DataFrame({"a": np.arange(300.0), "t": [f"c{i}" for i in range(300)]}), target="t"
        )
    unsupervised = dataset_from_frame(frame.drop(columns=["label"]), target=None, task_type="clustering")
    assert unsupervised.task_type == "clustering" and unsupervised.y is None


def test_missing_target_column_and_missing_target_values() -> None:
    frame = _frame()
    with pytest.raises(DatasetError, match="target column 'nope' not found") as err:
        dataset_from_frame(frame, target="nope")
    assert err.value.issues[0].code == "missing_target"
    with pytest.raises(DatasetError, match="target column is required"):
        dataset_from_frame(frame, target=None)

    frame.loc[[0, 1, 2], "label"] = np.nan
    ds = dataset_from_frame(frame, target="label")
    assert ds.n_rows == 57
    assert any(i.code == "rows_without_target" and "3 row" in i.message for i in ds.issues)

    frame["label"] = np.nan
    with pytest.raises(DatasetError, match="has no values"):
        dataset_from_frame(frame, target="label")


def test_constant_empty_and_identifier_columns_are_dropped_with_warnings() -> None:
    frame = _frame()
    frame["constant"] = 1.0
    frame["empty"] = np.nan
    frame["row_id"] = [f"id-{i}" for i in range(len(frame))]
    ds = dataset_from_frame(frame, target="label")
    assert ds.feature_names == ["age", "income", "city"]
    codes = {i.column: i.code for i in ds.issues if i.column}
    assert codes == {"constant": "constant_column", "empty": "empty_column", "row_id": "identifier_column"}
    assert all(i.level == "warning" for i in ds.issues)

    only_constant = pd.DataFrame({"c": [1] * 30, "label": ["a", "b"] * 15})
    with pytest.raises(DatasetError, match="no usable feature columns"):
        dataset_from_frame(only_constant, target="label")


def test_class_balance_and_tiny_dataset_rules() -> None:
    frame = _frame(100)
    frame["label"] = ["rare"] * 5 + ["common"] * 95
    ds = dataset_from_frame(frame, target="label")
    assert any(i.code == "class_imbalance" and "rare" in i.message for i in ds.issues)

    frame["label"] = ["one"] * 2 + ["common"] * 98
    with pytest.raises(DatasetError, match="fewer than 3 samples") as err:
        dataset_from_frame(frame, target="label")
    assert err.value.issues[-1].code == "rare_class"

    frame["label"] = "same"
    with pytest.raises(DatasetError, match="single class"):
        dataset_from_frame(frame, target="label")

    with pytest.raises(DatasetError, match="at least 20") as tiny:
        dataset_from_frame(_frame(12), target="label")
    assert tiny.value.issues[-1].code == "too_few_rows"
    small = dataset_from_frame(_frame(40), target="label")
    assert any(i.code == "small_dataset" for i in small.issues)


def test_unparseable_numeric_values_become_missing_with_a_warning() -> None:
    frame = _frame(100)
    frame["income"] = frame["income"].astype(str)
    frame.loc[3, "income"] = "n/a?"
    ds = dataset_from_frame(frame, target="label")
    assert "income" in ds.numeric_features and np.isnan(ds.X.loc[3, "income"])
    assert any(i.code == "unparseable_numeric" for i in ds.issues)


def test_malformed_csv_inputs(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_csv_dataset(tmp_path / "missing.csv", target="y")
    with pytest.raises(DatasetError, match="could not parse CSV"):
        load_csv_dataset(b"", target="y")
    with pytest.raises(DatasetError, match="could not parse CSV"):
        load_csv_dataset(b'a,b\n"unterminated,1\n2,3,4,5\n', target="b")
    with pytest.raises(DatasetError, match="duplicate column"):
        dataset_from_frame(pd.DataFrame([[1, 2, 3]] * 30, columns=["a", "a", "y"]), target="y")
    report, ds = validate_csv(b"a,b\n1,2\n", target="zzz")
    assert report.ok is False and ds is None and report.issues[0].level == "error"
    ok_report, ok_ds = validate_csv(_frame().to_csv(index=False).encode(), target="label")
    assert ok_report.ok and ok_ds is not None


def test_eda_summary_hand_checked() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, np.nan] * 6,
            "b": [2.0, 4.0, 6.0, 8.0, 10.0] * 6,
            "c": [5.0, 3.0, 4.0, 1.0, 2.0] * 6,
            "colour": ["red", "red", "blue", None, "green"] * 6,
            "label": ["p", "p", "p", "n", "n"] * 6,
        }
    )
    ds = dataset_from_frame(frame, target="label")
    eda = eda_summary(ds)
    assert (eda.n_rows, eda.n_features, eda.n_numeric, eda.n_categorical) == (30, 4, 3, 1)
    assert eda.dtypes == {"a": "numeric", "b": "numeric", "c": "numeric", "colour": "categorical"}
    assert eda.missing_by_feature == {"a": 6, "colour": 6} and eda.missing_cells == 12
    assert eda.missing_fraction == pytest.approx(12 / 120)
    assert eda.duplicate_rows == 25  # 5 distinct rows, each repeated 6 times
    a = next(s for s in eda.numeric_stats if s.feature == "a")
    assert (a.count, a.missing, a.n_unique) == (24, 6, 4)
    assert (a.mean, a.min, a.max, a.median) == (pytest.approx(2.5), 1.0, 4.0, pytest.approx(2.5))
    assert a.std == pytest.approx(float(np.std([1, 2, 3, 4] * 6, ddof=1)))
    assert a.skew == pytest.approx(0.0, abs=1e-12)
    colour = eda.categorical_stats[0]
    assert colour.n_unique == 3 and colour.missing == 6
    assert (colour.top[0].value, colour.top[0].count) == ("red", 12)
    assert [(c.label, c.count) for c in eda.class_distribution] == [("n", 12), ("p", 18)]
    assert eda.class_distribution[1].fraction == pytest.approx(0.6)
    assert eda.imbalance_ratio == pytest.approx(1.5)
    # a and b are perfectly correlated on the rows where a is present; that pair must rank first
    top = eda.top_correlations[0]
    assert {top.feature_a, top.feature_b} == {"a", "b"} and top.pearson == pytest.approx(1.0)
    assert len(eda.top_correlations) == 3
    assert len(eda.target_correlations) == 3  # binary target -> point-biserial correlations are reported
    expected = float(np.corrcoef(frame["b"], (frame["label"] == "p").astype(float))[0, 1])
    assert next(c.pearson for c in eda.target_correlations if c.feature_a == "b") == pytest.approx(expected)


def test_eda_for_regression_multiclass_and_feature_cap() -> None:
    reg = eda_summary(load_bundled_dataset("diabetes"))
    assert reg.class_distribution == [] and reg.target_stats is not None and reg.target_stats.count == 442
    assert len(reg.target_correlations) == 10
    multi = eda_summary(load_bundled_dataset("iris"))
    assert multi.target_correlations == []  # Pearson with a 3-class code would be meaningless
    assert [c.count for c in multi.class_distribution] == [50, 50, 50]
    capped = eda_summary(load_bundled_dataset("digits"), max_features=10)
    assert len(capped.numeric_stats) == 10 and capped.truncated_features == capped.n_features - 10
    assert len(capped.model_dump_json()) < 20_000
