"""Classical ML laboratory API: datasets, algorithms, experiment groups, comparison, model download."""

from __future__ import annotations

import hashlib
import io
import uuid
from typing import Any

import joblib
import numpy as np
import pytest

from eval_engine.classical_ml import load_bundled_dataset
from eval_engine.classical_ml.synthetic import synthetic_churn_csv
from tests.conftest import API

FAST = {
    "cv": {"folds": 3},
    "bootstrap": {"n_resamples": 200},
    "diagnostics": {"learning_curve": False, "permutation_repeats": 2, "slice_min_support": 5},
}


def _create(client: Any, project: dict[str, Any], **body: Any) -> Any:
    payload = {"project_id": project["id"], "name": "demo", "seed": 3, **FAST, **body}
    return client.post(f"{API}/ml/experiments", json=payload)


def _upload(client: Any, project: dict[str, Any], data: bytes, **form: str) -> Any:
    return client.post(
        f"{API}/ml/datasets/upload",
        data={"project_id": project["id"], "name": "churn-upload", **form},
        files={"file": ("churn.csv", data, "text/csv")},
    )


def test_datasets_catalogue_with_eda(client: Any, project: dict[str, Any]) -> None:
    resp = client.get(f"{API}/ml/datasets")
    assert resp.status_code == 200, resp.text
    items = {d["name"]: d for d in resp.json()["items"]}
    assert set(items) == {"iris", "wine", "breast_cancer", "digits", "diabetes", "synthetic_churn"}
    iris = items["iris"]
    assert (iris["kind"], iris["task_type"], iris["n_rows"], iris["is_synthetic"]) == (
        "bundled",
        "classification",
        150,
        False,
    )
    assert iris["eda"]["n_features"] == 4 and len(iris["eda"]["class_distribution"]) == 3 and iris["license"]
    churn = items["synthetic_churn"]
    assert (
        churn["is_synthetic"] is True
        and churn["eda"]["missing_cells"] > 0
        and churn["eda"]["n_categorical"] == 4
    )

    slim = client.get(f"{API}/ml/datasets", params={"include_eda": "false"}).json()
    assert all("eda" not in d for d in slim["items"]) and slim["total"] == 6
    detail = client.get(f"{API}/ml/datasets/bundled/diabetes").json()
    assert detail["task_type"] == "regression" and detail["eda"]["target_stats"]["count"] == 442
    assert client.get(f"{API}/ml/datasets/bundled/mnist").status_code == 404
    assert client.get(f"{API}/ml/datasets", params={"project_id": str(uuid.uuid4())}).status_code == 404


def test_algorithms_listing(client: Any) -> None:
    body = client.get(f"{API}/ml/algorithms").json()
    names = {a["name"] for a in body["items"]}
    assert names == {
        "logistic_regression",
        "linear_regression",
        "ridge",
        "random_forest",
        "gradient_boosting",
        "knn",
        "svm",
        "kmeans",
        "mlp",
    }
    forest = next(a for a in body["items"] if a["name"] == "random_forest")
    hp = {h["name"]: h for h in forest["hyperparameters"]}
    assert (
        hp["n_estimators"]["type"] == "int"
        and hp["n_estimators"]["default"] == 100
        and hp["max_depth"]["nullable"] is True
    )
    assert forest["default_search_grid"] and forest["native_importance"] == "feature_importances"
    assert body["primary_metric"]["regression"] == "rmse" and body["higher_is_better"]["log_loss"] is False
    regression = client.get(f"{API}/ml/algorithms", params={"task_type": "regression"}).json()
    assert "logistic_regression" not in {a["name"] for a in regression["items"]} and regression["total"] == 7
    assert client.get(f"{API}/ml/algorithms", params={"task_type": "ranking"}).status_code == 422


def test_experiment_group_end_to_end(client: Any, project: dict[str, Any]) -> None:
    resp = _create(
        client, project, name="wine-group", dataset={"name": "wine"},
        experiments=[
            {"algorithm": "logistic_regression", "search": {"method": "grid", "param_grid": {"C": [0.1, 1.0]}}},
            {"algorithm": "knn", "params": {"n_neighbors": 25}},
            {"algorithm": "random_forest", "params": {"n_estimators": 30}},
        ],
    )  # fmt: skip
    assert resp.status_code == 201, resp.text
    created = resp.json()
    group_id = created["group_id"]
    experiments = created["experiments"]
    assert [e["algorithm"] for e in experiments] == ["logistic_regression", "knn", "random_forest"]
    assert [e["name"] for e in experiments] == [
        "wine-group/logistic_regression",
        "wine-group/knn",
        "wine-group/random_forest",
    ]
    # jobs run eagerly in tests, so the rows are already terminal
    assert {e["status"] for e in experiments} == {"COMPLETED"}, [e["error"] for e in experiments]
    assert all(
        e["group_id"] == group_id and e["task_type"] == "classification" and e["seed"] == 3
        for e in experiments
    )
    assert all(e["primary_metric"] == "f1_macro" and e["metrics"]["test_accuracy"] > 0.6 for e in experiments)
    assert all(e["model_artifact_id"] and e["started_at"] and e["finished_at"] for e in experiments)

    # ---- list + filters
    listing = client.get(
        f"{API}/ml/experiments", params={"project_id": project["id"], "group_id": group_id}
    ).json()
    assert listing["total"] == 3 and "results" not in listing["items"][0]
    by_algo = client.get(
        f"{API}/ml/experiments",
        params={"project_id": project["id"], "algorithm": "knn", "status": "completed"},
    ).json()
    assert by_algo["total"] == 1
    assert client.get(f"{API}/ml/experiments", params={"status": "failed"}).json()["total"] == 0

    # ---- detail
    first = experiments[0]
    detail = client.get(f"{API}/ml/experiments/{first['id']}").json()
    results = detail["results"]
    assert detail["config"]["algorithm"] == "logistic_regression" and detail["config"]["seed"] == 3
    assert results["metrics"]["test"]["accuracy"] == detail["metrics"]["test_accuracy"]
    assert (
        results["split"]["n_test"] == 36
        and results["cv"]["folds"] == 3
        and len(results["cv"]["fold_results"]) == 3
    )
    assert results["search"]["n_candidates"] == 2 and results["search"]["best_params"]["C"] in (0.1, 1.0)
    assert (
        len(results["diagnostics"]["roc_curves"]) == 3
        and results["diagnostics"]["calibration"][0]["kind"] == "top_label"
    )
    assert results["diagnostics"]["error_slices"]["metric"] == "error_rate"
    assert (
        results["feature_importance"]["native_kind"] == "coefficients"
        and len(results["feature_importance"]["permutation"]) == 13
    )
    assert results["confidence_intervals"]["accuracy"]["n"] == 36
    assert results["eda"]["n_rows"] == 178 and results["training_history"] == []
    manifest = detail["manifest"]
    assert manifest["seed"] == 3 and manifest["config_sha256"] == results["config_checksum"]
    assert manifest["dataset"] == {
        "name": "wine",
        "sha256": load_bundled_dataset("wine").fingerprint(),
        "is_synthetic": False,
    }
    assert manifest["packages"]["scikit-learn"] and manifest["executed_on"] == "cpu"
    assert manifest["split"]["test_fingerprint"] == results["split"]["test_fingerprint"]

    # ---- groups overview
    groups = client.get(f"{API}/ml/groups", params={"project_id": project["id"]}).json()
    assert groups["total"] == 1
    group = groups["items"][0]
    assert (group["group_id"], group["name"], group["n_experiments"]) == (group_id, "wine-group", 3)
    assert group["status_counts"] == {"COMPLETED": 3} and group["best"]["metric"] == "f1_macro"
    best_f1 = max(e["metrics"]["test_f1_macro"] for e in experiments)
    assert group["best"]["value"] == best_f1

    # ---- comparison (same test split -> paired statistics)
    comparison_resp = client.get(f"{API}/ml/groups/{group_id}/comparison")
    assert comparison_resp.status_code == 200, comparison_resp.text
    body = comparison_resp.json()
    comparison = body["comparison"]
    assert body["group_id"] == group_id and body["excluded"] == [] and len(body["experiments"]) == 3
    ids = [e["id"] for e in experiments]
    assert [row["key"] for row in comparison["rows"]] == ids
    assert sorted(row["rank"] for row in comparison["rows"]) == [1, 2, 3]
    assert comparison["rows"][0]["metrics"]["accuracy"] == experiments[0]["metrics"]["test_accuracy"]
    assert len(comparison["pairwise"]) == 3
    for pair in comparison["pairwise"]:
        assert pair["same_test_set"] and pair["same_cv_folds"] and pair["primary_test"] == "mcnemar_exact"
        assert 0 <= pair["p_value"] <= pair["p_value_holm"] <= 1
        assert pair["test_set"]["n"] == 36 and pair["cv_ttest"]["n_folds"] == 3
    assert comparison["best"]["f1_macro"] == group["best"]["experiment_id"]

    subset = client.post(f"{API}/ml/comparisons", json={"experiment_ids": ids[:2]}).json()
    assert len(subset["comparison"]["rows"]) == 2 and len(subset["comparison"]["pairwise"]) == 1
    assert client.post(f"{API}/ml/comparisons", json={"experiment_ids": [ids[0], ids[0]]}).status_code == 422
    assert (
        client.post(f"{API}/ml/comparisons", json={"experiment_ids": [str(uuid.uuid4())]}).status_code == 404
    )
    assert client.get(f"{API}/ml/groups/{uuid.uuid4()}/comparison").status_code == 404

    # ---- model download, sidecar metadata and prediction
    download = client.get(f"{API}/ml/experiments/{first['id']}/model")
    assert download.status_code == 200 and download.headers["content-type"] == "application/octet-stream"
    assert "logistic_regression" in download.headers["content-disposition"]
    metadata = client.get(f"{API}/ml/experiments/{first['id']}/model/metadata").json()
    assert (
        metadata["model_sha256"]
        == hashlib.sha256(download.content).hexdigest()
        == download.headers["x-content-sha256"]
    )
    assert (
        metadata["class_names"] == ["class_0", "class_1", "class_2"] and len(metadata["feature_names"]) == 13
    )
    assert metadata["config_checksum"] == results["config_checksum"] and metadata["sklearn_version"]
    pipeline = joblib.load(io.BytesIO(download.content))  # our own artifact, safe to unpickle
    wine = load_bundled_dataset("wine")
    accuracy = float(np.mean(pipeline.predict(wine.X) == wine.y))
    assert accuracy > 0.9

    record = {name: float(wine.X.iloc[0][name]) for name in wine.feature_names}
    predicted = client.post(
        f"{API}/ml/experiments/{first['id']}/predict", json={"records": [record, {**record, "alcohol": None}]}
    )
    assert predicted.status_code == 200, predicted.text
    predictions = predicted.json()["predictions"]
    assert predictions[0]["prediction"] == "class_0" and sum(
        predictions[0]["probabilities"].values()
    ) == pytest.approx(1.0)
    assert len(predictions) == 2
    missing_column = client.post(
        f"{API}/ml/experiments/{first['id']}/predict", json={"records": [{"alcohol": 1.0}]}
    )
    assert (
        missing_column.status_code == 422
        and "missing feature column" in missing_column.json()["error"]["message"]
    )
    assert client.post(f"{API}/ml/experiments/{first['id']}/predict", json={"records": []}).status_code == 422

    # ---- delete removes the row and its model artifact
    assert client.delete(f"{API}/ml/experiments/{first['id']}").status_code == 204
    assert client.get(f"{API}/ml/experiments/{first['id']}").status_code == 404
    assert client.get(f"{API}/ml/experiments/{first['id']}/model").status_code == 404
    assert (
        client.get(f"{API}/ml/groups/{group_id}/comparison").json()["comparison"]["pairwise"].__len__() == 1
    )


def test_identical_requests_reproduce_identical_metrics(client: Any, project: dict[str, Any]) -> None:
    body = {
        "dataset": {"name": "synthetic_churn"},
        "experiments": [{"algorithm": "random_forest", "params": {"n_estimators": 20}}],
    }
    a = _create(client, project, **body).json()["experiments"][0]
    b = _create(client, project, **body).json()["experiments"][0]
    c = _create(client, project, **{**body, "seed": 4}).json()["experiments"][0]
    assert a["status"] == b["status"] == "COMPLETED" and a["dataset_is_synthetic"] is True
    assert a["metrics"] == b["metrics"] and a["group_id"] != b["group_id"]
    assert a["metrics"] != c["metrics"]
    # two separately created runs share the split (same data, fractions, seed) -> paired tests are still valid
    same = client.post(f"{API}/ml/comparisons", json={"experiment_ids": [a["id"], b["id"]]}).json()[
        "comparison"
    ]["pairwise"][0]
    assert same["same_test_set"] is True and same["test_set"]["mean_delta"] == 0.0 and same["p_value"] == 1.0
    # a different seed is a different test set: metric table only, with the reason spelled out
    different = client.post(f"{API}/ml/comparisons", json={"experiment_ids": [a["id"], c["id"]]}).json()[
        "comparison"
    ]["pairwise"][0]
    assert (
        different["same_test_set"] is False and different["test_set"] is None and different["p_value"] is None
    )
    assert any("different test sets" in n for n in different["notes"])


def test_regression_clustering_and_mlp_experiments(client: Any, project: dict[str, Any]) -> None:
    regression = _create(
        client,
        project,
        dataset={"name": "diabetes"},
        experiments=[{"algorithm": "ridge"}, {"algorithm": "linear_regression"}],
    ).json()
    assert {e["status"] for e in regression["experiments"]} == {"COMPLETED"}
    ridge = client.get(f"{API}/ml/experiments/{regression['experiments'][0]['id']}").json()
    assert ridge["task_type"] == "regression" and ridge["metrics"]["test_rmse"] > 0
    assert ridge["results"]["diagnostics"]["residuals"]["normality"]["test"] == "shapiro_wilk"
    pair = client.get(f"{API}/ml/groups/{regression['group_id']}/comparison").json()["comparison"][
        "pairwise"
    ][0]
    assert pair["primary_test"] == "paired_permutation" and pair["test_set"]["loss"] == "absolute_error"

    clustering = _create(
        client,
        project,
        dataset={"name": "iris"},
        experiments=[{"algorithm": "kmeans", "params": {"n_clusters": 3}}],
    ).json()
    kmeans = client.get(f"{API}/ml/experiments/{clustering['experiments'][0]['id']}").json()
    assert (
        kmeans["status"] == "COMPLETED"
        and kmeans["task_type"] == "clustering"
        and kmeans["primary_metric"] == "silhouette"
    )
    assert (
        kmeans["metrics"]["silhouette"] == pytest.approx(0.4599, abs=1e-3)
        and kmeans["metrics"]["n_clusters"] == 3
    )
    assert len(kmeans["results"]["diagnostics"]["cluster_scan"]) == 9
    cluster = client.post(
        f"{API}/ml/experiments/{kmeans['id']}/predict",
        json={
            "records": [
                {
                    "sepal length (cm)": 5.1,
                    "sepal width (cm)": 3.5,
                    "petal length (cm)": 1.4,
                    "petal width (cm)": 0.2,
                }
            ]
        },
    )
    assert cluster.status_code == 200 and cluster.json()["predictions"][0]["prediction"] in (0, 1, 2)

    pytest.importorskip("torch")
    mlp = _create(
        client, project, dataset={"name": "iris"}, cv={"folds": 0},
        experiments=[{"algorithm": "mlp", "params": {"hidden_sizes": [16], "max_epochs": 25, "patience": 5, "learning_rate": 0.02}}],
    ).json()["experiments"][0]  # fmt: skip
    assert mlp["status"] == "COMPLETED", mlp["error"]
    detail = client.get(f"{API}/ml/experiments/{mlp['id']}").json()
    history = detail["results"]["training_history"]
    assert history and set(history[0]) == {"epoch", "train_loss", "val_loss", "val_metric", "lr", "is_best"}
    assert (
        detail["results"]["training_summary"]["device"] == "cpu"
        and detail["manifest"]["executed_on"] == "cpu"
    )
    assert detail["results"]["cv"] is None
    assert client.get(f"{API}/ml/experiments/{mlp['id']}/model").status_code == 200


def test_csv_upload_and_custom_dataset_experiment(client: Any, project: dict[str, Any]) -> None:
    data = synthetic_churn_csv().encode()
    resp = _upload(client, project, data, target="churned")
    assert resp.status_code == 201, resp.text
    entry = resp.json()
    assert (entry["kind"], entry["task_type"], entry["n_rows"], entry["target"]) == (
        "custom",
        "classification",
        600,
        "churned",
    )
    assert (
        entry["class_names"] == ["no", "yes"]
        and entry["eda"]["n_categorical"] == 4
        and entry["is_synthetic"] is False
    )
    assert entry["fingerprint"] == load_bundled_dataset("synthetic_churn").fingerprint()
    dataset_id = entry["id"]

    listing = client.get(
        f"{API}/ml/datasets", params={"project_id": project["id"], "include_eda": "false"}
    ).json()
    assert listing["total"] == 7 and listing["items"][-1]["id"] == dataset_id
    assert (
        client.get(f"{API}/ml/datasets/custom/{dataset_id}").json()["eda"]["missing_cells"]
        == entry["eda"]["missing_cells"]
    )
    assert client.get(f"{API}/ml/datasets/custom/{uuid.uuid4()}").status_code == 404

    created = _create(
        client,
        project,
        dataset={"artifact_id": dataset_id},
        experiments=[{"algorithm": "logistic_regression"}],
    ).json()
    experiment = created["experiments"][0]
    assert experiment["status"] == "COMPLETED", experiment["error"]
    assert experiment["dataset_name"] == "churn-upload" and experiment["dataset_is_synthetic"] is False
    # identical content + seed => identical numbers to the bundled copy of the same table
    bundled = _create(
        client,
        project,
        dataset={"name": "synthetic_churn"},
        experiments=[{"algorithm": "logistic_regression"}],
    ).json()["experiments"][0]
    assert experiment["metrics"] == bundled["metrics"]
    names = client.get(f"{API}/ml/experiments/{experiment['id']}").json()["results"]["feature_importance"][
        "native"
    ]
    assert any(n["feature"].startswith("plan=") and n["source_feature"] == "plan" for n in names)

    # a dataset from another project cannot be used
    other = client.post(f"{API}/projects", json={"name": "Other", "description": ""}).json()
    foreign = _create(client, other, dataset={"artifact_id": dataset_id}, experiments=[{"algorithm": "knn"}])
    assert foreign.status_code == 422 and "different project" in foreign.json()["error"]["message"]

    assert client.delete(f"{API}/ml/datasets/custom/{dataset_id}").status_code == 204
    assert client.get(f"{API}/ml/datasets/custom/{dataset_id}").status_code == 404
    gone = _create(client, project, dataset={"artifact_id": dataset_id}, experiments=[{"algorithm": "knn"}])
    assert gone.status_code == 404
    assert (
        client.get(f"{API}/ml/experiments/{experiment['id']}").json()["status"] == "COMPLETED"
    )  # results survive


def test_csv_upload_validation_failures(client: Any, project: dict[str, Any]) -> None:
    good = synthetic_churn_csv().encode()
    missing_target = _upload(client, project, good, target="nope")
    assert missing_target.status_code == 422
    error = missing_target.json()["error"]
    assert (
        "target column 'nope' not found" in error["message"]
        and error["details"][0]["code"] == "missing_target"
    )

    assert _upload(client, project, good).status_code == 422  # target is required for supervised data
    assert _upload(client, project, b"   ", target="y").status_code == 422
    tiny = _upload(client, project, b"a,y\n1,0\n2,1\n3,0\n", target="y")
    assert tiny.status_code == 422 and tiny.json()["error"]["details"][-1]["code"] == "too_few_rows"
    constant = _upload(client, project, ("a,y\n" + "1,x\n" * 15 + "1,z\n" * 15).encode(), target="y")
    assert constant.status_code == 422 and "no usable feature columns" in constant.json()["error"]["message"]
    not_csv = _upload(client, project, b'a,b\n"unterminated,1\n2,3,4,5\n', target="b")
    assert not_csv.status_code == 422 and "could not parse CSV" in not_csv.json()["error"]["message"]
    unknown_project = client.post(
        f"{API}/ml/datasets/upload",
        data={"project_id": str(uuid.uuid4()), "name": "x", "target": "churned"},
        files={"file": ("c.csv", good)},
    )
    assert unknown_project.status_code == 404
    assert (
        client.get(f"{API}/ml/datasets", params={"project_id": project["id"]}).json()["total"] == 6
    )  # nothing was stored

    unlabelled = _upload(
        client,
        project,
        ("a,b\n" + "\n".join(f"{i},{(i * 7) % 11}" for i in range(40))).encode(),
        task_type="clustering",
    )
    assert (
        unlabelled.status_code == 201
        and unlabelled.json()["task_type"] == "clustering"
        and unlabelled.json()["target"] is None
    )
    supervised = _create(
        client, project, dataset={"artifact_id": unlabelled.json()["id"]}, experiments=[{"algorithm": "knn"}]
    )
    assert (
        supervised.status_code == 422
        and "does not support clustering" in supervised.json()["error"]["message"]
    )
    clustered = _create(
        client,
        project,
        dataset={"artifact_id": unlabelled.json()["id"]},
        experiments=[{"algorithm": "kmeans", "params": {"n_clusters": 2}}],
    )
    assert clustered.status_code == 201 and clustered.json()["experiments"][0]["status"] == "COMPLETED"


def test_create_experiment_validation(client: Any, project: dict[str, Any]) -> None:
    def expect(status: int, fragment: str, **body: Any) -> None:
        resp = _create(client, project, **body)
        assert resp.status_code == status, resp.text
        error = resp.json()["error"]
        assert fragment in error["message"] or fragment in str(error["details"]), error

    iris = {"name": "iris"}
    expect(422, "unknown bundled dataset", dataset={"name": "mnist"}, experiments=[{"algorithm": "knn"}])
    expect(422, "unknown algorithm", dataset=iris, experiments=[{"algorithm": "xgboost"}])
    expect(422, "does not support classification", dataset=iris, experiments=[{"algorithm": "ridge"}])
    expect(
        422,
        "outside the allowed range",
        dataset=iris,
        experiments=[{"algorithm": "knn", "params": {"n_neighbors": 0}}],
    )
    expect(
        422, "unknown hyperparameter", dataset=iris, experiments=[{"algorithm": "knn", "params": {"k": 3}}]
    )
    expect(
        422,
        "non-empty param_grid",
        dataset=iris,
        experiments=[{"algorithm": "knn", "search": {"method": "grid"}}],
    )
    expect(
        422,
        "not supported for clustering",
        dataset=iris,
        experiments=[
            {"algorithm": "kmeans", "search": {"method": "grid", "param_grid": {"n_clusters": [2]}}}
        ],
    )
    expect(
        422,
        "not accepted by the API",
        dataset={"path": "/etc/passwd", "target": "x"},
        experiments=[{"algorithm": "knn"}],
    )
    expect(422, "exactly one", dataset={}, experiments=[{"algorithm": "knn"}])
    expect(422, "experiments", dataset=iris, experiments=[])
    expect(422, "split", dataset=iris, split={"test_size": 0.9}, experiments=[{"algorithm": "knn"}])
    expect(422, "must be a UUID", dataset={"artifact_id": "not-a-uuid"}, experiments=[{"algorithm": "knn"}])
    resp = client.post(
        f"{API}/ml/experiments",
        json={"project_id": str(uuid.uuid4()), "dataset": iris, "experiments": [{"algorithm": "knn"}]},
    )
    assert resp.status_code == 404
    # nothing was queued by any of the rejected requests
    assert client.get(f"{API}/ml/experiments", params={"project_id": project["id"]}).json()["total"] == 0

    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if not has_cuda:
        resp = _create(
            client, project, dataset=iris, experiments=[{"algorithm": "mlp", "params": {"device": "cuda"}}]
        )
        assert resp.status_code == 503 and resp.json()["error"]["code"] == "unavailable"


def test_failure_partial_failure_and_cancellation(
    client: Any, project: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from evalbench_api import jobs
    from evalbench_api.models import MLExperiment
    from evalbench_api.services import ml as svc

    # ---- one member of a group fails at run time: the other still completes, and the failure is explicit
    real_train = svc.train_experiment

    def flaky_train(config: Any, *args: Any, **kwargs: Any) -> Any:
        if config.algorithm == "knn":
            raise RuntimeError("simulated crash with api_key=sk-secret-1234567890abcdef")
        return real_train(config, *args, **kwargs)

    monkeypatch.setattr(svc, "train_experiment", flaky_train)
    created = _create(
        client,
        project,
        dataset={"name": "iris"},
        experiments=[{"algorithm": "logistic_regression"}, {"algorithm": "knn"}],
    ).json()
    ok, failed = created["experiments"]
    assert ok["status"] == "COMPLETED" and failed["status"] == "FAILED"
    assert "RuntimeError" in failed["error"] and "sk-secret-1234567890abcdef" not in failed["error"]
    assert failed["metrics"] == {} and failed["model_artifact_id"] is None  # a failure is never a zero
    assert client.get(f"{API}/ml/experiments/{failed['id']}/model").status_code == 409
    assert (
        client.post(f"{API}/ml/experiments/{failed['id']}/predict", json={"records": [{"a": 1}]}).status_code
        == 409
    )
    comparison = client.get(f"{API}/ml/groups/{created['group_id']}/comparison").json()
    assert [e["id"] for e in comparison["experiments"]] == [ok["id"]]
    assert comparison["excluded"][0]["id"] == failed["id"] and comparison["excluded"][0]["status"] == "FAILED"
    only_failed = client.post(f"{API}/ml/comparisons", json={"experiment_ids": [failed["id"]]})
    assert only_failed.status_code == 409
    group = client.get(f"{API}/ml/groups", params={"project_id": project["id"]}).json()["items"][0]
    assert (
        group["status_counts"] == {"COMPLETED": 1, "FAILED": 1} and group["best"]["experiment_id"] == ok["id"]
    )
    monkeypatch.setattr(svc, "train_experiment", real_train)

    # ---- delivering a job twice does not re-run a finished experiment
    before = client.get(f"{API}/ml/experiments/{ok['id']}").json()
    svc.execute_experiment(ok["id"])
    svc.execute_experiment(str(uuid.uuid4()))  # unknown id: logged, no exception
    after = client.get(f"{API}/ml/experiments/{ok['id']}").json()
    assert (after["finished_at"], after["model_artifact_id"]) == (
        before["finished_at"],
        before["model_artifact_id"],
    )
    assert client.post(f"{API}/ml/experiments/{ok['id']}/cancel").status_code == 409  # already terminal

    # ---- cancel while queued: the job is a no-op afterwards
    queued: list[tuple[str, tuple[Any, ...]]] = []
    monkeypatch.setattr(jobs, "_run", lambda name, args: queued.append((name, args)))
    pending = _create(client, project, dataset={"name": "iris"}, experiments=[{"algorithm": "knn"}]).json()[
        "experiments"
    ][0]
    assert pending["status"] == "QUEUED" and queued[0][0] == "ml.run_experiment"
    cancelled = client.post(f"{API}/ml/experiments/{pending['id']}/cancel")
    assert (
        cancelled.status_code == 200
        and cancelled.json()["status"] == "CANCELLED"
        and cancelled.json()["cancel_requested"] is True
    )
    svc.execute_experiment(pending["id"])
    assert client.get(f"{API}/ml/experiments/{pending['id']}").json()["status"] == "CANCELLED"

    # ---- cancel while running: the trainer stops at its next phase boundary
    running = _create(client, project, dataset={"name": "iris"}, experiments=[{"algorithm": "knn"}]).json()[
        "experiments"
    ][0]

    def cancel_then_train(config: Any, dataset: Any, *, should_cancel: Any) -> Any:
        with svc.session_scope() as session:
            session.get(MLExperiment, uuid.UUID(running["id"])).cancel_requested = True
        return real_train(config, dataset, should_cancel=should_cancel)

    monkeypatch.setattr(svc, "train_experiment", cancel_then_train)
    svc.execute_experiment(running["id"])
    final = client.get(f"{API}/ml/experiments/{running['id']}").json()
    assert final["status"] == "CANCELLED" and final["metrics"] == {} and final["model_artifact_id"] is None
    assert client.delete(f"{API}/ml/experiments/{running['id']}").status_code == 204

    # ---- the dataset disappears between queueing and execution: FAILED with a reason
    monkeypatch.setattr(svc, "train_experiment", real_train)
    data = synthetic_churn_csv().encode()
    dataset_id = _upload(client, project, data, target="churned").json()["id"]
    orphan = _create(
        client, project, dataset={"artifact_id": dataset_id}, experiments=[{"algorithm": "knn"}]
    ).json()["experiments"][0]
    assert orphan["status"] == "QUEUED"
    assert client.delete(f"{API}/ml/datasets/custom/{dataset_id}").status_code == 204
    svc.execute_experiment(orphan["id"])
    failed_orphan = client.get(f"{API}/ml/experiments/{orphan['id']}").json()
    assert failed_orphan["status"] == "FAILED" and "dataset could not be loaded" in failed_orphan["error"]
