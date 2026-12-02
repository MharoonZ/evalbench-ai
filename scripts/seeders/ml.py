"""Classical ML demo: several algorithms on bundled datasets, trained for real on CPU."""

from __future__ import annotations

import time
from typing import Any

TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}


def _group(api: Any, body: dict[str, Any]) -> None:
    created = api.post("/ml/experiments", json=body)
    pending = {e["id"] for e in created["experiments"]}
    total = len(pending)
    deadline = time.monotonic() + 900
    while pending and time.monotonic() < deadline:
        for eid in list(pending):
            if api.get(f"/ml/experiments/{eid}")["status"] in TERMINAL:
                pending.discard(eid)
        time.sleep(1)
    print(f"[seed] ml group '{body['name']}': {total - len(pending)}/{total} experiments finished", flush=True)


def seed(api: Any, ctx: dict[str, Any]) -> None:
    pid = ctx["project_id"]
    light = {"learning_curve_points": 4, "permutation_repeats": 3}
    _group(
        api,
        {
            "project_id": pid, "name": "Breast cancer · classifier comparison", "dataset": {"name": "breast_cancer"}, "seed": 7,
            "diagnostics": light, "bootstrap": {"n_resamples": 500},
            "experiments": [
                {"algorithm": "logistic_regression"},
                {"algorithm": "random_forest", "search": {"method": "grid", "param_grid": {"n_estimators": [50, 150], "max_depth": [None, 6]}}},
                {"algorithm": "gradient_boosting"},
                {"algorithm": "knn"},
                {"algorithm": "svm"},
                {"algorithm": "mlp"},
            ],
        },  # fmt: skip
    )
    _group(
        api,
        {
            "project_id": pid, "name": "Diabetes · regression comparison", "dataset": {"name": "diabetes"}, "seed": 7,
            "diagnostics": light, "bootstrap": {"n_resamples": 500},
            "experiments": [{"algorithm": "linear_regression"}, {"algorithm": "random_forest"}, {"algorithm": "gradient_boosting"}],
        },  # fmt: skip
    )
    _group(api, {"project_id": pid, "name": "Iris · k-means clustering", "dataset": {"name": "iris", "task_type": "clustering"}, "seed": 7, "experiments": [{"algorithm": "kmeans", "params": {"n_clusters": 3}}]})
