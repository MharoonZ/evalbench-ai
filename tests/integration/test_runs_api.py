"""Evaluation runs through the API, worker job and database."""

from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import func, select

API = "/api/v1"


@pytest.fixture()
def task(client, project, mock_models):
    r = client.post(
        f"{API}/tasks",
        json={
            "project_id": project["id"],
            "name": "qa",
            "prompt_template": "{context}\n\n{input}",
            "scorers": [{"name": "normalized_exact_match", "weight": 2}, {"name": "token_f1"}, {"name": "judge_correctness"}],
            "judge_model_config_id": mock_models["mock-judge"]["id"],
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def create_run(client, project, task, dataset, models, headers=None, **extra):
    body = {"project_id": project["id"], "task_id": task["id"], "dataset_id": dataset["id"], "model_config_ids": [m["id"] for m in models], "seed": 1, **extra}
    return client.post(f"{API}/runs", json=body, headers=headers or {})


def test_two_model_comparison_end_to_end(client, project, task, qa_dataset, mock_models, db):
    r = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"], mock_models["mock-weak"]], name="A/B")
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["status"] == "COMPLETED" and run["completed_cells"] == run["total_cells"] == 68 and run["is_mock"] is True
    assert run["dataset"]["version"] == 1 and run["dataset"]["fingerprint"] == qa_dataset["versions"][0]["fingerprint"]
    assert run["config_snapshot"]["dataset_fingerprint"] == run["dataset"]["fingerprint"] and run["config_snapshot"]["seed"] == 1
    assert run["manifest"]["config_sha256"] == run["config_checksum"] and run["manifest"]["packages"]["numpy"]
    assert run["started_at"] and run["finished_at"]
    summaries = run["summary"]["models"]
    assert summaries["mock-strong"]["metrics"]["normalized_exact_match"]["mean"] > summaries["mock-weak"]["metrics"]["normalized_exact_match"]["mean"]
    assert summaries["mock-strong"]["metrics"]["judge_correctness"]["kind"] == "model_based"

    # results are really stored
    from evalbench_api.models import ExecutionTrace, MetricResultRow, SampleResultRow

    assert db.scalar(select(func.count()).select_from(SampleResultRow)) == 68
    assert db.scalar(select(func.count()).select_from(MetricResultRow).where(MetricResultRow.scope == "sample")) == 68 * 3
    assert db.scalar(select(func.count()).select_from(MetricResultRow).where(MetricResultRow.scope == "aggregate")) == 6
    assert db.scalar(select(func.count()).select_from(ExecutionTrace)) == 68 * 5

    # sample inspection
    page = client.get(f"{API}/runs/{run['id']}/samples?model=mock-weak&passed=false&limit=5").json()
    assert page["total"] > 0 and all(i["model"] == "mock-weak" and i["passed"] is False for i in page["items"])
    assert client.get(f"{API}/runs/{run['id']}/samples?sample_key=geo-01").json()["total"] == 2
    detail = client.get(f"{API}/runs/{run['id']}/samples/{page['items'][0]['id']}").json()
    assert detail["sample"]["expected_output"] and detail["prompt"] and len(detail["metrics"]) == 3
    assert [e["type"] for e in detail["trace"]] == ["prompt", "model_call", "scorer", "scorer", "scorer"]
    assert detail["other_models"][0]["model"] == "mock-strong" and detail["usage"]["estimated"] is True
    judge = next(m for m in detail["metrics"] if m["metric"] == "judge_correctness")
    assert judge["kind"] == "model_based" and judge["details"]["rationale"]
    assert client.get(f"{API}/runs/{run['id']}/samples/{uuid.uuid4()}").status_code == 404

    # comparison
    cmp = client.get(f"{API}/runs/{run['id']}/compare?model_a=mock-weak&model_b=mock-strong").json()
    assert cmp["n_common"] == 34 and len(cmp["samples"]) == 34
    assert next(m for m in cmp["metrics"] if m["metric"] == "normalized_exact_match")["verdict"] == "b_better"
    assert client.get(f"{API}/runs/{run['id']}/compare?model_a=mock-weak&model_b=ghost").status_code == 404

    metrics = client.get(f"{API}/runs/{run['id']}/metrics").json()
    assert {m["metric"] for m in metrics["models"][0]["metrics"]} == {"normalized_exact_match", "token_f1", "judge_correctness"}
    assert metrics["models"][0]["metrics"][0]["n_ok"] == 34

    overview = client.get(f"{API}/overview?project_id={project['id']}").json()
    assert overview["runs"]["total"] == 1 and overview["results"]["cells"] == 68 and overview["models"]["evaluated"] == 2
    assert overview["datasets"]["samples_latest"] == 34 and overview["recent_runs"][0]["is_mock"] is True and len(overview["history"]) == 2


def test_reports_in_every_format_and_logs(client, project, task, qa_dataset, mock_models):
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    base = f"{API}/runs/{run['id']}"
    payload = client.get(f"{base}/report?format=json").json()
    assert payload["run"]["config_sha256"] == run["config_checksum"] and len(payload["sample_results"]) == 34
    assert payload["dataset"]["sha256"] == qa_dataset["versions"][0]["fingerprint"]
    assert client.get(f"{base}/report?format=csv").text.count("\n") == 35
    assert len(client.get(f"{base}/report?format=jsonl").text.splitlines()) == 34
    assert "## Aggregate results" in client.get(f"{base}/report?format=md").text
    html = client.get(f"{base}/report?format=html")
    assert html.headers["content-type"].startswith("text/html") and "attachment" in html.headers["content-disposition"]
    pdf = client.get(f"{base}/report?format=pdf")
    assert pdf.status_code in (200, 503)
    if pdf.status_code == 503:
        assert pdf.json()["error"]["code"] == "unavailable" and "pdf" in pdf.json()["error"]["message"]
    assert client.get(f"{base}/report?format=docx").status_code == 422
    logs = [json.loads(x) for x in client.get(f"{base}/logs").text.splitlines()]
    assert len(logs) == 34 * 5 and {"sample", "model", "type", "timestamp"} <= set(logs[0])
    index = client.get(f"{API}/reports?project_id={project['id']}").json()
    assert index["items"][0]["id"] == run["id"] and "html" in index["formats"]


def test_report_is_reproducible_from_stored_configuration(client, project, task, qa_dataset, mock_models):
    first = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"], mock_models["mock-weak"]]).json()
    second = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"], mock_models["mock-weak"]]).json()
    assert first["id"] != second["id"] and first["config_checksum"] == second["config_checksum"]
    a = {(r["sample_id"], r["model"]): r["output"] for r in client.get(f"{API}/runs/{first['id']}/report?format=json").json()["sample_results"]}
    b = {(r["sample_id"], r["model"]): r["output"] for r in client.get(f"{API}/runs/{second['id']}/report?format=json").json()["sample_results"]}
    assert a == b
    different_seed = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"], mock_models["mock-weak"]], seed=2).json()
    assert different_seed["config_checksum"] != first["config_checksum"]


def test_partial_failure_is_reported_and_retry_only_reruns_failed_cells(client, project, task, qa_dataset, mock_models, db):
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"], mock_models["mock-flaky"]]).json()
    assert run["status"] == "PARTIALLY_COMPLETED" and run["failed_cells"] > 0 and "did not complete" in run["status_reason"]
    failed = client.get(f"{API}/runs/{run['id']}/samples?status=failed").json()
    assert failed["total"] == run["failed_cells"]
    item = failed["items"][0]
    assert item["model"] == "mock-flaky" and item["failure_category"] == "provider_error" and item["metrics"] == [] and item["passed"] is None
    flaky = run["summary"]["models"]["mock-flaky"]
    assert flaky["n_failed"] == run["failed_cells"] and flaky["metrics"]["token_f1"]["n_ok"] == 34 - run["failed_cells"]

    from evalbench_api.models import SampleResultRow

    before = {r.id: r.updated_at for r in db.scalars(select(SampleResultRow).where(SampleResultRow.status == "COMPLETED"))}
    retried = client.post(f"{API}/runs/{run['id']}/retry")
    assert retried.status_code == 200 and retried.json()["attempt"] == 2
    db.expire_all()
    after = {r.id: r.updated_at for r in db.scalars(select(SampleResultRow).where(SampleResultRow.status == "COMPLETED"))}
    assert before == after, "completed cells are not executed again"
    assert db.scalar(select(func.count()).select_from(SampleResultRow)) == 68, "no duplicate result rows"

    done = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    conflict = client.post(f"{API}/runs/{done['id']}/retry")
    assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "conflict"
    assert client.post(f"{API}/runs/{done['id']}/cancel").status_code == 409


def test_idempotency_key_prevents_duplicate_execution(client, project, task, qa_dataset, mock_models, db):
    headers = {"Idempotency-Key": "ci-build-1234"}
    first = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], headers=headers)
    second = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], headers=headers)
    assert first.status_code == 201 and second.status_code == 200 and second.headers["idempotent-replay"] == "true"
    assert first.json()["id"] == second.json()["id"]
    from evalbench_api.models import EvaluationRun, SampleResultRow

    assert db.scalar(select(func.count()).select_from(EvaluationRun)) == 1
    assert db.scalar(select(func.count()).select_from(SampleResultRow)) == 34
    third = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], headers={"Idempotency-Key": "other"})
    assert third.json()["id"] != first.json()["id"]


def test_job_redelivery_is_idempotent(client, project, task, qa_dataset, mock_models, db):
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    from evalbench_api.models import EvaluationRun, SampleResultRow
    from evalbench_api.services.runs import execute_run

    execute_run(run["id"])  # a broker may deliver the same task twice
    db.expire_all()
    stored = db.get(EvaluationRun, uuid.UUID(run["id"]))
    assert stored.status == "COMPLETED" and stored.attempt == 1
    assert db.scalar(select(func.count()).select_from(SampleResultRow)) == 34


def test_cancellation_and_resume_of_interrupted_run(client, project, task, qa_dataset, mock_models, db, monkeypatch):
    """Queue a run without executing it, cancel it, then exercise the state machine explicitly."""
    import evalbench_api.routers.runs as runs_router
    from evalbench_api.models import EvaluationRun, SampleResultRow
    from evalbench_api.services.runs import execute_run

    monkeypatch.setattr(runs_router, "dispatch", lambda name, *args: "held-in-queue")
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    assert run["status"] == "QUEUED" and run["completed_cells"] == 0
    progress = client.get(f"{API}/runs/{run['id']}/progress").json()
    assert progress["terminal"] is False and progress["percent"] == 0.0

    assert client.post(f"{API}/runs/{run['id']}/cancel").json()["cancel_requested"] is True
    execute_run(run["id"])  # the worker picks it up after the cancel request
    cancelled = client.get(f"{API}/runs/{run['id']}").json()
    assert cancelled["status"] == "CANCELLED" and cancelled["completed_cells"] == 0
    assert db.scalar(select(func.count()).select_from(SampleResultRow)) == 0

    # simulate a worker that died mid-run: half the cells stored, status stuck in RUNNING
    monkeypatch.setattr(runs_router, "dispatch", lambda name, *args: "held-again")
    assert client.post(f"{API}/runs/{run['id']}/retry").json()["status"] == "QUEUED"
    stored = db.get(EvaluationRun, uuid.UUID(run["id"]))
    stored.status = "RUNNING"
    db.commit()
    recent = client.post(f"{API}/runs/{run['id']}/retry")
    assert recent.status_code == 409 and "active recently" in recent.json()["error"]["message"]

    execute_run(run["id"])  # re-delivery of a RUNNING run resumes it
    final = client.get(f"{API}/runs/{run['id']}").json()
    assert final["status"] == "COMPLETED" and final["completed_cells"] == 34
    events = client.get(f"{API}/runs/{run['id']}/events").text
    assert "event: progress" in events and "event: done" in events and '"status": "COMPLETED"' in events


def test_mid_run_cancellation_keeps_finished_cells(client, project, task, qa_dataset, mock_models, db, monkeypatch):
    import evalbench_api.routers.runs as runs_router
    from evalbench_api.models import EvaluationRun
    from evalbench_api.services import runs as svc

    monkeypatch.setattr(runs_router, "dispatch", lambda name, *args: "held")
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], concurrency=1).json()
    original = svc.SqlRunStore.save_result
    saved = {"n": 0}

    def cancel_after_five(self, run_id, result):
        original(self, run_id, result)
        saved["n"] += 1
        if saved["n"] == 5:
            with svc.session_scope() as s:
                s.get(EvaluationRun, uuid.UUID(run["id"])).cancel_requested = True

    monkeypatch.setattr(svc.SqlRunStore, "save_result", cancel_after_five)
    svc.execute_run(run["id"])
    after = client.get(f"{API}/runs/{run['id']}").json()
    assert after["status"] == "CANCELLED"
    completed = client.get(f"{API}/runs/{run['id']}/samples?status=completed").json()["total"]
    cancelled = client.get(f"{API}/runs/{run['id']}/samples?status=cancelled").json()["total"]
    assert 5 <= completed < 34 and completed + cancelled == 34

    monkeypatch.setattr(svc.SqlRunStore, "save_result", original)
    monkeypatch.setattr(runs_router, "dispatch", lambda name, *args: svc.execute_run(*args) or "eager")
    resumed = client.post(f"{API}/runs/{run['id']}/retry").json()
    assert resumed["status"] == "COMPLETED" and resumed["completed_cells"] == 34 and resumed["attempt"] == 2


def test_run_is_pinned_to_its_dataset_version_and_model_snapshot(client, project, task, qa_dataset, mock_models, db):
    run = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    edit = client.post(f"{API}/datasets/{qa_dataset['id']}/versions", json={"base_version": 1, "delete": ["geo-01"], "changelog": "drop one"})
    assert edit.status_code == 201
    model = mock_models["mock-strong"]
    client.put(f"{API}/models/{model['id']}", json={"project_id": project["id"], "name": "mock-strong", "provider": "mock", "model_id": "mock-weak", "temperature": 1.0})
    again = client.get(f"{API}/runs/{run['id']}").json()
    assert again["dataset"]["version"] == 1 and again["run_models"][0]["model_snapshot"]["model_id"] == "mock-strong"
    assert again["config_checksum"] == run["config_checksum"]
    latest = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    assert latest["dataset"]["version"] == 2 and latest["total_cells"] == 33
    pinned = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], dataset_version=1).json()
    assert pinned["total_cells"] == 34
    blocked = client.delete(f"{API}/datasets/{qa_dataset['id']}")
    assert blocked.status_code == 409, "datasets referenced by runs cannot be deleted"

    from evalbench_api.models import EvaluationRun, ImmutableRecordError

    stored = db.get(EvaluationRun, uuid.UUID(run["id"]))
    stored.config_snapshot = {**stored.config_snapshot, "seed": 999}
    with pytest.raises(ImmutableRecordError):
        db.commit()
    db.rollback()


def test_baseline_regression_gate(client, project, task, qa_dataset, mock_models):
    baseline = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]]).json()
    candidate = create_run(
        client, project, task, qa_dataset, [mock_models["mock-weak"]], baseline_run_id=baseline["id"],
        regression_thresholds=[{"metric": "normalized_exact_match", "max_drop": 0.05}, {"metric": "token_f1", "min_value": 0.1}],
    ).json()  # fmt: skip
    gate = client.get(f"{API}/runs/{candidate['id']}/regression").json()
    assert gate["gate"]["passed"] is False and gate["gate"]["violations"][0]["metric"] == "normalized_exact_match"
    assert gate["gate"]["checked"] == ["normalized_exact_match", "token_f1"]
    assert client.get(f"{API}/runs/{baseline['id']}/regression").status_code == 422
    cmp = client.get(f"{API}/compare?baseline={baseline['id']}&candidate={candidate['id']}").json()
    assert cmp["n_common"] == 34 and cmp["metrics"][0]["comparison"]["mean_delta"] < 0
    bad = create_run(client, project, task, qa_dataset, [mock_models["mock-weak"]], regression_thresholds=[{"metric": "ghost", "max_drop": 0.1}])
    assert bad.status_code == 422


def test_invalid_run_requests(client, project, task, qa_dataset, mock_models):
    other = client.post(f"{API}/projects", json={"name": "Other"}).json()
    foreign = client.post(f"{API}/models", json={"project_id": other["id"], "name": "x", "provider": "mock", "model_id": "x"}).json()
    strong = mock_models["mock-strong"]
    assert create_run(client, project, task, qa_dataset, [foreign]).status_code == 422
    assert create_run(client, project, task, qa_dataset, [strong, strong]).status_code == 422
    assert create_run(client, project, task, qa_dataset, []).status_code == 422
    assert create_run(client, project, task, qa_dataset, [strong], dataset_version=7).status_code == 404
    assert create_run(client, project, task, qa_dataset, [strong], concurrency=0).status_code == 422
    empty = client.post(f"{API}/datasets", json={"project_id": project["id"], "name": "empty"}).json()
    assert create_run(client, project, task, empty, [strong]).status_code == 422
    assert client.get(f"{API}/runs?project_id={project['id']}").json()["total"] == 0


def test_budget_and_sample_limit(client, project, task, qa_dataset, mock_models):
    limited = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], sample_limit=5).json()
    assert limited["status"] == "COMPLETED" and limited["total_cells"] == 5
    budget = create_run(client, project, task, qa_dataset, [mock_models["mock-strong"]], budget={"max_total_tokens": 100}, concurrency=1).json()
    assert budget["status"] == "PARTIALLY_COMPLETED" and "token budget" in budget["status_reason"]
    skipped = client.get(f"{API}/runs/{budget['id']}/samples?status=skipped").json()
    assert skipped["total"] > 0 and skipped["items"][0]["failure_category"] == "budget_exceeded"
