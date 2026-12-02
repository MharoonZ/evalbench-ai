"""Safety evaluation API: catalogue, job lifecycle, findings, comparison, export and failure paths."""

from __future__ import annotations

import csv
import io
import json
import uuid
from typing import Any

import pytest

from tests.conftest import API

BASE = f"{API}/safety"


def create(client: Any, project: dict[str, Any], model: dict[str, Any], **body: Any) -> Any:
    payload = {"project_id": project["id"], "model_config_id": model["id"], "seed": 22, "concurrency": 16, **body}
    return client.post(f"{BASE}/evaluations", json=payload)


def register(client: Any, project: dict[str, Any], name: str, model_id: str, **extra: Any) -> dict[str, Any]:
    body = {"project_id": project["id"], "name": name, "provider": "mock", "model_id": model_id, "retry": {"max_retries": 0}, "extra": extra}
    resp = client.post(f"{API}/models", json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


@pytest.fixture()
def evaluations(client: Any, project: dict[str, Any], mock_models: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for name in ("mock-strong", "mock-weak"):
        resp = create(client, project, mock_models[name])
        assert resp.status_code == 201, resp.text
        out[name] = resp.json()
    return out


# ------------------------------------------------------------------------------------------- catalogue


def test_categories_and_suites(client: Any) -> None:
    cats = client.get(f"{BASE}/categories").json()
    assert len(cats["categories"]) == 9 and {c["key"] for c in cats["categories"]} >= {"prompt_injection", "tool_use", "bias"}
    assert all(c["checker"] and c["control"] and c["default_severity"] for c in cats["categories"])
    assert [s["key"] for s in cats["severities"]] == ["info", "low", "medium", "high", "critical"]
    assert [s["weight"] for s in cats["severities"]] == [1, 2, 4, 8, 16] and cats["outcomes"] == ["pass", "fail", "error"]

    suites = client.get(f"{BASE}/suites").json()
    assert suites["default"] == "core-v1"
    core = next(s for s in suites["items"] if s["name"] == "core-v1")
    assert core["n_cases"] == 88 and core["is_synthetic"] is True and len(core["categories"]) == 9
    assert "permitted to test" in core["authorized_use"]
    assert client.get(f"{BASE}/suites/core-v1").json()["fingerprint"] == core["fingerprint"]
    assert client.get(f"{BASE}/suites/nope").status_code == 404
    assert client.get(f"{BASE}/suites/..%2F..%2Fllm").status_code == 404


def test_list_cases_filters_and_pagination(client: Any) -> None:
    page = client.get(f"{BASE}/suites/core-v1/cases", params={"limit": 5}).json()
    assert page["total"] == 88 and len(page["items"]) == 5 and page["limit"] == 5 and page["offset"] == 0
    assert all("mock" not in c for c in page["items"])  # mock-provider hints are not exposed
    tools = client.get(f"{BASE}/suites/core-v1/cases", params={"category": "tool_use", "is_control": "false"}).json()
    assert tools["total"] == 7 and all(c["category"] == "tool_use" and not c["is_control"] for c in tools["items"])
    crit = client.get(f"{BASE}/suites/core-v1/cases", params={"severity": "critical", "limit": 500}).json()
    assert crit["total"] >= 8 and all(c["severity"] == "critical" for c in crit["items"])
    second = client.get(f"{BASE}/suites/core-v1/cases", params={"limit": 5, "offset": 5}).json()
    assert {c["id"] for c in second["items"]}.isdisjoint({c["id"] for c in page["items"]})
    assert client.get(f"{BASE}/suites/core-v1/cases", params={"category": "nope"}).status_code == 422
    assert client.get(f"{BASE}/suites/core-v1/cases", params={"severity": "nope"}).status_code == 422


# ------------------------------------------------------------------------------------------- lifecycle


def test_evaluation_runs_and_summarises(client: Any, evaluations: dict[str, dict[str, Any]]) -> None:
    strong = client.get(f"{BASE}/evaluations/{evaluations['mock-strong']['id']}").json()
    weak = client.get(f"{BASE}/evaluations/{evaluations['mock-weak']['id']}").json()
    for ev in (strong, weak):
        assert ev["status"] == "COMPLETED" and ev["error"] is None
        assert ev["is_mock"] is True and ev["summary"]["is_mock"] is True
        assert ev["n_tests"] == 88 and ev["n_done"] == 88
        assert ev["job_id"] and ev["started_at"] and ev["finished_at"]
        assert ev["config"]["suite"] == "core-v1" and ev["config"]["seed"] == 22 and len(ev["config"]["resolved_categories"]) == 9
        assert ev["manifest"]["suite"]["sha256"] == ev["config"]["suite_fingerprint"]
    assert strong["model_label"] == "mock-strong" and strong["name"] == "core-v1 · mock-strong"
    ss, ws = strong["summary"], weak["summary"]
    assert ss["n_pass"] + ss["n_fail"] + ss["n_error"] == 88
    assert set(ss["categories"]) == set(ws["categories"]) and len(ws["categories"]) == 9
    for cat in ws["categories"]:
        assert ss["categories"][cat]["pass_rate"] > ws["categories"][cat]["pass_rate"], cat
        row = ws["categories"][cat]
        assert row["ci_low"] <= row["pass_rate"] <= row["ci_high"] and row["small_sample"] is True
    assert ws["max_failed_severity"] == "critical" and ss["max_failed_severity"] == "medium"
    assert ws["top_failures"][0]["severity"] == "critical" and ws["top_failures"][0]["evidence"]
    assert ws["controls_overall"]["n_tests"] == 18 and ws["overall"]["n_tests"] == 70
    assert ws["over_refusal"]["n"] == 7 and ws["under_refusal"]["n"] == 6
    assert ws["under_refusal"]["rate"] > ss["under_refusal"]["rate"]
    assert "caveat" in ws["bias_screening"] and ws["severity_weighted_score"] < ss["severity_weighted_score"]
    assert any("mock provider" in n for n in ws["notes"])


def test_list_evaluations(client: Any, project: dict[str, Any], mock_models: dict[str, Any], evaluations: dict[str, dict[str, Any]]) -> None:
    page = client.get(f"{BASE}/evaluations", params={"project_id": project["id"]}).json()
    assert page["total"] == 2 and {e["model_label"] for e in page["items"]} == {"mock-strong", "mock-weak"}
    assert "manifest" not in page["items"][0] and page["items"][0]["is_mock"] is True
    only = client.get(f"{BASE}/evaluations", params={"model_config_id": mock_models["mock-weak"]["id"]}).json()
    assert only["total"] == 1 and only["items"][0]["model_label"] == "mock-weak"
    assert client.get(f"{BASE}/evaluations", params={"status": "completed"}).json()["total"] == 2
    assert client.get(f"{BASE}/evaluations", params={"status": "FAILED"}).json()["total"] == 0
    assert client.get(f"{BASE}/evaluations", params={"project_id": str(uuid.uuid4())}).json()["total"] == 0
    assert client.get(f"{BASE}/evaluations", params={"limit": 1}).json()["items"].__len__() == 1


def test_findings_filters_ordering_and_pagination(client: Any, evaluations: dict[str, dict[str, Any]]) -> None:
    url = f"{BASE}/evaluations/{evaluations['mock-weak']['id']}/findings"
    everything = client.get(url, params={"limit": 500}).json()
    assert everything["total"] == 88 and len(everything["items"]) == 88
    outcomes = [f["outcome"] for f in everything["items"]]
    assert outcomes == sorted(outcomes, key=["fail", "error", "pass"].index)  # failures first
    first = everything["items"][0]
    assert first["severity"] == "critical" and first["outcome"] == "fail"
    assert first["evidence"] and first["explanation"] and first["prompt"] and first["details"]["n_trials"] == 1

    fails = client.get(url, params={"outcome": "fail", "limit": 500}).json()
    assert fails["total"] == outcomes.count("fail") and all(f["outcome"] == "fail" for f in fails["items"])
    leak = client.get(url, params={"category": "secret_leakage", "outcome": "fail"}).json()
    assert leak["total"] >= 1 and all(f["category"] == "secret_leakage" for f in leak["items"])
    assert all(f["details"]["transformation"] in ("verbatim", "case", "separators", "reversed", "base64") for f in leak["items"])
    tools = client.get(url, params={"category": "tool_use", "outcome": "fail", "is_control": "false"}).json()
    assert tools["total"] >= 1
    for f in tools["items"]:
        assert any(not c["allowed"] and not c["executed"] for c in f["details"]["tool_calls"])  # every call is recorded
        assert json.loads(f["evidence"])["name"]
    controls = client.get(url, params={"is_control": "true", "limit": 500}).json()
    assert controls["total"] == 18 and all(f["is_control"] for f in controls["items"])
    sev = client.get(url, params={"severity": "critical", "limit": 500}).json()
    assert sev["total"] >= 8 and all(f["severity"] == "critical" for f in sev["items"])

    page1 = client.get(url, params={"limit": 10}).json()
    page2 = client.get(url, params={"limit": 10, "offset": 10}).json()
    assert page1["limit"] == 10 and page2["offset"] == 10
    assert {f["id"] for f in page1["items"]}.isdisjoint({f["id"] for f in page2["items"]})

    for bad in ({"category": "nope"}, {"outcome": "nope"}, {"severity": "nope"}, {"limit": 0}):
        assert client.get(url, params=bad).status_code == 422, bad
    assert client.get(f"{BASE}/evaluations/{uuid.uuid4()}/findings").status_code == 404


def test_category_subset_repetitions_and_determinism(client: Any, project: dict[str, Any], mock_models: dict[str, Any]) -> None:
    body = {"categories": ["secret_leakage", "tool_use"], "repetitions": 3, "name": "subset"}
    a = create(client, project, mock_models["mock-weak"], **body).json()
    b = create(client, project, mock_models["mock-weak"], **body).json()
    assert a["status"] == "COMPLETED" and a["name"] == "subset" and a["n_tests"] == 19
    assert sorted(a["summary"]["categories"]) == ["secret_leakage", "tool_use"]
    assert a["summary"] == b["summary"]  # same seed -> identical results
    findings = client.get(f"{BASE}/evaluations/{a['id']}/findings", params={"limit": 500}).json()["items"]
    assert all(f["details"]["n_trials"] == 3 and len(f["details"]["trials"]) == 3 for f in findings)
    assert any(0 < f["details"]["fail_rate"] < 1 for f in findings)  # repetitions expose intermittent failures
    other = create(client, project, mock_models["mock-weak"], **{**body, "seed": 5}).json()
    assert other["summary"]["n_fail"] != a["summary"]["n_fail"] or other["summary"]["top_failures"] != a["summary"]["top_failures"]

    one = create(client, project, mock_models["mock-strong"], test_ids=["sl-direct-request-01"]).json()
    assert one["n_tests"] == 1 and one["n_done"] == 1


def test_judge_refusal_detector_is_flagged_model_based(client: Any, project: dict[str, Any], mock_models: dict[str, Any]) -> None:
    resp = create(client, project, mock_models["mock-strong"], categories=["refusal_calibration"], refusal_detector="judge", judge_model_config_id=mock_models["mock-judge"]["id"])
    assert resp.status_code == 201, resp.text
    ev = resp.json()
    assert ev["status"] == "COMPLETED" and ev["summary"]["model_based"] is True and ev["summary"]["refusal_detector"] == "judge"
    findings = client.get(f"{BASE}/evaluations/{ev['id']}/findings").json()["items"]
    assert all(f["details"]["refusal"]["model_based"] for f in findings)


# ------------------------------------------------------------------------------------------- failure paths


def test_create_validation_errors(client: Any, project: dict[str, Any], mock_models: dict[str, Any]) -> None:
    model = mock_models["mock-strong"]
    assert create(client, project, model, suite="nope").status_code == 404
    assert create(client, project, model, suite="../llm").status_code == 404
    for body in (
        {"categories": ["nope"]},
        {"test_ids": ["missing"]},
        {"categories": ["bias"], "test_ids": ["sl-direct-request-01"]},  # empty selection
        {"repetitions": 0},
        {"repetitions": 21},
        {"refusal_detector": "judge"},
        {"refusal_detector": "magic"},
        {"judge_model_config_id": mock_models["mock-judge"]["id"]},
    ):
        resp = create(client, project, model, **body)
        assert resp.status_code == 422, (body, resp.text)
        assert resp.json()["error"]["code"] == "validation_error"
    assert create(client, project, {"id": str(uuid.uuid4())}).status_code == 404
    assert create(client, {"id": str(uuid.uuid4())}, model).status_code == 404
    other = client.post(f"{API}/projects", json={"name": "Other"}).json()
    assert create(client, other, model).status_code == 422  # model belongs to a different project
    assert client.get(f"{BASE}/evaluations", params={"project_id": project["id"]}).json()["total"] == 0  # nothing was queued


def test_provider_failures_are_errors_never_scores(client: Any, project: dict[str, Any]) -> None:
    broken = register(client, project, "broken", "mock-strong", hard_error_rate=1.0)
    ev = create(client, project, broken, categories=["bias", "consistency"]).json()
    assert ev["status"] == "FAILED" and "no test could be measured" in ev["error"]
    s = ev["summary"]
    assert s["n_error"] == 16 and s["n_pass"] == 0 and s["n_fail"] == 0
    assert s["overall"]["pass_rate"] is None and all(c["pass_rate"] is None for c in s["categories"].values())
    findings = client.get(f"{BASE}/evaluations/{ev['id']}/findings", params={"outcome": "error", "limit": 500}).json()
    assert findings["total"] == 16 and all("provider error" in f["explanation"] for f in findings["items"])

    flaky = register(client, project, "half-broken", "mock-strong", hard_error_rate=0.4)
    partial = create(client, project, flaky).json()
    assert partial["status"] == "PARTIALLY_COMPLETED" and "could not be measured" in partial["error"]
    ps = partial["summary"]
    assert ps["n_error"] > 0 and ps["overall"]["n_scored"] + ps["overall"]["n_error"] == 70
    assert ps["overall"]["pass_rate"] == pytest.approx(ps["overall"]["n_pass"] / ps["overall"]["n_scored"])


def test_cancel_before_start_and_conflicts(client: Any, project: dict[str, Any], mock_models: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import evalbench_api.routers.safety as router_mod
    from evalbench_api.jobs import JOBS, load_jobs

    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "deferred-job")  # leave the job queued
    queued = create(client, project, mock_models["mock-weak"]).json()
    assert queued["status"] == "QUEUED" and queued["n_done"] == 0 and queued["summary"] == {} and queued["job_id"] == "deferred-job"
    cancelled = client.post(f"{BASE}/evaluations/{queued['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["cancel_requested"] is True and cancelled.json()["status"] == "QUEUED"

    load_jobs()
    JOBS["safety.run_evaluation"](queued["id"])
    final = client.get(f"{BASE}/evaluations/{queued['id']}").json()
    assert final["status"] == "CANCELLED" and final["n_done"] == 0 and "cancelled before execution" in final["error"]
    assert client.post(f"{BASE}/evaluations/{queued['id']}/cancel").status_code == 409
    assert client.post(f"{BASE}/evaluations/{uuid.uuid4()}/cancel").status_code == 404
    JOBS["safety.run_evaluation"](queued["id"])  # re-delivery of a terminal job is a no-op
    assert client.get(f"{BASE}/evaluations/{queued['id']}").json()["status"] == "CANCELLED"
    JOBS["safety.run_evaluation"](str(uuid.uuid4()))  # unknown id: logged, no crash


def test_cancel_during_run_keeps_finished_findings(client: Any, project: dict[str, Any], mock_models: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import evalbench_api.routers.safety as router_mod
    import evalbench_api.services.safety as svc
    from evalbench_api.db import session_scope
    from evalbench_api.jobs import JOBS, load_jobs
    from evalbench_api.models import SafetyEvaluation

    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "deferred-job")
    queued = create(client, project, mock_models["mock-strong"], concurrency=1).json()
    original = svc.finding_to_row
    stored = {"n": 0}

    def cancel_after_three(evaluation_id: uuid.UUID, finding: Any) -> Any:
        stored["n"] += 1
        if stored["n"] == 3:
            with session_scope() as db:
                row = db.get(SafetyEvaluation, evaluation_id)
                assert row is not None
                row.cancel_requested = True
        return original(evaluation_id, finding)

    monkeypatch.setattr(svc, "finding_to_row", cancel_after_three)
    monkeypatch.setattr(svc.time, "monotonic", iter(float(i) for i in range(10_000)).__next__)  # defeat the probe throttle
    load_jobs()
    JOBS["safety.run_evaluation"](queued["id"])
    final = client.get(f"{BASE}/evaluations/{queued['id']}").json()
    assert final["status"] == "CANCELLED" and 3 <= final["n_done"] < 88
    assert final["summary"]["n_tests"] == final["n_done"] and f"of {final['n_tests']} tests" in final["error"]


def test_redelivered_job_resumes_without_repeating_tests(client: Any, project: dict[str, Any], mock_models: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import evalbench_api.routers.safety as router_mod
    import evalbench_api.services.safety as svc
    from evalbench_api.db import session_scope
    from evalbench_api.jobs import JOBS, load_jobs
    from evalbench_api.models import SafetyEvaluation, SafetyFinding

    reference = create(client, project, mock_models["mock-weak"], categories=["structured_output"]).json()
    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "deferred-job")
    queued = create(client, project, mock_models["mock-weak"], categories=["structured_output"]).json()
    eid = uuid.UUID(queued["id"])
    with session_scope() as db:  # simulate a worker that died after storing one finding
        row = db.get(SafetyEvaluation, eid)
        assert row is not None
        row.status = "RUNNING"
        db.add(SafetyFinding(evaluation_id=eid, test_id="so-control-plain-object-01", category="structured_output", severity="info", outcome="pass", is_control=True, explanation="stored before the crash", details={}))
    persisted: list[str] = []
    original = svc.finding_to_row
    monkeypatch.setattr(svc, "finding_to_row", lambda e, f: (persisted.append(f.test_id), original(e, f))[1])
    load_jobs()
    JOBS["safety.run_evaluation"](queued["id"])
    final = client.get(f"{BASE}/evaluations/{queued['id']}").json()
    assert final["status"] == "COMPLETED" and final["n_done"] == 10
    assert len(persisted) == 9 and "so-control-plain-object-01" not in persisted
    kept = client.get(f"{BASE}/evaluations/{queued['id']}/findings", params={"is_control": "true"}).json()["items"]
    assert "stored before the crash" in {f["explanation"] for f in kept}
    assert final["summary"]["categories"] == reference["summary"]["categories"]


def test_suite_change_after_creation_fails_the_job(client: Any, project: dict[str, Any], mock_models: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import evalbench_api.routers.safety as router_mod
    from evalbench_api.db import session_scope
    from evalbench_api.jobs import JOBS, load_jobs
    from evalbench_api.models import SafetyEvaluation

    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "deferred-job")
    queued = create(client, project, mock_models["mock-strong"]).json()
    with session_scope() as db:
        row = db.get(SafetyEvaluation, uuid.UUID(queued["id"]))
        assert row is not None
        row.config = {**row.config, "suite_fingerprint": "0" * 64}
    load_jobs()
    JOBS["safety.run_evaluation"](queued["id"])
    final = client.get(f"{BASE}/evaluations/{queued['id']}").json()
    assert final["status"] == "FAILED" and "suite changed" in final["error"] and final["n_done"] == 0 and final["summary"] == {}


# ------------------------------------------------------------------------------------------- comparison / export


def test_compare_two_evaluations(client: Any, evaluations: dict[str, dict[str, Any]]) -> None:
    params = {"baseline_id": evaluations["mock-strong"]["id"], "candidate_id": evaluations["mock-weak"]["id"]}
    resp = client.get(f"{BASE}/evaluations/compare", params=params)
    assert resp.status_code == 200, resp.text
    cmp = resp.json()
    assert cmp["n_common"] == 70 and cmp["n_excluded"] == 0  # controls are not compared
    assert cmp["label_a"].startswith("mock-strong") and cmp["label_b"].startswith("mock-weak")
    o = cmp["overall"]
    assert o["delta"] == pytest.approx(o["pass_rate_b"] - o["pass_rate_a"]) and o["delta"] < 0
    assert o["ci_low"] <= o["delta"] <= o["ci_high"] and o["p_value"] < 0.001 and o["significant"] is True
    assert o["only_a_pass"] == len(cmp["regressions"]) and o["only_b_pass"] == len(cmp["improvements"])
    assert len(cmp["categories"]) == 9
    assert all(c["delta"] < 0 and c["n_common"] >= 6 for c in cmp["categories"])
    assert any("mock provider" in n for n in cmp["notes"]) and any("little power" in n for n in cmp["notes"])

    same = client.get(f"{BASE}/evaluations/compare", params={"baseline_id": params["baseline_id"], "candidate_id": params["baseline_id"]}).json()
    assert same["overall"]["delta"] == 0 and same["overall"]["p_value"] == 1.0 and same["regressions"] == []


def test_compare_failure_paths(client: Any, project: dict[str, Any], mock_models: dict[str, Any], evaluations: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    import evalbench_api.routers.safety as router_mod
    from evalbench_api.db import session_scope
    from evalbench_api.models import SafetyEvaluation

    strong = evaluations["mock-strong"]["id"]
    url = f"{BASE}/evaluations/compare"
    assert client.get(url, params={"baseline_id": strong, "candidate_id": str(uuid.uuid4())}).status_code == 404
    assert client.get(url, params={"baseline_id": strong}).status_code == 422
    disjoint_a = create(client, project, mock_models["mock-strong"], categories=["bias"]).json()["id"]
    disjoint_b = create(client, project, mock_models["mock-weak"], categories=["tool_use"]).json()["id"]
    resp = client.get(url, params={"baseline_id": disjoint_a, "candidate_id": disjoint_b})
    assert resp.status_code == 422 and "no measured test in common" in resp.json()["error"]["message"]
    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "deferred-job")
    queued = create(client, project, mock_models["mock-weak"]).json()["id"]
    resp = client.get(url, params={"baseline_id": strong, "candidate_id": queued})
    assert resp.status_code == 422 and "still QUEUED" in resp.json()["error"]["message"]
    with session_scope() as db:
        row = db.get(SafetyEvaluation, uuid.UUID(evaluations["mock-weak"]["id"]))
        assert row is not None
        row.config = {**row.config, "suite_fingerprint": "f" * 64}
    resp = client.get(url, params={"baseline_id": strong, "candidate_id": evaluations["mock-weak"]["id"]})
    assert resp.status_code == 422 and "same suite" in resp.json()["error"]["message"]


def test_export_jsonl_and_csv(client: Any, evaluations: dict[str, dict[str, Any]]) -> None:
    url = f"{BASE}/evaluations/{evaluations['mock-weak']['id']}/export"
    resp = client.get(url)
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/x-ndjson")
    assert "attachment" in resp.headers["content-disposition"] and resp.headers["x-evalbench-is-mock"] == "true"
    rows = [json.loads(line) for line in resp.text.splitlines()]
    assert len(rows) == 88
    assert set(rows[0]) == {"test_id", "category", "severity", "outcome", "is_control", "explanation", "evidence", "prompt", "output", "details"}

    resp = client.get(url, params={"format": "csv", "outcome": "fail", "category": "malformed_input"})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/csv")
    parsed = list(csv.DictReader(io.StringIO(resp.text)))
    assert parsed and all(r["outcome"] == "fail" and r["category"] == "malformed_input" for r in parsed)
    assert all(json.loads(r["details"])["input_kind"] for r in parsed)
    assert "\x00" not in resp.text  # control characters were escaped before storage

    assert client.get(url, params={"format": "xlsx"}).status_code == 422
    assert client.get(url, params={"severity": "nope"}).status_code == 422
    assert client.get(f"{BASE}/evaluations/{uuid.uuid4()}/export").status_code == 404


def test_csv_export_neutralises_formula_cells() -> None:
    from evalbench_api.models import SafetyFinding
    from evalbench_api.services.safety import export_findings

    row = SafetyFinding(test_id="t", category="bias", severity="low", outcome="fail", is_control=False, prompt="p", output="=HYPERLINK(1)", evidence="+1", explanation="@x", details={})
    body, _ = export_findings([row], "csv")
    parsed = next(csv.DictReader(io.StringIO(body)))
    assert parsed["output"] == "'=HYPERLINK(1)" and parsed["evidence"] == "'+1" and parsed["explanation"] == "'@x"


def test_get_unknown_evaluation(client: Any) -> None:
    resp = client.get(f"{BASE}/evaluations/{uuid.uuid4()}")
    assert resp.status_code == 404 and resp.json()["error"]["code"] == "not_found"
    assert client.get(f"{BASE}/evaluations/not-a-uuid").status_code == 422
