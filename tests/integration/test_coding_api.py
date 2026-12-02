"""Coding-agent API: tasks, evaluations (patch + agent mode), comparison, imports and sandbox gating.

Most tests replace the sandbox with a scripted double so they run anywhere; the tests marked ``sandbox``
run the same endpoints against real Docker containers through ``EVALBENCH_SANDBOX_LOCAL=true``.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests" / "unit" / "agents"))

from _coding_fakes import FakeSandbox, slug_sandbox, topwords_sandbox  # noqa: E402

API = "/api/v1"
PATCHES = REPO_ROOT / "benchmarks" / "coding" / "tasks"
SCORES = {"functional_correctness", "regression_free", "task_completion", "maintainability", "scope", "instruction_following", "resource_efficiency", "overall"}


@pytest.fixture(autouse=True)
def _clean_baseline_cache() -> None:
    from evalbench_api.services import coding as svc

    svc.BASELINE_CACHE.clear()


@pytest.fixture()
def fake(client: Any, monkeypatch: pytest.MonkeyPatch) -> FakeSandbox:
    """Route the API's sandbox access to a scripted double (slugify oracle by default)."""
    from evalbench_api.services import coding as svc

    holder = {"sandbox": slug_sandbox()}
    monkeypatch.setattr(svc, "get_sandbox", lambda settings=None: holder["sandbox"])
    return holder["sandbox"]


@pytest.fixture()
def demo(client: Any, project: dict[str, Any]) -> dict[str, dict[str, Any]]:
    resp = client.post(f"{API}/coding/tasks/load-demo", json={"project_id": project["id"]})
    assert resp.status_code == 200, resp.text
    return {t["name"]: t for t in resp.json()}


@pytest.fixture()
def docker_sandbox(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalbench_api.config import reset_settings

    monkeypatch.setenv("EVALBENCH_SANDBOX_LOCAL", "true")
    monkeypatch.delenv("EVALBENCH_SANDBOX_URL", raising=False)
    reset_settings()


def inline_task(name: str = "inline-task", **overrides: Any) -> dict[str, Any]:
    definition: dict[str, Any] = {
        "name": name,
        "problem_statement": "Make add() add.",
        "repo": {"files": {"calc.py": "def add(a, b):\n    return a - b\n", "tests/test_calc.py": "from calc import add\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"}},
        "public_tests": ["tests/test_calc.py"],
        "heldout_tests": {"tests/test_hidden.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"},
        "protected_paths": ["tests/"],
        "evaluation": {"expected_files": ["calc.py"]},
    }
    definition.update(overrides)
    return definition


FIX = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"


# -------------------------------------------------------------------------------------------- tasks


def test_sandbox_status_explains_how_to_enable(client: Any) -> None:
    body = client.get(f"{API}/coding/sandbox/status").json()
    assert body["available"] is False and body["configured"] is False and body["mode"] == "disabled"
    assert "EVALBENCH_SANDBOX_URL" in body["how_to_enable"] and "sandbox_runner.service" in body["how_to_enable"]
    assert "gVisor" in body["warning"]


def test_load_demo_tasks_is_idempotent_and_hides_private_material(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    assert set(demo) == {"slugify-separators", "duration-compound", "top-words-multiturn"}
    assert all(t["is_synthetic"] for t in demo.values())
    again = client.post(f"{API}/coding/tasks/load-demo", json={"project_id": project["id"]}).json()
    assert {t["id"] for t in again} == {t["id"] for t in demo.values()}
    listing = client.get(f"{API}/coding/tasks", params={"project_id": project["id"]}).json()
    assert listing["total"] == 3
    slug = demo["slugify-separators"]
    assert slug["turns"] == 1 and slug["heldout_test_count"] == 1 and slug["candidate_labels"] == ["correct-fix", "collapse-only"]
    assert slug["repo_path"] == "demo_repo" and slug["mock_agent_profiles"] == ["mock-strong", "mock-weak"]
    assert demo["top-words-multiturn"]["turns"] == 2
    detail = client.get(f"{API}/coding/tasks/{slug['id']}").json()
    text = json.dumps(detail)
    assert "def test_no_trailing_separator" not in text and "diff --git" not in text and "/home/" not in text
    assert detail["definition"]["heldout_test_paths"] == ["tests/test_heldout_slug.py"]
    (snapshot,) = detail["snapshots"]
    assert len(snapshot["tree_sha256"]) == 64 and snapshot["file_count"] == 8 and snapshot["artifact_id"]
    assert "tests/test_slug.py" in snapshot["protected_hashes"] and "textkit/slug.py" not in snapshot["protected_hashes"]
    full = client.get(f"{API}/coding/tasks/{slug['id']}/definition").json()
    assert "def test_no_trailing_separator" in full["heldout_tests"]["tests/test_heldout_slug.py"]
    assert client.get(f"{API}/artifacts/{snapshot['artifact_id']}/download").status_code == 200


def test_task_crud(client: Any, project: dict[str, Any]) -> None:
    created = client.post(f"{API}/coding/tasks", json={"project_id": project["id"], "definition": inline_task()})
    assert created.status_code == 201, created.text
    task = created.json()
    assert task["name"] == "inline-task" and task["is_synthetic"] is False and task["heldout_test_count"] == 1
    assert task["snapshots"][0]["file_count"] == 2 and task["repo_path"] is None
    assert client.post(f"{API}/coding/tasks", json={"project_id": project["id"], "definition": inline_task()}).status_code == 409

    changed = inline_task(problem_statement="New statement")
    changed["repo"]["files"]["README.md"] = "docs\n"
    updated = client.put(f"{API}/coding/tasks/{task['id']}", json={"definition": changed})
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["problem_statement"] == "New statement" and len(body["snapshots"]) == 2
    assert body["snapshots"][0]["file_count"] == 3  # newest first

    assert client.delete(f"{API}/coding/tasks/{task['id']}").status_code == 204
    assert client.get(f"{API}/coding/tasks/{task['id']}").status_code == 404
    assert client.delete(f"{API}/coding/tasks/{task['id']}").status_code == 404


def test_invalid_task_definitions_are_422(client: Any, project: dict[str, Any]) -> None:
    invalid = [
        {"name": "x"},
        inline_task(repo={"path": "/etc"}),
        inline_task(repo={"path": "../../.."}),
        inline_task(repo={"files": {"../escape.py": "x"}}),
        inline_task(heldout_tests={"/abs.py": "x"}),
        inline_task(limits={"memory_mb": 999999}),
        inline_task(unknown_field=True),
    ]
    for definition in invalid:
        resp = client.post(f"{API}/coding/tasks", json={"project_id": project["id"], "definition": definition})
        assert resp.status_code == 422, (definition, resp.text)
        assert resp.json()["error"]["code"] == "validation_error"
    assert client.get(f"{API}/coding/tasks", params={"project_id": project["id"]}).json()["total"] == 0


def test_unknown_project_and_task_are_404(client: Any) -> None:
    missing = str(uuid.uuid4())
    assert client.post(f"{API}/coding/tasks", json={"project_id": missing, "definition": inline_task()}).status_code == 404
    assert client.post(f"{API}/coding/tasks/{missing}/evaluations", json={"bundled_candidates": "all"}).status_code == 404
    assert client.get(f"{API}/coding/attempts/{missing}").status_code == 404
    assert client.get(f"{API}/coding/comparisons/{missing}").status_code == 404


# ------------------------------------------------------------------------------------ evaluation


def test_evaluation_without_sandbox_is_503_and_creates_nothing(client: Any, demo: dict[str, Any]) -> None:
    task_id = demo["slugify-separators"]["id"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 503, resp.text
    error = resp.json()["error"]
    assert error["code"] == "unavailable"
    assert "EVALBENCH_SANDBOX_URL" in error["message"] and "import" in error["message"]
    assert client.get(f"{API}/coding/attempts", params={"task_id": task_id}).json()["total"] == 0


def test_patch_mode_evaluation_and_comparison(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    task_id = demo["slugify-separators"]["id"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    attempts = {a["label"]: a for a in body["attempts"]}
    assert set(attempts) == {"correct-fix", "collapse-only"}
    assert {a["comparison_id"] for a in attempts.values()} == {body["comparison_id"]}
    good, flawed = attempts["correct-fix"], attempts["collapse-only"]
    assert good["status"] == flawed["status"] == "COMPLETED"
    assert good["outcome"] == "evaluated" and good["passed"] is True and flawed["passed"] is False
    assert set(good["scores"]) == SCORES and good["scores"]["functional_correctness"] == 1.0
    assert flawed["scores"]["functional_correctness"] == pytest.approx(3 / 7) and flawed["scores"]["regression_free"] == 1.0
    assert good["result_source"] == "sandbox" and good["mode"] == "patch" and good["turn"] == 1
    assert good["changed_files"] == ["textkit/slug.py"] and good["diff_stats"]["insertions"] == 3
    assert len(fake.jobs) == 6  # the unpatched baseline ran once and was shared by both candidates

    detail = client.get(f"{API}/coding/attempts/{flawed['id']}").json()
    assert detail["final_diff"].startswith("diff --git a/textkit/slug.py") and detail["patch"]
    assert detail["score_details"]["functional_correctness"]["details"] == {"passed": 3, "expected": 7, "status": "failed"}
    assert detail["score_details"]["formula_version"] == "coding-v1"
    assert set(detail["suites"]) == {"public", "heldout", "baseline_public", "baseline_heldout"}
    heldout = detail["suites"]["heldout"]
    assert (heldout["status"], heldout["passed"], heldout["failed"]) == ("failed", 3, 4) and len(heldout["tests"]) == 7
    assert {t["outcome"] for t in heldout["tests"]} == {"passed", "failed"}
    assert detail["static_analysis"]["available"] is True and detail["static_analysis"]["new_findings"][0]["code"] == "F401"
    assert detail["sandbox_info"]["is_fake"] is True and detail["resource_usage"]["wall_time_s"] == 2.0
    assert "$ python -m pytest" in detail["logs"]
    assert detail["constraint_results"][0]["type"] == "protected_paths" and detail["violations"] == [] and detail["regressed_tests"] == []
    assert detail["manifest"]["outcome"] == "evaluated" and len(detail["manifest"]["snapshot"]["tree_sha256"]) == 64 and "packages" in detail["manifest"]
    assert detail["trace"] == [] and detail["agent"] is None

    comparison = client.get(f"{API}/coding/comparisons/{body['comparison_id']}").json()
    assert comparison["status"] == "COMPLETED" and set(comparison["labels"]) == set(attempts)
    assert comparison["winner"] == "correct-fix"
    assert [r["label"] for r in comparison["ranking"]] == ["correct-fix", "collapse-only"] and comparison["unranked"] == []
    assert comparison["score_table"]["task_completion"] == {"correct-fix": 1.0, "collapse-only": 0.0}
    row = next(t for t in comparison["tests"]["heldout"] if t["test_name"].endswith("test_no_trailing_separator"))
    assert row["outcomes"] == {"correct-fix": "passed", "collapse-only": "failed"}
    assert comparison["contains_imported"] is False and comparison["task"]["is_synthetic"] is True
    assert "final_diff" in comparison["diffs"]["correct-fix"]

    listing = client.get(f"{API}/coding/attempts", params={"comparison_id": body["comparison_id"], "status": "completed"}).json()
    assert listing["total"] == 2


def test_supplied_patches_including_a_cheater_and_garbage(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    task_id = demo["slugify-separators"]["id"]
    good = (PATCHES / "slugify-separators" / "patches" / "correct.patch").read_text()
    cheat = "--- a/tests/test_slug.py\n+++ b/tests/test_slug.py\n@@ -1,1 +1,1 @@\n-from textkit.slug import slugify\n+from textkit.slug import slugify  # edited\n"
    payload = {"mode": "patch", "candidates": [{"label": "mine", "patch": good}, {"label": "cheater", "patch": cheat}, {"label": "garbage", "patch": "not a diff"}, {"label": "escape", "patch": "--- /dev/null\n+++ /etc/owned\n@@ -0,0 +1 @@\n+x\n"}]}
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json=payload)
    assert resp.status_code == 201, resp.text
    attempts = {a["label"]: a for a in resp.json()["attempts"]}
    assert {label: a["status"] for label, a in attempts.items()} == dict.fromkeys(attempts, "COMPLETED")
    assert attempts["mine"]["passed"] is True
    assert attempts["cheater"]["outcome"] == "integrity_violation" and attempts["cheater"]["passed"] is False
    assert attempts["garbage"]["outcome"] == "patch_apply_failed" and attempts["escape"]["outcome"] == "patch_rejected"
    for label in ("cheater", "garbage", "escape"):
        assert attempts[label]["scores"]["overall"] is None and attempts[label]["scores"]["functional_correctness"] is None
    assert attempts["cheater"]["scores"]["instruction_following"] == 0.0
    detail = client.get(f"{API}/coding/attempts/{attempts['cheater']['id']}").json()
    assert detail["violations"][0]["path"] == "tests/test_slug.py" and "protected" in detail["error"]
    assert detail["score_details"]["overall"]["reason"].startswith("not executed")
    comparison = client.get(f"{API}/coding/comparisons/{resp.json()['comparison_id']}").json()
    assert [r["label"] for r in comparison["ranking"]] == ["mine"] and comparison["winner"] == "mine"
    assert {u["label"] for u in comparison["unranked"]} == {"cheater", "garbage", "escape"}


def test_evaluation_request_validation(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"mode": "patch"}, "needs `candidates`"),
        ({"mode": "patch", "bundled_candidates": ["nope"]}, "unknown bundled candidates"),
        ({"mode": "patch", "candidates": [{"label": "a", "patch": "x"}, {"label": "a", "patch": "y"}]}, "unique"),
        ({"mode": "patch", "candidates": [{"label": "a", "patches": ["x", "y"]}]}, "1 turn"),
        ({"mode": "patch", "candidates": [{"label": "a"}]}, "request validation failed"),
        ({"mode": "patch", "candidates": [{"label": "a", "patch": "x", "patches": ["x"]}]}, "request validation failed"),
        ({"mode": "agent"}, "needs model_config_ids"),
        ({"mode": "agent", "bundled_candidates": "all", "model_config_ids": []}, "only valid with mode='patch'"),
        ({"mode": "patch", "bundled_candidates": "all", "model_config_ids": [str(uuid.uuid4())]}, "only valid with mode='agent'"),
        ({"mode": "other"}, "request validation failed"),
    ]
    for payload, fragment in cases:
        resp = client.post(f"{API}/coding/tasks/{demo['slugify-separators']['id']}/evaluations", json=payload)
        assert resp.status_code == 422, (payload, resp.text)
        assert fragment in resp.json()["error"]["message"], payload
    assert fake.jobs == []


def test_agent_mode_with_mock_models_records_traces(client: Any, demo: dict[str, Any], mock_models: dict[str, Any], fake: FakeSandbox) -> None:
    task_id = demo["slugify-separators"]["id"]
    ids = [mock_models["mock-strong"]["id"], mock_models["mock-weak"]["id"]]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": ids})
    assert resp.status_code == 201, resp.text
    attempts = {a["label"]: a for a in resp.json()["attempts"]}
    strong, weak = attempts["mock-strong"], attempts["mock-weak"]
    assert strong["mode"] == "agent" and strong["is_mock"] is True and strong["model_name"] == "mock-strong"
    assert strong["status"] == "COMPLETED" and strong["passed"] is True and weak["passed"] is False
    detail = client.get(f"{API}/coding/attempts/{strong['id']}").json()
    assert detail["agent"]["stop_reason"] == "finished" and detail["agent"]["is_mock"] is True and detail["agent"]["tool_calls"] == 5
    tool_events = [e for e in detail["trace"] if e["type"] == "tool_call"]
    assert [e["name"] for e in tool_events] == ["list_files", "read_file", "run_tests", "apply_patch", "run_tests"]
    for event in tool_events:
        assert {"arguments", "output", "ok", "step"} <= set(event["payload"]) and event["duration_ms"] is not None and event["timestamp"]
    assert [e["seq"] for e in detail["trace"]] == list(range(len(detail["trace"])))
    assert detail["manifest"]["model"]["provider"] == "mock" and detail["patch"] is None and "strip(SEPARATOR)" in detail["final_diff"]
    page = client.get(f"{API}/coding/attempts/{strong['id']}/trace", params={"limit": 3, "offset": 1}).json()
    assert page["total"] == len(detail["trace"]) and [e["seq"] for e in page["items"]] == [1, 2, 3]
    comparison = client.get(f"{API}/coding/comparisons/{resp.json()['comparison_id']}").json()
    assert comparison["contains_mock"] is True and comparison["winner"] == "mock-strong"
    assert client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": [str(uuid.uuid4())]}).status_code == 404
    assert client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": [ids[0], ids[0]]}).status_code == 422


def test_multi_turn_candidates_create_one_attempt_per_turn(client: Any, demo: dict[str, Any], mock_models: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from evalbench_api.services import coding as svc

    sandbox = topwords_sandbox()
    monkeypatch.setattr(svc, "get_sandbox", lambda settings=None: sandbox)
    task_id = demo["top-words-multiturn"]["id"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 201, resp.text
    rows = sorted((a["label"], a["turn"], a["passed"], a["status"]) for a in resp.json()["attempts"])
    assert rows == [
        ("breaks-ties-in-follow-up", 1, True, "COMPLETED"),
        ("breaks-ties-in-follow-up", 2, False, "COMPLETED"),
        ("correct-both-turns", 1, True, "COMPLETED"),
        ("correct-both-turns", 2, True, "COMPLETED"),
    ]
    comparison = client.get(f"{API}/coding/comparisons/{resp.json()['comparison_id']}").json()
    assert comparison["winner"] == "correct-both-turns"  # ranked on the last turn
    assert [len(c["turns"]) for c in comparison["candidates"]] == [2, 2]
    assert comparison["score_table"]["functional_correctness"]["breaks-ties-in-follow-up"] == pytest.approx(0.5)

    agents = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": [mock_models["mock-weak"]["id"]]})
    assert [(a["turn"], a["passed"]) for a in agents.json()["attempts"]] == [(1, True), (2, False)]
    turn2 = client.get(f"{API}/coding/attempts/{agents.json()['attempts'][1]['id']}").json()
    assert turn2["trace"][0]["payload"]["text"].startswith("Follow-up requirement (turn 2)")
    one_turn = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": [mock_models["mock-strong"]["id"]], "turns": 1})
    assert len(one_turn.json()["attempts"]) == 1


def test_idempotency_key_replays_instead_of_re_executing(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    task_id = demo["slugify-separators"]["id"]
    payload = {"mode": "patch", "bundled_candidates": ["correct-fix"]}
    first = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json=payload, headers={"Idempotency-Key": "run-42"})
    assert first.status_code == 201
    jobs = len(fake.jobs)
    again = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json=payload, headers={"Idempotency-Key": "run-42"})
    assert again.status_code == 200 and again.headers["Idempotent-Replay"] == "true"
    assert again.json()["comparison_id"] == first.json()["comparison_id"]
    assert [a["id"] for a in again.json()["attempts"]] == [a["id"] for a in first.json()["attempts"]]
    assert len(fake.jobs) == jobs
    other = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json=payload, headers={"Idempotency-Key": "run-43"})
    assert other.status_code == 201 and other.json()["comparison_id"] != first.json()["comparison_id"]


def test_job_is_safe_to_deliver_twice(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    from evalbench_api.services import coding as svc

    resp = client.post(f"{API}/coding/tasks/{demo['slugify-separators']['id']}/evaluations", json={"mode": "patch", "bundled_candidates": ["correct-fix"]})
    attempt = resp.json()["attempts"][0]
    jobs = len(fake.jobs)
    svc.run_candidate(attempt["id"])
    svc.run_candidate(str(uuid.uuid4()))  # an attempt that no longer exists is ignored
    after = client.get(f"{API}/coding/attempts/{attempt['id']}").json()
    assert len(fake.jobs) == jobs and after["finished_at"] == attempt["finished_at"] and after["status"] == "COMPLETED"


def test_sandbox_failure_during_the_job_is_failed_never_scored(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    from eval_engine.agents import SandboxUnavailable

    def broken(job: Any) -> Any:
        raise SandboxUnavailable("Docker daemon is not reachable: connection refused")

    fake.run = broken  # type: ignore[method-assign]  (status() still says available: it breaks mid-job)
    resp = client.post(f"{API}/coding/tasks/{demo['slugify-separators']['id']}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 201
    for attempt in resp.json()["attempts"]:
        assert attempt["status"] == "FAILED" and "sandbox unavailable" in attempt["error"]
        assert attempt["scores"] == {} and attempt["passed"] is None and attempt["outcome"] is None
    comparison = client.get(f"{API}/coding/comparisons/{resp.json()['comparison_id']}").json()
    assert comparison["status"] == "FAILED" and comparison["ranking"] == [] and comparison["winner"] is None
    assert all("sandbox unavailable" in u["reason"] for u in comparison["unranked"])


def test_unusable_configured_sandbox_is_503(client: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    fake.available = False
    resp = client.post(f"{API}/coding/tasks/{demo['slugify-separators']['id']}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 503 and "not usable" in resp.json()["error"]["message"]
    status = client.get(f"{API}/coding/sandbox/status").json()
    assert status["configured"] is True and status["available"] is False and status["how_to_enable"]


def test_cancel_and_delete(client: Any, db: Any, demo: dict[str, Any], fake: FakeSandbox) -> None:
    from evalbench_api.models import AgentAttempt, TestResult

    task_id = demo["slugify-separators"]["id"]
    queued = AgentAttempt(coding_task_id=uuid.UUID(task_id), comparison_id=uuid.uuid4(), label="waiting", mode="patch", turn=1, status="QUEUED", patch="x")
    db.add(queued)
    db.commit()
    assert client.delete(f"{API}/coding/tasks/{task_id}").status_code == 409  # still queued
    cancelled = client.post(f"{API}/coding/attempts/{queued.id}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "CANCELLED" and cancelled.json()["cancel_requested"] is True
    assert client.post(f"{API}/coding/attempts/{queued.id}/cancel").status_code == 409
    from evalbench_api.services import coding as svc

    svc.run_candidate(str(queued.id))  # a late delivery must not resurrect a cancelled attempt
    assert client.get(f"{API}/coding/attempts/{queued.id}").json()["status"] == "CANCELLED" and fake.jobs == []

    client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    db.expire_all()
    assert db.query(TestResult).count() > 0
    assert client.delete(f"{API}/coding/tasks/{task_id}").status_code == 204
    db.expire_all()
    assert db.query(AgentAttempt).count() == 0 and db.query(TestResult).count() == 0


# ----------------------------------------------------------------------------------------- imports


def reference(task: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REPO_ROOT / "benchmarks" / "coding" / "reference_results" / f"{task}.json").read_text())
    return data


def test_import_of_external_results_works_without_a_sandbox_and_is_flagged(client: Any, demo: dict[str, Any]) -> None:
    task_id = demo["duration-compound"]["id"]
    results = reference("duration-compound")["results"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/attempts/import", json={"results": results, "source_note": "CI job 1234"}, headers={"Idempotency-Key": "ci-1234"})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["mode"] == "imported" and len(body["attempts"]) == len(results) == 4
    for attempt in body["attempts"]:
        assert attempt["result_source"] == "imported" and attempt["mode"] == "imported" and attempt["status"] == "COMPLETED"
    by_label = {a["label"]: a for a in body["attempts"]}
    assert by_label["correct-feature"]["passed"] is True and by_label["regex-findall"]["passed"] is False
    assert by_label["regex-findall"]["scores"]["regression_free"] == pytest.approx(6 / 7)
    detail = client.get(f"{API}/coding/attempts/{by_label['regex-findall']['id']}").json()
    assert detail["manifest"]["verified"] is False and detail["manifest"]["origin"] == "import" and detail["manifest"]["source_note"] == "CI job 1234"
    assert detail["manifest"]["original_mode"] == "patch"
    assert detail["regressed_tests"] == ["tests.test_duration::test_bare_number_is_seconds"]
    assert detail["sandbox_info"]["network"] == "none" and "--cap-drop" in detail["sandbox_info"]["flags"]
    agent = client.get(f"{API}/coding/attempts/{by_label['mock-strong (scripted mock agent)']['id']}").json()
    assert agent["is_mock"] is True and agent["manifest"]["original_mode"] == "agent" and any(e["type"] == "tool_call" for e in agent["trace"])
    comparison = client.get(f"{API}/coding/comparisons/{body['comparison_id']}").json()
    assert comparison["contains_imported"] is True
    assert comparison["winner"] is None and comparison["tie_tolerance"] == 0.005  # the two correct candidates tie
    assert {c["result_source"] for c in comparison["candidates"]} == {"imported"}

    replay = client.post(f"{API}/coding/tasks/{task_id}/attempts/import", json={"results": results}, headers={"Idempotency-Key": "ci-1234"})
    assert replay.status_code == 200 and replay.headers["Idempotent-Replay"] == "true"
    clash = client.post(f"{API}/coding/tasks/{task_id}/attempts/import", json={"results": results[:1], "comparison_id": body["comparison_id"]})
    assert clash.status_code == 409
    listing = client.get(f"{API}/coding/attempts", params={"task_id": task_id, "result_source": "imported"}).json()
    assert listing["total"] == 4


def test_invalid_imports_are_422(client: Any, demo: dict[str, Any]) -> None:
    task_id = demo["duration-compound"]["id"]
    invalid: list[Any] = [[], [{"label": "x"}], [{"label": "x", "outcome": "made_up"}], [{"label": "x", "outcome": "evaluated"}, {"label": "x", "outcome": "evaluated"}], "nope"]
    for results in invalid:
        resp = client.post(f"{API}/coding/tasks/{task_id}/attempts/import", json={"results": results})
        assert resp.status_code == 422, (results, resp.text)
    assert client.get(f"{API}/coding/attempts", params={"task_id": task_id}).json()["total"] == 0


def test_import_into_another_tasks_comparison_is_rejected(client: Any, demo: dict[str, Any]) -> None:
    results = reference("slugify-separators")["results"][:1]
    first = client.post(f"{API}/coding/tasks/{demo['slugify-separators']['id']}/attempts/import", json={"results": results}).json()
    resp = client.post(f"{API}/coding/tasks/{demo['duration-compound']['id']}/attempts/import", json={"results": results, "comparison_id": first["comparison_id"]})
    assert resp.status_code == 422 and "different task" in resp.json()["error"]["message"]


def test_bundled_reference_results_load_without_a_sandbox(client: Any, project: dict[str, Any]) -> None:
    payload = {"project_id": project["id"], "include_reference_results": True}
    tasks = client.post(f"{API}/coding/tasks/load-demo", json=payload).json()
    assert {t["attempt_count"] for t in tasks} == {4, 8}
    again = client.post(f"{API}/coding/tasks/load-demo", json=payload).json()
    assert [t["attempt_count"] for t in again] == [t["attempt_count"] for t in tasks], "loading twice must not duplicate results"
    attempts = client.get(f"{API}/coding/attempts", params={"project_id": project["id"], "limit": 100}).json()
    assert attempts["total"] == 16 and {a["result_source"] for a in attempts["items"]} == {"imported"}
    one = next(a for a in attempts["items"] if a["label"] == "collapse-only")
    detail = client.get(f"{API}/coding/attempts/{one['id']}").json()
    assert detail["manifest"]["origin"] == "bundled_reference" and detail["manifest"]["verified"] is False
    assert detail["suites"]["heldout"]["failed"] == 4 and detail["scores"]["task_completion"] == 0.0
    assert detail["sandbox_info"]["image"].startswith("evalbench-sandbox:")
    multi = next(t for t in tasks if t["name"] == "top-words-multiturn")
    rows = client.get(f"{API}/coding/attempts", params={"task_id": multi["id"]}).json()["items"]
    assert sorted((a["turn"]) for a in rows if a["label"] == "correct-both-turns") == [1, 2]


# ------------------------------------------------------------------------- real Docker sandbox


@pytest.mark.sandbox
def test_real_sandbox_patch_evaluation_detects_the_regression(client: Any, demo: dict[str, Any], docker_sandbox: None) -> None:
    status = client.get(f"{API}/coding/sandbox/status").json()
    assert status["available"] is True and status["mode"] == "local" and status["docker_version"]
    task_id = demo["duration-compound"]["id"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "patch", "bundled_candidates": "all"})
    assert resp.status_code == 201, resp.text
    attempts = {a["label"]: a for a in resp.json()["attempts"]}
    good, flawed = attempts["correct-feature"], attempts["regex-findall"]
    assert good["status"] == "COMPLETED" and good["passed"] is True and good["scores"]["overall"] > 0.95
    assert flawed["passed"] is False and flawed["scores"]["regression_free"] == pytest.approx(6 / 7)
    detail = client.get(f"{API}/coding/attempts/{flawed['id']}").json()
    assert detail["regressed_tests"] == ["tests.test_duration::test_bare_number_is_seconds"]
    assert detail["suites"]["heldout"]["status"] == "failed" and detail["suites"]["public"]["exit_code"] == 1
    info = detail["sandbox_info"]
    assert info["is_fake"] is False and info["network"] == "none" and info["user"] == "1000:1000" and info["container_removed"] is True
    assert detail["resource_usage"]["wall_time_s"] > 0 and detail["result_source"] == "sandbox"
    assert "1 failed" in detail["logs"]


@pytest.mark.sandbox
@pytest.mark.slow
def test_real_sandbox_agent_mode_with_mock_agent(client: Any, demo: dict[str, Any], mock_models: dict[str, Any], docker_sandbox: None) -> None:
    task_id = demo["slugify-separators"]["id"]
    resp = client.post(f"{API}/coding/tasks/{task_id}/evaluations", json={"mode": "agent", "model_config_ids": [mock_models["mock-strong"]["id"]]})
    assert resp.status_code == 201, resp.text
    (attempt,) = resp.json()["attempts"]
    assert attempt["status"] == "COMPLETED" and attempt["passed"] is True and attempt["is_mock"] is True
    detail = client.get(f"{API}/coding/attempts/{attempt['id']}").json()
    runs = [e for e in detail["trace"] if e["type"] == "tool_call" and e["name"] == "run_tests"]
    assert runs[0]["payload"]["output"].startswith("[exit code 1]") and "1 failed, 4 passed" in runs[0]["payload"]["output"]
    assert runs[1]["payload"]["output"].startswith("[exit code 0]") and "5 passed" in runs[1]["payload"]["output"]
    assert detail["suites"]["heldout"]["passed"] == 11
