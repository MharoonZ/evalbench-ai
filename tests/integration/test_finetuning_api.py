"""Fine-tuning laboratory API: capabilities, training runs, polling, cancellation, checkpoints.

Jobs run eagerly inside ``dispatch`` in tests, so a created run is already finished when the POST returns.
Most runs fine-tune a tiny base checkpoint that is "pre-trained" once per module and copied into the
artifact directory (the only place, besides the bundled benchmark, the API may read a model from).
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import API

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from eval_engine.fine_tuning import benchmark_dir, default_config, detect_capabilities  # noqa: E402
from eval_engine.fine_tuning.modeling import load_base_model  # noqa: E402

RUNS = f"{API}/finetuning/runs"
FAST = {"max_steps": 12, "eval_steps": 4, "save_steps": 5, "keep_last_k": 2}


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    out = tmp_path_factory.mktemp("api-tiny-base")
    load_base_model(default_config("sft", model={"kind": "tiny", "tiny": {"pretrain_steps": 40}}), "cpu", out)
    torch.set_num_threads(previous)
    return out / "base"


@pytest.fixture()
def base_config(client: Any, tiny_base: Path) -> dict[str, Any]:
    """Config override that fine-tunes the shared base from inside this test's artifact directory."""
    from evalbench_api.config import get_settings

    target = get_settings().artifact_dir / "models" / "tiny-base"
    shutil.copytree(tiny_base, target)
    return {"model": {"kind": "pretrained", "name_or_path": str(target), "local_files_only": True}, "num_threads": 1, "training": dict(FAST), "evaluation": {"n_resamples": 200}}


def _create(client: Any, project: dict[str, Any], method: str = "sft", **body: Any) -> Any:
    return client.post(RUNS, json={"project_id": project["id"], "method": method, **body})


def test_capabilities_report_what_this_deployment_can_run(client: Any) -> None:
    resp = client.get(f"{API}/finetuning/capabilities")
    assert resp.status_code == 200, resp.text
    caps = resp.json()
    local = detect_capabilities()
    assert caps["torch"] is True and caps["cuda"] == local.cuda and caps["bitsandbytes"] == local.bitsandbytes
    assert caps["peft"] == local.peft and caps["trl"] == local.trl and caps["device"] == local.device
    assert set(caps["methods"]) == {"sft", "lora", "qlora", "dpo"} and caps["methods"]["sft"]["runnable"] is True
    qlora = caps["methods"]["qlora"]
    assert qlora["runnable"] == local.methods["qlora"].runnable and qlora["tested_here"] is False
    if not local.cuda:
        assert qlora["runnable"] is False and "cuda" in qlora["missing"] and qlora["reason"]
        assert caps["gpu"] == {"available": False, "devices": [], "reason": caps["gpu"]["reason"]} and caps["gpu"]["reason"]
        assert caps["mixed_precision"]["supported"] is False
    assert "not model quality" in caps["demo"]["disclaimer"]


def test_default_config_is_the_tiny_synthetic_demo(client: Any) -> None:
    resp = client.get(f"{API}/finetuning/default-config", params={"method": "lora"})
    body = resp.json()
    assert resp.status_code == 200 and body["is_synthetic_demo"] is True and body["config"]["method"] == "lora"
    assert body["config"]["model"]["kind"] == "tiny" and body["config"]["data"]["train_path"] is None
    assert body["config"]["output_dir"] == "<artifact_dir>/finetuning/<run id>"
    assert client.get(f"{API}/finetuning/default-config", params={"method": "mlp"}).status_code == 422


def test_sft_run_lifecycle(client: Any, project: dict[str, Any], base_config: dict[str, Any]) -> None:
    from evalbench_api.config import get_settings

    resp = _create(client, project, name="my sft run", config=base_config)
    assert resp.status_code == 201, resp.text
    run_id = resp.json()["id"]
    run = client.get(f"{RUNS}/{run_id}").json()
    assert run["status"] == "COMPLETED" and run["error"] is None and run["name"] == "my sft run" and run["method"] == "sft"
    assert run["executed_on"] == "cpu" and run["hardware"]["device"] == "cpu" and run["hardware"]["cuda_device"] is None
    assert run["started_at"] and run["finished_at"] and run["is_synthetic_demo"] is False

    # the server decides where artifacts go, whatever the request says
    run_dir = get_settings().artifact_dir.resolve() / "finetuning" / run_id
    assert run["config"]["output_dir"] == str(run_dir) and (run_dir / "final" / "model.safetensors").is_file()

    # history series
    assert [h["step"] for h in run["history"]] == list(range(1, 13))
    assert all(h["train_loss"] is not None and h["learning_rate"] is not None for h in run["history"])
    assert [h["step"] for h in run["history"] if h["eval_loss"] is not None] == [4, 8, 12]
    assert run["progress"] == {"stage": "finished", "step": 12, "total_steps": 12, "percent": 100.0, "history_points": 12, "terminal": True}

    # metrics, parameters, evaluation, comparison
    assert run["parameters"]["trainable"] == run["parameters"]["total"] > 200_000
    assert run["metrics"]["train_duration_s"] > 0 and run["metrics"]["memory"]["gpu_peak_memory_mb"] is None
    assert run["metrics"]["mixed_precision"]["applied"] is False
    assert run["base_eval"]["n_examples"] == run["tuned_eval"]["n_examples"] == 60
    assert run["tuned_eval"]["loss"] < run["base_eval"]["loss"]
    loss = next(m for m in run["comparison"]["metrics"] if m["metric"] == "loss")
    assert loss["improved"] is True and loss["ci_high"] < 0 and loss["n_pairs"] == 60
    assert run["summary"]["tuned"]["loss"] == run["tuned_eval"]["loss"] and "loss" in run["summary"]["comparison_summary"]
    assert run["summary"]["contaminated_prompts"] == 0

    # data report and manifest
    assert run["data_report"]["splits"] == {"train": 320, "validation": 40, "test": 60} and run["data_report"]["is_synthetic"] is True
    assert run["data_report"]["template"]["ok"] is True and run["data_report"]["contamination"]["total"] == 0
    manifest = run["manifest"]
    assert manifest["kind"] == "fine_tuning" and manifest["executed_on"] == "cpu" and manifest["cuda_available"] == detect_capabilities().cuda
    assert len(manifest["config_sha256"]) == 64 and len(manifest["data_files"]["train"]["sha256"]) == 64 and manifest["packages"]["torch"]

    # checkpoints: rows mirror what retention left on disk
    checkpoints = client.get(f"{RUNS}/{run_id}/checkpoints").json()
    assert checkpoints == run["checkpoints"] and [c["step"] for c in checkpoints][-1] == 12
    on_disk = sorted(int(p.name.split("-")[1]) for p in (run_dir / "checkpoints").iterdir())
    assert [c["step"] for c in checkpoints] == on_disk
    assert all(c["exists"] and len(c["sha256"]) == 64 and c["size_bytes"] > 0 and Path(c["path"]).is_dir() for c in checkpoints)
    assert sum(c["is_best"] for c in checkpoints) == 1 and checkpoints[-1]["metrics"]["eval_loss"] is not None

    # polling endpoint
    history = client.get(f"{RUNS}/{run_id}/history", params={"after_step": 9}).json()
    assert history["status"] == "COMPLETED" and history["terminal"] is True and history["last_step"] == 12
    assert history["series"]["step"] == [10, 11, 12] and len(history["series"]["train_loss"]) == 3 and len(history["items"]) == 3

    # listing and filters
    listing = client.get(RUNS, params={"project_id": project["id"], "status": "completed", "method": "sft"}).json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == run_id and "history" not in listing["items"][0]
    assert listing["items"][0]["summary"]["last_train_loss"] == run["history"][-1]["train_loss"]
    assert client.get(RUNS, params={"method": "dpo"}).json()["total"] == 0

    # a second delivery of the job must not retrain or alter a finished run
    from evalbench_api.services.finetuning import execute_training_run

    execute_training_run(run_id)
    assert client.get(f"{RUNS}/{run_id}").json()["finished_at"] == run["finished_at"]

    # delete removes rows and local files
    assert client.delete(f"{RUNS}/{run_id}").status_code == 204
    assert client.get(f"{RUNS}/{run_id}").status_code == 404 and not run_dir.exists()
    assert client.get(f"{RUNS}/{run_id}/checkpoints").status_code == 404


@pytest.mark.training
def test_lora_run_reports_adapter_parameters(client: Any, project: dict[str, Any], base_config: dict[str, Any]) -> None:
    pytest.importorskip("peft")
    run = client.get(f"{RUNS}/{_create(client, project, 'lora', config=base_config).json()['id']}").json()
    assert run["status"] == "COMPLETED", run["error"]
    p = run["parameters"]
    assert 0 < p["trainable"] == p["adapter"] < p["base_total"] and p["total"] == p["base_total"] + p["adapter"]
    assert run["metrics"]["lora_base_weights_unchanged"] is True and run["summary"]["trainable_parameters"] == p["trainable"]
    assert run["tuned_eval"]["loss"] < run["base_eval"]["loss"]
    assert Path(run["checkpoints"][-1]["path"], "adapter_model.safetensors").is_file()


def test_dpo_run_reports_preference_metrics(client: Any, project: dict[str, Any], base_config: dict[str, Any]) -> None:
    config = {**base_config, "training": {**FAST, "learning_rate": 0.001}, "dpo": {"backend": "native"}}
    run = client.get(f"{RUNS}/{_create(client, project, 'dpo', config=config).json()['id']}").json()
    assert run["status"] == "COMPLETED", run["error"]
    assert run["metrics"]["dpo"] == {"backend": "native", "reason": "requested explicitly"}
    assert run["base_eval"]["kind"] == "preference" and run["data_report"]["kind"] == "preference"
    assert run["summary"]["tuned"]["preference_accuracy"] > run["summary"]["base"]["preference_accuracy"]
    margin = next(m for m in run["comparison"]["metrics"] if m["metric"] == "preference_margin")
    assert margin["improved"] is True and margin["ci_low"] > 0
    assert run["history"][0]["extra"]["reward_accuracy"] == 0.0 and run["history"][-1]["extra"]["reward_accuracy"] == 1.0


def test_tiny_demo_run_is_labelled_synthetic(client: Any, project: dict[str, Any]) -> None:
    config = {"model": {"tiny": {"pretrain_steps": 20, "n_layer": 1, "n_head": 2, "n_embd": 32}}, "training": {"max_steps": 6, "eval_steps": 3}, "evaluation": {"n_resamples": 200}}
    resp = _create(client, project, config=config)
    assert resp.status_code == 201, resp.text
    run = client.get(f"{RUNS}/{resp.json()['id']}").json()
    assert run["status"] == "COMPLETED", run["error"]
    assert run["is_synthetic_demo"] is True and "not model quality" in run["disclaimer"] and run["name"] == "tiny-synthetic-sft"
    assert run["base_model"] == "tiny-gpt2-synthetic(L1-H2-E32)" and run["metrics"]["model"]["is_synthetic"] is True
    assert run["manifest"]["is_synthetic_demo"] is True and run["data_report"]["is_synthetic"] is True
    assert Path(run["metrics"]["artifacts"]["base_model_dir"], "model.safetensors").is_file()


@pytest.mark.slow
def test_default_request_runs_the_full_tiny_demo(client: Any, project: dict[str, Any]) -> None:
    """No config at all: the complete demonstration, which learns the synthetic task on CPU."""
    resp = _create(client, project)
    assert resp.status_code == 201, resp.text
    run = client.get(f"{RUNS}/{resp.json()['id']}").json()
    assert run["status"] == "COMPLETED" and run["is_synthetic_demo"] is True and run["executed_on"] == "cpu"
    assert run["summary"]["base"]["exact_match"] == 0.0 and run["summary"]["tuned"]["exact_match"] >= 0.9
    assert next(m for m in run["comparison"]["metrics"] if m["metric"] == "exact_match")["improved"] is True


def test_unavailable_methods_and_devices_return_503_with_requirements(client: Any, project: dict[str, Any]) -> None:
    caps = detect_capabilities()
    if caps.methods["qlora"].runnable:
        pytest.skip("QLoRA is runnable on this machine")
    resp = _create(client, project, "qlora")
    assert resp.status_code == 503, resp.text
    error = resp.json()["error"]
    assert error["code"] == "unavailable" and "'qlora' is unavailable" in error["message"]
    assert any("bitsandbytes" in r for r in error["details"]["requirements"]) and any("CUDA" in r for r in error["details"]["requirements"])
    assert set(error["details"]["missing"]) <= {"bitsandbytes", "cuda", "peft"}
    if not caps.cuda:
        resp = _create(client, project, config={"device": "cuda"})
        assert resp.status_code == 503 and resp.json()["error"]["details"]["missing"] == ["cuda"]
    assert client.get(RUNS).json()["total"] == 0, "an unavailable request must not create a run"
    from evalbench_api.config import get_settings

    leftovers = get_settings().artifact_dir / "finetuning"
    assert not leftovers.exists() or not any(leftovers.iterdir())


def test_request_validation(client: Any, project: dict[str, Any], tmp_path: Path) -> None:
    def error(**body: Any) -> dict[str, Any]:
        resp = _create(client, project, **body)
        assert resp.status_code == 422, resp.text
        return resp.json()["error"]

    assert _create(client, project, "mlp").status_code == 422
    details = error(config={"training": {"learning_rat": 1}, "data": {"max_length": 1}})["details"]
    assert {d["field"] for d in details} == {"training.learning_rat", "data.max_length"}
    assert "contradicts" in error(config={"method": "lora"})["message"]
    outside = tmp_path / "secret.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    assert "must point inside" in error(config={"data": {"train_path": str(outside)}})["message"]
    assert "must point inside" in error(config={"data": {"train_path": "/etc/passwd"}})["message"]
    assert "does not exist" in error(config={"data": {"train_path": str(benchmark_dir() / "nope.jsonl")}})["message"]
    assert "must be a Hugging Face Hub id or a directory inside" in error(config={"model": {"kind": "pretrained", "name_or_path": str(tmp_path)}})["message"]
    assert "requires train_records" in error(test_records=[{"prompt": "a", "completion": "b"}])["message"]
    assert "never executes model repository code" in json.dumps(error(config={"model": {"kind": "pretrained", "name_or_path": "a/b", "trust_remote_code": True}}))
    missing_project = client.post(RUNS, json={"project_id": str(uuid.uuid4()), "method": "sft"})
    assert missing_project.status_code == 404
    assert client.get(f"{RUNS}/{uuid.uuid4()}").status_code == 404 and client.post(f"{RUNS}/{uuid.uuid4()}/cancel").status_code == 404
    assert client.get(RUNS).json()["total"] == 0


def _inline_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bench = benchmark_dir()
    train = [json.loads(line) for line in (bench / "instruct_train.jsonl").read_text().splitlines()][:60]
    test = [json.loads(line) for line in (bench / "instruct_test.jsonl").read_text().splitlines()][:12]
    return train + [{**row, "id": f"leak-{i}"} for i, row in enumerate(test[:4])], test


def test_contamination_is_reported_and_can_fail_the_run(client: Any, project: dict[str, Any], base_config: dict[str, Any]) -> None:
    train, test = _inline_records()
    config = {**base_config, "training": {"max_steps": 3, "eval_steps": 3, "save_steps": None}}
    reported = client.get(f"{RUNS}/{_create(client, project, config=config, train_records=train, test_records=test).json()['id']}").json()
    assert reported["status"] == "COMPLETED", reported["error"]
    contamination = reported["data_report"]["contamination"]
    assert contamination["total"] == 4 and contamination["checks"][0]["count"] == 4 and contamination["action"] == "report"
    assert sorted(p[1] for p in contamination["checks"][0]["pairs"]) == ["test-0000", "test-0001", "test-0002", "test-0003"]
    assert reported["summary"]["contaminated_prompts"] == 4 and reported["data_report"]["is_synthetic"] is False
    assert reported["is_synthetic_demo"] is False and Path(reported["config"]["data"]["train_path"]).name == "train.jsonl"

    strict = {**config, "data": {"on_contamination": "fail"}}
    failed = client.get(f"{RUNS}/{_create(client, project, config=strict, train_records=train, test_records=test).json()['id']}").json()
    assert failed["status"] == "FAILED" and failed["error"].startswith("data contamination:") and failed["finished_at"]
    assert failed["data_report"]["contamination"]["total"] == 4 and failed["data_report"]["splits"]["test"] == 12
    assert failed["history"] == [] and failed["tuned_eval"] == {} and failed["checkpoints"] == []

    invalid = client.get(f"{RUNS}/{_create(client, project, config=config, train_records=[{'prompt': 'only a prompt'}]).json()['id']}").json()
    assert invalid["status"] == "FAILED" and "DataValidationError" in invalid["error"] and invalid["metrics"]["errors"]


def test_model_that_cannot_be_loaded_fails_with_an_unavailable_explanation(client: Any, project: dict[str, Any]) -> None:
    config = {"model": {"kind": "pretrained", "name_or_path": "evalbench-tests/not-downloaded", "local_files_only": True}}
    run = client.get(f"{RUNS}/{_create(client, project, config=config).json()['id']}").json()
    assert run["status"] == "FAILED" and run["error"].startswith("unavailable: cannot load base model 'evalbench-tests/not-downloaded'")
    assert run["metrics"]["unavailable"]["missing"] == ["model"] and run["history"] == [] and run["executed_on"] == "cpu"


def _queue_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Create runs without executing them (as if no worker had picked the job up yet)."""
    import evalbench_api.routers.finetuning as router_mod

    monkeypatch.setattr(router_mod, "dispatch", lambda name, *args: "test-not-dispatched")


def test_cancel_queued_run_and_conflicts(client: Any, project: dict[str, Any], base_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from evalbench_api.services.finetuning import execute_training_run

    _queue_only(monkeypatch)
    created = _create(client, project, config=base_config).json()
    assert created["status"] == "QUEUED" and created["progress"]["stage"] == "queued" and created["history"] == []
    assert client.delete(f"{RUNS}/{created['id']}").status_code == 409, "a queued run must be cancelled before it can be deleted"
    cancelled = client.post(f"{RUNS}/{created['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "CANCELLED" and cancelled.json()["cancel_requested"] is True
    assert client.post(f"{RUNS}/{created['id']}/cancel").status_code == 409
    execute_training_run(created["id"])  # a late worker must not start a cancelled run
    after = client.get(f"{RUNS}/{created['id']}").json()
    assert after["status"] == "CANCELLED" and after["history"] == [] and after["started_at"] is None
    assert client.delete(f"{RUNS}/{created['id']}").status_code == 204


def test_history_is_written_incrementally_and_running_runs_can_be_cancelled(
    client: Any, project: dict[str, Any], base_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import evalbench_api.services.finetuning as svc

    _queue_only(monkeypatch)
    run_id = _create(client, project, config=base_config).json()["id"]
    monkeypatch.setattr(svc, "FLUSH_INTERVAL_S", 0.0)
    observed: list[dict[str, Any]] = []
    original = svc._Recorder.log

    def spying_log(self: Any, record: Any) -> None:
        original(self, record)
        if record.step == 6:  # what a client polling the API would see while the job is still training
            observed.append(client.get(f"{RUNS}/{run_id}/history", params={"after_step": 2}).json())
            observed.append(client.get(f"{RUNS}/{run_id}").json())
            assert client.post(f"{RUNS}/{run_id}/cancel").json()["status"] == "RUNNING"

    monkeypatch.setattr(svc._Recorder, "log", spying_log)
    svc.execute_training_run(run_id)

    polled, detail = observed
    assert polled["status"] == "RUNNING" and polled["terminal"] is False and polled["series"]["step"] == [3, 4, 5, 6]
    assert polled["progress"]["total_steps"] == 12 and polled["progress"]["percent"] == 50.0 and polled["progress"]["stage"] == "training_started"
    assert detail["base_eval"]["n_examples"] == 60 and detail["tuned_eval"] == {}, "the base evaluation is visible before training ends"
    assert detail["data_report"]["splits"]["train"] == 320 and detail["hardware"]["device"] == "cpu"
    assert [c["step"] for c in detail["checkpoints"]] == [4, 5], "checkpoints appear as they are written (best at 4, scheduled at 5)"

    final = client.get(f"{RUNS}/{run_id}").json()
    assert final["status"] == "CANCELLED" and final["error"] == "cancelled while training" and final["cancel_requested"] is True
    assert 6 <= final["progress"]["step"] < 12 and final["tuned_eval"] == {} and final["comparison"] is None
    assert final["metrics"]["stop_reason"] == "cancelled" and final["finished_at"]


def test_redelivered_job_resumes_from_the_latest_checkpoint(
    client: Any, project: dict[str, Any], base_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import evalbench_api.services.finetuning as svc

    _queue_only(monkeypatch)
    run_id = _create(client, project, config=base_config).json()["id"]
    original = svc._Recorder.log

    class WorkerLost(BaseException):
        """Stands in for a killed worker: not an Exception, so the job cannot mark the run FAILED."""

    def dying_log(self: Any, record: Any) -> None:
        original(self, record)
        if record.step == 7:
            self.flush()
            raise WorkerLost

    with monkeypatch.context() as patch:
        patch.setattr(svc._Recorder, "log", dying_log)
        with pytest.raises(WorkerLost):
            svc.execute_training_run(run_id)
    crashed = client.get(f"{RUNS}/{run_id}").json()
    assert crashed["status"] == "RUNNING" and crashed["progress"]["step"] == 7 and crashed["finished_at"] is None

    svc.execute_training_run(run_id)  # the broker re-delivers the job
    run = client.get(f"{RUNS}/{run_id}").json()
    assert run["status"] == "COMPLETED", run["error"]
    assert run["metrics"]["resumed_at_step"] == 5 and run["metrics"]["resumed_from"].endswith("checkpoint-5")
    assert [h["step"] for h in run["history"]] == list(range(1, 13)) and run["started_at"] == crashed["started_at"]
    assert run["tuned_eval"]["loss"] < run["base_eval"]["loss"] and [c["step"] for c in run["checkpoints"]][-1] == 12


def test_data_check_endpoint(client: Any) -> None:
    train, test = _inline_records()
    url = f"{API}/finetuning/data/check"
    ok = client.post(url, json={"records": train, "test_records": test}).json()
    assert ok["ok"] is True and ok["report"]["contamination"]["total"] == 4 and ok["report"]["splits"]["test"] == 12
    failing = client.post(url, json={"records": train, "test_records": test, "on_contamination": "fail"}).json()
    assert failing["ok"] is False and "contamination detected" in failing["errors"][0] and failing["report"]["contamination"]["total"] == 4
    bad = client.post(url, json={"records": [{"messages": [{"role": "user", "content": "hi"}]}, {"nope": 1}]}).json()
    assert bad["ok"] is False and len(bad["errors"]) == 2 and bad["report"] is None
    prefs = client.post(url, json={"kind": "preference", "records": [{"prompt": f"p{i}", "chosen": "a", "rejected": "b"} for i in range(10)]}).json()
    assert prefs["ok"] is True and prefs["report"]["kind"] == "preference" and sum(prefs["report"]["splits"].values()) == 10
    assert client.post(url, json={"records": []}).status_code == 422
    assert client.post(url, json={"records": train, "split_ratios": {"train": 0}}).status_code == 422
