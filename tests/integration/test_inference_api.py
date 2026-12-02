"""Inference benchmarking API: benchmarks, sweeps, precision experiment, policy and failure paths.

Jobs run eagerly. The "model" target tests register the in-process mock server (ephemeral loopback
port) as an ordinary OpenAI-compatible endpoint, so the full HTTP path is exercised without a network.
"""

from __future__ import annotations

import csv
import io
import json
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from eval_engine.inference import MockLLMServer, MockServerConfig
from tests.conftest import API

FAST_MOCK = {"ttft_ms": 5, "per_token_delay_ms": 1, "max_concurrency": 4}
SMALL_LOAD = {
    "num_requests": 12,
    "concurrency": 4,
    "input_tokens": 20,
    "output_tokens": 4,
    "warmup_requests": 2,
}


def post_benchmark(client: Any, project: dict[str, Any], **body: Any) -> Any:
    payload = {"project_id": project["id"], "target": "mock", "mock": FAST_MOCK, "load": SMALL_LOAD, **body}
    return client.post(f"{API}/inference/benchmarks", json=payload)


@pytest.fixture()
def llm_server() -> Iterator[MockLLMServer]:
    with MockLLMServer(MockServerConfig(ttft_ms=5, per_token_delay_ms=1, max_concurrency=4)) as srv:
        yield srv


def register_endpoint(
    client: Any, project: dict[str, Any], base_url: str, name: str = "local-endpoint", **extra: Any
) -> dict[str, Any]:
    body = {
        "project_id": project["id"],
        "name": name,
        "provider": "openai_compatible",
        "model_id": "served-model",
        "base_url": base_url,
        **extra,
    }
    resp = client.post(f"{API}/models", json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


# ------------------------------------------------------------------------------------- benchmarks
def test_capabilities(client: Any) -> None:
    caps = client.get(f"{API}/inference/capabilities").json()
    assert caps["mock_target"] == {"available": True, "mode": "in_process", "url": None, "is_synthetic": True}
    assert caps["gpu"]["available"] is False and caps["gpu"]["reason"]  # CPU-only host, explicit reason
    assert caps["precision"]["available"] is True
    assert "batch_size" in caps["sweep_parameters"] and "vllm" in caps["supported_providers"]


def test_mock_benchmark_end_to_end(client: Any, project: dict[str, Any]) -> None:
    resp = post_benchmark(client, project, name="demo")
    assert resp.status_code == 201, resp.text
    b = resp.json()
    assert b["status"] == "COMPLETED" and b["kind"] == "benchmark" and b["target"] == "mock"
    assert b["is_mock_target"] is True and b["is_synthetic"] is True and b["error"] is None
    assert b["config"]["load"]["num_requests"] == 12 and b["config"]["mock"]["ttft_ms"] == 5
    s = b["summary"]
    assert (s["attempted"], s["successful"], s["warmup_requests"]) == (12, 12, 2)
    assert s["is_mock_target"] is True and s["error_rate"] == 0.0 and s["timeout_rate"] == 0.0
    assert s["token_count_source"] == "provider" and s["total_output_tokens"] == 48
    for key in ("latency_ms", "ttft_ms", "inter_token_ms"):
        assert s[key]["p50"] <= s[key]["p95"] <= s[key]["p99"] <= s[key]["max"]
    assert s["requests_per_second"] > 0 and s["output_tokens_per_second"] > 0
    assert (
        s["gpu"] == {"available": False, "reason": s["gpu"]["reason"], "devices": []}
        and "pynvml" in s["gpu"]["reason"]
    )
    assert "samples" not in s["server_queue"]
    assert s["cost"]["available"] is False
    assert any("mock LLM server" in n for n in s["notes"])
    # bounded chart series
    series = b["series"]
    assert sum(series["latency_histogram"]["counts"]) == 12
    assert (
        len(series["latency_over_time"]) == 12
        and len(series["requests"]) == 12
        and series["requests_truncated"] is False
    )
    assert series["in_flight"] and {"t_s", "in_flight", "client_queued"} <= set(series["in_flight"][0])
    assert b["manifest"]["inference"]["mock_server"] == "in_process" and "packages" in b["manifest"]

    # detail + list
    detail = client.get(f"{API}/inference/benchmarks/{b['id']}").json()
    assert detail["summary"] == s and detail["series"]["requests_total"] == 12
    page = client.get(
        f"{API}/inference/benchmarks", params={"project_id": project["id"], "kind": "benchmark"}
    ).json()
    assert page["total"] == 1 and page["items"][0]["id"] == b["id"] and "series" not in page["items"][0]
    assert client.get(f"{API}/inference/benchmarks", params={"status": "failed"}).json()["total"] == 0

    # full per-request table as an artifact (warm-up rows included and flagged)
    assert b["requests_download_url"] == f"/api/v1/inference/benchmarks/{b['id']}/requests"
    csv_resp = client.get(b["requests_download_url"])
    assert csv_resp.status_code == 200 and csv_resp.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 14 and sum(r["warmup"] == "True" for r in rows) == 2
    assert all(r["token_source"] == "provider" and r["status"] == "ok" for r in rows)
    jsonl = client.get(b["requests_download_url"], params={"format": "jsonl"})
    lines = [json.loads(line) for line in jsonl.text.splitlines()]
    assert len(lines) == 14 and lines[0]["error"] is None and float(lines[-1]["latency_ms"]) > 0
    assert client.get(b["requests_download_url"], params={"format": "xml"}).status_code == 422

    # finished benchmarks cannot be cancelled; a re-delivered job leaves the result alone
    assert client.post(f"{API}/inference/benchmarks/{b['id']}/cancel").status_code == 409
    from evalbench_api.services.inference import execute_benchmark

    execute_benchmark(b["id"])
    assert client.get(f"{API}/inference/benchmarks/{b['id']}").json()["finished_at"] == detail["finished_at"]

    assert client.delete(f"{API}/inference/benchmarks/{b['id']}").status_code == 204
    assert client.get(f"{API}/inference/benchmarks/{b['id']}").status_code == 404


def test_series_are_bounded(client: Any, project: dict[str, Any]) -> None:
    load = {"num_requests": 700, "concurrency": 64, "input_tokens": 4, "output_tokens": 1, "stream": False}
    b = post_benchmark(
        client, project, load=load, mock={"ttft_ms": 0, "per_token_delay_ms": 0, "max_concurrency": 64}
    ).json()
    assert b["status"] == "COMPLETED" and b["summary"]["ttft_ms"] is None
    assert "non-streaming" in b["summary"]["ttft_unavailable_reason"]
    series = b["series"]
    assert (
        len(series["requests"]) <= 300
        and series["requests_truncated"] is True
        and series["requests_total"] == 700
    )
    assert len(series["latency_over_time"]) <= 500 and len(series["in_flight"]) <= 500
    assert len(client.get(b["requests_download_url"]).text.splitlines()) == 701  # the artifact is complete


def test_injected_failures_give_partial_status(client: Any, project: dict[str, Any]) -> None:
    b = post_benchmark(
        client,
        project,
        mock={**FAST_MOCK, "error_rate": 0.4, "seed": 1},
        load={**SMALL_LOAD, "num_requests": 30},
    ).json()
    assert b["status"] == "PARTIALLY_COMPLETED" and "requests failed" in b["status_reason"]
    s = b["summary"]
    assert 0 < s["errors"] < 30 and s["error_rate"] == pytest.approx(s["errors"] / 30)
    assert s["latency_ms"]["n"] == s["successful"]
    assert any(r["status"] == "error" and r["latency_ms"] is None for r in b["series"]["requests"])


INVALID_REQUESTS: list[tuple[dict[str, Any], str]] = [
    ({"model_config_id": str(uuid.uuid4())}, "must not be set"),
    ({"target": "model"}, "model_config_id is required"),
    ({"load": {"tokenizer_path": "/etc/passwd"}}, "tokenizer_path"),
    ({"load": {"num_requests": 20000, "repetitions": 2}}, "must not exceed"),
    ({"load": {"concurrency": 1000}}, "concurrency"),
    ({"load": {"metrics_url": "http://169.254.169.254/metrics"}}, "metrics_url"),
    ({"load": {"num_requests": 0}}, "validation"),
    ({"load": {"request_rate": -1}}, "validation"),
    ({"mock": {"error_rate": 0.8, "timeout_rate": 0.8}}, "validation"),
    ({"api_key": "sk-raw-key-not-accepted"}, "validation"),
    ({"target": "gpu"}, "validation"),
]


def test_invalid_requests(client: Any, project: dict[str, Any]) -> None:
    # One test for all cases: the per-test database setup dominates the runtime of this module.
    for patch, needle in INVALID_REQUESTS:
        resp = post_benchmark(client, project, **patch)
        assert resp.status_code == 422, (patch, resp.text)
        assert needle in json.dumps(resp.json()), (patch, resp.text)
    assert client.get(f"{API}/inference/benchmarks").json()["total"] == 0  # nothing was queued


def test_unknown_project_and_benchmark(client: Any) -> None:
    resp = client.post(f"{API}/inference/benchmarks", json={"project_id": str(uuid.uuid4())})
    assert resp.status_code == 404
    missing = uuid.uuid4()
    assert client.get(f"{API}/inference/benchmarks/{missing}").status_code == 404
    assert client.get(f"{API}/inference/benchmarks/{missing}/requests").status_code == 404
    assert client.post(f"{API}/inference/benchmarks/{missing}/cancel").status_code == 404
    assert client.get(f"{API}/inference/sweeps/{missing}").status_code == 404


# ----------------------------------------------------------------------------- registered models
def test_registered_openai_compatible_endpoint(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer
) -> None:
    model = register_endpoint(
        client, project, llm_server.base_url, pricing={"input_per_mtok": 1.0, "output_per_mtok": 2.0}
    )
    resp = post_benchmark(client, project, target="model", model_config_id=model["id"], mock={})
    assert resp.status_code == 201, resp.text
    b = resp.json()
    assert b["status"] == "COMPLETED" and b["target"] == "model" and b["model_config_id"] == model["id"]
    assert b["is_mock_target"] is False and b["name"] == "local-endpoint benchmark"
    assert (
        b["config"]["model"]["base_url"].endswith("/v1/chat/completions")
        and b["config"]["model"]["api_key_env"] is None
    )
    s = b["summary"]
    assert s["successful"] == 12 and s["server_queue"]["available"] is True
    assert s["cost"]["available"] is True and s["cost"]["mean_per_successful_request"] == pytest.approx(
        (20 * 1.0 + 4 * 2.0) / 1e6
    )
    assert llm_server.app.outcomes["ok"] == 14


def test_model_target_rejects_non_openai_providers(
    client: Any, project: dict[str, Any], mock_models: dict[str, Any]
) -> None:
    resp = post_benchmark(client, project, target="model", model_config_id=mock_models["mock-strong"]["id"])
    assert resp.status_code == 422
    message = resp.json()["error"]["message"]
    assert "provider 'mock'" in message and "target 'mock'" in message


def test_model_from_another_project_or_archived(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer
) -> None:
    other = client.post(f"{API}/projects", json={"name": "Other"}).json()
    foreign = register_endpoint(client, other, llm_server.base_url)
    assert (
        "different project"
        in post_benchmark(client, project, target="model", model_config_id=foreign["id"]).json()["error"][
            "message"
        ]
    )
    mine = register_endpoint(client, project, llm_server.base_url, name="to-archive")
    assert client.delete(f"{API}/models/{mine['id']}").status_code == 204
    assert (
        "archived"
        in post_benchmark(client, project, target="model", model_config_id=mine["id"]).json()["error"][
            "message"
        ]
    )
    assert (
        post_benchmark(client, project, target="model", model_config_id=str(uuid.uuid4())).status_code == 404
    )


def test_endpoint_policy_is_enforced(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evalbench_api.config import reset_settings

    model = register_endpoint(client, project, llm_server.base_url)
    monkeypatch.setenv("EVALBENCH_ALLOWED_ENDPOINT_HOSTS", '["models.internal.example"]')
    reset_settings()
    try:
        resp = post_benchmark(client, project, target="model", model_config_id=model["id"])
        assert (
            resp.status_code == 422 and "EVALBENCH_ALLOWED_ENDPOINT_HOSTS" in resp.json()["error"]["message"]
        )
        assert llm_server.app.received == 0  # refused before any request left the API
    finally:
        monkeypatch.delenv("EVALBENCH_ALLOWED_ENDPOINT_HOSTS")
        reset_settings()


def test_metrics_url_must_stay_on_the_model_host(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer
) -> None:
    model = register_endpoint(client, project, llm_server.base_url)
    bad = post_benchmark(
        client,
        project,
        target="model",
        model_config_id=model["id"],
        load={**SMALL_LOAD, "metrics_url": "http://internal.example/metrics"},
    )
    assert bad.status_code == 422 and "same host" in bad.json()["error"]["message"]
    ok = post_benchmark(
        client,
        project,
        target="model",
        model_config_id=model["id"],
        load={**SMALL_LOAD, "metrics_url": llm_server.metrics_url},
    )
    assert ok.status_code == 201 and ok.json()["summary"]["server_queue"]["available"] is True


def test_unreachable_endpoint_fails_with_explanation(client: Any, project: dict[str, Any]) -> None:
    model = register_endpoint(client, project, "http://127.0.0.1:9/v1", name="dead")
    b = post_benchmark(
        client,
        project,
        target="model",
        model_config_id=model["id"],
        load={"num_requests": 3, "concurrency": 1, "timeout_s": 2},
    ).json()
    assert b["status"] == "FAILED" and "no request succeeded" in b["error"]
    s = b["summary"]
    assert s["successful"] == 0 and s["error_rate"] == 1.0
    assert (
        s["latency_ms"] is None and s["requests_per_second"] == 0.0 and s["output_tokens_per_second"] is None
    )
    assert s["server_queue"]["available"] is False and s["server_queue"]["reason"]


def test_external_mock_url_from_environment(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALBENCH_MOCK_LLM_URL", f"http://127.0.0.1:{llm_server.port}")  # /v1 is appended
    assert client.get(f"{API}/inference/capabilities").json()["mock_target"]["mode"] == "external"
    b = post_benchmark(client, project).json()
    assert b["status"] == "COMPLETED" and b["is_mock_target"] is True
    assert b["manifest"]["inference"]["mock_server"] == "external"
    assert any("External mock server" in n for n in b["summary"]["notes"])
    assert llm_server.app.outcomes["ok"] == 14
    sweep = client.post(
        f"{API}/inference/sweeps",
        json={"project_id": project["id"], "sweep": {"parameter": "batch_size", "values": [1, 2]}},
    )
    assert sweep.status_code == 422 and "not applicable" in sweep.json()["error"]["message"]


# ----------------------------------------------------------------------------------- cancellation
def _queued_row(db: Any, project: dict[str, Any], mock: dict[str, Any], load: dict[str, Any]) -> uuid.UUID:
    from evalbench_api.models import InferenceBenchmark

    from eval_engine.inference import BenchmarkConfig

    config = BenchmarkConfig.model_validate({"name": "slow", "target": "mock", "mock": mock, "load": load})
    row = InferenceBenchmark(
        id=uuid.uuid4(),
        project_id=uuid.UUID(project["id"]),
        name="slow",
        status="QUEUED",
        is_mock_target=True,
        config={"kind": "benchmark", "config": config.model_dump(mode="json")},
        summary={},
        series={},
    )
    db.add(row)
    db.commit()
    return row.id


def test_cancel_before_start(client: Any, db: Any, project: dict[str, Any]) -> None:
    from evalbench_api.services.inference import execute_benchmark

    row_id = _queued_row(db, project, FAST_MOCK, SMALL_LOAD)
    resp = client.post(f"{API}/inference/benchmarks/{row_id}/cancel")
    assert (
        resp.status_code == 200
        and resp.json()["cancel_requested"] is True
        and resp.json()["status"] == "QUEUED"
    )
    assert client.delete(f"{API}/inference/benchmarks/{row_id}").status_code == 409  # not finished yet
    execute_benchmark(str(row_id))
    b = client.get(f"{API}/inference/benchmarks/{row_id}").json()
    assert b["status"] == "CANCELLED" and "before execution" in b["status_reason"] and b["summary"] == {}


def test_cancel_while_running(client: Any, db: Any, project: dict[str, Any]) -> None:
    from evalbench_api.services.inference import execute_benchmark

    slow_mock = {"ttft_ms": 40, "per_token_delay_ms": 5, "max_concurrency": 2}
    row_id = _queued_row(
        db, project, slow_mock, {"num_requests": 2000, "concurrency": 4, "output_tokens": 10}
    )
    worker = threading.Thread(target=execute_benchmark, args=(str(row_id),))
    started = time.monotonic()
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            current = client.get(f"{API}/inference/benchmarks/{row_id}").json()
            if current["status"] == "RUNNING" and current["progress"]:
                break
            time.sleep(0.1)
        assert current["status"] == "RUNNING" and current["progress"]["total"] == 2000  # live progress
        assert client.post(f"{API}/inference/benchmarks/{row_id}/cancel").status_code == 200
    finally:
        worker.join(timeout=20)
    assert not worker.is_alive() and time.monotonic() - started < 15
    b = client.get(f"{API}/inference/benchmarks/{row_id}").json()
    assert b["status"] == "CANCELLED" and "cancelled after" in b["status_reason"]
    assert 0 < b["summary"]["attempted"] < 2000 and b["summary"]["cancelled"] >= 1
    assert b["requests_artifact_id"] is not None and b["progress"] is None


# ------------------------------------------------------------------------------------------ sweeps
def test_concurrency_sweep_and_comparison_table(client: Any, project: dict[str, Any]) -> None:
    body = {
        "project_id": project["id"],
        "name": "conc",
        "mock": {"ttft_ms": 20, "per_token_delay_ms": 1, "max_concurrency": 2},
        "load": {"num_requests": 12, "output_tokens": 2, "input_tokens": 8},
        "sweep": {"parameter": "concurrency", "values": [1, 2, 6]},
    }
    resp = client.post(f"{API}/inference/sweeps", json=body)
    assert resp.status_code == 201, resp.text
    sweep = resp.json()
    assert (
        sweep["status"] == "COMPLETED"
        and sweep["parameter"] == "concurrency"
        and sweep["is_mock_target"] is True
    )
    assert [i["sweep"]["value"] for i in sweep["items"]] == [1, 2, 6]
    assert {i["group_id"] for i in sweep["items"]} == {sweep["group_id"]} and all(
        i["kind"] == "sweep_point" for i in sweep["items"]
    )
    assert [i["config"]["load"]["concurrency"] for i in sweep["items"]] == [1, 2, 6]
    table = sweep["table"]
    assert [r["value"] for r in table] == [1, 2, 6] and set(sweep["columns"]) <= set(table[0])
    assert all(r["status"] == "COMPLETED" and r["error_rate"] == 0.0 and r["benchmark_id"] for r in table)
    assert table[1]["requests_per_second"] > 1.5 * table[0]["requests_per_second"]  # second worker is used
    assert table[2]["latency_p50_ms"] > 2 * table[1]["latency_p50_ms"]  # beyond the pool: queueing
    assert table[2]["ttft_p50_ms"] > table[1]["ttft_p50_ms"]

    again = client.get(f"{API}/inference/sweeps/{sweep['group_id']}").json()
    assert again["table"] == table
    listed = client.get(f"{API}/inference/benchmarks", params={"group_id": sweep["group_id"]}).json()
    assert listed["total"] == 3
    assert client.get(f"{API}/inference/benchmarks", params={"kind": "benchmark"}).json()["total"] == 0
    assert client.post(f"{API}/inference/sweeps/{sweep['group_id']}/cancel").status_code == 409


def test_batch_size_sweep_only_for_in_process_mock(
    client: Any, project: dict[str, Any], llm_server: MockLLMServer
) -> None:
    base = {
        "project_id": project["id"],
        "mock": {"ttft_ms": 15, "per_token_delay_ms": 0},
        "load": {"num_requests": 8, "concurrency": 8, "output_tokens": 1},
    }
    ok = client.post(
        f"{API}/inference/sweeps", json={**base, "sweep": {"parameter": "batch_size", "values": [1, 8]}}
    ).json()
    assert ok["status"] == "COMPLETED" and any("worker-pool" in n for n in ok["notes"])
    assert [i["config"]["mock"]["max_concurrency"] for i in ok["items"]] == [1, 8]
    assert ok["table"][0]["latency_p95_ms"] > ok["table"][1]["latency_p95_ms"]

    model = register_endpoint(client, project, llm_server.base_url)
    na = client.post(
        f"{API}/inference/sweeps",
        json={
            **base,
            "target": "model",
            "model_config_id": model["id"],
            "sweep": {"parameter": "batch_size", "values": [2]},
        },
    )
    assert (
        na.status_code == 422
        and "cannot be set by a client of a remote endpoint" in na.json()["error"]["message"]
    )


INVALID_SWEEPS: list[dict[str, Any]] = [
    {"parameter": "concurrency", "values": []},
    {"parameter": "concurrency", "values": [2.5]},
    {"parameter": "concurrency", "values": [2, 2]},
    {"parameter": "concurrency", "values": [100000]},
    {"parameter": "concurrency", "values": [300]},
    {"parameter": "request_rate", "values": [-1]},
    {"parameter": "temperature", "values": [1]},
    {"parameter": "input_tokens", "values": list(range(1, 14))},
]


def test_invalid_sweeps(client: Any, project: dict[str, Any]) -> None:
    for sweep in INVALID_SWEEPS:
        resp = client.post(f"{API}/inference/sweeps", json={"project_id": project["id"], "sweep": sweep})
        assert resp.status_code == 422, (sweep, resp.text)
    assert client.get(f"{API}/inference/benchmarks").json()["total"] == 0


def test_sweep_cancellation_marks_remaining_points(client: Any, db: Any, project: dict[str, Any]) -> None:
    from evalbench_api.models import InferenceBenchmark
    from evalbench_api.services.inference import execute_sweep

    from eval_engine.inference import BenchmarkConfig

    group = uuid.uuid4()
    for position, conc in enumerate([1, 2]):
        cfg = BenchmarkConfig.model_validate(
            {"name": f"p{position}", "mock": FAST_MOCK, "load": {**SMALL_LOAD, "concurrency": conc}}
        )
        db.add(InferenceBenchmark(id=uuid.uuid4(), project_id=uuid.UUID(project["id"]), name=cfg.name, status="QUEUED", group_id=group, is_mock_target=True,
                                  config={"kind": "sweep_point", "config": cfg.model_dump(mode="json"), "sweep": {"parameter": "concurrency", "value": conc, "position": position}}, summary={}, series={}))  # fmt: skip
    db.commit()
    queued = client.get(f"{API}/inference/sweeps/{group}").json()
    assert (
        queued["status"] == "QUEUED" and queued["table"][0]["requests_per_second"] is None
    )  # not measured yet: None, not 0
    cancelled = client.post(f"{API}/inference/sweeps/{group}/cancel").json()
    assert all(i["cancel_requested"] for i in cancelled["items"])
    execute_sweep(str(group))
    final = client.get(f"{API}/inference/sweeps/{group}").json()
    assert final["status"] == "CANCELLED" and [r["status"] for r in final["table"]] == [
        "CANCELLED",
        "CANCELLED",
    ]
    assert all(r["latency_p50_ms"] is None for r in final["table"])


# --------------------------------------------------------------------------------------- precision
@pytest.mark.torch
def test_precision_experiment_job(client: Any, project: dict[str, Any]) -> None:
    config = {
        "seed": 1,
        "train_steps": 30,
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 2,
        "seq_len": 32,
        "eval_sequences": 4,
        "timing_iterations": 2,
    }
    resp = client.post(f"{API}/inference/precision", json={"project_id": project["id"], "config": config})
    assert resp.status_code == 201, resp.text
    b = resp.json()
    assert (
        b["kind"] == "precision"
        and b["is_synthetic"] is True
        and b["is_mock_target"] is False
        and b["target"] is None
    )
    assert b["status"] in ("COMPLETED", "PARTIALLY_COMPLETED") and b["requests_download_url"] is None
    report = b["summary"]
    assert report["is_synthetic"] is True and report["device"] == "cpu" and report["untested_paths"]
    variants = {v["name"]: v for v in report["variants"]}
    assert set(variants) == {"float32", "bfloat16", "float16", "int8_dynamic"}
    assert variants["float32"]["status"] == "ok" and variants["float32"]["top1_agreement"] == 1.0
    for v in variants.values():
        if v["status"] == "ok":
            assert v["perplexity"] > 1 and v["parameter_bytes"] > 0 and v["latency_ms_median"] > 0
            assert v["gpu_peak_memory_bytes"] is None and v["gpu_memory_reason"]
        else:
            assert v["reason"] and v["perplexity"] is None and v["latency_ms_median"] is None
    if b["status"] == "PARTIALLY_COMPLETED":
        assert "not executed" in b["status_reason"]
    assert client.get(f"{API}/inference/benchmarks", params={"kind": "precision"}).json()["total"] == 1
    assert client.get(f"{API}/inference/benchmarks/{b['id']}/requests").status_code == 404


@pytest.mark.torch
def test_precision_invalid_and_unavailable(client: Any, project: dict[str, Any]) -> None:
    def post(config: dict[str, Any]) -> Any:
        return client.post(f"{API}/inference/precision", json={"project_id": project["id"], "config": config})

    assert post({"variants": ["float8"]}).status_code == 422
    assert post({"train_steps": -1}).status_code == 422
    assert post({"d_model": 30, "n_heads": 4}).status_code == 422
    gpu = post({"device": "cuda"})  # no GPU in the test environment: explicit 503, not a fake result
    assert gpu.status_code == 503 and "CUDA" in gpu.json()["error"]["message"]
    assert client.get(f"{API}/inference/benchmarks").json()["total"] == 0
