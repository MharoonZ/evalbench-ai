"""HTTP service + client, exercised with a scripted executor (no Docker)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from eval_engine.agents.sandbox import (
    CommandNotAllowed,
    CommandResult,
    SandboxCommand,
    SandboxError,
    SandboxJob,
    SandboxResult,
    SandboxStatus,
    SandboxUnavailable,
)
from eval_engine.agents.snapshot import files_to_tar
from sandbox_runner import SandboxClient
from sandbox_runner.service import TOKEN_HEADER, ServiceConfigError, create_app

REPO_ROOT = Path(__file__).resolve().parents[3]
TOKEN = "test-token-0123456789"


class Recorder:
    def __init__(self) -> None:
        self.jobs: list[SandboxJob] = []
        self.fail: Exception | None = None

    def status(self) -> SandboxStatus:
        return SandboxStatus(available=True, docker_version="fake", base_image="fake:1", base_image_present=True)

    def run(self, job: SandboxJob) -> SandboxResult:
        if self.fail is not None:
            raise self.fail
        self.jobs.append(job)
        return SandboxResult(job_id=job.job_id, status="completed", commands=[CommandResult(name=c.name, argv=c.argv, exit_code=0, stdout="ok") for c in job.commands])


def make_job(**kw: object) -> SandboxJob:
    return SandboxJob.from_tar(files_to_tar({"m.py": b"print(1)\n"}), [SandboxCommand(name="c", argv=["python", "m.py"])], **kw)  # type: ignore[arg-type]


@pytest.fixture()
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture()
def http(recorder: Recorder) -> TestClient:
    return TestClient(create_app(recorder, token=TOKEN, max_request_bytes=200_000))


def test_app_refuses_to_exist_without_a_token():
    with pytest.raises(ServiceConfigError, match="token"):
        create_app(Recorder())
    assert create_app(Recorder(), allow_unauthenticated=True) is not None


def test_health_is_open_but_reveals_nothing(http: TestClient):
    assert http.get("/health").json() == {"status": "ok"}
    assert http.get("/docs").status_code == 404 and http.get("/openapi.json").status_code == 404


@pytest.mark.parametrize("headers", [{}, {TOKEN_HEADER: "wrong"}, {TOKEN_HEADER: TOKEN + "x"}, {"Authorization": f"Bearer {TOKEN}"}])
def test_endpoints_require_the_shared_token(http: TestClient, recorder: Recorder, headers):
    assert http.get("/v1/status", headers=headers).status_code == 401
    response = http.post("/v1/execute", headers=headers, json=make_job().model_dump(mode="json"))
    assert response.status_code == 401 and response.json()["error"]["code"] == "unauthorized"
    assert recorder.jobs == []


def test_execute_round_trip_through_the_client(http: TestClient, recorder: Recorder):
    client = SandboxClient("http://testserver", TOKEN, client=http)
    status = client.status()
    assert status.available and status.mode == "remote" and status.docker_version == "fake"
    job = make_job(overlay_files={"tests/t.py": "x"}, env={"FLAG": "1"})
    result = client.run(job)
    assert result.job_id == job.job_id and result.commands[0].stdout == "ok"
    assert recorder.jobs[0].model_dump() == job.model_dump()


def test_request_size_limit(http: TestClient, recorder: Recorder):
    big = make_job().model_dump(mode="json")
    big["patch"] = "x" * 300_000
    response = http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN}, json=big)
    assert response.status_code == 413 and response.json()["error"]["code"] == "payload_too_large"
    # chunked upload without a Content-Length header is cut off while streaming
    body = json.dumps(big).encode()
    chunked = http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN, "content-type": "application/json"}, content=(body[i : i + 50_000] for i in range(0, len(body), 50_000)))
    assert chunked.status_code == 413
    assert recorder.jobs == []
    with pytest.raises(SandboxError):
        SandboxClient("http://testserver", TOKEN, client=http).run(make_job(patch="y" * 300_000))


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"commands": []}', json.dumps({"workspace_tar_b64": "", "commands": [{"name": "c", "argv": []}]}).encode()])
def test_malformed_jobs_are_422(http: TestClient, body: bytes):
    response = http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN, "content-type": "application/json"}, content=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_job"


def test_error_mapping_between_service_and_client(http: TestClient, recorder: Recorder):
    client = SandboxClient("http://testserver", TOKEN, client=http)
    recorder.fail = CommandNotAllowed("command 'sh' is not allowlisted")
    with pytest.raises(CommandNotAllowed, match="not allowlisted"):
        client.run(make_job())
    recorder.fail = SandboxError("workspace exceeds the limit")
    with pytest.raises(SandboxError, match="exceeds"):
        client.run(make_job())
    recorder.fail = SandboxUnavailable("Docker daemon is not reachable")
    with pytest.raises(SandboxUnavailable, match="not reachable"):
        client.run(make_job())
    assert http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN}, json=make_job().model_dump(mode="json")).status_code == 503


def test_client_fails_closed_on_bad_token_and_unreachable_service(http: TestClient):
    with pytest.raises(SandboxUnavailable, match="rejected the token"):
        SandboxClient("http://testserver", "wrong", client=http).run(make_job())
    assert SandboxClient("http://testserver", "wrong", client=http).status().available is False
    dead = SandboxClient("http://127.0.0.1:18099", TOKEN, timeout_s=1)  # nothing listens here
    with pytest.raises(SandboxUnavailable, match="unreachable"):
        dead.run(make_job())
    status = dead.status()
    assert status.available is False and status.mode == "remote"
    dead.close()


def test_busy_service_answers_429(recorder: Recorder):
    import threading

    gate, entered = threading.Event(), threading.Event()

    def slow(job: SandboxJob) -> SandboxResult:
        entered.set()
        gate.wait(5)
        return SandboxResult(job_id=job.job_id, status="completed")

    recorder.run = slow  # type: ignore[method-assign]
    http = TestClient(create_app(recorder, token=TOKEN, max_concurrent_jobs=1))
    payload = make_job().model_dump(mode="json")
    first: dict[str, httpx.Response] = {}
    worker = threading.Thread(target=lambda: first.update(r=http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN}, json=payload)))
    worker.start()
    assert entered.wait(5)
    busy = http.post("/v1/execute", headers={TOKEN_HEADER: TOKEN}, json=payload)
    gate.set()
    worker.join(5)
    assert busy.status_code == 429 and first["r"].status_code == 200
    assert busy.json()["error"]["code"] == "busy"


def _service(args: list[str], env_extra: dict[str, str]) -> subprocess.Popen[str]:
    env = {k: v for k, v in os.environ.items() if k != "EVALBENCH_SANDBOX_TOKEN"}
    env.update(env_extra)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.Popen([sys.executable, "-m", "sandbox_runner.service", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_process_refuses_non_loopback_bind_without_token():
    proc = _service(["--host", "0.0.0.0", "--port", "18091"], {})
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 2
    assert "EVALBENCH_SANDBOX_TOKEN" in err and "refusing" in err


def test_process_serves_with_token_on_a_real_port():
    proc = _service(["--host", "127.0.0.1", "--port", "18092"], {"EVALBENCH_SANDBOX_TOKEN": TOKEN, "EVALBENCH_DOCKER_BIN": "/nonexistent/docker"})
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get("http://127.0.0.1:18092/health", timeout=1, trust_env=False).status_code == 200:
                    break
            except httpx.HTTPError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise
                time.sleep(0.2)
        assert httpx.get("http://127.0.0.1:18092/v1/status", timeout=5, trust_env=False).status_code == 401
        client = SandboxClient("http://127.0.0.1:18092", TOKEN)
        status = client.status()
        assert status.available is False and status.mode == "remote" and "not found" in (status.reason or "")
        with pytest.raises(SandboxUnavailable):  # the service has no Docker: it must refuse, not improvise
            client.run(make_job())
        client.close()
    finally:
        proc.terminate()
        proc.wait(timeout=20)
