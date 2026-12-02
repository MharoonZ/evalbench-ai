"""A real Celery worker process executing an evaluation run through Redis.

Requires ``EVALBENCH_TEST_REDIS_URL``. Uses PostgreSQL when ``EVALBENCH_TEST_DATABASE_URL`` points at one,
otherwise a temporary SQLite file shared between the API process and the worker process.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

API = "/api/v1"
REPO = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.redis, pytest.mark.slow]


@pytest.fixture()
def worker_stack(tmp_path, monkeypatch):
    from evalbench_api import db as dbmod
    from evalbench_api import jobs
    from evalbench_api.config import reset_settings

    redis_url = os.environ["EVALBENCH_TEST_REDIS_URL"]
    db_url = os.environ.get("EVALBENCH_TEST_DATABASE_URL", "")
    if not db_url.startswith("postgresql"):
        db_url = f"sqlite:///{tmp_path / 'worker.sqlite3'}"
    env = {
        "EVALBENCH_DATABASE_URL": db_url,
        "EVALBENCH_REDIS_URL": redis_url,
        "EVALBENCH_EXECUTION_MODE": "celery",
        "EVALBENCH_AUTH_MODE": "disabled",
        "EVALBENCH_ARTIFACT_DIR": str(tmp_path / "artifacts"),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    reset_settings()
    jobs._celery_app = None
    engine = dbmod.make_engine(db_url)
    dbmod.set_engine(engine)
    import evalbench_api.models  # noqa: F401

    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
    dbmod.Base.metadata.drop_all(engine)
    dbmod.Base.metadata.create_all(engine)

    queue = f"evalbench-test-{os.getpid()}"
    jobs.celery_app().conf.task_default_queue = queue
    worker_env = {**os.environ, **env, "PYTHONPATH": f"{REPO}:{REPO / 'apps' / 'api'}"}
    worker = subprocess.Popen(
        [sys.executable, "-m", "celery", "-A", "evalbench_api.worker", "worker", "--loglevel=WARNING", "--concurrency=2", "--pool=threads", "-Q", queue],
        env=worker_env,
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    from fastapi.testclient import TestClient

    from evalbench_api.main import create_app

    try:
        with TestClient(create_app()) as client:
            yield client
    finally:
        worker.send_signal(signal.SIGTERM)
        try:
            worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            worker.kill()
        dbmod.Base.metadata.drop_all(engine)
        dbmod.set_engine(None)
        jobs._celery_app = None
        reset_settings()


def wait_for(client, run_id: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"{API}/runs/{run_id}").json()
        if run["status"] in {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}:
            return run
        time.sleep(0.3)
    raise AssertionError(f"run did not finish in {timeout}s (last status {run['status']})")


def test_run_executes_in_a_separate_worker_process(worker_stack):
    client = worker_stack
    project = client.post(f"{API}/projects", json={"name": "Worker test"}).json()
    models = [client.post(f"{API}/models", json={"project_id": project["id"], "name": n, "provider": "mock", "model_id": n}).json() for n in ("mock-strong", "mock-weak")]
    path = REPO / "benchmarks" / "llm" / "synthetic_qa.jsonl"
    with path.open("rb") as fh:
        dataset = client.post(f"{API}/datasets/import", data={"project_id": project["id"], "name": "qa"}, files={"file": (path.name, fh)}).json()
    task = client.post(f"{API}/tasks", json={"project_id": project["id"], "name": "qa", "scorers": [{"name": "normalized_exact_match"}, {"name": "token_f1"}]}).json()
    created = client.post(
        f"{API}/runs", json={"project_id": project["id"], "task_id": task["id"], "dataset_id": dataset["id"], "model_config_ids": [m["id"] for m in models], "seed": 1}
    ).json()
    assert created["status"] == "QUEUED", "the API only enqueues; execution happens in the worker"
    run = wait_for(client, created["id"])
    assert run["status"] == "COMPLETED" and run["completed_cells"] == 68 and run["attempt"] == 1
    assert client.get(f"{API}/runs/{run['id']}/samples?limit=1").json()["total"] == 68
    assert run["summary"]["models"]["mock-strong"]["pass_rate"] > run["summary"]["models"]["mock-weak"]["pass_rate"]

    # cancellation of a queued/running job is honoured by the worker
    slow = client.post(f"{API}/models", json={"project_id": project["id"], "name": "slow", "provider": "mock", "model_id": "slow", "extra": {"latency_ms": 400}}).json()
    second = client.post(
        f"{API}/runs", json={"project_id": project["id"], "task_id": task["id"], "dataset_id": dataset["id"], "model_config_ids": [slow["id"]], "seed": 1, "concurrency": 1}
    ).json()
    time.sleep(1.5)
    assert client.post(f"{API}/runs/{second['id']}/cancel").status_code == 200
    cancelled = wait_for(client, second["id"])
    assert cancelled["status"] == "CANCELLED" and 0 < cancelled["completed_cells"] <= 34
    done = client.get(f"{API}/runs/{second['id']}/samples?status=completed").json()["total"]
    assert 0 < done < 34, "cells finished before the cancellation are kept"
