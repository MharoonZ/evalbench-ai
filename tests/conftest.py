"""Shared fixtures.

Integration tests use SQLite by default so the suite runs anywhere in seconds. Set
``EVALBENCH_TEST_DATABASE_URL`` (e.g. ``postgresql+psycopg://evalbench:evalbench@localhost:5432/evalbench_test``)
to run the same tests against PostgreSQL + pgvector, as CI does.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "apps" / "api"))

TEST_DB_URL = os.environ.get("EVALBENCH_TEST_DATABASE_URL", "sqlite://")
os.environ["EVALBENCH_DATABASE_URL"] = TEST_DB_URL
os.environ["EVALBENCH_AUTH_MODE"] = "disabled"
os.environ["EVALBENCH_EXECUTION_MODE"] = "eager"
os.environ["EVALBENCH_ENV"] = "test"
# CLI output must not depend on where the tests run: CI runners advertise colour support, which makes
# Rich split option names such as "--port" into separately styled fragments.
os.environ["NO_COLOR"] = "1"
os.environ["TERM"] = "dumb"
os.environ.pop("FORCE_COLOR", None)
os.environ.pop("GITHUB_ACTIONS", None)
os.environ.setdefault("EVALBENCH_SANDBOX_LOCAL", "false")

API = "/api/v1"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


_DOCKER = None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    global _DOCKER
    for item in items:
        if "sandbox" in item.keywords:
            if _DOCKER is None:
                _DOCKER = docker_available()
            if not _DOCKER:
                item.add_marker(pytest.mark.skip(reason="Docker daemon not available"))
        if "postgres" in item.keywords and not TEST_DB_URL.startswith("postgresql"):
            item.add_marker(pytest.mark.skip(reason="set EVALBENCH_TEST_DATABASE_URL to a PostgreSQL URL"))
        if "redis" in item.keywords and not os.environ.get("EVALBENCH_TEST_REDIS_URL"):
            item.add_marker(pytest.mark.skip(reason="set EVALBENCH_TEST_REDIS_URL"))


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from evalbench_api.config import get_settings, reset_settings

    monkeypatch.setenv("EVALBENCH_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    reset_settings()
    yield get_settings()
    reset_settings()


@pytest.fixture()
def engine(settings: Any) -> Iterator[Any]:
    """A fresh, empty schema for every test."""
    import evalbench_api.models  # noqa: F401
    from evalbench_api import db as dbmod

    eng = dbmod.make_engine(TEST_DB_URL)
    dbmod.set_engine(eng)
    if eng.dialect.name == "postgresql":
        with eng.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
    dbmod.Base.metadata.drop_all(eng)
    dbmod.Base.metadata.create_all(eng)
    yield eng
    dbmod.Base.metadata.drop_all(eng)
    dbmod.set_engine(None)


@pytest.fixture()
def db(engine: Any) -> Iterator[Any]:
    from evalbench_api.db import session_factory

    session = session_factory()()
    yield session
    session.close()


@pytest.fixture()
def client(engine: Any) -> Iterator[Any]:
    from evalbench_api.main import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app()) as c:
        yield c


@pytest.fixture()
def project(client: Any) -> dict[str, Any]:
    resp = client.post(f"{API}/projects", json={"name": "Test Project", "description": "created by tests"})
    assert resp.status_code == 201, resp.text
    return resp.json()


@pytest.fixture()
def mock_models(client: Any, project: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for name in ("mock-strong", "mock-weak", "mock-flaky", "mock-judge"):
        resp = client.post(f"{API}/models", json={"project_id": project["id"], "name": name, "provider": "mock", "model_id": name})
        assert resp.status_code == 201, resp.text
        out[name] = resp.json()
    return out


@pytest.fixture()
def qa_dataset(client: Any, project: dict[str, Any]) -> dict[str, Any]:
    path = REPO_ROOT / "benchmarks" / "llm" / "synthetic_qa.jsonl"
    with path.open("rb") as fh:
        resp = client.post(
            f"{API}/datasets/import",
            data={"project_id": project["id"], "name": "synthetic-qa", "is_synthetic": "true"},
            files={"file": (path.name, fh)},
        )
    assert resp.status_code == 201, resp.text
    return resp.json()
