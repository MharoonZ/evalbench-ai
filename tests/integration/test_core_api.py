"""API + database: projects, models, datasets, tasks. Runs on SQLite by default and on PostgreSQL in CI."""

from __future__ import annotations

import io
import json

import pytest
from sqlalchemy import select

API = "/api/v1"


def upload(client, project, text: str, filename="data.jsonl", **data):
    return client.post(f"{API}/datasets/import", data={"project_id": project["id"], **data}, files={"file": (filename, io.BytesIO(text.encode()))})


ROWS = "".join(json.dumps({"id": f"s{i}", "input": f"q{i}", "expected_output": str(i), "category": "odd" if i % 2 else "even"}) + "\n" for i in range(10))


def test_health_openapi_and_error_envelope(client):
    assert client.get(f"{API}/health").json()["database"] == "ok"
    spec = client.get(f"{API}/openapi.json").json()
    assert "/api/v1/runs" in spec["paths"] and "/api/v1/datasets/import" in spec["paths"]
    missing = client.get(f"{API}/projects/00000000-0000-0000-0000-000000000000")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    invalid = client.post(f"{API}/projects", json={"name": ""})
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "validation_error" and invalid.json()["error"]["details"][0]["field"] == "name"
    assert client.get(f"{API}/nope").json()["error"]["code"] == "not_found"
    assert "x-request-id" in client.get(f"{API}/health").headers


def test_project_crud_pagination_and_conflict(client):
    for i in range(3):
        assert client.post(f"{API}/projects", json={"name": f"Project {i}"}).status_code == 201
    dup = client.post(f"{API}/projects", json={"name": "project 0"})
    assert dup.status_code == 409 and dup.json()["error"]["code"] == "conflict"
    page = client.get(f"{API}/projects?limit=2&offset=1").json()
    assert (page["total"], page["limit"], page["offset"], len(page["items"])) == (3, 2, 1, 2)
    assert client.get(f"{API}/projects?limit=0").status_code == 422


def test_model_registry_validation_policy_and_no_secret_exposure(client, project, monkeypatch):
    body = {"project_id": project["id"], "name": "gpt", "provider": "openai", "model_id": "gpt-4o", "api_key_env": "OPENAI_API_KEY", "temperature": 0.2}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    created = client.post(f"{API}/models", json=body)
    assert created.status_code == 201
    model = created.json()
    assert model["api_key_present"] is False and model["is_mock"] is False
    assert any(i["field"] == "api_key_env" and i["level"] == "error" for i in model["issues"])
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-THIS-MUST-NEVER-LEAK-0123456789")
    fetched = client.get(f"{API}/models/{model['id']}")
    assert fetched.json()["api_key_present"] is True and "THIS-MUST-NEVER-LEAK" not in fetched.text
    assert "THIS-MUST-NEVER-LEAK" not in client.get(f"{API}/meta/system").text
    assert client.get(f"{API}/meta/system").json()["provider_keys_present"]["OPENAI_API_KEY"] is True

    # arbitrary server environment variables cannot be used as "API keys" (exfiltration guard)
    for env_name in ("EVALBENCH_DATABASE_URL", "AWS_SECRET_ACCESS_KEY", "PATH"):
        r = client.post(f"{API}/models", json={**body, "name": env_name, "api_key_env": env_name, "provider": "openai_compatible", "base_url": "http://attacker.example/v1"})
        assert r.status_code == 422 and "not allowlisted" in r.json()["error"]["message"], env_name
    assert client.post(f"{API}/models", json={**body, "name": "raw", "api_key_env": "sk-abc-123-raw-secret"}).status_code == 422
    assert client.post(f"{API}/models", json={**body, "name": "custom", "api_key_env": "EVALBENCH_PROVIDER_KEY_ACME"}).status_code == 201
    assert client.post(f"{API}/models", json={**body, "name": "x", "provider": "unknown"}).status_code == 422
    assert client.post(f"{API}/models", json={**body, "name": "creds", "provider": "openai_compatible", "base_url": "http://user:pw@host/v1"}).status_code == 422
    assert client.post(f"{API}/models", json=body).status_code == 409

    validation = client.post(f"{API}/models/validate", json={**body, "name": "v", "provider": "anthropic", "model_id": "claude-opus-5-5", "api_key_env": "ANTHROPIC_API_KEY", "seed": 1}).json()
    assert validation["capabilities"]["supports_seed"] is False and any(i["field"] == "seed" for i in validation["issues"])
    providers = client.get(f"{API}/meta/providers").json()
    assert {"openai", "anthropic", "gemini", "ollama", "vllm", "huggingface_local", "openai_compatible", "mock"} <= set(providers["providers"])

    assert client.delete(f"{API}/models/{model['id']}").status_code == 204
    assert all(m["id"] != model["id"] for m in client.get(f"{API}/models?project_id={project['id']}").json()["items"])
    assert client.get(f"{API}/models/{model['id']}").json()["archived"] is True


def test_endpoint_host_allowlist(client, project, monkeypatch):
    from evalbench_api.config import reset_settings

    monkeypatch.setenv("EVALBENCH_ALLOWED_ENDPOINT_HOSTS", '["llm.internal"]')
    reset_settings()
    base = {"project_id": project["id"], "provider": "openai_compatible", "model_id": "m"}
    assert client.post(f"{API}/models", json={**base, "name": "ok", "base_url": "http://llm.internal:8000/v1"}).status_code == 201
    blocked = client.post(f"{API}/models", json={**base, "name": "bad", "base_url": "http://169.254.169.254/latest"})
    assert blocked.status_code == 422 and "EVALBENCH_ALLOWED_ENDPOINT_HOSTS" in blocked.json()["error"]["message"]


def test_mock_model_connection_test(client, mock_models):
    r = client.post(f"{API}/models/{mock_models['mock-strong']['id']}/test", json={}).json()
    assert r["ok"] is True and r["is_mock"] is True and r["usage"]["estimated"] is True and r["latency_ms"] > 0


def test_dataset_import_versioning_and_immutability(client, project, db):
    created = upload(client, project, ROWS, name="nums", is_synthetic="true")
    assert created.status_code == 201
    ds = created.json()
    v1 = ds["versions"][0]
    assert ds["latest_version"] == 1 and v1["sample_count"] == 10 and len(v1["fingerprint"]) == 64 and ds["is_synthetic"] is True
    assert v1["stats"]["categories"] == {"even": 5, "odd": 5}

    # identical content is not a new version
    same = upload(client, project, ROWS, dataset_id=ds["id"])
    assert same.status_code == 409 and "no changes" in same.json()["error"]["message"]
    # same name without dataset_id is a conflict, not a silent overwrite
    assert upload(client, project, ROWS, name="nums").status_code == 409

    edit = client.post(
        f"{API}/datasets/{ds['id']}/versions",
        json={"base_version": 1, "upsert": [{"id": "s0", "input": "q0 edited", "expected_output": "0"}, {"id": "new", "input": "brand new", "expected_output": "x"}], "delete": ["s9"], "changelog": "edit"},
    )
    assert edit.status_code == 201
    v2 = edit.json()
    assert v2["version"] == 2 and v2["sample_count"] == 10 and v2["fingerprint"] != v1["fingerprint"]
    diff = client.get(f"{API}/datasets/{ds['id']}/diff?from_version=1&to_version=2").json()
    assert (diff["added"], diff["removed"], diff["changed"], diff["unchanged"]) == (["new"], ["s9"], ["s0"], 8)

    # version 1 is untouched
    old = client.get(f"{API}/datasets/{ds['id']}/versions/1/samples?limit=100").json()
    assert old["total"] == 10 and old["items"][0]["sample"]["input"] == "q0"
    assert client.get(f"{API}/datasets/{ds['id']}/versions/1").json()["fingerprint"] == v1["fingerprint"]
    assert client.post(f"{API}/datasets/{ds['id']}/versions", json={"base_version": 1, "delete": ["ghost"]}).status_code == 422

    # immutability is enforced below the API as well
    from evalbench_api.models import DatasetSample, DatasetVersion, ImmutableRecordError

    sample = db.scalars(select(DatasetSample)).first()
    sample.input = "tampered"
    with pytest.raises(ImmutableRecordError):
        db.commit()
    db.rollback()
    version = db.scalars(select(DatasetVersion)).first()
    version.fingerprint = "0" * 64
    with pytest.raises(ImmutableRecordError):
        db.commit()
    db.rollback()


def test_dataset_filters_split_and_export_round_trip(client, project):
    ds = upload(client, project, ROWS, name="nums").json()
    base = f"{API}/datasets/{ds['id']}"
    assert client.get(f"{base}/versions/1/samples?category=odd").json()["total"] == 5
    assert client.get(f"{base}/versions/1/samples?q=q7").json()["items"][0]["sample"]["id"] == "s7"
    split = client.post(f"{base}/versions/1/split", json={"ratios": {"train": 0.6, "test": 0.4}, "seed": 3})
    assert split.status_code == 201 and split.json()["stats"]["splits"] == {"train": 6, "test": 4}
    assert split.json()["fingerprint"] == ds["versions"][0]["fingerprint"], "splitting does not change content identity"
    assert client.get(f"{base}/versions/2/samples?split=test").json()["total"] == 4
    assert client.post(f"{base}/versions/1/split", json={"ratios": {"train": -1}}).status_code == 422
    for fmt in ("jsonl", "json", "csv"):
        exported = client.get(f"{base}/versions/1/export?format={fmt}")
        assert exported.status_code == 200 and exported.headers["x-dataset-fingerprint"] == ds["versions"][0]["fingerprint"]
        again = upload(client, project, exported.text, filename=f"copy.{fmt}", name=f"copy-{fmt}")
        assert again.status_code == 201 and again.json()["versions"][0]["fingerprint"] == ds["versions"][0]["fingerprint"], fmt
    assert client.get(f"{base}/versions/1/export?format=xml").status_code == 422
    assert client.get(f"{base}/versions/9").status_code == 404


def test_dataset_validation_and_malformed_uploads(client, project):
    report = client.post(f"{API}/datasets/validate", files={"file": ("d.jsonl", io.BytesIO(ROWS.encode()))}).json()
    assert report["valid"] is True and len(report["fingerprint"]) == 64 and len(report["preview"]) == 5
    dup = ROWS + json.dumps({"id": "s1", "input": "dup id"}) + "\n"
    bad = upload(client, project, dup, name="dup")
    assert bad.status_code == 422 and bad.json()["error"]["details"][0]["code"] == "duplicate_id"
    assert client.post(f"{API}/datasets/validate", files={"file": ("d.jsonl", io.BytesIO(b'{"id": 1\n'))}).json()["valid"] is False
    assert upload(client, project, "{broken", name="x").status_code == 422
    assert upload(client, project, "", name="empty").status_code == 422
    assert upload(client, project, ROWS, filename="data.xlsx", name="x").status_code == 422
    assert client.post(f"{API}/datasets/import", data={"project_id": project["id"]}, files={"file": ("d.jsonl", io.BytesIO(b"\xff\xfe\x00"))}).status_code == 422
    missing_field = upload(client, project, '{"id": "a"}\n', name="nofield")
    assert missing_field.status_code == 422 and missing_field.json()["error"]["details"][0]["row"] == 1
    empty_ds = client.post(f"{API}/datasets", json={"project_id": project["id"], "name": "empty"})
    assert empty_ds.status_code == 201 and empty_ds.json()["latest_version"] == 0


def test_request_size_limit(client, project, monkeypatch):
    from evalbench_api.config import reset_settings

    monkeypatch.setenv("EVALBENCH_MAX_REQUEST_BYTES", "2000")
    reset_settings()
    big = upload(client, project, ROWS * 20, name="big")
    assert big.status_code == 413 and big.json()["error"]["code"] == "payload_too_large"
    assert upload(client, project, ROWS, name="small").status_code == 201


def test_task_versioning_and_validation(client, project, mock_models):
    base = {"project_id": project["id"], "name": "qa", "scorers": [{"name": "exact_match"}]}
    v1 = client.post(f"{API}/tasks", json=base).json()
    v2 = client.post(f"{API}/tasks", json={**base, "scorers": [{"name": "token_f1"}], "prompt_template": "Q: {input}"}).json()
    assert (v1["version"], v2["version"]) == (1, 2) and v1["id"] != v2["id"]
    assert client.get(f"{API}/tasks/{v1['id']}").json()["definition"]["scorers"][0]["name"] == "exact_match", "old versions are preserved"
    assert [t["version"] for t in client.get(f"{API}/tasks/{v2['id']}/versions").json()] == [2, 1]
    listed = client.get(f"{API}/tasks?project_id={project['id']}").json()
    assert listed["total"] == 1 and listed["items"][0]["version"] == 2
    assert client.post(f"{API}/tasks", json={**base, "name": "a", "scorers": [{"name": "nope"}]}).status_code == 422
    assert client.post(f"{API}/tasks", json={**base, "name": "b", "scorers": [{"name": "exact_match", "params": {"typo": 1}}]}).status_code == 422
    assert client.post(f"{API}/tasks", json={**base, "name": "c", "scorers": [{"name": "exact_match"}, {"name": "exact_match"}]}).status_code == 422
    assert client.post(f"{API}/tasks", json={**base, "name": "d", "scorers": [{"name": "exact_match"}, {"name": "exact_match", "alias": "em2"}]}).status_code == 201
    needs_judge = client.post(f"{API}/tasks", json={**base, "name": "e", "scorers": [{"name": "judge_correctness"}]})
    assert needs_judge.status_code == 422 and "judge_model_config_id" in needs_judge.json()["error"]["message"]
    assert client.post(f"{API}/tasks", json={**base, "name": "f", "scorers": [{"name": "judge_correctness"}], "judge_model_config_id": mock_models["mock-judge"]["id"]}).status_code == 201
    assert client.post(f"{API}/tasks", json={**base, "name": "g", "primary_metric": "ghost"}).status_code == 422
    assert len(client.get(f"{API}/meta/scorers").json()) >= 19


def test_api_key_authentication_and_roles(client, project, monkeypatch):
    from evalbench_api.config import reset_settings

    admin = client.post(f"{API}/users", json={"email": "admin@example.com", "display_name": "Admin", "role": "admin"}).json()
    viewer = client.post(f"{API}/users", json={"email": "viewer@example.com", "display_name": "Viewer", "role": "viewer"}).json()
    assert admin["api_key"].startswith("eb_") and admin["api_key_prefix"] == admin["api_key"][:8]
    assert admin["api_key"] not in client.get(f"{API}/users").text, "keys are shown once and stored only as a hash"

    monkeypatch.setenv("EVALBENCH_AUTH_MODE", "api_key")
    reset_settings()
    assert client.get(f"{API}/projects").status_code == 401
    assert client.get(f"{API}/projects", headers={"X-API-Key": "eb_wrong"}).json()["error"]["code"] == "unauthorized"
    assert client.get(f"{API}/health").status_code == 200
    v = {"X-API-Key": viewer["api_key"]}
    assert client.get(f"{API}/projects", headers=v).status_code == 200
    denied = client.post(f"{API}/projects", json={"name": "nope"}, headers=v)
    assert denied.status_code == 403 and denied.json()["error"]["code"] == "forbidden"
    assert client.post(f"{API}/projects", json={"name": "yes"}, headers={"Authorization": f"Bearer {admin['api_key']}"}).status_code == 201
    assert client.get(f"{API}/audit-logs", headers=v).status_code == 403
    logs = client.get(f"{API}/audit-logs", headers={"X-API-Key": admin["api_key"]}).json()
    assert any(entry["action"] == "project.create" for entry in logs["items"])
    assert client.get(f"{API}/me", headers=v).json()["email"] == "viewer@example.com"
    rotated = client.post(f"{API}/users/{viewer['id']}/rotate-key", headers={"X-API-Key": admin["api_key"]}).json()
    assert client.get(f"{API}/projects", headers=v).status_code == 401 and client.get(f"{API}/projects", headers={"X-API-Key": rotated["api_key"]}).status_code == 200
