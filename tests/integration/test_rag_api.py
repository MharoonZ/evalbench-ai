"""RAG laboratory API: documents, indexes, experiments, sweeps and the playground.

Runs on SQLite (NumPy vector search) by default and on PostgreSQL + pgvector (SQL vector search) when
``EVALBENCH_TEST_DATABASE_URL`` points at one.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import API, REPO_ROOT

CORPUS = REPO_ROOT / "benchmarks" / "rag" / "corpus"
DEMO = "kestrel-ridge-demo"


@pytest.fixture()
def demo(client: Any, project: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(f"{API}/rag/demo", json={"project_id": project["id"]})
    assert resp.status_code == 201, resp.text
    return resp.json()


def _experiment(client: Any, project: dict[str, Any], **body: Any) -> Any:
    payload = {"project_id": project["id"], "collection": DEMO, "use_demo_questions": True, **body}
    return client.post(f"{API}/rag/experiments", json=payload)


def _upload(client: Any, project: dict[str, Any], files: list[tuple[str, bytes]], collection: str = "notes", **data: Any) -> Any:
    return client.post(
        f"{API}/rag/documents",
        data={"project_id": project["id"], "collection": collection, **data},
        files=[("files", (name, content)) for name, content in files],
    )


# ------------------------------------------------------------------------------------------ documents


def test_demo_corpus_loads_idempotently_and_is_flagged_synthetic(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    assert demo["is_synthetic"] is True and demo["n_documents"] == 14 and demo["n_created"] == 14
    assert demo["n_questions"] == 25
    assert {d["source_type"] for d in demo["documents"]} == {"md", "txt", "json", "pdf"}
    assert demo["index_job"]["status"] == "COMPLETED" and demo["index_job"]["kind"] == "index"
    assert demo["index_job"]["summary"]["n_chunks"] > 14

    again = client.post(f"{API}/rag/demo", json={"project_id": project["id"], "build_index": False}).json()
    assert again["n_created"] == 0 and again["index_job"] is None

    cols = client.get(f"{API}/rag/collections", params={"project_id": project["id"]}).json()
    assert cols["total"] == 1
    col = cols["items"][0]
    assert col["collection"] == DEMO and col["n_documents"] == 14 and col["is_synthetic"] is True
    assert len(col["indexes"]) == 1 and col["indexes"][0]["complete"] is True
    assert col["indexes"][0]["embedding_model"] == "hashing-v1"
    assert col["indexes"][0]["chunking"]["chunk_size"] == 400


def test_upload_browse_and_delete_documents(client: Any, project: dict[str, Any]) -> None:
    files = [
        ("Alpha Notes.txt", b"Alpha notes\n\nThe alpha reactor runs at 300 kelvin. It was built in 1999."),
        ("beta.md", b"# Beta\n\nThe **beta** lab studies moss."),
        ("records.json", json.dumps([{"id": "rec-a", "title": "A", "text": "Record A text."}, {"id": "rec-b", "text": "Record B text."}]).encode()),
        ("stats.pdf", (CORPUS / "collection-statistics.pdf").read_bytes()),
    ]
    resp = _upload(client, project, files)
    assert resp.status_code == 201, resp.text
    items = resp.json()["items"]
    assert [i["doc_key"] for i in items] == ["alpha-notes", "beta", "rec-a", "rec-b", "stats"]
    assert all(i["state"] == "created" and i["is_synthetic"] is False for i in items)
    assert len(items[0]["content_sha256"]) == 64

    listing = client.get(f"{API}/rag/documents", params={"project_id": project["id"], "collection": "notes"}).json()
    assert listing["total"] == 5
    found = client.get(f"{API}/rag/documents", params={"project_id": project["id"], "q": "moss"}).json()
    assert [d["doc_key"] for d in found["items"]] == ["beta"]
    detail = client.get(f"{API}/rag/documents/{items[1]['id']}").json()
    assert detail["text"] == "# Beta\n\nThe beta lab studies moss." and detail["title"] == "Beta"
    pdf = client.get(f"{API}/rag/documents/{items[4]['id']}").json()
    assert "1,137,400 accessions" in pdf["text"] and pdf["metadata"]["pages"] == 1

    # identical re-upload is a no-op; changed content conflicts unless replace=true
    assert _upload(client, project, files[:1]).json()["items"][0]["state"] == "unchanged"
    changed = [("Alpha Notes.txt", b"Completely new alpha text.")]
    conflict = _upload(client, project, changed)
    assert conflict.status_code == 409 and conflict.json()["error"]["details"]["doc_key"] == "alpha-notes"
    assert _upload(client, project, changed, replace="true").json()["items"][0]["state"] == "replaced"

    assert client.delete(f"{API}/rag/documents/{items[1]['id']}").status_code == 204
    assert client.get(f"{API}/rag/documents/{items[1]['id']}").status_code == 404


def test_upload_rejects_bad_files(client: Any, project: dict[str, Any]) -> None:
    too_big = _upload(client, project, [("big.txt", b"x" * (5 * 1024 * 1024 + 1))])
    assert too_big.status_code == 413 and too_big.json()["error"]["code"] == "payload_too_large"
    assert _upload(client, project, [("virus.exe", b"MZ")]).status_code == 422
    assert _upload(client, project, [("empty.txt", b"")]).status_code == 422
    assert _upload(client, project, [("bad.json", b"{not json")]).status_code == 422
    assert _upload(client, project, [("broken.pdf", b"%PDF-1.4 garbage")]).status_code == 422
    assert _upload(client, project, [("a.txt", b"one"), ("a.md", b"two")]).status_code == 422  # same doc id twice
    assert _upload(client, project, [("ok.txt", b"fine")], collection="bad name!").status_code == 422
    # nothing was stored by the rejected uploads
    assert client.get(f"{API}/rag/documents", params={"project_id": project["id"]}).json()["total"] == 0
    missing_project = client.post(f"{API}/rag/documents", data={"project_id": str(uuid.uuid4()), "collection": "c"}, files=[("files", ("a.txt", b"hello"))])
    assert missing_project.status_code == 404


# -------------------------------------------------------------------------------------------- indexes


def test_index_job_and_chunk_browsing(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    body = {"project_id": project["id"], "collection": DEMO, "chunking": {"strategy": "fixed", "chunk_size": 200, "chunk_overlap": 20}}
    resp = client.post(f"{API}/rag/indexes", json=body)
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["status"] == "COMPLETED" and job["summary"]["complete"] is True
    assert job["summary"]["n_chunks_created"] == job["summary"]["n_chunks"] > 50
    assert "not a neural model" in job["summary"]["embedding_note"]
    digest = job["summary"]["index_config_hash"]

    detail = client.get(f"{API}/rag/indexes/{job['id']}").json()
    assert detail["manifest"]["kind"] == "rag.build_index" and detail["job_id"]

    # building the same index again creates nothing new
    again = client.post(f"{API}/rag/indexes", json=body).json()
    assert again["summary"]["n_chunks_created"] == 0 and again["summary"]["n_chunks"] == job["summary"]["n_chunks"]
    assert client.get(f"{API}/rag/indexes", params={"project_id": project["id"]}).json()["total"] == 3

    predicted = client.get(f"{API}/rag/index-hash", params={"strategy": "fixed", "chunk_size": 200, "chunk_overlap": 20}).json()
    assert predicted["index_config_hash"] == digest

    doc = next(d for d in demo["documents"] if d["doc_key"] == "vault-facilities")
    chunks = client.get(f"{API}/rag/chunks", params={"project_id": project["id"], "document_id": doc["id"], "index_config_hash": digest, "limit": 100}).json()
    assert chunks["total"] >= 5
    text = client.get(f"{API}/rag/documents/{doc['id']}").json()["text"]
    for i, chunk in enumerate(chunks["items"]):
        assert chunk["chunk_index"] == i and chunk["chunk_key"] == f"vault-facilities#{digest}#{i}"
        assert text[chunk["start_char"] : chunk["end_char"]] == chunk["text"]  # provenance offsets are exact
        assert chunk["has_embedding"] is True and chunk["embedding_model"] == "hashing-v1"
    one = client.get(f"{API}/rag/chunks/{chunks['items'][0]['id']}").json()
    assert one["text"] == chunks["items"][0]["text"]
    hits = client.get(f"{API}/rag/chunks", params={"project_id": project["id"], "q": "Brinewater", "index_config_hash": digest}).json()
    assert hits["total"] >= 1 and all(h["doc_key"] == "energy-systems" for h in hits["items"])


def test_index_validation_and_unavailable_embedders(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    base = {"project_id": project["id"], "collection": DEMO}
    assert client.post(f"{API}/rag/indexes", json={**base, "collection": "nope"}).status_code == 422
    assert client.post(f"{API}/rag/indexes", json={**base, "chunking": {"chunk_size": 100, "chunk_overlap": 100}}).status_code == 422
    st = client.post(f"{API}/rag/indexes", json={**base, "embedding": {"kind": "sentence-transformers", "model": "all-MiniLM-L6-v2"}})
    assert st.status_code == 503 and "sentence-transformers" in st.json()["error"]["message"]
    wrong_dim = client.post(f"{API}/rag/indexes", json={**base, "embedding": {"kind": "hashing", "dimensions": 128}})
    assert wrong_dim.status_code == 422
    not_allowed = client.post(f"{API}/rag/indexes", json={**base, "embedding": {"kind": "api", "model": "m", "base_url": "https://e.example/v1", "api_key_env": "HOME"}})
    assert not_allowed.status_code == 422 and "allowlisted" in not_allowed.json()["error"]["message"]
    # an embedding API that cannot be reached fails the *job* with a stored error, not the request
    dead = client.post(f"{API}/rag/indexes", json={**base, "embedding": {"kind": "api", "model": "m", "base_url": "http://127.0.0.1:9/v1", "timeout_s": 2}})
    assert dead.status_code == 202
    assert dead.json()["status"] == "FAILED" and "embedding request failed" in dead.json()["error"]


# ---------------------------------------------------------------------------------------- experiments


def test_experiment_end_to_end(client: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    resp = _experiment(
        client,
        project,
        name="baseline",
        retrieval={"strategy": "hybrid", "top_k": 3},
        generator_model_config_id=mock_models["mock-strong"]["id"],
        judge_model_config_id=mock_models["mock-judge"]["id"],
    )
    assert resp.status_code == 201, resp.text
    created = resp.json()
    assert created["group_id"] is None and len(created["experiments"]) == 1
    exp = created["experiments"][0]
    assert exp["status"] == "COMPLETED", exp
    assert exp["is_mock"] is True and exp["n_questions"] == 25 and exp["kind"] == "experiment"

    detail = client.get(f"{API}/rag/experiments/{exp['id']}").json()
    summary = detail["summary"]
    assert summary["n_questions"] == 25 and summary["n_answerable"] == 22 and summary["n_errors"] == 0
    assert summary["is_mock"] is True and "not a neural model" in summary["embedding_note"]
    expected_engine = "pgvector" if _is_postgres() else "numpy"
    assert expected_engine in summary["dense_search_engine"]
    recall = summary["retrieval"]["recall_at_k"]
    assert recall["n"] == 22 and recall["n_not_measured"] == 3  # unanswerable questions have no retrieval labels
    assert 0.6 < recall["mean"] <= 1.0 and recall["ci_low"] <= recall["mean"] <= recall["ci_high"]
    assert set(summary["generation"]) >= {"answer_correctness", "faithfulness", "citation_correctness", "unsupported_claim_rate", "judge_faithfulness"}
    assert summary["generation"]["judge_faithfulness"]["kind"] == "model_based"
    assert summary["generation"]["unsupported_claim_rate"]["higher_is_better"] is False
    assert sum(summary["failure_stages"].values()) == 25
    assert summary["failure_stages"]["none"] == summary["n_correct"] and 0.4 < summary["accuracy"] < 1.0
    assert detail["manifest"]["kind"] == "rag.run_experiment" and len(detail["manifest"]["corpus"]["sha256"]) == 64
    assert detail["config"]["generator"]["model_id"] == "mock-strong"

    results = client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"limit": 100}).json()
    assert results["total"] == 25
    by_key = {r["question_key"]: r for r in results["items"]}
    q1 = by_key["q01"]
    assert q1["correct"] is True and q1["failure_stage"] == "none" and "14 March 1994" in q1["answer"]
    assert q1["relevance_level"] == "chunk" and q1["retrieval_metrics"]["hit_rate"] == 1.0
    assert [r["rank"] for r in q1["retrievals"]] == [1, 2, 3]
    top = next(r for r in q1["retrievals"] if r["is_relevant"])  # the chunk holding the evidence passage
    assert top["doc_key"] == "founding-charter" and top["in_context"] is True
    assert top["retriever"] == "hybrid" and {"bm25", "dense", "rrf"} <= set(top["scores"]) and top["chunk_id"]
    assert "founded on 14 March 1994" in top["text_preview"]
    assert q1["citations"][0]["valid"] is True and q1["citations"][0]["doc_key"] == "founding-charter"
    assert q1["generation_metrics"]["answer_correctness"]["value"] == 1.0
    assert q1["generation_metrics"]["judge_answer_correctness"]["kind"] == "model_based"
    assert client.get(f"{API}/rag/chunks/{top['chunk_id']}").json()["chunk_key"] == top["chunk_key"]

    unanswerable = by_key["q24"]
    assert unanswerable["answerable"] is False and unanswerable["retrieval_metrics"]["recall_at_k"] is None
    assert unanswerable["retrievals"][0]["is_relevant"] is None
    assert unanswerable["generation_metrics"]["judge_answer_correctness"]["status"] == "MISSING_DATA"

    # every wrong answer carries a stage and a diagnosis
    wrong = [r for r in results["items"] if r["correct"] is False]
    assert wrong and all(r["failure_stage"] in ("retrieval", "context", "generation") and r["diagnosis"] for r in wrong)
    for stage in ("none", "retrieval", "context", "generation"):
        filtered = client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"failure_stage": stage, "limit": 100}).json()
        assert filtered["total"] == summary["failure_stages"][stage]
    single = client.get(f"{API}/rag/experiments/{exp['id']}/results/q01").json()
    assert single["id"] == q1["id"]
    assert client.get(f"{API}/rag/experiments/{exp['id']}/results/nope").status_code == 404

    listed = client.get(f"{API}/rag/experiments", params={"project_id": project["id"]}).json()
    assert listed["total"] == 1 and listed["items"][0]["id"] == exp["id"]  # index jobs are not experiments
    assert client.post(f"{API}/rag/experiments/{exp['id']}/cancel").status_code == 409
    assert client.post(f"{API}/rag/experiments/{exp['id']}/retry").status_code == 409
    assert client.delete(f"{API}/rag/experiments/{exp['id']}").status_code == 204
    assert client.get(f"{API}/rag/experiments/{exp['id']}").status_code == 404


def _is_postgres() -> bool:
    from evalbench_api.db import get_engine

    return get_engine().dialect.name == "postgresql"


def test_context_budget_produces_context_failures(client: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    """With a budget that fits a single small chunk, evidence retrieved at rank >= 2 is cut."""
    resp = _experiment(
        client,
        project,
        chunking={"strategy": "fixed", "chunk_size": 150, "chunk_overlap": 75},
        retrieval={"strategy": "dense", "top_k": 5},
        context={"max_chars": 160},
        generator_model_config_id=mock_models["mock-strong"]["id"],
    )
    exp = resp.json()["experiments"][0]
    assert exp["status"] == "COMPLETED", exp
    stages = exp["summary"]["failure_stages"]
    assert stages["context"] >= 1 and stages["retrieval"] >= 1
    rows = client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"failure_stage": "context", "limit": 100}).json()["items"]
    for row in rows:
        assert len(row["context"]["chunk_ids"]) == 1 and len(row["context"]["dropped_chunk_ids"]) == 4
        relevant = [r for r in row["retrievals"] if r["is_relevant"]]
        assert relevant and not any(r["in_context"] for r in relevant)
        assert "cut by the context budget" in row["diagnosis"]


def test_retrieval_only_experiment_with_inline_questions(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    questions = [
        {"id": "a", "question": "Which creek powers the micro-hydro plant?", "expected_answer": "Brinewater Creek", "relevant_doc_ids": ["energy-systems"]},
        {"id": "b", "question": "What is the capital of France?", "answerable": False},
    ]
    resp = client.post(f"{API}/rag/experiments", json={"project_id": project["id"], "collection": DEMO, "questions": questions, "retrieval": {"strategy": "bm25", "top_k": 2}})
    assert resp.status_code == 201, resp.text
    exp = resp.json()["experiments"][0]
    assert exp["status"] == "COMPLETED" and exp["is_mock"] is False
    assert exp["summary"]["generation"] == {} and exp["summary"]["accuracy"] is None
    assert exp["summary"]["retrieval"]["hit_rate"] == {"metric": "hit_rate", "kind": "deterministic", "higher_is_better": True, "mean": 1.0, "ci_low": 1.0, "ci_high": 1.0, "n": 1, "n_not_measured": 1}
    rows = client.get(f"{API}/rag/experiments/{exp['id']}/results").json()["items"]
    a = next(r for r in rows if r["question_key"] == "a")
    assert a["answer"] is None and a["failure_stage"] is None and a["relevance_level"] == "document"
    assert a["retrievals"][0]["retriever"] == "bm25" and a["retrievals"][0]["doc_key"] == "energy-systems"
    assert "retrieval-only" in a["diagnosis"]


def test_experiment_validation(client: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    assert _experiment(client, project, collection="missing").status_code == 422
    assert client.post(f"{API}/rag/experiments", json={"project_id": project["id"], "collection": DEMO}).status_code == 422  # no questions
    bad_label = [{"id": "x", "question": "q?", "expected_answer": "a", "relevant_doc_ids": ["no-such-doc"]}]
    resp = client.post(f"{API}/rag/experiments", json={"project_id": project["id"], "collection": DEMO, "questions": bad_label})
    assert resp.status_code == 422 and "no-such-doc" in json.dumps(resp.json()["error"]["details"])
    dupes = [{"id": "x", "question": "q?"}, {"id": "x", "question": "r?"}]
    assert client.post(f"{API}/rag/experiments", json={"project_id": project["id"], "collection": DEMO, "questions": dupes}).status_code == 422
    assert _experiment(client, project, judge_model_config_id=mock_models["mock-judge"]["id"]).status_code == 422  # judge without generator
    assert _experiment(client, project, generator_model_config_id=str(uuid.uuid4())).status_code == 404
    assert _experiment(client, project, retrieval={"top_k": 0}).status_code == 422
    rerank = _experiment(client, project, retrieval={"reranker": "cross-encoder"})
    assert rerank.status_code == 503 and "sentence-transformers" in rerank.json()["error"]["message"]
    assert _experiment(client, project, sweep={"chunking.chunk_size": [100], "chunking.chunk_overlap": [100]}).status_code == 422
    assert _experiment(client, project, sweep={"retrieval.top_k": list(range(1, 70))}).status_code == 422  # too many configs
    assert _experiment(client, project, sweep={"generator.api_key_env": ["HOME"]}).status_code == 422
    assert _experiment(client, project, sweep={"nonsense.path": [1]}).status_code == 422
    assert client.get(f"{API}/rag/experiments", params={"project_id": project["id"]}).json()["total"] == 0


def test_generation_errors_are_not_scored_as_zero(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    """A generator that always fails yields a FAILED experiment whose metrics are unmeasured, not 0."""
    model = client.post(
        f"{API}/models",
        json={"project_id": project["id"], "name": "always-down", "provider": "mock", "model_id": "mock-down", "extra": {"hard_error_rate": 1.0}, "retry": {"max_retries": 0}},
    )
    assert model.status_code == 201, model.text
    exp = _experiment(client, project, generator_model_config_id=model.json()["id"], retrieval={"top_k": 2}).json()["experiments"][0]
    assert exp["status"] == "FAILED" and "all 25 questions failed" in exp["error"]
    summary = exp["summary"]
    assert summary["n_errors"] == 25 and summary["accuracy"] is None and summary["failure_stages"]["error"] == 25
    correctness = summary["generation"]["answer_correctness"]
    assert correctness["mean"] is None and correctness["n"] == 0 and correctness["n_not_measured"] == 25
    assert summary["retrieval"]["recall_at_k"]["n"] == 22  # retrieval was still measured
    rows = client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"has_error": True, "limit": 100}).json()
    assert rows["total"] == 25 and rows["items"][0]["answer"] is None and "generation failed" in rows["items"][0]["error"]
    assert rows["items"][0]["failure_stage"] is None and rows["items"][0]["retrievals"]


def test_partial_failure_and_retry_keeps_finished_questions(client: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    model = client.post(
        f"{API}/models",
        json={"project_id": project["id"], "name": "half-down", "provider": "mock", "model_id": "mock-strong", "extra": {"hard_error_rate": 0.4}, "retry": {"max_retries": 0}},
    ).json()
    exp = _experiment(client, project, generator_model_config_id=model["id"], retrieval={"top_k": 2}).json()["experiments"][0]
    assert exp["status"] == "PARTIALLY_COMPLETED"
    n_err = exp["summary"]["n_errors"]
    assert 0 < n_err < 25 and exp["summary"]["generation"]["answer_correctness"]["n"] == 25 - n_err
    before = {r["question_key"]: r["id"] for r in client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"has_error": False, "limit": 100}).json()["items"]}

    # the mock fails deterministically, so a retry reproduces the same errors - but must not redo finished work
    retried = client.post(f"{API}/rag/experiments/{exp['id']}/retry")
    assert retried.status_code == 200, retried.text
    assert retried.json()["status"] == "PARTIALLY_COMPLETED" and retried.json()["summary"]["n_errors"] == n_err
    after = {r["question_key"]: r["id"] for r in client.get(f"{API}/rag/experiments/{exp['id']}/results", params={"has_error": False, "limit": 100}).json()["items"]}
    assert after == before


def test_job_is_safe_to_deliver_twice_and_honours_cancellation(client: Any, db: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    from evalbench_api.models import RagExperiment, RagQueryResult
    from evalbench_api.services.rag import execute_experiment

    exp = _experiment(client, project, generator_model_config_id=mock_models["mock-weak"]["id"]).json()["experiments"][0]
    ids_before = sorted(str(i) for i in db.scalars(RagQueryResult.__table__.select().with_only_columns(RagQueryResult.id).where(RagQueryResult.experiment_id == uuid.UUID(exp["id"]))))
    execute_experiment(exp["id"])  # second delivery of a finished job: no-op
    db.expire_all()
    ids_after = sorted(str(i) for i in db.scalars(RagQueryResult.__table__.select().with_only_columns(RagQueryResult.id).where(RagQueryResult.experiment_id == uuid.UUID(exp["id"]))))
    assert ids_after == ids_before and len(ids_after) == 25
    execute_experiment(str(uuid.uuid4()))  # unknown id: ignored

    # a job whose cancellation was requested before it started ends CANCELLED without results
    row = db.get(RagExperiment, uuid.UUID(exp["id"]))
    clone = RagExperiment(project_id=row.project_id, name="to-cancel", collection=row.collection, status="QUEUED", cancel_requested=True, config=row.config)
    db.add(clone)
    db.commit()
    execute_experiment(str(clone.id))
    out = client.get(f"{API}/rag/experiments/{clone.id}").json()
    assert out["status"] == "CANCELLED" and out["summary"] == {}
    assert client.get(f"{API}/rag/experiments/{clone.id}/results").json()["total"] == 0


# --------------------------------------------------------------------------------------------- sweeps


def test_sweep_and_comparison(client: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    resp = _experiment(
        client,
        project,
        name="sweep",
        retrieval={"top_k": 3},
        generator_model_config_id=mock_models["mock-strong"]["id"],
        sweep={
            "chunking.chunk_size": [150, 400],
            "retrieval.strategy": ["bm25", "hybrid"],
            "generator_model_config_id": [mock_models["mock-strong"]["id"], mock_models["mock-weak"]["id"]],
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["group_id"] and len(body["experiments"]) == 8
    assert all(e["status"] == "COMPLETED" and e["group_id"] == body["group_id"] for e in body["experiments"])
    assert body["experiments"][0]["sweep_params"] == {"chunking.chunk_size": 150, "retrieval.strategy": "bm25", "generator": "mock-strong"}
    assert len({e["name"] for e in body["experiments"]}) == 8

    listed = client.get(f"{API}/rag/experiments", params={"project_id": project["id"], "group_id": body["group_id"]}).json()
    assert listed["total"] == 8
    # two chunk sizes -> two indexes built by the experiments, plus the default one from the demo fixture
    indexes = client.get(f"{API}/rag/collections", params={"project_id": project["id"]}).json()["items"][0]["indexes"]
    assert len(indexes) == 2 and all(i["complete"] for i in indexes)

    cmp = client.get(f"{API}/rag/sweeps/{body['group_id']}/comparison").json()
    assert cmp["n_experiments"] == cmp["n_finished"] == 8 and cmp["pending"] == []
    assert "chunking.chunk_size" in cmp["varied"] and "retrieval.strategy" in cmp["varied"] and "generator.model_id" in cmp["varied"]
    assert "embedding.model" not in cmp["varied"]
    assert len(cmp["rows"]) == 8 and cmp["baseline_id"] == cmp["rows"][0]["experiment_id"]
    row = cmp["rows"][1]
    assert set(row["params"]) == set(cmp["varied"])
    assert row["metrics"]["recall_at_k"]["mean"] is not None and row["metrics"]["recall_at_k"]["ci_low"] is not None
    delta = row["vs_baseline"]["answer_correctness"]
    assert delta["n_pairs"] == 25 and delta["test"] == "paired_bootstrap"
    assert cmp["rows"][0]["vs_baseline"] == {}
    assert set(cmp["best"]) >= {"recall_at_k", "answer_correctness", "unsupported_claim_rate"}
    assert any("mock generator" in n for n in cmp["notes"])
    # the strong mock generator beats the weak one on the same retrieval configuration
    acc = {(r["params"]["chunking.chunk_size"], r["params"]["retrieval.strategy"], r["params"]["generator.model_id"]): r["accuracy"] for r in cmp["rows"]}
    assert acc[(400, "hybrid", "mock-strong")] > acc[(400, "hybrid", "mock-weak")]
    # retrieval metrics do not depend on the generator
    rec = {(r["params"]["chunking.chunk_size"], r["params"]["retrieval.strategy"], r["params"]["generator.model_id"]): r["metrics"]["recall_at_k"]["mean"] for r in cmp["rows"]}
    assert rec[(150, "bm25", "mock-strong")] == rec[(150, "bm25", "mock-weak")]

    two = [body["experiments"][0]["id"], body["experiments"][7]["id"]]
    selected = client.get(f"{API}/rag/experiments-comparison", params={"ids": two}).json()
    assert [r["experiment_id"] for r in selected["rows"]] == two and selected["group_id"] is None
    assert client.get(f"{API}/rag/sweeps/{uuid.uuid4()}/comparison").status_code == 404


# ----------------------------------------------------------------------------------------- playground


def test_playground_query(client: Any, project: dict[str, Any], mock_models: dict[str, Any], demo: dict[str, Any]) -> None:
    base = {"project_id": project["id"], "collection": DEMO, "question": "How many days of written notice does a standard withdrawal require?"}
    retrieval_only = client.post(f"{API}/rag/query", json={**base, "retrieval": {"strategy": "dense", "top_k": 4}})
    assert retrieval_only.status_code == 200, retrieval_only.text
    out = retrieval_only.json()
    assert out["answer"] is None and out["prompt"] is None and len(out["retrieved"]) == 4
    assert out["retrieved"][0]["doc_key"] == "withdrawal-procedure" and out["retrieved"][0]["retriever"] == "dense"
    scores = [r["score"] for r in out["retrieved"]]
    assert scores == sorted(scores, reverse=True) and -1.0001 <= scores[-1] <= scores[0] <= 1.0001
    assert out["retrieval_metrics"]["recall_at_k"] is None and out["retrieved"][0]["chunk_id"]
    assert ("pgvector" if _is_postgres() else "numpy") in out["dense_search_engine"]

    full = client.post(
        f"{API}/rag/query",
        json={**base, "generator_model_config_id": mock_models["mock-strong"]["id"], "retrieval": {"strategy": "hybrid", "top_k": 3, "reranker": "lexical"}, "relevant_doc_ids": ["withdrawal-procedure"], "expected_answer": "30 days"},
    ).json()
    assert "30 days" in full["answer"] and full["correct"] is True and full["failure_stage"] == "none" and full["is_mock"] is True
    assert full["prompt"].startswith("Sources:\n[1] (source: withdrawal-procedure)") and full["prompt"].endswith("Answer:")
    assert full["citations"][0]["doc_key"] == "withdrawal-procedure"
    assert full["retrieved"][0]["retriever"] == "hybrid+rerank" and "rerank" in full["retrieved"][0]["scores"]
    assert full["retrieval_metrics"]["hit_rate"] == 1.0 and full["relevance_level"] == "document"
    assert full["generation_metrics"]["faithfulness"]["value"] == 1.0

    no_index = client.post(f"{API}/rag/query", json={**base, "chunking": {"chunk_size": 123, "chunk_overlap": 0}})
    assert no_index.status_code == 409 and "POST /rag/indexes" in no_index.json()["error"]["message"]
    assert client.post(f"{API}/rag/query", json={**base, "collection": "missing"}).status_code == 422
    assert client.post(f"{API}/rag/query", json={**base, "question": ""}).status_code == 422


@pytest.mark.postgres
def test_pgvector_sql_search_matches_numpy(client: Any, db: Any, project: dict[str, Any], demo: dict[str, Any]) -> None:
    """The SQL cosine search (``<=>``) returns the same ranking and scores as the exact NumPy search."""
    from evalbench_api.services.rag import SqlDenseBackend

    from eval_engine.rag import (
        ChunkingConfig,
        HashingEmbedder,
        InMemoryIndex,
        index_config_hash,
        load_benchmark_corpus,
    )

    embedder = HashingEmbedder()
    index = InMemoryIndex.build(load_benchmark_corpus(), ChunkingConfig(), embedder)
    backend = SqlDenseBackend(uuid.UUID(project["id"]), DEMO, index_config_hash(ChunkingConfig(), embedder.name))
    assert backend.dialect == "postgresql"
    for question in ("Who chairs the Stewards' Council?", "refrigeration cascade energy", "minimum seeds per accession"):
        vector = embedder.embed_query(question)
        sql_hits = backend.search(vector, 6)
        np_hits = index.dense.search(vector, 6)
        assert [h[0] for h in sql_hits] == [h[0] for h in np_hits]
        assert [h[1] for h in sql_hits] == pytest.approx([h[1] for h in np_hits], abs=1e-5)


def test_options_and_demo_questions(client: Any) -> None:
    opts = client.get(f"{API}/rag/options").json()
    assert opts["embedding_dimension"] == 384 and opts["retrieval_strategies"] == ["bm25", "dense", "hybrid"]
    st = next(e for e in opts["embedders"] if e["kind"] == "sentence-transformers")
    assert st["available"] is False and "not installed" in st["unavailable_reason"]
    assert "not a neural model" in opts["embedders"][0]["note"]
    questions = client.get(f"{API}/rag/demo/questions").json()
    assert questions["is_synthetic"] is True and questions["total"] == 25
    assert sum(not q["answerable"] for q in questions["items"]) == 3
    assert Path(CORPUS).is_dir()
