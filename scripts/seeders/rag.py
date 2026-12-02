"""RAG laboratory demo: bundled synthetic corpus, an index and a small retrieval/generation sweep."""

from __future__ import annotations

import time
from typing import Any

TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}


def seed(api: Any, ctx: dict[str, Any]) -> None:
    pid = ctx["project_id"]
    demo = api.post("/rag/demo", json={"project_id": pid, "build_index": True})
    if demo.get("index_job"):
        api.wait(f"/rag/indexes/{demo['index_job']['id']}")
    print(f"[seed] rag corpus '{demo['collection']}': {demo['n_documents']} synthetic documents, {demo['n_questions']} labelled questions", flush=True)
    created = api.post(
        "/rag/experiments",
        json={
            "project_id": pid,
            "name": "Retrieval strategy × chunk size (mock generator)",
            "collection": demo["collection"],
            "use_demo_questions": True,
            "generator_model_config_id": ctx["models"]["mock-strong"]["id"],
            "retrieval": {"top_k": 5},
            "sweep": {"retrieval.strategy": ["bm25", "dense", "hybrid"], "chunking.chunk_size": [300, 600]},
        },
    )
    ids = [e["id"] for e in created["experiments"]]
    deadline = time.monotonic() + 600
    pending = set(ids)
    while pending and time.monotonic() < deadline:
        for eid in list(pending):
            if api.get(f"/rag/experiments/{eid}")["status"] in TERMINAL:
                pending.discard(eid)
        time.sleep(0.5)
    print(f"[seed] rag sweep: {len(ids) - len(pending)}/{len(ids)} experiments finished (group {created['group_id']})", flush=True)
