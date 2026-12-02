"""Inference benchmarking demo against the deterministic mock LLM server (a synthetic target)."""

from __future__ import annotations

from typing import Any


def seed(api: Any, ctx: dict[str, Any]) -> None:
    pid = ctx["project_id"]
    load = {"num_requests": 60, "concurrency": 4, "input_tokens": 64, "output_tokens": 24, "warmup_requests": 4, "stream": True}
    bench = api.post("/inference/benchmarks", json={"project_id": pid, "name": "Mock endpoint · streaming baseline", "target": "mock", "load": load})
    done = api.wait(f"/inference/benchmarks/{bench['id']}")
    s = done.get("summary") or {}
    print(f"[seed] inference benchmark: {done['status']} ({s.get('successful')}/{s.get('attempted')} ok, {s.get('requests_per_second')} req/s)", flush=True)

    sweep = api.post(
        "/inference/sweeps",
        json={"project_id": pid, "name": "Mock endpoint · concurrency sweep", "target": "mock", "load": {**load, "num_requests": 40}, "sweep": {"parameter": "concurrency", "values": [1, 2, 4, 8, 16]}},
    )
    import time

    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        state = api.get(f"/inference/sweeps/{sweep['group_id']}")
        if state["status"] in {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(0.5)
    print(f"[seed] inference concurrency sweep: {state['status']} ({len(state['items'])} points)", flush=True)

    precision = api.post("/inference/precision", json={"project_id": pid, "name": "Numerical precision · tiny CPU model"})
    done = api.wait(f"/inference/benchmarks/{precision['id']}")
    print(f"[seed] precision experiment: {done['status']}", flush=True)
