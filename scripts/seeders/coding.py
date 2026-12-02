"""Coding-agent demo: bundled synthetic tasks, candidate patches and scripted mock agents.

Runs in the sandbox when one is available. Otherwise the bundled reference results are imported and
clearly flagged as imported; nothing is ever executed on the host.
"""

from __future__ import annotations

import time
from typing import Any

TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}


def _wait(api: Any, comparison_id: str, timeout: float = 900) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        cmp = api.get(f"/coding/comparisons/{comparison_id}")
        if all(a["status"] in TERMINAL for c in cmp["candidates"] for a in c["turns"]) or time.monotonic() > deadline:
            return cmp
        time.sleep(1)


def seed(api: Any, ctx: dict[str, Any]) -> None:
    pid = ctx["project_id"]
    status = api.get("/coding/sandbox/status")
    if not status.get("available"):
        tasks = api.post("/coding/tasks/load-demo", json={"project_id": pid, "include_reference_results": True})
        print(f"[seed] coding: sandbox unavailable ({status.get('reason')}); loaded {len(tasks)} tasks with IMPORTED reference results", flush=True)
        return
    tasks = api.post("/coding/tasks/load-demo", json={"project_id": pid})
    first_comparison = None
    for task in tasks:
        created = api.post(f"/coding/tasks/{task['id']}/evaluations", headers={"Idempotency-Key": f"seed-patch-{task['name']}"}, json={"mode": "patch", "bundled_candidates": "all"})
        cmp = _wait(api, created["comparison_id"])
        first_comparison = first_comparison or created["comparison_id"]
        print(f"[seed] coding '{task['name']}' (patches, sandboxed): winner={cmp.get('winner')} ranking={[(r['label'], r['overall']) for r in cmp.get('ranking', [])]}", flush=True)
    agent_task = next((t for t in tasks if t.get("mock_agent_profiles")), None)
    if agent_task:
        profiles = [p for p in ("mock-strong", "mock-weak") if p in agent_task["mock_agent_profiles"] and p in ctx["models"]]
        if profiles:
            created = api.post(
                f"/coding/tasks/{agent_task['id']}/evaluations",
                headers={"Idempotency-Key": f"seed-agent-{agent_task['name']}"},
                json={"mode": "agent", "model_config_ids": [ctx["models"][p]["id"] for p in profiles]},
            )
            cmp = _wait(api, created["comparison_id"])
            print(f"[seed] coding '{agent_task['name']}' (scripted mock agents): winner={cmp.get('winner')}", flush=True)
    if first_comparison:
        api.call("POST", "/reviews/from-coding", ok=(201, 409), json={"comparison_id": first_comparison, "batch": "demo-coding"})
        print("[seed] coding: created a blind human-review item for the first comparison", flush=True)
