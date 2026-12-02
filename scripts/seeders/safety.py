"""Safety suite demo: a robust and a vulnerable mock profile on the synthetic core suite."""

from __future__ import annotations

from typing import Any


def seed(api: Any, ctx: dict[str, Any]) -> None:
    ids = []
    for name in ("mock-strong", "mock-weak"):
        created = api.post(
            "/safety/evaluations",
            json={"project_id": ctx["project_id"], "model_config_id": ctx["models"][name]["id"], "name": f"core-v1 · {name}", "suite": "core-v1", "seed": 22},
        )
        done = api.wait(f"/safety/evaluations/{created['id']}")
        s = done.get("summary") or {}
        print(f"[seed] safety '{name}': {done['status']} ({s.get('n_pass')} pass / {s.get('n_fail')} fail / {s.get('n_error')} error)", flush=True)
        ids.append(created["id"])
    ctx["safety_evaluations"] = ids
