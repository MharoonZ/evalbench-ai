"""Fine-tuning demo: tiny synthetic causal LM trained on CPU (SFT, LoRA, DPO). Pipeline demonstration only."""

from __future__ import annotations

from typing import Any


def seed(api: Any, ctx: dict[str, Any]) -> None:
    caps = api.get("/finetuning/capabilities")
    runs = [
        ("Tiny demo · supervised fine-tuning", "sft", {}),
        ("Tiny demo · LoRA", "lora", {"training": {"num_epochs": 8, "learning_rate": 0.005}}),
        ("Tiny demo · DPO", "dpo", {"training": {"num_epochs": 2, "learning_rate": 0.001}}),
    ]
    for name, method, config in runs:
        if not (caps.get("methods", {}).get(method) or {}).get("runnable"):
            print(f"[seed] fine-tuning '{method}' skipped: not runnable in this deployment", flush=True)
            continue
        created = api.post("/finetuning/runs", json={"project_id": ctx["project_id"], "name": name, "method": method, "config": config})
        done = api.wait(f"/finetuning/runs/{created['id']}", timeout=900)
        print(f"[seed] fine-tuning '{name}': {done['status']} on {done.get('executed_on')}", flush=True)
