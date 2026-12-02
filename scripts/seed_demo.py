#!/usr/bin/env python
"""Seed the offline demonstration through the public HTTP API.

Everything created here is synthetic and labelled as such (mock models, synthetic datasets, synthetic
review annotations). The script only talks to the API, so it exercises the same request validation,
database storage and background jobs as a real user would. It is idempotent: re-running it against a
database that already contains the demo project does nothing unless ``--force`` is given.

    python scripts/seed_demo.py --api-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import pkgutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[1]
DEMO_PROJECT = "Offline Demo"
TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}


class Api:
    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        headers = {"X-API-Key": api_key} if api_key else {}
        self.http = httpx.Client(base_url=base_url.rstrip("/") + "/api/v1", headers=headers, timeout=120)

    def call(self, method: str, path: str, ok: tuple[int, ...] = (200, 201, 202, 204), **kw: Any) -> Any:
        resp = self.http.request(method, path, **kw)
        if resp.status_code not in ok:
            raise SystemExit(f"{method} {path} failed: HTTP {resp.status_code} {resp.text[:500]}")
        return resp.json() if resp.content and resp.headers.get("content-type", "").startswith("application/json") else resp

    def get(self, path: str, **kw: Any) -> Any:
        return self.call("GET", path, **kw)

    def post(self, path: str, **kw: Any) -> Any:
        return self.call("POST", path, **kw)

    def wait(self, path: str, timeout: float = 600, field: str = "status") -> dict[str, Any]:
        """Poll a job resource until it reaches a terminal status."""
        deadline = time.monotonic() + timeout
        while True:
            obj = self.get(path)
            if obj.get(field) in TERMINAL:
                return obj
            if time.monotonic() > deadline:
                raise SystemExit(f"timed out waiting for {path} (last status: {obj.get(field)})")
            time.sleep(0.5)


def log(message: str) -> None:
    print(f"[seed] {message}", flush=True)


def seed_core(api: Api, ctx: dict[str, Any]) -> None:
    project = api.post("/projects", json={"name": DEMO_PROJECT, "description": "Synthetic offline demonstration. All models are deterministic mocks."})
    pid = ctx["project_id"] = project["id"]
    log(f"project {pid}")

    for email, name, role in [("alice@demo.local", "Alice (demo reviewer)", "reviewer"), ("bob@demo.local", "Bob (demo reviewer)", "reviewer")]:
        api.call("POST", "/users", ok=(201, 409), json={"email": email, "display_name": name, "role": role})

    models = {}
    for name, extra in [
        ("mock-strong", {}),
        ("mock-weak", {}),
        ("mock-flaky", {}),
        ("mock-judge", {}),
    ]:
        models[name] = api.post(
            "/models",
            json={"project_id": pid, "name": name, "provider": "mock", "model_id": name, "extra": extra, "pricing": {"input_per_mtok": 0.5, "output_per_mtok": 1.5}},
        )
    ctx["models"] = models
    log(f"registered {len(models)} mock models")

    path = REPO / "benchmarks" / "llm" / "synthetic_qa.jsonl"
    with path.open("rb") as fh:
        dataset = api.post(
            "/datasets/import",
            data={"project_id": pid, "name": "synthetic-qa", "is_synthetic": "true", "description": "Original synthetic QA benchmark (34 samples).", "changelog": "initial import"},
            files={"file": (path.name, fh)},
        )
    api.post(f"/datasets/{dataset['id']}/versions/1/split", json={"ratios": {"train": 0.6, "validation": 0.2, "test": 0.2}, "seed": 7, "stratify_by_category": True})
    ctx["dataset"] = dataset
    log(f"dataset {dataset['name']} v1 + v2 (split)")

    task = api.post(
        "/tasks",
        json={
            "project_id": pid,
            "name": "closed-book-qa",
            "description": "Short-answer QA scored with deterministic metrics and a (mock) LLM judge.",
            "prompt_template": "{context}\n\n{input}",
            "primary_metric": "normalized_exact_match",
            "scorers": [{"name": "normalized_exact_match", "weight": 2}, {"name": "token_f1"}, {"name": "numeric_tolerance"}, {"name": "judge_correctness"}],
            "judge_model_config_id": models["mock-judge"]["id"],
        },
    )
    ctx["task"] = task

    def run(name: str, model_names: list[str], key: str, **extra: Any) -> dict[str, Any]:
        created = api.post(
            "/runs",
            headers={"Idempotency-Key": f"seed-{key}"},
            json={"project_id": pid, "name": name, "task_id": task["id"], "dataset_id": dataset["id"], "dataset_version": 1, "model_config_ids": [models[m]["id"] for m in model_names], "seed": 7, "concurrency": 8, **extra},
        )
        done = api.wait(f"/runs/{created['id']}")
        log(f"run '{name}': {done['status']} ({done['completed_cells']}/{done['total_cells']} cells, {done['failed_cells']} failed)")
        return done

    ctx["run_ab"] = run("Strong vs weak (mock)", ["mock-strong", "mock-weak"], "ab")
    ctx["run_flaky"] = run("Failure isolation demo (mock-flaky)", ["mock-strong", "mock-flaky"], "flaky")
    baseline = run("Baseline: mock-strong", ["mock-strong"], "baseline")
    ctx["run_regression"] = run(
        "Candidate vs baseline (regression gate)",
        ["mock-weak"],
        "candidate",
        baseline_run_id=baseline["id"],
        regression_thresholds=[{"metric": "normalized_exact_match", "max_drop": 0.05}, {"metric": "token_f1", "max_drop": 0.05}],
    )

    # ---- human review batch with clearly labelled synthetic annotations
    batch = api.post("/reviews/from-run", json={"run_id": ctx["run_ab"]["id"], "model_a": "mock-strong", "model_b": "mock-weak", "batch": "demo-strong-vs-weak", "selection": "disagreements"})
    ctx["review_batch"] = batch["batch"]
    reviews = api.get("/reviews", params={"project_id": pid, "batch": batch["batch"], "limit": 500})["items"]
    half = reviews[: max(1, len(reviews) // 2)]  # leave the other half untouched for a human to review
    for review in half:
        detail = api.get(f"/reviews/{review['id']}")
        a_passed = bool((detail["candidate_a"].get("extra") or {}).get("passed"))
        for reviewer, noise in (("reviewer-1", 0.10), ("reviewer-2", 0.25)):
            # deterministic simulated judgement: prefers the side that passed, with reviewer-specific noise
            u = int(hashlib.sha256(f"{reviewer}|{review['id']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            prefers_a = a_passed if u >= noise else not a_passed
            strength = 1 + int(u * 3)  # 1..3
            preference = strength if prefers_a else 9 - strength
            api.post(f"/reviews/{review['id']}/synthetic-annotations", json={"reviewer_label": reviewer, "preference": preference, "rationale": "Synthetic demo annotation generated by the seed script."})
    api.post("/reviews/auto-annotate", json={"project_id": pid, "batch": batch["batch"], "judge_model_config_id": models["mock-judge"]["id"]})
    log(f"review batch '{batch['batch']}': {len(reviews)} blind comparisons, {len(half)} with synthetic annotations, all with automated (mock judge) annotations")


def discover_seeders() -> list[Any]:
    """Feature areas contribute ``seed(api, ctx)`` functions from ``scripts/seeders/*.py``."""
    import seeders  # type: ignore[import-not-found]

    found = []
    for mod in sorted(pkgutil.iter_modules(seeders.__path__), key=lambda m: m.name):
        module = importlib.import_module(f"seeders.{mod.name}")
        if hasattr(module, "seed"):
            found.append((mod.name, module.seed))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-url", default=os.environ.get("EVALBENCH_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("EVALBENCH_API_KEY"))
    parser.add_argument("--force", action="store_true", help="seed even if the demo project already exists (creates a second copy is NOT supported: the existing project is deleted first)")
    parser.add_argument("--only", default="", help="comma separated list of sections (core, or seeder module names)")
    parser.add_argument("--wait", type=float, default=60, help="seconds to wait for the API to become healthy")
    args = parser.parse_args()

    api = Api(args.api_url, args.api_key)
    deadline = time.monotonic() + args.wait
    while True:
        try:
            if api.http.get("/health").status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            print(f"API at {args.api_url} is not reachable", file=sys.stderr)
            return 1
        time.sleep(1)

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    ctx: dict[str, Any] = {"repo": REPO}
    existing = [p for p in api.get("/projects", params={"limit": 500})["items"] if p["name"] == DEMO_PROJECT]
    if existing and not args.force:
        if not only or only == {"core"}:
            log(f"demo project already exists ({existing[0]['id']}); nothing to do. Use --force to recreate it.")
            return 0
        # add individual sections to the existing demo project
        ctx["project_id"] = existing[0]["id"]
        ctx["models"] = {m["name"]: m for m in api.get("/models", params={"project_id": ctx["project_id"], "limit": 500})["items"]}
        log(f"adding sections {sorted(only)} to existing demo project {ctx['project_id']}")
    else:
        for project in existing:
            api.call("DELETE", f"/projects/{project['id']}")
            log("removed existing demo project")
        seed_core(api, ctx)
    sys.path.insert(0, str(Path(__file__).parent))
    for name, fn in discover_seeders():
        if only and name not in only:
            continue
        try:
            fn(api, ctx)
        except SystemExit as exc:  # one lab failing must not hide the others
            log(f"section '{name}' FAILED: {exc}")
            ctx.setdefault("failed", []).append(name)
    log("done" + (f" (failed sections: {', '.join(ctx['failed'])})" if ctx.get("failed") else ""))
    return 1 if ctx.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
