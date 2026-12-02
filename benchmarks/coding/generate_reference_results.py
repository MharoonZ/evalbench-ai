"""Regenerate ``reference_results/*.json`` for the bundled synthetic coding tasks.

    uv run python benchmarks/coding/generate_reference_results.py      # needs Docker

Each file holds the real results of evaluating the task's bundled candidate patches and the scripted mock
agents in the Docker sandbox. Deployments without a sandbox can load them through
``POST /api/v1/coding/tasks/load-demo`` (``include_reference_results``); they are then stored as
``result_source="imported"`` so they are never mistaken for results produced by that deployment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from eval_engine.agents import CodingEvaluator, load_snapshot, load_task, run_agent_attempt_sync  # noqa: E402
from eval_engine.core.types import ModelConfig, utcnow  # noqa: E402
from eval_engine.providers import create_provider  # noqa: E402
from sandbox_runner import DockerSandbox  # noqa: E402


def main() -> int:
    sandbox = DockerSandbox()
    evaluator = CodingEvaluator(sandbox)
    out_dir = ROOT / "reference_results"
    out_dir.mkdir(exist_ok=True)
    for task_file in sorted((ROOT / "tasks").glob("*/task.yaml")):
        spec = load_task(task_file)
        snapshot = load_snapshot(spec)
        results = []
        for candidate in spec.candidates:
            results += evaluator.evaluate_patches(spec, snapshot, candidate.patches, candidate.label)
        for profile in sorted(spec.mock_agent_scripts):
            provider = create_provider(ModelConfig(name=profile, provider="mock", model_id=profile))
            results += run_agent_attempt_sync(spec, snapshot, provider, sandbox, label=f"{profile} (scripted mock agent)", evaluator=evaluator)
        payload = {
            "task": spec.name,
            "is_synthetic": spec.is_synthetic,
            "note": "Bundled reference results: produced with benchmarks/coding/generate_reference_results.py in the Docker sandbox.",
            "produced_at": utcnow().isoformat(),
            "tree_sha256": snapshot.tree_sha256,
            "sandbox": next((r.sandbox.model_dump(mode="json") for r in results if r.sandbox), None),
            "results": [r.model_dump(mode="json") for r in results],
        }
        target = out_dir / f"{spec.name}.json"
        target.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        print(f"{target.relative_to(ROOT)}: {len(results)} results, {target.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
