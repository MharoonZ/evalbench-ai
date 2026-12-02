"""Background jobs of the safety evaluation area."""

from evalbench_api.jobs import job
from evalbench_api.services.safety import execute_evaluation


@job("safety.run_evaluation")
def run_safety_evaluation_job(evaluation_id: str) -> None:
    execute_evaluation(evaluation_id)
