from evalbench_api.jobs import job
from evalbench_api.services.coding import run_candidate


@job("coding.run_candidate")
def run_candidate_job(first_attempt_id: str) -> None:
    """Evaluate one candidate (every turn) of a coding comparison inside the sandbox."""
    run_candidate(first_attempt_id)
