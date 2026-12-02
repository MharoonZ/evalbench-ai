from evalbench_api.jobs import job
from evalbench_api.services.runs import execute_run


@job("evaluation.execute_run")
def execute_run_job(run_id: str) -> None:
    execute_run(run_id)
