"""Background jobs of the RAG laboratory."""

from evalbench_api.jobs import job
from evalbench_api.services.rag import execute_experiment, execute_index_job


@job("rag.build_index")
def build_index_job(job_id: str) -> None:
    execute_index_job(job_id)


@job("rag.run_experiment")
def run_experiment_job(experiment_id: str) -> None:
    execute_experiment(experiment_id)
