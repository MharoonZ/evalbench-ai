"""Background jobs of the fine-tuning laboratory."""

from evalbench_api.jobs import job
from evalbench_api.services.finetuning import execute_training_run


@job("finetuning.train")
def train_job(run_id: str) -> None:
    execute_training_run(run_id)
