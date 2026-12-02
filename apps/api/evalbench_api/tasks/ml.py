"""Background jobs of the classical ML laboratory."""

from __future__ import annotations

from evalbench_api.jobs import job
from evalbench_api.services.ml import execute_experiment


@job("ml.run_experiment")
def run_experiment_job(experiment_id: str) -> None:
    """Train and evaluate one queued experiment (idempotent; see ``execute_experiment``)."""
    execute_experiment(experiment_id)
