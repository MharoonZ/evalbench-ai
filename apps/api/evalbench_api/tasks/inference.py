"""Background jobs of the inference benchmarking area."""

from evalbench_api.jobs import job
from evalbench_api.services.inference import execute_benchmark, execute_precision, execute_sweep


@job("inference.benchmark")
def benchmark_job(benchmark_id: str) -> None:
    execute_benchmark(benchmark_id)


@job("inference.sweep")
def sweep_job(group_id: str) -> None:
    execute_sweep(group_id)


@job("inference.precision")
def precision_job(benchmark_id: str) -> None:
    execute_precision(benchmark_id)
