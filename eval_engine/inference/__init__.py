"""LLM inference performance benchmarking (load generation, statistics, mock server, sweeps).

``eval_engine.inference.precision`` (the numerical precision experiment) needs torch and is imported
explicitly, so that load testing works without the optional torch extra.
"""

from eval_engine.inference.config import InferenceConfigError, load_benchmark_config, parse_benchmark_config
from eval_engine.inference.gpu import GpuSampler
from eval_engine.inference.loadgen import (
    EndpointConfigError,
    build_payload,
    chat_completions_url,
    parse_prometheus,
    run_benchmark,
    run_benchmark_sync,
)
from eval_engine.inference.mock_server import MockLLMApp, MockLLMServer
from eval_engine.inference.series import build_series, requests_csv, requests_jsonl
from eval_engine.inference.stats import arrival_schedule, distribution, histogram, percentile, summarize
from eval_engine.inference.sweep import comparison_row, mock_model_config, run_configured, run_sweep
from eval_engine.inference.tokens import (
    TokenizerUnavailable,
    estimate_tokens,
    make_counter,
    synthesize_prompt,
)
from eval_engine.inference.types import (
    OPENAI_STYLE_PROVIDERS,
    BenchmarkConfig,
    BenchmarkProgress,
    BenchmarkResult,
    BenchmarkStatus,
    BenchmarkSummary,
    Distribution,
    GpuReport,
    LoadConfig,
    MockServerConfig,
    RequestRecord,
    RequestStatus,
    SweepPoint,
    SweepResult,
    SweepSpec,
    TokenSource,
)

__all__ = [
    "OPENAI_STYLE_PROVIDERS",
    "BenchmarkConfig",
    "BenchmarkProgress",
    "BenchmarkResult",
    "BenchmarkStatus",
    "BenchmarkSummary",
    "Distribution",
    "EndpointConfigError",
    "GpuReport",
    "GpuSampler",
    "InferenceConfigError",
    "LoadConfig",
    "MockLLMApp",
    "MockLLMServer",
    "MockServerConfig",
    "RequestRecord",
    "RequestStatus",
    "SweepPoint",
    "SweepResult",
    "SweepSpec",
    "TokenSource",
    "TokenizerUnavailable",
    "arrival_schedule",
    "build_payload",
    "build_series",
    "chat_completions_url",
    "comparison_row",
    "distribution",
    "estimate_tokens",
    "histogram",
    "load_benchmark_config",
    "make_counter",
    "mock_model_config",
    "parse_benchmark_config",
    "parse_prometheus",
    "percentile",
    "requests_csv",
    "requests_jsonl",
    "run_benchmark",
    "run_benchmark_sync",
    "run_configured",
    "run_sweep",
    "summarize",
    "synthesize_prompt",
]
