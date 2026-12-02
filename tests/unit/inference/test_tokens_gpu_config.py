from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_engine.inference import BenchmarkConfig, InferenceConfigError, SweepSpec, load_benchmark_config
from eval_engine.inference.gpu import GpuSampler, load_nvml
from eval_engine.inference.loadgen import build_payload, chat_completions_url, default_metrics_url, parse_prometheus
from eval_engine.inference.sweep import apply_sweep_value, mock_model_config
from eval_engine.inference.tokens import (
    HeuristicCounter,
    LocalTokenizerCounter,
    TokenizerUnavailable,
    estimate_tokens,
    make_counter,
    synthesize_prompt,
)
from eval_engine.inference.types import LoadConfig, MockServerConfig, TokenSource

REPO = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------------------------------ tokens
def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


@pytest.mark.parametrize("target", [1, 3, 10, 64, 1000])
def test_heuristic_prompt_has_exact_estimated_length(target: int) -> None:
    counter = HeuristicCounter()
    prompt = synthesize_prompt(target, counter, seed=1, index=5)
    assert counter.count(prompt) == target
    assert len(prompt) == 4 * target and not prompt.endswith(" ")
    assert prompt == synthesize_prompt(target, counter, seed=1, index=5)  # deterministic
    if target >= 64:
        assert prompt != synthesize_prompt(target, counter, seed=1, index=6)  # varies per request
    with pytest.raises(ValueError):
        synthesize_prompt(0, counter)


def test_local_tokenizer_counter(tmp_path: Path) -> None:
    """A real (tiny, locally built) tokenizer: whitespace word-level, no download."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"[UNK]": 0, "amber": 1}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))

    counter = make_counter(str(path))
    assert isinstance(counter, LocalTokenizerCounter) and counter.source == TokenSource.TOKENIZER
    assert counter.count("one two three") == 3 and counter.count("") == 0
    assert LocalTokenizerCounter(tmp_path).count("a b") == 2  # directory containing tokenizer.json
    prompt = synthesize_prompt(37, counter, seed=0)
    assert counter.count(prompt) == 37
    assert make_counter(None).source == TokenSource.ESTIMATED


def test_missing_tokenizer_is_an_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(TokenizerUnavailable, match="does not exist"):
        LocalTokenizerCounter(tmp_path / "nope.json")
    bad = tmp_path / "tokenizer.json"
    bad.write_text("not json")
    with pytest.raises(TokenizerUnavailable, match="cannot load"):
        LocalTokenizerCounter(bad)


# --------------------------------------------------------------------------------------------- gpu
def test_gpu_sampler_on_cpu_only_host_reports_none_with_reason() -> None:
    """This environment has no pynvml and no GPU: nothing may be fabricated."""
    module, reason = load_nvml()
    assert module is None and reason and "pynvml" in reason
    sampler = GpuSampler(interval_s=0.01)
    assert sampler.start() is False
    assert not sampler.available
    report = sampler.stop()
    assert report.available is False
    assert report.devices == [] and report.samples == []
    assert report.reason and "pynvml is not installed" in report.reason


class FakeNvml:
    """Stand-in for pynvml to exercise the sampling code path (NOT real hardware)."""

    def __init__(self, count: int = 1, fail_init: bool = False) -> None:
        self.count, self.calls = count, 0

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802
        return self.count

    def nvmlDeviceGetHandleByIndex(self, i: int) -> int:  # noqa: N802
        return i

    def nvmlDeviceGetName(self, _h: int) -> bytes:  # noqa: N802
        return b"Fake GPU"

    def nvmlDeviceGetMemoryInfo(self, _h: int) -> SimpleNamespace:  # noqa: N802
        return SimpleNamespace(total=8 * 2**30, used=(1 + self.calls % 2) * 2**30)

    def nvmlDeviceGetUtilizationRates(self, _h: int) -> SimpleNamespace:  # noqa: N802
        self.calls += 1
        return SimpleNamespace(gpu=40.0 if self.calls % 2 else 60.0)


def test_gpu_sampler_aggregates_injected_nvml_readings() -> None:
    sampler = GpuSampler(interval_s=0.01, nvml=FakeNvml())
    assert sampler.start() is True
    time.sleep(0.08)
    report = sampler.stop()
    assert report.available and report.reason is None
    dev = report.devices[0]
    assert dev.name == "Fake GPU" and dev.memory_total_mb == 8192
    assert dev.utilization_pct.n >= 3
    assert dev.utilization_pct.min == 40.0 and dev.utilization_pct.max == 60.0
    assert set(s.memory_used_mb for s in report.samples) <= {1024.0, 2048.0}


def test_gpu_sampler_no_devices() -> None:
    sampler = GpuSampler(nvml=FakeNvml(count=0))
    assert sampler.start() is False
    assert "no GPU devices" in (sampler.stop().reason or "")


# ------------------------------------------------------------------------------- urls and payloads
def test_chat_urls() -> None:
    m = mock_model_config("http://h:1/v1/")
    assert chat_completions_url(m) == "http://h:1/v1/chat/completions"
    assert chat_completions_url(m.model_copy(update={"provider": "ollama", "base_url": "http://h:11434"})) == "http://h:11434/v1/chat/completions"
    assert chat_completions_url(m.model_copy(update={"provider": "ollama", "base_url": None})) == "http://localhost:11434/v1/chat/completions"
    assert chat_completions_url(m.model_copy(update={"base_url": "http://h/x/chat/completions"})) == "http://h/x/chat/completions"
    assert default_metrics_url("http://h:1/v1/chat/completions") == "http://h:1/metrics"
    from eval_engine.inference import EndpointConfigError

    with pytest.raises(EndpointConfigError):
        chat_completions_url(m.model_copy(update={"base_url": None}))


def test_build_payload() -> None:
    m = mock_model_config("http://h/v1").model_copy(update={"system_prompt": "sys", "seed": 3, "top_p": 0.9})
    p = build_payload(m, LoadConfig(output_tokens=7), "hello")
    assert p["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    assert p["max_tokens"] == 7 and p["stream"] is True and p["stream_options"] == {"include_usage": True}
    assert p["seed"] == 3 and p["top_p"] == 0.9 and p["temperature"] == 0.0
    p2 = build_payload(m.model_copy(update={"provider": "openai"}), LoadConfig(stream=False), "x")
    assert "max_completion_tokens" in p2 and "max_tokens" not in p2 and "stream_options" not in p2


def test_parse_prometheus_sums_label_sets_and_skips_junk() -> None:
    text = """# HELP vllm:num_requests_waiting waiting
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="a"} 3.0
vllm:num_requests_waiting{model_name="b"} 2
vllm:num_requests_running{model_name="a"} 1e1
plain_metric 7 1700000000000
garbage line here
bad_value{x="y"} abc
"""
    parsed = parse_prometheus(text)
    assert parsed == {"vllm:num_requests_waiting": 5.0, "vllm:num_requests_running": 10.0, "plain_metric": 7.0}


# ------------------------------------------------------------------------------------------ config
def test_example_config_loads() -> None:
    cfg = load_benchmark_config(REPO / "examples" / "inference.yaml")
    assert cfg.target == "mock" and cfg.sweep is not None and cfg.sweep.parameter == "concurrency"
    assert cfg.load.mode == "closed"


def test_config_errors(tmp_path: Path) -> None:
    with pytest.raises(InferenceConfigError, match="cannot read"):
        load_benchmark_config(tmp_path / "missing.yaml")
    p = tmp_path / "c.yaml"
    p.write_text("- a\n- b\n")
    with pytest.raises(InferenceConfigError, match="mapping"):
        load_benchmark_config(p)
    p.write_text("load: {num_requests: 0}\nunknown: 1\n")
    with pytest.raises(InferenceConfigError) as err:
        load_benchmark_config(p)
    assert any("load.num_requests" in e for e in err.value.errors) and any("unknown" in e for e in err.value.errors)
    p.write_text("target: endpoint\n")
    with pytest.raises(InferenceConfigError) as err:
        load_benchmark_config(p)
    assert "requires a `model`" in " ".join(err.value.errors)
    p.write_text("target: endpoint\nmodel: {name: a, provider: anthropic, model_id: x}\n")
    with pytest.raises(InferenceConfigError) as err:
        load_benchmark_config(p)
    assert "OpenAI-compatible" in " ".join(err.value.errors)
    p.write_text(json.dumps({"target": "endpoint", "model": {"name": "a", "provider": "vllm", "model_id": "x", "api_key": "sk-123"}}))
    with pytest.raises(InferenceConfigError, match="raw API keys"):
        load_benchmark_config(p)
    p.write_text("mock: {error_rate: 0.7, timeout_rate: 0.7}\n")
    with pytest.raises(InferenceConfigError):
        load_benchmark_config(p)


def test_sweep_spec_validation_and_application() -> None:
    with pytest.raises(ValueError):
        SweepSpec(parameter="concurrency", values=[1.5])
    with pytest.raises(ValueError):
        SweepSpec(parameter="concurrency", values=[1, 1])
    with pytest.raises(ValueError):
        SweepSpec(parameter="request_rate", values=[0])
    assert SweepSpec(parameter="request_rate", values=[0.5, 2]).values == [0.5, 2]
    cfg = BenchmarkConfig(mock=MockServerConfig(max_concurrency=2))
    point = apply_sweep_value(cfg, "request_rate", 12.5)
    assert point is not None and point.load.request_rate == 12.5 and point.load.mode == "open" and "request_rate=12.5" in point.name
    batch = apply_sweep_value(cfg, "batch_size", 6)
    assert batch is not None and batch.mock.max_concurrency == 6
    endpoint = BenchmarkConfig(target="endpoint", model=mock_model_config("http://h/v1"))
    assert apply_sweep_value(endpoint, "batch_size", 4) is None  # not applicable to remote endpoints
    with pytest.raises(ValueError):
        apply_sweep_value(cfg, "concurrency", 10_000_000)
