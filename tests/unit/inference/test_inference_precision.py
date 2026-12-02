"""Numerical precision experiment on the tiny CPU model (real torch execution, no downloads)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from eval_engine.core.cancel import CancellationToken, CancelledError  # noqa: E402
from eval_engine.inference import precision as P  # noqa: E402

pytestmark = pytest.mark.torch

SMALL = {
    "d_model": 32,
    "n_layers": 1,
    "n_heads": 2,
    "seq_len": 32,
    "eval_sequences": 4,
    "timing_iterations": 2,
    "timing_warmup": 0,
}


@pytest.fixture(autouse=True)
def _single_thread():  # type: ignore[no-untyped-def]
    """Direct model builds in tests bypass the experiment's own thread pinning."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_thread_setting_is_restored() -> None:
    torch.set_num_threads(2)
    rep = P.run_precision_experiment(P.PrecisionConfig(train_steps=0, variants=[], **SMALL))
    assert rep.num_threads == 1 and torch.get_num_threads() == 2


@pytest.fixture(scope="module")
def report() -> P.PrecisionReport:
    return P.run_precision_experiment(P.PrecisionConfig(seed=3, train_steps=60, **SMALL))


def test_report_is_flagged_synthetic_and_lists_untested_paths(report: P.PrecisionReport) -> None:
    assert report.is_synthetic and report.device == "cpu"
    assert "TinyCausalLM" in report.model_description
    assert any("cuda" in p for p in report.untested_paths)
    assert [v.name for v in report.variants] == ["float32", "bfloat16", "float16", "int8_dynamic"]
    assert report.eval_tokens == 4 * 32 and report.n_parameters > 0


def test_baseline_is_identity(report: P.PrecisionReport) -> None:
    base = report.variants[0]
    assert base.is_baseline and base.status == "ok"
    assert base.max_abs_logit_diff == 0.0 and base.top1_agreement == 1.0 and base.perplexity_delta == 0.0
    assert base.latency_ms_median is not None and base.latency_ms_median > 0
    assert base.tokens_per_second == pytest.approx(report.eval_tokens / (base.latency_ms_median / 1000))
    # training on the synthetic grammar must beat a uniform model (perplexity == vocab size)
    assert base.perplexity is not None and 1.0 < base.perplexity < 40
    assert base.gpu_peak_memory_bytes is None and "CPU" in (base.gpu_memory_reason or "")
    assert base.task_quality is not None and 0.0 <= base.task_quality["next_token_accuracy"] <= 1.0


def test_variants_have_real_measurements_or_explicit_unsupported(report: P.PrecisionReport) -> None:
    base = report.variants[0]
    for v in report.variants[1:]:
        if v.status != "ok":
            # a device that cannot run a variant must say why and carry no numbers
            assert v.status == "unsupported" and v.reason
            assert v.latency_ms_median is None and v.perplexity is None and v.top1_agreement is None
            continue
        assert v.max_abs_logit_diff is not None and v.mean_abs_logit_diff is not None
        assert 0 < v.mean_abs_logit_diff <= v.max_abs_logit_diff < 5.0  # lossy but close
        assert v.top1_agreement is not None and 0.8 <= v.top1_agreement <= 1.0
        assert v.perplexity is not None and base.perplexity is not None
        assert v.perplexity_delta == pytest.approx(v.perplexity - base.perplexity)
        assert abs(v.perplexity_delta) < 0.25 * base.perplexity
        assert v.speedup_vs_baseline is not None and v.speedup_vs_baseline > 0


def test_parameter_memory_matches_dtype_sizes(report: P.PrecisionReport) -> None:
    by_name = {v.name: v for v in report.variants if v.status == "ok"}
    base = by_name["float32"]
    assert base.parameter_bytes is not None
    for half in ("bfloat16", "float16"):
        if half in by_name:
            # all float weights halve; only the boolean causal mask (seq_len^2 bytes) stays
            assert by_name[half].parameter_bytes == (base.parameter_bytes - 32 * 32) // 2 + 32 * 32
    if "int8_dynamic" in by_name:
        q = by_name["int8_dynamic"]
        assert q.parameter_bytes is not None and q.parameter_bytes < 0.6 * base.parameter_bytes
        assert (
            q.state_dict_bytes is not None
            and base.state_dict_bytes is not None
            and q.state_dict_bytes < base.state_dict_bytes
        )


def test_parameter_bytes_hand_computed() -> None:
    lin = torch.nn.Linear(10, 4)  # 40 weights + 4 biases, float32
    assert P.parameter_bytes(lin) == 44 * 4
    assert P.parameter_bytes(lin.to(torch.float16)) == 44 * 2
    quantized = torch.ao.quantization.quantize_dynamic(
        torch.nn.Sequential(torch.nn.Linear(10, 4)), {torch.nn.Linear}, dtype=torch.qint8
    )
    assert P.parameter_bytes(quantized) == 40 * 1 + 4 * 4  # int8 weights, float32 bias


def test_perplexity_reference_values() -> None:
    ids = torch.tensor([[0, 1, 2, 3]])
    uniform = torch.zeros(1, 4, 8)
    assert P.perplexity(uniform, ids) == pytest.approx(8.0)  # uniform over 8 tokens
    peaked = torch.full((1, 4, 8), -1e4)
    for t, nxt in enumerate([1, 2, 3]):
        peaked[0, t, nxt] = 0.0
    assert P.perplexity(peaked, ids) == pytest.approx(1.0)
    half = torch.zeros(1, 4, 8)
    half[..., :2] = math.log(3.0)  # p(token 0) = p(token 1) = 3/12, others 1/12
    assert P.perplexity(half, torch.tensor([[0, 1, 0, 1]])) == pytest.approx(4.0)
    assert P.perplexity(torch.full((1, 4, 8), float("nan")), ids) is None


def test_deterministic_model_and_data() -> None:
    cfg = P.PrecisionConfig(seed=5, train_steps=5, **SMALL)
    m1, ids1 = P.build_tiny_causal_lm(cfg)
    m2, ids2 = P.build_tiny_causal_lm(cfg)
    assert torch.equal(ids1, ids2) and ids1.shape == (4, 32)
    assert torch.allclose(m1(ids1), m2(ids2), atol=1e-6)
    assert P.synthetic_text(3, 1) == P.synthetic_text(3, 1) != P.synthetic_text(3, 2)


def test_untrained_model_is_near_uniform_and_noted() -> None:
    rep = P.run_precision_experiment(P.PrecisionConfig(train_steps=0, variants=["bfloat16"], **SMALL))
    assert [v.name for v in rep.variants] == ["float32", "bfloat16"]  # baseline is always included
    assert rep.variants[0].perplexity is not None and rep.variants[0].perplexity > 60
    assert any("untrained" in n for n in rep.notes)


def test_unsupported_variant_is_reported_without_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    real = P.make_variant

    def fake(baseline: torch.nn.Module, name: str, device: str) -> torch.nn.Module:
        if name == "float16":
            raise RuntimeError("\"addmm_impl_cpu_\" not implemented for 'Half'")
        return real(baseline, name, device)

    monkeypatch.setattr(P, "make_variant", fake)
    rep = P.run_precision_experiment(
        P.PrecisionConfig(train_steps=0, variants=["float16", "bfloat16"], **SMALL)
    )
    f16 = next(v for v in rep.variants if v.name == "float16")
    assert f16.status == "unsupported" and "not implemented for 'Half'" in (f16.reason or "")
    assert (
        f16.latency_ms_median is None
        and f16.parameter_bytes is None
        and f16.max_abs_logit_diff is None
        and f16.perplexity is None
    )
    assert next(v for v in rep.variants if v.name == "bfloat16").status == "ok"  # others still run


def test_int8_dynamic_is_cpu_only_and_cuda_is_unavailable_here() -> None:
    model, _ = P.build_tiny_causal_lm(P.PrecisionConfig(train_steps=0, **SMALL))
    with pytest.raises(P.PrecisionUnavailable, match="CPU only"):
        P.make_variant(model, "int8_dynamic", "cuda")
    with pytest.raises(ValueError, match="unknown variant"):
        P.make_variant(model, "float8", "cpu")
    assert not torch.cuda.is_available()  # documents the environment these tests ran in
    with pytest.raises(P.PrecisionUnavailable, match="CUDA is not available"):
        P.run_precision_experiment(P.PrecisionConfig(device="cuda"))


def test_custom_model_and_quality_hook() -> None:
    cfg = P.PrecisionConfig(train_steps=0, variants=["bfloat16"], **SMALL)
    model, ids = P.build_tiny_causal_lm(cfg)
    calls: list[str] = []

    def hook(forward, variant):  # type: ignore[no-untyped-def]
        calls.append(variant)
        if variant == "bfloat16":
            raise RuntimeError("boom")
        return {"mean_logit": float(forward(ids).mean())}

    rep = P.run_precision_experiment(
        cfg, model=model, eval_ids=ids, quality_hook=hook, model_description="mine"
    )
    assert not rep.is_synthetic and rep.model_description == "mine" and calls == ["float32", "bfloat16"]
    assert rep.variants[0].task_quality is not None and "mean_logit" in rep.variants[0].task_quality
    assert rep.variants[1].task_quality is None and "quality hook failed" in (
        rep.variants[1].task_quality_reason or ""
    )
    assert rep.variants[1].perplexity is not None  # measurements survive a failing hook
    no_hook = P.run_precision_experiment(cfg, model=model, eval_ids=ids)
    assert no_hook.variants[0].task_quality is None and "no task-specific" in (
        no_hook.variants[0].task_quality_reason or ""
    )
    with pytest.raises(ValueError, match="eval_ids"):
        P.run_precision_experiment(cfg, model=model)


def test_cancellation() -> None:
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CancelledError):
        P.run_precision_experiment(P.PrecisionConfig(train_steps=0, **SMALL), cancel=token)
