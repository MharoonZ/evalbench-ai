"""Numerical precision experiment for a LOCAL torch causal language model.

Compares a float32 baseline with reduced-precision variants of the *same weights*:

* ``bfloat16`` / ``float16`` - weights and activations cast with ``module.to(dtype)``;
* ``int8_dynamic``           - PyTorch dynamic quantization of ``nn.Linear`` layers (int8 weights,
  activations quantized on the fly, CPU only).

Per variant: forward latency and token throughput, parameter memory, maximum / mean absolute logit
difference to the baseline, top-1 next-token agreement with the baseline, perplexity on held-out text,
and the output of an optional task-specific quality hook. A variant the device cannot execute is
reported with ``status="unsupported"`` and the reason; no numbers are invented for it.

The built-in demo builds a tiny transformer from plain torch modules (random initialisation, optionally
a few hundred CPU training steps on bundled synthetic text so that its predictions are peaked enough for
agreement and perplexity to be informative). It demonstrates the *method*; its numbers are properties of
a toy model on a CPU and do not transfer to real models or GPUs.

Executed here: CPU only. NOT executed/tested here: any CUDA path (``device="cuda"``, GPU peak-memory
measurement via ``torch.cuda.max_memory_allocated``, FP16/BF16 on GPU, where half precision is
normally *faster*; on CPU it is usually slower because kernels are not optimised for it).
"""

from __future__ import annotations

import copy
import io
import math
import random
import time
import warnings
from collections.abc import Callable
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field
from torch import nn

from eval_engine.core.cancel import CancellationToken

VariantName = Literal["float32", "bfloat16", "float16", "int8_dynamic"]
VARIANTS = ("float32", "bfloat16", "float16", "int8_dynamic")
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}

#: ``hook(forward, variant_name) -> {"metric": value}`` where ``forward(ids) -> float32 logits``.
QualityHook = Callable[[Callable[[torch.Tensor], torch.Tensor], str], dict[str, float]]

UNTESTED_PATHS = [
    "device='cuda' (no GPU in the environment where this was developed and tested)",
    "GPU peak memory measurement (torch.cuda.max_memory_allocated)",
    "float16 / bfloat16 latency on GPU (the setting where half precision is expected to be faster)",
    "int8 static quantization and GPU quantization backends (bitsandbytes, TensorRT) - not implemented",
]


class PrecisionUnavailable(RuntimeError):
    """The experiment cannot run in this environment (e.g. CUDA requested on a CPU-only host)."""


class PrecisionConfig(BaseModel):
    """Configuration of the tiny-model precision demo."""

    seed: int = 0
    device: Literal["cpu", "cuda"] = "cpu"
    variants: list[VariantName] = ["float32", "bfloat16", "float16", "int8_dynamic"]
    vocab_size: int = Field(128, ge=16, le=4096)
    d_model: int = Field(64, ge=8, le=512)
    n_layers: int = Field(2, ge=1, le=8)
    n_heads: int = Field(4, ge=1, le=16)
    seq_len: int = Field(64, ge=8, le=512)
    train_steps: int = Field(150, ge=0, le=2000, description="0 keeps the random initialisation")
    train_batch_size: int = Field(16, ge=1, le=128)
    eval_sequences: int = Field(16, ge=1, le=256)
    timing_iterations: int = Field(15, ge=1, le=500)
    timing_warmup: int = Field(2, ge=0, le=50)
    num_threads: int | None = Field(
        1,
        ge=1,
        le=256,
        description="Intra-op threads during the experiment (restored afterwards); None keeps torch's setting",
    )


class PrecisionVariantResult(BaseModel):
    name: str
    status: Literal["ok", "unsupported", "failed"]
    reason: str | None = None
    is_baseline: bool = False
    latency_ms_median: float | None = None
    latency_ms_min: float | None = None
    tokens_per_second: float | None = None
    speedup_vs_baseline: float | None = None
    parameter_bytes: int | None = None
    parameter_bytes_ratio: float | None = None
    state_dict_bytes: int | None = None
    gpu_peak_memory_bytes: int | None = None
    gpu_memory_reason: str | None = None
    max_abs_logit_diff: float | None = None
    mean_abs_logit_diff: float | None = None
    top1_agreement: float | None = None
    perplexity: float | None = None
    perplexity_delta: float | None = None
    task_quality: dict[str, float] | None = None
    task_quality_reason: str | None = None


class PrecisionReport(BaseModel):
    is_synthetic: bool
    device: str
    model_description: str
    n_parameters: int
    eval_tokens: int
    torch_version: str
    num_threads: int
    variants: list[PrecisionVariantResult]
    notes: list[str] = Field(default_factory=list)
    untested_paths: list[str] = Field(default_factory=lambda: list(UNTESTED_PATHS))
    config: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------------------------------- tiny model


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.n_heads)
        att = att.masked_fill(mask[:t, :t], float("-inf")).softmax(dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))


class TinyCausalLM(nn.Module):
    """A minimal pre-norm GPT built from ``nn.Linear`` / ``nn.LayerNorm`` only.

    Attention is written out with linear layers (instead of ``nn.MultiheadAttention``) so that dtype
    casts and dynamic quantization apply uniformly to every weight matrix.
    """

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, max_len: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(_Block(d_model, n_heads) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.mask: torch.Tensor
        self.register_buffer(
            "mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1), persistent=False
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x, self.mask)
        return self.head(self.ln(x))


_SUBJECTS = (
    "the probe",
    "a sensor",
    "the relay",
    "one valve",
    "the rotor",
    "a beacon",
    "the gauge",
    "that pump",
)
_VERBS = ("reports", "records", "signals", "measures", "repeats", "confirms", "returns", "logs")
_OBJECTS = (
    "a steady value",
    "low pressure",
    "the same count",
    "a slow drift",
    "nominal flow",
    "a short pulse",
    "zero faults",
)
_TAILS = ("at dawn", "every hour", "after reset", "on request", "by default", "in sequence")


def synthetic_text(n_sentences: int, seed: int) -> str:
    """Original, clearly synthetic text from a tiny template grammar (no third-party data)."""
    rng = random.Random(seed)
    return " ".join(
        f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} {rng.choice(_TAILS)}."
        for _ in range(n_sentences)
    )


def encode(text: str, vocab_size: int) -> torch.Tensor:
    """Character-level ids (code point modulo vocabulary size)."""
    return torch.tensor([ord(c) % vocab_size for c in text], dtype=torch.long)


def _windows(ids: torch.Tensor, seq_len: int, n: int) -> torch.Tensor:
    usable = (ids.numel() // seq_len) * seq_len
    return ids[:usable].view(-1, seq_len)[:n]


def build_tiny_causal_lm(config: PrecisionConfig) -> tuple[TinyCausalLM, torch.Tensor]:
    """Build (and optionally briefly train) the demo model; returns it with held-out evaluation ids.

    Training text and held-out text come from the same grammar with different seeds, so held-out
    perplexity measures generalisation to unseen sentences of that grammar.
    """
    torch.manual_seed(config.seed)
    model = TinyCausalLM(config.vocab_size, config.d_model, config.n_layers, config.n_heads, config.seq_len)
    if config.train_steps:
        train = encode(synthetic_text(600, config.seed + 1), config.vocab_size)
        gen = torch.Generator().manual_seed(config.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        model.train()
        for _ in range(config.train_steps):
            starts = torch.randint(
                0, train.numel() - config.seq_len - 1, (config.train_batch_size,), generator=gen
            )
            batch = torch.stack([train[s : s + config.seq_len + 1] for s in starts.tolist()])
            logits = model(batch[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    held_out = encode(
        synthetic_text(config.eval_sequences * config.seq_len // 30 + 8, config.seed + 10_007),
        config.vocab_size,
    )
    eval_ids = _windows(held_out, config.seq_len, config.eval_sequences)
    return model, eval_ids


# ------------------------------------------------------------------------------------- measurement


def parameter_bytes(model: nn.Module) -> int:
    """Bytes occupied by weights: parameters, buffers and packed int8 weights of quantized layers."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    for module in model.modules():
        packed = getattr(module, "_packed_params", None)
        if packed is not None and hasattr(packed, "_weight_bias"):
            weight, bias = packed._weight_bias()
            total += weight.numel() * weight.element_size()  # qint8 -> 1 byte per weight
            if bias is not None:
                total += bias.numel() * bias.element_size()
    return int(total)


def state_dict_bytes(model: nn.Module) -> int:
    """Size of the serialized state dict (includes container overhead and quantization parameters)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def perplexity(logits: torch.Tensor, ids: torch.Tensor) -> float | None:
    """exp(mean next-token cross-entropy), computed in float64. None if the logits are not finite."""
    lg = logits[:, :-1].double()
    if not torch.isfinite(lg).all():
        return None
    loss = nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1))
    return float(torch.exp(loss))


def next_token_accuracy_hook(eval_ids: torch.Tensor) -> QualityHook:
    """Example task-quality hook: accuracy of greedy next-token prediction against the held-out text."""

    def hook(forward: Callable[[torch.Tensor], torch.Tensor], _variant: str) -> dict[str, float]:
        pred = forward(eval_ids)[:, :-1].argmax(dim=-1)
        return {"next_token_accuracy": float((pred == eval_ids[:, 1:].to(pred.device)).float().mean())}

    return hook


def _logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    out = model(ids)
    return out.logits if hasattr(out, "logits") else out  # HF-style outputs are accepted too


def _forward_fn(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda ids: _logits(model, ids).float()


def make_variant(baseline: nn.Module, name: str, device: str) -> nn.Module:
    """Derive a variant from the float32 baseline. Raises with an explanatory message if impossible."""
    if name in _DTYPES:
        return copy.deepcopy(baseline).to(_DTYPES[name]).eval()
    if name == "int8_dynamic":
        if device != "cpu":
            raise PrecisionUnavailable("PyTorch dynamic quantization runs on CPU only")
        engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
        if not engines:
            raise PrecisionUnavailable("this PyTorch build has no quantized CPU backend")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch.ao.quantization is deprecated but still the built-in path
            return torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(baseline).float().eval(), {nn.Linear}, dtype=torch.qint8
            )
    raise ValueError(f"unknown variant '{name}'. Known: {', '.join(VARIANTS)}")


def _time_forward(
    model: nn.Module, ids: torch.Tensor, iterations: int, warmup: int, device: str
) -> list[float]:
    times = []
    for i in range(warmup + iterations):
        start = time.perf_counter()
        _logits(model, ids)
        if device == "cuda":
            torch.cuda.synchronize()  # CUDA is asynchronous: without this only the launch is timed
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000.0)
    return times


def run_precision_experiment(
    config: PrecisionConfig | None = None,
    *,
    model: nn.Module | None = None,
    eval_ids: torch.Tensor | None = None,
    quality_hook: QualityHook | None = None,
    model_description: str | None = None,
    is_synthetic: bool | None = None,
    cancel: CancellationToken | None = None,
) -> PrecisionReport:
    """Compare precision variants of a causal LM.

    Without ``model`` the tiny demo model is built (synthetic; ``next_token_accuracy`` is used as the
    example quality hook). With ``model`` (any module mapping ``LongTensor[B, T]`` to logits or to an
    object with ``.logits``) ``eval_ids`` (held-out token ids, ``[B, T]``) is required.
    """
    config = config or PrecisionConfig()
    previous = torch.get_num_threads()
    if config.num_threads is not None:
        # Tiny tensors gain nothing from intra-op parallelism, and on a busy host thread
        # oversubscription makes timings wildly noisy; pin for the experiment and restore afterwards.
        torch.set_num_threads(config.num_threads)
    try:
        return _run(config, model, eval_ids, quality_hook, model_description, is_synthetic, cancel)
    finally:
        torch.set_num_threads(previous)


def _run(
    config: PrecisionConfig,
    model: nn.Module | None,
    eval_ids: torch.Tensor | None,
    quality_hook: QualityHook | None,
    model_description: str | None,
    is_synthetic: bool | None,
    cancel: CancellationToken | None,
) -> PrecisionReport:
    if config.device == "cuda" and not torch.cuda.is_available():
        raise PrecisionUnavailable(
            "device 'cuda' requested but CUDA is not available on this host; the GPU path is untested"
        )
    notes: list[str] = []
    if model is None:
        model, eval_ids = build_tiny_causal_lm(config)
        description = (
            f"TinyCausalLM (plain torch, {config.n_layers} layers, d_model={config.d_model}, {config.n_heads} heads, vocab={config.vocab_size}, "
            f"character-level; {'random init + ' + str(config.train_steps) + ' CPU training steps on synthetic text' if config.train_steps else 'random init, untrained'})"
        )
        synthetic = True
        quality_hook = quality_hook or next_token_accuracy_hook(eval_ids)
        notes.append(
            "Synthetic demo: a toy model and template-generated text. Numbers illustrate the method only."
        )
        if not config.train_steps:
            notes.append(
                "The model is untrained: its perplexity is near the vocabulary size and top-1 agreement is fragile (near-uniform logits)."
            )
    else:
        if eval_ids is None:
            raise ValueError("eval_ids is required when a model is supplied")
        description, synthetic = model_description or type(model).__name__, bool(is_synthetic)
    assert eval_ids is not None
    device = config.device
    baseline = copy.deepcopy(model).float().eval().to(device)
    eval_ids = eval_ids.to(device)
    if device == "cpu":
        notes.append(
            "Measured on CPU. Half-precision CPU kernels are typically slower than float32; expect the opposite on GPUs (untested here)."
        )

    names = list(dict.fromkeys(["float32", *config.variants]))  # baseline always first, no duplicates
    results: list[PrecisionVariantResult] = []
    base_logits: torch.Tensor | None = None
    base: PrecisionVariantResult | None = None
    with torch.no_grad():
        for name in names:
            if cancel is not None:
                cancel.raise_if_cancelled()
            res = PrecisionVariantResult(name=name, status="ok", is_baseline=name == "float32")
            try:
                variant = baseline if name == "float32" else make_variant(baseline, name, device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                logits = _logits(variant, eval_ids).float()
                times = _time_forward(
                    variant, eval_ids, config.timing_iterations, config.timing_warmup, device
                )
            except (PrecisionUnavailable, RuntimeError, NotImplementedError, TypeError) as exc:
                if name == "float32":
                    raise
                res.status, res.reason = (
                    "unsupported",
                    f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}",
                )
                results.append(res)
                continue
            times.sort()
            res.latency_ms_median = (
                times[len(times) // 2]
                if len(times) % 2
                else (times[len(times) // 2 - 1] + times[len(times) // 2]) / 2
            )
            res.latency_ms_min = times[0]
            res.tokens_per_second = (
                eval_ids.numel() / (res.latency_ms_median / 1000.0) if res.latency_ms_median > 0 else None
            )
            res.parameter_bytes = parameter_bytes(variant)
            res.state_dict_bytes = state_dict_bytes(variant)
            if device == "cuda":
                res.gpu_peak_memory_bytes = int(torch.cuda.max_memory_allocated())
            else:
                res.gpu_memory_reason = "experiment ran on CPU; no GPU memory to measure"
            res.perplexity = perplexity(logits, eval_ids)
            if res.perplexity is None:
                res.reason = (
                    "logits contain non-finite values at this precision (overflow); perplexity is undefined"
                )
            if name == "float32":
                base_logits, base = logits, res
                res.max_abs_logit_diff = res.mean_abs_logit_diff = 0.0
                res.top1_agreement = res.speedup_vs_baseline = res.parameter_bytes_ratio = 1.0
                res.perplexity_delta = 0.0 if res.perplexity is not None else None
            else:
                assert base_logits is not None and base is not None
                diff = (logits - base_logits).abs()
                if torch.isfinite(diff).all():
                    res.max_abs_logit_diff, res.mean_abs_logit_diff = float(diff.max()), float(diff.mean())
                res.top1_agreement = float((logits.argmax(-1) == base_logits.argmax(-1)).float().mean())
                if res.perplexity is not None and base.perplexity is not None:
                    res.perplexity_delta = res.perplexity - base.perplexity
                if base.latency_ms_median and res.latency_ms_median:
                    res.speedup_vs_baseline = base.latency_ms_median / res.latency_ms_median
                if base.parameter_bytes:
                    res.parameter_bytes_ratio = res.parameter_bytes / base.parameter_bytes
            if quality_hook is None:
                res.task_quality_reason = "no task-specific quality hook was supplied"
            else:
                try:
                    res.task_quality = {
                        k: float(v) for k, v in quality_hook(_forward_fn(variant), name).items()
                    }
                except Exception as exc:  # the hook is user code: report, do not lose the measurements
                    res.task_quality_reason = f"quality hook failed: {type(exc).__name__}: {exc}"
            results.append(res)

    return PrecisionReport(
        is_synthetic=synthetic,
        device=device,
        model_description=description,
        n_parameters=sum(p.numel() for p in baseline.parameters()),
        eval_tokens=int(eval_ids.numel()),
        torch_version=torch.__version__,
        num_threads=torch.get_num_threads(),
        variants=results,
        notes=notes,
        config=config.model_dump(),
    )
