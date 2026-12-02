"""Model loading, device resolution, adapters and parameter accounting."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from eval_engine.fine_tuning.config import FineTuneConfig, LoraSettings, QuantizationSettings
from eval_engine.fine_tuning.data import ensure_chat_template, ensure_pad_token
from eval_engine.fine_tuning.errors import FineTuningError, FineTuningUnavailable
from eval_engine.fine_tuning.tiny import build_tiny_model, build_tiny_tokenizer, pretrain_tiny, read_corpus

GPT2_LORA_TARGETS = ["c_attn", "c_proj", "c_fc"]
HASH_PARAMETER_LIMIT = 50_000_000  # above this, hashing the frozen base weights is skipped (reported as None)


class ParameterCounts(BaseModel):
    total: int
    trainable: int
    trainable_percent: float


class LoadedModel:
    """A base model, its tokenizer and how it was obtained."""

    def __init__(self, model: Any, tokenizer: Any, info: dict[str, Any]) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.info = info


def resolve_device(requested: str = "auto") -> str:
    """Return 'cuda' or 'cpu'. An explicit 'cuda' on a machine without CUDA is an error, never a silent CPU run."""
    import torch

    has_cuda = bool(torch.cuda.is_available())
    if requested == "cuda" and not has_cuda:
        raise FineTuningUnavailable(
            "device 'cuda' was requested but no CUDA device is available to PyTorch",
            requirements=["a CUDA-capable NVIDIA GPU and a CUDA build of PyTorch"],
            missing=["cuda"],
        )
    if requested == "cpu":
        return "cpu"
    return "cuda" if has_cuda else "cpu"


def count_parameters(model: Any) -> ParameterCounts:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParameterCounts(total=total, trainable=trainable, trainable_percent=100.0 * trainable / total if total else 0.0)


def base_weights_fingerprint(model: Any) -> str | None:
    """sha256 over the *base* parameters of a model, ignoring LoRA adapter tensors.

    Computed before adapters are attached and again after training, this proves (rather than assumes)
    that LoRA left the base weights untouched. Names are normalised because PEFT moves an adapted layer's
    weight to ``<module>.base_layer.weight``. Skipped (None) for very large models, where copying every
    tensor to the CPU would dominate the run.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    selected = [(n.replace(".base_layer", ""), p) for n, p in base.named_parameters() if "lora_" not in n]
    if sum(p.numel() for _, p in selected) > HASH_PARAMETER_LIMIT:
        return None
    digest = hashlib.sha256()
    for name, param in sorted(selected, key=lambda item: item[0]):
        digest.update(name.encode())
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _load_pretrained(cfg: FineTuneConfig, device: str) -> LoadedModel:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = cfg.model
    kwargs: dict[str, Any] = {"revision": src.revision, "local_files_only": src.local_files_only, "trust_remote_code": False}
    info: dict[str, Any] = {"kind": "pretrained", "name_or_path": src.name_or_path, "revision": src.revision, "quantization": None}
    model_kwargs = dict(kwargs)
    if cfg.method == "qlora":
        model_kwargs["quantization_config"] = _bitsandbytes_config(cfg.quantization)
        model_kwargs["device_map"] = "auto"
        info["quantization"] = cfg.quantization.model_dump()
    try:
        tokenizer = AutoTokenizer.from_pretrained(src.name_or_path, **kwargs)
        model = AutoModelForCausalLM.from_pretrained(src.name_or_path, **model_kwargs)
    except (OSError, ValueError, ImportError) as exc:
        local = Path(str(src.name_or_path)).exists()
        hint = (
            "the directory exists but is not a loadable causal-LM checkpoint"
            if local
            else "it is not a local directory, and it could not be fetched from the Hugging Face Hub (offline, unknown id, or gated model)"
        )
        raise FineTuningUnavailable(
            f"cannot load base model '{src.name_or_path}': {hint}. Underlying error: {type(exc).__name__}: {str(exc)[:300]}",
            requirements=["a local model directory, or network access to the Hugging Face Hub for the given model id"],
            missing=["model"],
        ) from exc
    if cfg.method == "qlora":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
    else:
        model.to(device)
    return LoadedModel(model, tokenizer, info)


def _bitsandbytes_config(q: QuantizationSettings) -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=q.load_in_4bit,
        bnb_4bit_quant_type=q.quant_type,
        bnb_4bit_use_double_quant=q.double_quant,
        bnb_4bit_compute_dtype=getattr(torch, q.compute_dtype),
    )


def _load_tiny(cfg: FineTuneConfig, device: str, base_dir: Path) -> LoadedModel:
    tiny = cfg.model.tiny
    lines, dialogues = read_corpus(tiny)
    texts = [*lines, *(m["content"] for d in dialogues for m in d)]
    tokenizer = build_tiny_tokenizer(texts, tiny)
    model = build_tiny_model(tokenizer, tiny, seed=cfg.seed)
    model.to(device)
    losses = pretrain_tiny(model, tokenizer, lines, dialogues, tiny, seed=cfg.seed)
    info = {
        "kind": "tiny",
        "is_synthetic": True,
        "architecture": "GPT2LMHeadModel (random init)",
        "vocab_size": len(tokenizer),
        "tokenizer": tiny.tokenizer,
        "pretrain": {
            "steps": tiny.pretrain_steps,
            "corpus_sentences": len(lines),
            "dialogues": len(dialogues),
            "first_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
        },
        "base_model_dir": str(base_dir),
    }
    # The base checkpoint is a normal save_pretrained directory, so it can be reused through the
    # real-model path (model.kind='pretrained', name_or_path=<this directory>).
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    return LoadedModel(model, tokenizer, info)


def load_base_model(cfg: FineTuneConfig, device: str, output_dir: Path) -> LoadedModel:
    """Build the tiny demo model or load a real one; the tokenizer always ends up with a pad token and a chat template."""
    loaded = _load_tiny(cfg, device, output_dir / "base") if cfg.model.kind == "tiny" else _load_pretrained(cfg, device)
    loaded.info["chat_template_source"] = ensure_chat_template(loaded.tokenizer, cfg.model.chat_template)
    loaded.info["pad_token_fallback"] = ensure_pad_token(loaded.tokenizer)
    loaded.model.eval()
    return loaded


def apply_lora(model: Any, settings: LoraSettings) -> Any:
    """Wrap ``model`` with LoRA adapters; afterwards only adapter parameters require gradients."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers.pytorch_utils import Conv1D

    targets = settings.target_modules
    has_conv1d = any(isinstance(m, Conv1D) for m in model.modules())
    if targets is None and getattr(getattr(model, "config", None), "model_type", "") == "gpt2":
        targets = list(GPT2_LORA_TARGETS)
    config = LoraConfig(
        r=settings.r,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=targets,
        bias=settings.bias,
        # GPT-2 stores linear weights transposed (Conv1D); PEFT must be told or the update has the wrong shape.
        fan_in_fan_out=has_conv1d,
        task_type=TaskType.CAUSAL_LM,
    )
    try:
        return get_peft_model(model, config)
    except ValueError as exc:
        raise FineTuningError(
            f"could not attach LoRA adapters ({exc}). Set lora.target_modules to module name suffixes that exist in this model."
        ) from exc


def save_model_weights(model: Any, path: Path) -> None:
    """``save_pretrained`` into ``path``: the full model for SFT, only the adapter for a PEFT model."""
    model.save_pretrained(str(path))


def load_model_weights(model: Any, path: Path) -> None:
    """Load weights written by :func:`save_model_weights` back into an already constructed model."""
    from safetensors.torch import load_file

    device = str(next(model.parameters()).device)
    adapter = path / "adapter_model.safetensors"
    if adapter.is_file():
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, load_file(str(adapter), device=device))
        return
    shards = sorted(path.glob("model*.safetensors"))
    if not shards:
        raise FineTuningError(f"checkpoint {path} contains no safetensors weights")
    state: dict[str, Any] = {}
    for shard in shards:
        state.update(load_file(str(shard), device=device))
    # strict=False because tied weights (e.g. GPT-2's lm_head) are stored once; anything *unexpected*
    # means the checkpoint belongs to a different architecture.
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise FineTuningError(f"checkpoint {path} does not match the model (unexpected keys: {result.unexpected_keys[:5]})")
