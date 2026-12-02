"""Configuration of a fine-tuning run (pydantic, so it round-trips through YAML, JSON columns and the API).

The defaults describe the bundled *tiny synthetic CPU demonstration*: a randomly initialised GPT-2-style
model with a tokenizer trained on the fly, fine-tuned on ``benchmarks/finetune``. Pointing ``model`` at a
Hub id or a local directory switches to the real-model path with the same code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Method = Literal["sft", "lora", "qlora", "dpo"]


def benchmark_dir() -> Path:
    """Directory of the bundled synthetic benchmark (source checkout or installed wheel)."""
    here = Path(__file__).resolve()
    candidates = [here.parents[2] / "benchmarks" / "finetune", here.parents[1] / "evalbench_benchmarks" / "finetune"]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


class _Strict(BaseModel):
    # Unknown keys are almost always typos ("learning_rat"); silently ignoring them would train with a
    # default the user did not intend, so they are rejected.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class TinyModelConfig(_Strict):
    """Architecture and brief language-model "pre-training" of the synthetic demo model."""

    n_layer: int = Field(3, ge=1, le=12)
    n_head: int = Field(4, ge=1, le=16)
    n_embd: int = Field(96, ge=8, le=512)
    n_positions: int = Field(64, ge=16, le=1024)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    tokenizer: Literal["wordlevel", "bpe"] = "wordlevel"
    bpe_vocab_size: int = Field(400, ge=64, le=8000)
    corpus_path: str | None = Field(None, description="Plain-text corpus, one sentence per line. Default: bundled synthetic corpus")
    dialogues_path: str | None = Field(None, description="Chat JSONL mixed into pre-training. Default: bundled small talk")
    pretrain_steps: int = Field(150, ge=0, le=20000)
    pretrain_learning_rate: float = Field(3e-3, gt=0)
    pretrain_batch_size: int = Field(32, ge=1, le=512)

    @model_validator(mode="after")
    def _heads_divide(self) -> TinyModelConfig:
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        return self


class ModelSource(_Strict):
    kind: Literal["tiny", "pretrained"] = "tiny"
    name_or_path: str | None = Field(None, description="Hub model id or local directory (kind='pretrained')")
    revision: str | None = None
    local_files_only: bool = Field(False, description="Never contact the Hugging Face Hub")
    trust_remote_code: bool = Field(False, description="Kept False: repository code from the Hub is never executed")
    chat_template: str | None = Field(None, description="Jinja chat template to use when the tokenizer has none")
    tiny: TinyModelConfig = Field(default_factory=TinyModelConfig)

    @model_validator(mode="after")
    def _check(self) -> ModelSource:
        if self.kind == "pretrained" and not self.name_or_path:
            raise ValueError("model.name_or_path is required when model.kind is 'pretrained'")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is not supported: EvalBench never executes model repository code")
        return self

    @property
    def label(self) -> str:
        if self.kind == "tiny":
            t = self.tiny
            return f"tiny-gpt2-synthetic(L{t.n_layer}-H{t.n_head}-E{t.n_embd})"
        return str(self.name_or_path)


class DataConfig(_Strict):
    train_path: str | None = Field(None, description="Instruction/chat JSONL. Default: bundled synthetic task")
    validation_path: str | None = None
    test_path: str | None = Field(None, description="Held-out test JSONL. When omitted the test split is carved out of train_path")
    split_ratios: dict[str, float] = Field(default_factory=lambda: {"train": 0.8, "validation": 0.1, "test": 0.1})
    max_length: int = Field(64, ge=4, le=8192, description="Maximum tokens per example (prompt + completion)")
    train_on_prompt: bool = Field(False, description="Also compute the loss on prompt tokens (default: completion only)")
    deduplicate: bool = Field(True, description="Drop exact duplicate (prompt, completion) rows inside each split")
    on_contamination: Literal["report", "fail", "drop"] = Field(
        "report",
        description="What to do when a train/validation prompt also appears in an evaluation split: report it, "
        "fail the run, or drop the leaking rows from the training side",
    )
    max_train_samples: int | None = Field(None, ge=1)
    max_eval_samples: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _ratios(self) -> DataConfig:
        unknown = set(self.split_ratios) - {"train", "validation", "test"}
        if unknown:
            raise ValueError(f"unknown split names: {sorted(unknown)}")
        if any(v < 0 for v in self.split_ratios.values()) or self.split_ratios.get("train", 0) <= 0:
            raise ValueError("split_ratios must be non-negative with a positive 'train' share")
        return self


class TrainingConfig(_Strict):
    learning_rate: float = Field(4e-3, gt=0)
    batch_size: int = Field(16, ge=1, le=1024)
    eval_batch_size: int = Field(32, ge=1, le=1024)
    gradient_accumulation_steps: int = Field(1, ge=1, le=256)
    num_epochs: float = Field(16.0, gt=0)
    max_steps: int | None = Field(None, ge=1, description="Optimizer-step budget; overrides num_epochs when set")
    lr_scheduler: Literal["constant", "linear", "cosine"] = "cosine"
    warmup_steps: int = Field(0, ge=0)
    warmup_ratio: float = Field(0.05, ge=0.0, lt=1.0, description="Used when warmup_steps is 0")
    weight_decay: float = Field(0.0, ge=0.0)
    max_grad_norm: float | None = Field(1.0, gt=0)
    mixed_precision: Literal["off", "fp16", "bf16"] = Field("off", description="Applied on CUDA only; reported as not applied on CPU")
    logging_steps: int = Field(1, ge=1, description="Record train loss / LR every N optimizer steps")
    eval_steps: int = Field(10, ge=1, description="Compute validation loss every N optimizer steps")
    save_steps: int | None = Field(50, ge=1, description="Write a checkpoint every N optimizer steps (None = only the final one)")
    save_best: bool = Field(True, description="Track the checkpoint with the lowest validation loss")
    load_best_at_end: bool = Field(True, description="Evaluate / export the best checkpoint rather than the last step")
    keep_last_k: int = Field(2, ge=1, description="Keep the K most recent checkpoints (the best one is always kept)")
    early_stopping_patience: int | None = Field(None, ge=1, description="Stop after this many evaluations without improvement")
    early_stopping_min_delta: float = Field(0.0, ge=0.0)
    resume_from_checkpoint: str | None = Field(None, description="Checkpoint directory, or 'latest' to pick the newest in output_dir")


class LoraSettings(_Strict):
    r: int = Field(8, ge=1, le=512)
    alpha: int = Field(16, ge=1)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    target_modules: list[str] | None = Field(
        None, description="Module name suffixes to adapt. None = attention + MLP projections for GPT-2, PEFT's default otherwise"
    )
    bias: Literal["none", "all", "lora_only"] = "none"


class QuantizationSettings(_Strict):
    """QLoRA only (bitsandbytes 4-bit). Documented, NOT executed in this repository's CPU test-suite."""

    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: Literal["float16", "bfloat16"] = "bfloat16"


class DPOSettings(_Strict):
    beta: float = Field(0.1, gt=0, description="Strength of the implicit KL constraint towards the reference model")
    backend: Literal["auto", "trl", "native"] = Field(
        "auto", description="'trl' = TRL's DPOTrainer, 'native' = EvalBench's PyTorch loop, 'auto' = TRL when importable"
    )
    use_lora: bool = Field(False, description="Train a LoRA adapter as the policy instead of all weights")
    preferences_train_path: str | None = Field(None, description="JSONL of prompt/chosen/rejected. Default: bundled synthetic set")
    preferences_test_path: str | None = None


class EvalSettings(_Strict):
    generate: bool = Field(True, description="Also generate completions and score exact match / token F1")
    max_new_tokens: int = Field(12, ge=1, le=1024)
    n_resamples: int = Field(2000, ge=100, le=100000, description="Bootstrap resamples for confidence intervals")
    confidence: float = Field(0.95, gt=0.5, lt=1.0)
    keep_examples: int = Field(50, ge=0, description="Per-example rows stored in the report (statistics always use all)")


class FineTuneConfig(_Strict):
    name: str = "tiny-synthetic-demo"
    method: Method = "sft"
    seed: int = 0
    output_dir: str = Field(".evalbench/finetune/run", description="All artifacts stay under this local directory")
    model: ModelSource = Field(default_factory=ModelSource)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    lora: LoraSettings = Field(default_factory=LoraSettings)
    quantization: QuantizationSettings = Field(default_factory=QuantizationSettings)
    dpo: DPOSettings = Field(default_factory=DPOSettings)
    evaluation: EvalSettings = Field(default_factory=EvalSettings)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_threads: int | None = Field(
        None,
        ge=1,
        description="CPU threads PyTorch may use during the run. None = 1 for the tiny demo model (thread hand-off costs "
        "far more than it saves on such small matrices, and contention with other processes is ruinous), PyTorch's default otherwise",
    )

    @property
    def is_synthetic_demo(self) -> bool:
        """True when both the model and the data are the bundled synthetic ones."""
        if self.model.kind != "tiny":
            return False
        if self.method == "dpo":
            return self.dpo.preferences_train_path is None
        return self.data.train_path is None


def default_config(method: str = "sft", **overrides: Any) -> FineTuneConfig:
    """The tiny CPU demo configuration for ``method`` (hyper-parameters tuned to finish in seconds)."""
    base: dict[str, Any] = {"method": method, "name": f"tiny-synthetic-{method}"}
    if method in ("lora", "qlora"):
        # Adapters start at zero and have far fewer parameters, so they tolerate (and need) a larger LR.
        base["training"] = {"learning_rate": 5e-3, "num_epochs": 8}
        base["lora"] = {"r": 16, "alpha": 32}
    elif method == "dpo":
        base["training"] = {"learning_rate": 1e-3, "num_epochs": 2, "eval_steps": 5, "save_steps": 10}
    base.update(overrides)
    return FineTuneConfig.model_validate(base)


def load_config(path: str | Path) -> FineTuneConfig:
    """Load a YAML/JSON config. Relative data/model/output paths are resolved against the config file."""
    import yaml

    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("fine-tuning config must be a mapping")
    cfg = FineTuneConfig.model_validate(raw)
    base = p.resolve().parent

    def rel(value: str | None) -> str | None:
        if value is None or value == "latest":
            return value
        candidate = Path(value)
        return str(candidate if candidate.is_absolute() else (base / candidate))

    cfg.output_dir = rel(cfg.output_dir) or cfg.output_dir
    for field in ("train_path", "validation_path", "test_path"):
        setattr(cfg.data, field, rel(getattr(cfg.data, field)))
    cfg.dpo.preferences_train_path = rel(cfg.dpo.preferences_train_path)
    cfg.dpo.preferences_test_path = rel(cfg.dpo.preferences_test_path)
    cfg.model.tiny.corpus_path = rel(cfg.model.tiny.corpus_path)
    cfg.model.tiny.dialogues_path = rel(cfg.model.tiny.dialogues_path)
    cfg.training.resume_from_checkpoint = rel(cfg.training.resume_from_checkpoint)
    # A Hub id ("org/model") is not a path; only rewrite it when it points at an existing local directory.
    if cfg.model.name_or_path and (base / cfg.model.name_or_path).is_dir():
        cfg.model.name_or_path = str(base / cfg.model.name_or_path)
    return cfg
