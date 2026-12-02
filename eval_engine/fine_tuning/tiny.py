"""The offline demonstration model: a tiny GPT-2-style causal LM with a tokenizer trained on the fly.

Everything is built locally from a ``transformers`` config (random initialisation) and the ``tokenizers``
library - no Hub download. The model has a few hundred thousand parameters and is "pre-trained" for a
few seconds on a synthetic corpus. It exists to exercise the *pipeline* (data checks, training loops,
adapters, checkpoints, evaluation); its outputs say nothing about the quality of any real model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval_engine.fine_tuning.config import TinyModelConfig, benchmark_dir
from eval_engine.fine_tuning.errors import DataValidationError, FineTuningError

PAD, UNK, BOS, EOS = "<|pad|>", "<|unk|>", "<|bos|>", "<|end|>"
ROLE_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>")
# Every turn is "<|role|> content <|end|> "; the generation prompt is "<|assistant|> ". The rendered prompt
# is therefore an exact prefix of the rendered conversation, which is what completion-only loss masking
# relies on (see data.encode_completion).
TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '<|' + m['role'] + '|> ' + m['content'] + ' <|end|> ' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|> ' }}{% endif %}"
)
DISCLAIMER = (
    "Synthetic tiny-model demonstration: a randomly initialised ~300k-parameter GPT-2-style model trained on "
    "an invented corpus, on CPU. It demonstrates that the pipeline works, not model quality."
)


def read_corpus(cfg: TinyModelConfig) -> tuple[list[str], list[list[dict[str, str]]]]:
    """Return (plain sentences, chat dialogues) used for tokenizer training and pre-training."""
    corpus_path = Path(cfg.corpus_path) if cfg.corpus_path else benchmark_dir() / "pretrain_corpus.txt"
    dialogues_path = Path(cfg.dialogues_path) if cfg.dialogues_path else (None if cfg.corpus_path else benchmark_dir() / "pretrain_dialogues.jsonl")
    try:
        lines = [ln.strip() for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError as exc:
        raise DataValidationError(f"cannot read the pre-training corpus {corpus_path}: {exc.strerror or exc}") from exc
    if not lines:
        raise DataValidationError(f"the pre-training corpus {corpus_path} is empty")
    dialogues: list[list[dict[str, str]]] = []
    if dialogues_path is not None:
        try:
            for ln in dialogues_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    dialogues.append(json.loads(ln)["messages"])
        except (OSError, ValueError, KeyError) as exc:
            raise DataValidationError(f"cannot read the pre-training dialogues {dialogues_path}: {exc}") from exc
    return lines, dialogues


def build_tiny_tokenizer(texts: Sequence[str], cfg: TinyModelConfig | None = None) -> Any:
    """Train a tokenizer with the ``tokenizers`` library and wrap it for ``transformers``.

    ``wordlevel`` (default) maps whitespace-separated words to ids, which keeps sequences short enough for
    a CPU demo; ``bpe`` trains a byte-level BPE vocabulary like GPT-2's.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    cfg = cfg or TinyModelConfig()
    specials = [PAD, UNK, BOS, EOS, *ROLE_TOKENS]
    if cfg.tokenizer == "bpe":
        tok = Tokenizer(models.BPE(unk_token=UNK))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tok.decoder = decoders.ByteLevel()
        trainer: Any = trainers.BpeTrainer(
            vocab_size=cfg.bpe_vocab_size, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
        )
    else:
        tok = Tokenizer(models.WordLevel(unk_token=UNK))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.WordLevelTrainer(special_tokens=specials, show_progress=False)
    # Sorting makes the vocabulary independent of the order in which sentences are supplied.
    tok.train_from_iterator(sorted(set(texts)), trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token=PAD, unk_token=UNK, bos_token=BOS, eos_token=EOS, additional_special_tokens=list(ROLE_TOKENS)
    )
    fast.chat_template = TINY_CHAT_TEMPLATE
    fast.model_max_length = cfg.n_positions
    return fast


def build_tiny_model(tokenizer: Any, cfg: TinyModelConfig | None = None, *, seed: int = 0) -> Any:
    """Randomly initialised GPT-2 architecture sized by ``cfg`` (deterministic for a given seed)."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = cfg or TinyModelConfig()
    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=cfg.n_positions,
        n_embd=cfg.n_embd,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        resid_pdrop=cfg.dropout,
        embd_pdrop=cfg.dropout,
        attn_pdrop=cfg.dropout,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config)


def pretrain_tiny(
    model: Any, tokenizer: Any, lines: Sequence[str], dialogues: Sequence[list[dict[str, str]]], cfg: TinyModelConfig, *, seed: int = 0
) -> list[float]:
    """Brief next-token pre-training on the synthetic corpus; returns the loss of every step.

    The point is only to give fine-tuning a non-random starting point (a "base checkpoint") so that the
    base-vs-tuned comparison and LoRA (which cannot fix a random base on its own) are meaningful.
    """
    import torch

    if cfg.pretrain_steps == 0:
        return []
    eos = int(tokenizer.eos_token_id)
    sequences = [[*tokenizer(line, add_special_tokens=False)["input_ids"], eos] for line in lines]
    for messages in dialogues:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        sequences.append(list(tokenizer(text, add_special_tokens=False)["input_ids"]))
    sequences = [s[: cfg.n_positions] for s in sequences if len(s) >= 2]
    if not sequences:
        raise FineTuningError("the pre-training corpus produced no usable sequences")
    device = next(model.parameters()).device
    pad = int(tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(seed + 7919)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.pretrain_learning_rate)
    losses: list[float] = []
    model.train()
    for _ in range(cfg.pretrain_steps):
        picks = torch.randint(0, len(sequences), (cfg.pretrain_batch_size,), generator=generator).tolist()
        batch = [sequences[i] for i in picks]
        width = max(len(s) for s in batch)
        ids = torch.full((len(batch), width), pad, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for row, seq in enumerate(batch):
            ids[row, : len(seq)] = torch.tensor(seq)
            labels[row, : len(seq)] = torch.tensor(seq)
        out = model(input_ids=ids.to(device), attention_mask=(labels != -100).long().to(device), labels=labels.to(device))
        optimizer.zero_grad(set_to_none=True)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(out.loss.detach()))
    model.eval()
    return losses
