"""Token accounting and prompt synthesis.

Three sources of token counts exist, in decreasing order of trust:

1. ``provider``  - the ``usage`` object returned by the server (authoritative for billing and throughput);
2. ``tokenizer`` - a *local* tokenizer file configured by the user (exact for that tokenizer, but chat
   templates add a few tokens the server counts and we do not);
3. ``estimated`` - a 4-characters-per-token heuristic. Useful for orders of magnitude only and always
   labelled.

The mock server uses the same heuristic as its "tokenizer", which is why a prompt synthesised for N
estimated tokens is reported by the mock as exactly N prompt tokens.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Protocol

from eval_engine.inference.types import TokenSource

CHARS_PER_TOKEN = 4

# Original, meaningless filler vocabulary: prompts are synthetic load, not natural language data.
_WORDS = (
    "amber", "basin", "cedar", "delta", "ember", "fjord", "grove", "haven", "inlet", "jetty", "knoll",
    "lumen", "marsh", "north", "ocean", "prism", "quill", "ridge", "shoal", "tidal", "umbra", "vapor",
    "woven", "xenon", "yield", "zonal", "river", "stone", "cloud", "field", "light", "sound",
)  # fmt: skip
PROMPT_PREFIX = "Continue this synthetic benchmark text: "


class TokenizerUnavailable(RuntimeError):
    """The configured local tokenizer could not be loaded."""


class TokenCounter(Protocol):
    source: TokenSource

    def count(self, text: str) -> int: ...


def estimate_tokens(text: str) -> int:
    """Heuristic token count: ``ceil(len(text) / 4)``. Always reported as ``estimated``."""
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


class HeuristicCounter:
    source = TokenSource.ESTIMATED

    def count(self, text: str) -> int:
        return estimate_tokens(text)


class LocalTokenizerCounter:
    """Counts with a tokenizer loaded from a local file or directory. Never downloads anything."""

    source = TokenSource.TOKENIZER

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            raise TokenizerUnavailable(
                f"tokenizer path '{path}' does not exist (only local files are loaded)"
            )
        self._tok: Any
        try:
            if p.is_file():
                from tokenizers import Tokenizer

                self._tok = Tokenizer.from_file(str(p))
                self._kind = "tokenizers"
            elif (p / "tokenizer.json").is_file():
                from tokenizers import Tokenizer

                self._tok = Tokenizer.from_file(str(p / "tokenizer.json"))
                self._kind = "tokenizers"
            else:
                from transformers import AutoTokenizer

                self._tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
                self._kind = "transformers"
        except TokenizerUnavailable:
            raise
        except Exception as exc:
            raise TokenizerUnavailable(
                f"cannot load tokenizer from '{path}': {type(exc).__name__}: {exc}"
            ) from exc

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._kind == "tokenizers":
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return len(self._tok.encode(text, add_special_tokens=False))


def make_counter(tokenizer_path: str | None) -> TokenCounter:
    """The best available *client-side* counter (used only when the provider reports no usage)."""
    return LocalTokenizerCounter(tokenizer_path) if tokenizer_path else HeuristicCounter()


def _filler(rng: random.Random, n_chars: int) -> str:
    parts: list[str] = []
    size = 0
    while size - 1 < n_chars:  # joined length is size - 1 (no trailing separator)
        word = rng.choice(_WORDS)
        parts.append(word)
        size += len(word) + 1
    return " ".join(parts)


def synthesize_prompt(target_tokens: int, counter: TokenCounter, *, seed: int = 0, index: int = 0) -> str:
    """Build a deterministic prompt whose length is ``target_tokens`` according to ``counter``.

    With the heuristic counter the result is exact by construction (``4 * target`` characters). With a
    real tokenizer the text is grown and then trimmed word by word, so the count is the largest value
    ``<= target`` reachable at a word boundary (usually exact, at worst a couple of tokens short).
    """
    if target_tokens < 1:
        raise ValueError("target_tokens must be >= 1")
    rng = random.Random(f"{seed}:{index}")
    if counter.source == TokenSource.ESTIMATED:
        n_chars = target_tokens * CHARS_PER_TOKEN
        text = PROMPT_PREFIX + _filler(rng, n_chars)
        if n_chars <= len(PROMPT_PREFIX):
            text = _filler(rng, n_chars)
        text = text[:n_chars]
        # A trailing space would be stripped by some servers and change the count; make it a letter.
        return text[:-1] + "x" if text.endswith(" ") else text
    words = (PROMPT_PREFIX + _filler(rng, target_tokens * 8)).split(" ")
    lo, hi = 1, len(words)
    while lo < hi:  # largest prefix whose token count does not exceed the target
        mid = (lo + hi + 1) // 2
        if counter.count(" ".join(words[:mid])) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo])
