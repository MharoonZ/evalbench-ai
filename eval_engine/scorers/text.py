"""Text normalization and overlap helpers shared by deterministic scorers."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)
_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?|[-+]?\.\d+")


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: NFKC, lowercase, strip punctuation, articles and extra whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return normalize_answer(text).split()


def token_f1(prediction: str, reference: str) -> tuple[float, float, float]:
    """Return (precision, recall, f1) over normalized token multisets (SQuAD definition)."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        same = float(pred == ref)
        return same, same, same
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return precision, recall, 2 * precision * recall / (precision + recall)


def extract_numbers(text: str) -> list[float]:
    values = []
    for match in _NUMBER.findall(text):
        raw = match.replace(",", "")
        percent = raw.endswith("%")
        try:
            value = float(raw.rstrip("%"))
        except ValueError:
            continue
        values.append(value / 100 if percent else value)
    return values
