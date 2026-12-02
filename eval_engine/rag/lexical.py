"""Small, dependency-free lexical helpers shared by the RAG heuristics.

Everything here is deliberately simple and deterministic: lower-cased alphanumeric tokens, a short
English stop-word list and a one-rule plural normaliser. These helpers power the *lexical heuristics*
(reranker, faithfulness, relevance, the offline mock generator); they are not a linguistic model.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")
_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_ABBREVIATIONS = frozenset(["dr", "mr", "mrs", "ms", "prof", "st", "no", "vs", "etc", "e.g", "i.e", "fig", "approx"])

STOPWORDS: frozenset[str] = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "many", "much", "may", "might", "must", "of", "on", "or", "shall", "should", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "whose", "why", "will", "with", "would", "you", "your", "about", "after", "all", "also", "any", "each", "per", "not", "no", "nor", "only", "own", "same", "such", "too", "very", "just", "over", "under", "again", "once", "here", "both", "more", "most", "other", "some", "during", "before", "between", "through", "while", "above", "below", "up", "down", "out", "off"]
)


def tokens(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens, in order. Used verbatim by BM25."""
    return _TOKEN.findall(text.lower())


def stem(token: str) -> str:
    """Strip a plural ``s`` (``chambers`` -> ``chamber``). Intentionally minimal and predictable."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss") and not token.isdigit():
        return token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    """Tokens without stop words, lightly stemmed."""
    return [stem(t) for t in tokens(text) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split into sentences / lines.

    Boundaries are line breaks and sentence punctuation (optionally followed by a closing quote or
    bracket) before whitespace and a capital letter, digit or opening quote/bracket. A period after a
    known abbreviation (``Dr.``, ``No.``, ``e.g.`` ...) or a single capital letter (initials) is not a
    boundary. Leading list bullets and heading marks are kept; callers strip them if they care.
    """
    out: list[str] = []
    for line in text.split("\n"):
        start = 0
        for match in _BOUNDARY.finditer(line):
            before = line[start : match.start() + 1]
            last_word = before.rsplit(None, 1)[-1].rstrip(".").lower() if before.strip() else ""
            if match.group(0)[0] == "." and (last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha())):
                continue
            out.append(line[start : match.end()].strip())
            start = match.end()
        out.append(line[start:].strip())
    return [s for s in out if s]


def coverage(needle: str, haystack: str) -> float | None:
    """Fraction of the distinct content tokens of ``needle`` that occur in ``haystack``.

    ``None`` when ``needle`` has no content tokens (nothing to measure).
    """
    need = set(content_tokens(needle))
    if not need:
        return None
    hay = set(content_tokens(haystack))
    return len(need & hay) / len(need)


def numbers(text: str) -> set[str]:
    """Digit sequences of a text with thousands separators removed (``1,860`` -> ``1860``)."""
    return set(re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)))
