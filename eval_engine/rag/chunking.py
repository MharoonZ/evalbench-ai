"""Chunking with exact character provenance.

Both strategies return chunks that are *contiguous spans* of ``Document.text``: ``chunk.text ==
document.text[chunk.start_char:chunk.end_char]`` always holds, so a retrieved chunk can be highlighted in
its source and labelled evidence passages can be mapped onto chunks by offset arithmetic.

Sizes are measured in characters. That keeps chunk boundaries independent of any tokenizer (and therefore
of the embedding or generator model), which is what makes chunk ids stable across experiments.
"""

from __future__ import annotations

from eval_engine.providers.base import estimate_tokens
from eval_engine.rag.types import Chunk, ChunkingConfig, Document

Span = tuple[int, int]


def _trim(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def fixed_spans(text: str, size: int, overlap: int) -> list[Span]:
    """Sliding windows of ``size`` characters advancing by ``size - overlap``."""
    step = size - overlap
    spans: list[Span] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start += step
    return spans


def _split(text: str, start: int, end: int, size: int, separators: list[str]) -> list[Span]:
    """Split ``text[start:end]`` into pieces of at most ``size`` characters.

    The coarsest separator that occurs is tried first; a separator stays attached to the piece before it
    so that concatenating the pieces reproduces the span exactly. Pieces that are still too long are split
    with the next finer separator; the empty separator (or running out of separators) cuts hard.
    """
    if end - start <= size:
        return [(start, end)]
    for i, sep in enumerate(separators):
        if sep == "":
            break
        pieces: list[Span] = []
        cursor = start
        while True:
            hit = text.find(sep, cursor, end)
            if hit == -1:
                break
            pieces.append((cursor, hit + len(sep)))
            cursor = hit + len(sep)
        if not pieces:
            continue
        if cursor < end:
            pieces.append((cursor, end))
        out: list[Span] = []
        for s, e in pieces:
            out.extend(_split(text, s, e, size, separators[i + 1 :]))
        return out
    return [(s, min(s + size, end)) for s in range(start, end, size)]


def recursive_spans(text: str, size: int, overlap: int, separators: list[str]) -> list[Span]:
    """Greedily merge the pieces of :func:`_split` into chunks of at most ``size`` characters.

    A new chunk starts with the trailing pieces of the previous chunk whose combined length is at most
    ``overlap`` - so overlap respects separator boundaries and may be smaller than requested (it is 0 when
    the last piece alone is longer than ``overlap``).
    """
    pieces = _split(text, 0, len(text), size, separators)
    spans: list[Span] = []
    current: list[Span] = []
    for piece in pieces:
        if current and piece[1] - current[0][0] > size:
            spans.append((current[0][0], current[-1][1]))
            tail: list[Span] = []
            for prev in reversed(current):
                if current[-1][1] - prev[0] > overlap or piece[1] - prev[0] > size:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(piece)
    if current:
        spans.append((current[0][0], current[-1][1]))
    return spans


def chunk_id(doc_key: str, config_hash: str, index: int) -> str:
    return f"{doc_key}#{config_hash}#{index}"


def chunk_document(document: Document, config: ChunkingConfig, *, config_hash: str | None = None) -> list[Chunk]:
    """Chunk one document.

    ``config_hash`` namespaces the chunk ids. It defaults to the chunking configuration hash; an index
    passes the hash of (chunking configuration, embedding model) so that the same text embedded by two
    models yields two distinct, stable sets of ids.
    """
    text = document.text
    if config.strategy == "fixed":
        spans = fixed_spans(text, config.chunk_size, config.chunk_overlap)
    else:
        spans = recursive_spans(text, config.chunk_size, config.chunk_overlap, config.separators)
    digest = config_hash or config.config_hash()
    chunks: list[Chunk] = []
    for start, end in spans:
        s, e = _trim(text, start, end)
        if s >= e:
            continue
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=chunk_id(document.doc_key, digest, index),
                doc_key=document.doc_key,
                index=index,
                text=text[s:e],
                start_char=s,
                end_char=e,
                token_count=estimate_tokens(text[s:e]),
            )
        )
    return chunks


def chunk_documents(documents: list[Document], config: ChunkingConfig, *, config_hash: str | None = None) -> list[Chunk]:
    return [c for doc in documents for c in chunk_document(doc, config, config_hash=config_hash)]
