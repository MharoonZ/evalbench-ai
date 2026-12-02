"""Retrieval: BM25, dense cosine search, reciprocal rank fusion and reranking.

Ties are always broken by chunk id so that rankings are reproducible.
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from eval_engine.core.types import checksum
from eval_engine.rag.chunking import chunk_documents
from eval_engine.rag.embeddings import Embedder, EmbeddingError, HashingEmbedder
from eval_engine.rag.lexical import content_tokens, tokens
from eval_engine.rag.types import Chunk, ChunkingConfig, Document, RetrievalConfig, ScoredChunk

Hit = tuple[str, float]
"""(chunk_id, score), best first."""


class RerankerUnavailable(RuntimeError):
    """The requested reranker cannot run in this environment."""


def index_config_hash(chunking: ChunkingConfig, embedding_label: str) -> str:
    """Identity of an index = chunking configuration + embedding model (16 hex chars)."""
    return checksum({"chunking": chunking.config_hash(), "embedding": embedding_label})[:16]


# ------------------------------------------------------------------------------------------- BM25


class BM25Index:
    """Okapi BM25 over lower-cased alphanumeric tokens (no stemming, no stop-word removal).

    ``score(q, d) = Σ_{t ∈ q} idf(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 - b + b · |d| / avgdl))``

    with ``idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`` (the non-negative "Lucene" variant, so a
    term that occurs in most chunks can never make a matching chunk rank below a non-matching one).
    Repeated query terms count once per occurrence in the query. Chunks with a score of 0 are not returned.
    """

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids = [c.chunk_id for c in chunks]
        self._tf = [Counter(tokens(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self.n = len(chunks)
        self.avgdl = sum(self._len) / self.n if self.n else 0.0
        self.df: Counter[str] = Counter()
        for tf in self._tf:
            self.df.update(tf.keys())

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query: str, position: int) -> float:
        tf, length = self._tf[position], self._len[position]
        norm = self.k1 * (1 - self.b + self.b * length / self.avgdl) if self.avgdl else self.k1
        total = 0.0
        for term in tokens(query):
            freq = tf.get(term, 0)
            if freq:
                total += self.idf(term) * freq * (self.k1 + 1) / (freq + norm)
        return total

    def search(self, query: str, k: int) -> list[Hit]:
        scored = [(self.ids[i], self.score(query, i)) for i in range(self.n)]
        hits = sorted((h for h in scored if h[1] > 0), key=lambda h: (-h[1], h[0]))
        return hits[:k]


# ------------------------------------------------------------------------------------------ dense


class DenseBackend(Protocol):
    """Nearest-neighbour search by cosine similarity. Implemented in memory here and in SQL (pgvector)
    by the API service."""

    def search(self, query_vector: np.ndarray, k: int) -> list[Hit]: ...


class NumpyDenseBackend:
    """Exact cosine search over an in-memory matrix of L2-normalised vectors."""

    def __init__(self, ids: Sequence[str], matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != len(ids):
            raise ValueError("matrix must have one row per chunk id")
        self.ids = list(ids)
        self.matrix = matrix.astype(np.float32, copy=False)

    def search(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        if not self.ids:
            return []
        if query_vector.shape[0] != self.matrix.shape[1]:
            raise EmbeddingError(f"query vector has {query_vector.shape[0]} dimensions but the index has {self.matrix.shape[1]}")
        norm = float(np.linalg.norm(query_vector))
        sims = self.matrix @ (query_vector / norm if norm else query_vector)
        order = sorted(range(len(self.ids)), key=lambda i: (-float(sims[i]), self.ids[i]))[:k]
        return [(self.ids[i], float(sims[i])) for i in order]


# ----------------------------------------------------------------------------------------- fusion


def reciprocal_rank_fusion(rankings: dict[str, list[str]], weights: dict[str, float] | None = None, *, rrf_k: int = 60) -> list[Hit]:
    """Weighted reciprocal rank fusion (Cormack, Clarke & Büttcher 2009).

    ``score(d) = Σ_r w_r / (rrf_k + rank_r(d))`` with 1-based ranks; a retriever that did not return ``d``
    contributes nothing. Only ranks are used, so BM25 scores and cosine similarities never need to be put
    on a common scale.
    """
    weights = weights or {}
    fused: dict[str, float] = {}
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        if weight == 0:
            continue
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + weight / (rrf_k + rank)
    return sorted(fused.items(), key=lambda h: (-h[1], h[0]))


# -------------------------------------------------------------------------------------- reranking


class Reranker(ABC):
    name: str = "reranker"

    @abstractmethod
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text (higher = more relevant)."""


class LexicalReranker(Reranker):
    """Deterministic offline reranker - a heuristic, not a learned model.

    ``score = coverage + 0.5 · bigram_coverage`` where *coverage* is the fraction of distinct query content
    tokens (stop words removed, plural-stripped) present in the chunk and *bigram_coverage* the fraction of
    adjacent query content-token pairs that also occur adjacently in the chunk. It rewards chunks that
    contain *all* the query's content words, close together, which BM25's additive scoring and a hashed
    bag-of-n-grams embedding both under-weight.
    """

    name = "lexical"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = content_tokens(query)
        q_set = set(q)
        q_bigrams = set(itertools.pairwise(q))
        out: list[float] = []
        for text in texts:
            t = content_tokens(text)
            cov = len(q_set & set(t)) / len(q_set) if q_set else 0.0
            bi = len(q_bigrams & set(itertools.pairwise(t))) / len(q_bigrams) if q_bigrams else 0.0
            out.append(cov + 0.5 * bi)
        return out


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranking via ``sentence-transformers``. Untested in the default environment (the
    package is not installed); the constructor raises :class:`RerankerUnavailable` in that case."""

    name = "cross-encoder"

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerUnavailable(
                "cross-encoder reranking needs the 'sentence-transformers' package, which is not installed in this "
                "environment. Install it and make the model available locally, or use the offline 'lexical' reranker."
            ) from exc
        try:
            self._model = CrossEncoder(model)
        except Exception as exc:
            raise RerankerUnavailable(f"could not load cross-encoder '{model}': {type(exc).__name__}: {exc}") from exc

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


def create_reranker(config: RetrievalConfig) -> Reranker | None:
    if config.reranker == "none":
        return None
    if config.reranker == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(config.reranker_model or "cross-encoder/ms-marco-MiniLM-L-6-v2")


# -------------------------------------------------------------------------------------- retriever


class Retriever:
    """Runs one retrieval configuration against a set of chunks.

    Keyword search always runs in Python over ``chunks``; dense search is delegated to ``dense`` so the
    same code serves an in-memory NumPy index and a pgvector-backed one.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        config: RetrievalConfig,
        *,
        embedder: Embedder | None = None,
        dense: DenseBackend | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config
        self.chunks = {c.chunk_id: c for c in chunks}
        self.embedder = embedder
        self.dense = dense
        self.reranker = reranker if reranker is not None else create_reranker(config)
        needs_dense = config.strategy == "dense" or (config.strategy == "hybrid" and config.dense_weight > 0)
        if needs_dense and (embedder is None or dense is None):
            raise ValueError(f"'{config.strategy}' retrieval needs an embedder and a dense backend")
        self._needs_dense = needs_dense
        self._needs_bm25 = config.strategy == "bm25" or (config.strategy == "hybrid" and config.bm25_weight > 0)
        self.bm25 = BM25Index(list(chunks), k1=config.bm25_k1, b=config.bm25_b) if self._needs_bm25 else None

    def retrieve(self, query: str) -> list[ScoredChunk]:
        cfg = self.config
        fetch = cfg.candidates if (cfg.strategy == "hybrid" or self.reranker is not None) else cfg.top_k
        bm25_hits: list[Hit] = self.bm25.search(query, fetch) if self.bm25 is not None else []
        dense_hits: list[Hit] = []
        if self._needs_dense:
            assert self.embedder is not None and self.dense is not None
            dense_hits = [h for h in self.dense.search(self.embedder.embed_query(query), fetch) if h[0] in self.chunks]
        bm25_rank = {cid: (rank, score) for rank, (cid, score) in enumerate(bm25_hits, start=1)}
        dense_rank = {cid: (rank, score) for rank, (cid, score) in enumerate(dense_hits, start=1)}

        if cfg.strategy == "bm25":
            first = bm25_hits
        elif cfg.strategy == "dense":
            first = dense_hits
        else:
            first = reciprocal_rank_fusion(
                {"bm25": [h[0] for h in bm25_hits], "dense": [h[0] for h in dense_hits]},
                {"bm25": cfg.bm25_weight, "dense": cfg.dense_weight},
                rrf_k=cfg.rrf_k,
            )
        first_scores = dict(first)
        ranked = first
        retriever: str = cfg.strategy
        rerank_scores: dict[str, float] = {}
        if self.reranker is not None and first:
            pool = first[:fetch]
            scores = self.reranker.score(query, [self.chunks[cid].text for cid, _ in pool])
            rerank_scores = {cid: s for (cid, _), s in zip(pool, scores, strict=True)}
            prior = {cid: pos for pos, (cid, _) in enumerate(pool)}
            # stable: equal rerank scores keep the first-stage order
            ranked = sorted(((cid, rerank_scores[cid]) for cid, _ in pool), key=lambda h: (-h[1], prior[h[0]]))
            retriever = f"{cfg.strategy}+rerank"

        out: list[ScoredChunk] = []
        for rank, (cid, score) in enumerate(ranked[: cfg.top_k], start=1):
            chunk = self.chunks[cid]
            components: dict[str, float | int | None] = {}
            if cid in bm25_rank:
                components["bm25"], components["bm25_rank"] = bm25_rank[cid][1], bm25_rank[cid][0]
            if cid in dense_rank:
                components["dense"], components["dense_rank"] = dense_rank[cid][1], dense_rank[cid][0]
            if cfg.strategy == "hybrid":
                components["rrf"] = first_scores[cid]
            if rerank_scores:
                components["rerank"] = rerank_scores[cid]
            out.append(
                ScoredChunk(
                    chunk_id=cid,
                    doc_key=chunk.doc_key,
                    text=chunk.text,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    rank=rank,
                    score=float(score),
                    retriever=retriever,
                    scores=components,
                )
            )
        return out


class InMemoryIndex:
    """A fully local index: chunks + embedding matrix. This is what the SDK and the CLI use."""

    def __init__(self, documents: Sequence[Document], chunks: Sequence[Chunk], embedder: Embedder, matrix: np.ndarray, chunking: ChunkingConfig) -> None:
        self.documents = {d.doc_key: d for d in documents}
        self.chunks = list(chunks)
        self.embedder = embedder
        self.matrix = matrix
        self.chunking = chunking
        self.config_hash = index_config_hash(chunking, embedder.name)
        self.dense = NumpyDenseBackend([c.chunk_id for c in self.chunks], matrix)

    @classmethod
    def build(cls, documents: Sequence[Document], chunking: ChunkingConfig | None = None, embedder: Embedder | None = None) -> InMemoryIndex:
        chunking = chunking or ChunkingConfig()
        embedder = embedder or HashingEmbedder()
        keys = [d.doc_key for d in documents]
        if len(set(keys)) != len(keys):
            raise ValueError("document ids (doc_key) must be unique within an index")
        chunks = chunk_documents(list(documents), chunking, config_hash=index_config_hash(chunking, embedder.name))
        matrix = embedder.embed([c.text for c in chunks]) if chunks else np.zeros((0, embedder.dimension), dtype=np.float32)
        return cls(documents, chunks, embedder, matrix, chunking)

    def retriever(self, config: RetrievalConfig | None = None, *, reranker: Reranker | None = None) -> Retriever:
        return Retriever(self.chunks, config or RetrievalConfig(), embedder=self.embedder, dense=self.dense, reranker=reranker)

    def search(self, query: str, config: RetrievalConfig | None = None) -> list[ScoredChunk]:
        return self.retriever(config).retrieve(query)
