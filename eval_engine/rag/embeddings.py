"""Embedding models behind one interface.

* :class:`HashingEmbedder` - the offline default. **A lightweight lexical embedding, not a neural model**:
  feature hashing of words and character n-grams into 384 dimensions. It captures word and sub-word
  overlap (so it tolerates inflections and typos better than exact keyword match) but knows nothing about
  synonyms or meaning. It needs no download, is deterministic across machines and makes the whole
  laboratory runnable without network access.
* :class:`SentenceTransformerEmbedder` - real neural sentence embeddings via ``sentence-transformers``.
  The package is an optional dependency; when it is missing the constructor raises
  :class:`EmbedderUnavailable` with instructions.
* :class:`ApiEmbedder` - any OpenAI-compatible ``POST {base_url}/embeddings`` endpoint.

All embedders return L2-normalised ``float32`` matrices, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np

from eval_engine.providers.redaction import redact
from eval_engine.rag.lexical import tokens
from eval_engine.rag.types import EMBEDDING_DIM, EmbedderSpec

HASHING_NOTE = "lightweight lexical embedding (feature hashing of words and character n-grams), not a neural model"


class EmbeddingError(RuntimeError):
    """An embedding request failed or returned something unusable."""


class EmbedderUnavailable(EmbeddingError):
    """The embedder cannot run in this environment (missing optional dependency, model or API key)."""


class EmbeddingDimensionError(EmbeddingError):
    """The embedder's dimension does not fit the vector column."""


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; all-zero rows stay zero (cosine with them is defined as 0)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class Embedder(ABC):
    """Interface every embedding backend implements."""

    name: str = "embedder"
    dimension: int = EMBEDDING_DIM
    is_neural: bool = False
    note: str = ""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dimension)`` L2-normalised float32 matrix."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    """Stable (index, sign) for a feature. BLAKE2 rather than ``hash()``: Python's string hash is salted
    per process, which would make vectors differ between the API and the worker."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


class HashingEmbedder(Embedder):
    """Signed feature hashing (the "hashing trick") over word and character n-gram counts.

    Features per text: word unigrams (weight 1), word bigrams (weight 0.5) and, unless
    ``char_ngrams=False``, character 3-5-grams of each word padded with ``<`` ``>`` (weight 0.3). Each
    feature's sub-linear term frequency ``1 + ln(tf)`` is added to ``hash(feature) mod dim`` with a
    hash-derived sign, which makes collisions cancel in expectation instead of accumulating.
    """

    is_neural = False
    note = HASHING_NOTE

    def __init__(self, dimension: int = EMBEDDING_DIM, *, char_ngrams: bool = True, name: str | None = None) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.dimension = dimension
        self.char_ngrams = char_ngrams
        self.name = name or ("hashing-v1" if char_ngrams else "hashing-word-v1")

    def features(self, text: str) -> Counter[tuple[str, float]]:
        words = tokens(text)
        feats: Counter[tuple[str, float]] = Counter()
        for word in words:
            feats[(f"w:{word}", 1.0)] += 1
            if self.char_ngrams:
                padded = f"<{word}>"
                for n in (3, 4, 5):
                    for i in range(len(padded) - n + 1):
                        feats[(f"c{n}:{padded[i : i + n]}", 0.3)] += 1
        for first, second in itertools.pairwise(words):
            feats[(f"b:{first} {second}", 0.5)] += 1
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float64)
        for row, text in enumerate(texts):
            for (feature, weight), count in self.features(text).items():
                index, sign = _bucket(feature, self.dimension)
                matrix[row, index] += sign * weight * (1.0 + math.log(count))
        return l2_normalize(matrix)


class SentenceTransformerEmbedder(Embedder):
    """Neural sentence embeddings from a Hugging Face ``sentence-transformers`` model.

    Untested in the default environment: the package is not installed and model weights are not
    downloaded automatically in offline deployments.
    """

    is_neural = True

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", *, batch_size: int = 64) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderUnavailable(
                "the 'sentence-transformers' package is not installed, so Hugging Face embedding models are "
                "unavailable in this environment. Install it (pip install sentence-transformers) and make the "
                f"model '{model}' available locally, or use the offline 'hashing' embedder."
            ) from exc
        try:
            self._model = SentenceTransformer(model)
        except Exception as exc:  # download / load failures surface as "unavailable", not as a crash
            raise EmbedderUnavailable(f"could not load sentence-transformers model '{model}': {type(exc).__name__}: {exc}") from exc
        self.name = model
        self.batch_size = batch_size
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        self.note = "neural sentence embedding (sentence-transformers)"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(np.asarray(vectors, dtype=np.float64))


class ApiEmbedder(Embedder):
    """Client for OpenAI-compatible embedding endpoints (``POST {base_url}/embeddings``).

    The API key is read from the environment variable *named* by ``api_key_env`` at call time and is never
    stored. Pass ``transport`` (e.g. ``httpx.MockTransport``) to test without a network.
    """

    is_neural = True

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key_env: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 64,
        timeout_s: float = 30.0,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise EmbeddingError("base_url must start with http:// or https://")
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.requested_dimensions = dimensions
        self.dimension = dimensions or 0  # 0 = unknown until the first response
        self.batch_size = batch_size
        self.note = "embedding served by an external API"
        env = env if env is not None else os.environ
        headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = env.get(api_key_env)
            if not key:
                raise EmbedderUnavailable(f"environment variable {api_key_env} is not set, so the embedding API cannot be called")
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.Client(timeout=timeout_s, headers=headers, transport=transport)

    def _request(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.name, "input": batch}
        if self.requested_dimensions:
            payload["dimensions"] = self.requested_dimensions
        try:
            response = self._client.post(f"{self.base_url}/embeddings", json=payload)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding request failed: {type(exc).__name__}: {redact(str(exc))}") from exc
        if response.status_code >= 400:
            raise EmbeddingError(f"embedding API returned HTTP {response.status_code}: {redact(response.text[:300])}")
        try:
            items = response.json()["data"]
            ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
            vectors = [[float(x) for x in item["embedding"]] for item in ordered]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingError(f"embedding API returned an unexpected payload ({type(exc).__name__})") from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(f"embedding API returned {len(vectors)} vectors for {len(batch)} inputs")
        return vectors

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        items = list(texts)
        for start in range(0, len(items), self.batch_size):
            rows.extend(self._request(items[start : start + self.batch_size]))
        if not rows:
            return np.zeros((0, self.dimension), dtype=np.float32)
        widths = {len(r) for r in rows}
        if len(widths) != 1 or 0 in widths:
            raise EmbeddingError(f"embedding API returned vectors of inconsistent or zero length: {sorted(widths)}")
        width = widths.pop()
        if self.dimension and width != self.dimension:
            raise EmbeddingDimensionError(f"embedding API returned {width}-d vectors but {self.dimension} were expected")
        self.dimension = width
        matrix = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise EmbeddingError("embedding API returned non-finite values")
        return l2_normalize(matrix)

    def close(self) -> None:
        self._client.close()


def create_embedder(spec: EmbedderSpec | None = None, *, env: Mapping[str, str] | None = None, transport: httpx.BaseTransport | None = None) -> Embedder:
    """Build the embedder described by ``spec`` (default: the offline hashing embedder)."""
    spec = spec or EmbedderSpec()
    if spec.kind == "hashing":
        if spec.model not in ("hashing-v1", "hashing-word-v1"):
            raise EmbeddingError(f"unknown hashing embedder '{spec.model}'. Available: hashing-v1, hashing-word-v1")
        return HashingEmbedder(spec.dimensions or EMBEDDING_DIM, char_ngrams=spec.model == "hashing-v1", name=spec.model)
    if spec.kind == "sentence-transformers":
        return SentenceTransformerEmbedder(spec.model, batch_size=spec.batch_size)
    if not spec.base_url:
        raise EmbeddingError("the API embedder needs base_url")
    return ApiEmbedder(
        spec.model,
        spec.base_url,
        api_key_env=spec.api_key_env,
        dimensions=spec.dimensions,
        batch_size=spec.batch_size,
        timeout_s=spec.timeout_s,
        env=env,
        transport=transport,
    )


def validate_embedding_dim(matrix: np.ndarray, expected: int = EMBEDDING_DIM, *, model: str = "") -> None:
    """Guard for persistence: the vector column has a fixed width, so anything else must be rejected
    before it reaches the database (pgvector would raise an opaque error; JSON storage would silently
    accept it and break later similarity queries)."""
    if matrix.ndim != 2 or matrix.shape[1] != expected:
        got = matrix.shape[1] if matrix.ndim == 2 else "?"
        raise EmbeddingDimensionError(
            f"embedding model '{model}' produces {got}-dimensional vectors but the vector store column is "
            f"{expected}-dimensional. Use a {expected}-d model (e.g. all-MiniLM-L6-v2) or request 'dimensions: {expected}'."
        )
