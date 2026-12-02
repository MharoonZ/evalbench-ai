"""Embedders, BM25 (hand-computed reference values), dense search, RRF, reranking and the retriever."""

from __future__ import annotations

import json
import math

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from eval_engine.rag import (
    EMBEDDING_DIM,
    ApiEmbedder,
    BM25Index,
    Chunk,
    ChunkingConfig,
    CrossEncoderReranker,
    Document,
    EmbedderSpec,
    EmbedderUnavailable,
    EmbeddingDimensionError,
    EmbeddingError,
    HashingEmbedder,
    InMemoryIndex,
    LexicalReranker,
    NumpyDenseBackend,
    RerankerUnavailable,
    RetrievalConfig,
    Retriever,
    SentenceTransformerEmbedder,
    create_embedder,
    create_reranker,
    index_config_hash,
    reciprocal_rank_fusion,
    validate_embedding_dim,
)
from eval_engine.rag.embeddings import HASHING_NOTE, l2_normalize


def chunk(key: str, text: str) -> Chunk:
    return Chunk(chunk_id=key, doc_key=key.split("#")[0], index=0, text=text, start_char=0, end_char=len(text), token_count=1)


def doc(key: str, text: str) -> Document:
    return Document(doc_key=key, source_type="txt", text=text, content_sha256="0" * 64)


# ----------------------------------------------------------------------------------------- embeddings


def test_hashing_embedder_is_deterministic_normalised_and_lexical() -> None:
    emb = HashingEmbedder()
    assert emb.dimension == EMBEDDING_DIM == 384 and emb.name == "hashing-v1" and emb.is_neural is False
    assert "not a neural model" in emb.note == HASHING_NOTE
    texts = ["Chamber Borage cooling failure", "cooling failure in chamber borage", "annual membership fees", "chambers", ""]
    m = emb.embed(texts)
    assert m.shape == (5, 384) and m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m[:4], axis=1), 1.0, atol=1e-6) and not m[4].any()  # empty text -> zero vector
    np.testing.assert_array_equal(m, HashingEmbedder().embed(texts))  # no per-process hash salt
    np.testing.assert_array_equal(emb.embed_query(texts[0]), m[0])
    sims = m @ m.T
    assert sims[0, 1] > 0.8 > 0.3 > abs(sims[0, 2])  # same words, different order vs unrelated text
    # character n-grams give partial credit for an inflected form; the word-only variant gives none
    assert sims[0, 3] > 0.1
    words = HashingEmbedder(char_ngrams=False)
    assert words.name == "hashing-word-v1"
    w = words.embed(["chamber", "chambers", "chamber"])
    assert float(w[0] @ w[1]) == pytest.approx(0.0, abs=1e-6) and float(w[0] @ w[2]) == pytest.approx(1.0)
    assert HashingEmbedder(64).embed(["a b"]).shape == (1, 64)
    with pytest.raises(ValueError):
        HashingEmbedder(4)


def test_hashing_embedder_reference_vector() -> None:
    """One word, words-only: exactly one bucket is set, with the sign and index of the BLAKE2 hash."""
    import hashlib

    value = int.from_bytes(hashlib.blake2b(b"w:seed", digest_size=8).digest(), "big")
    vec = HashingEmbedder(char_ngrams=False).embed(["Seed"])[0]
    expected = np.zeros(384, dtype=np.float32)
    expected[value % 384] = 1.0 if (value >> 63) & 1 else -1.0
    np.testing.assert_array_equal(vec, expected)
    # "seed seed": unigram tf=2 -> 1+ln2 ; bigram "seed seed" weight 0.5 -> a second bucket (or the same one)
    two = HashingEmbedder(char_ngrams=False).embed(["seed seed"])[0]
    assert np.count_nonzero(two) in (1, 2) and float(np.linalg.norm(two)) == pytest.approx(1.0)
    if np.count_nonzero(two) == 2:
        ratio = sorted(np.abs(two[np.nonzero(two)]))
        assert ratio[1] / ratio[0] == pytest.approx((1 + math.log(2)) / 0.5, rel=1e-5)


def test_l2_normalize_and_dimension_validation() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])
    validate_embedding_dim(np.zeros((2, 384)))
    with pytest.raises(EmbeddingDimensionError, match="1536-dimensional vectors but the vector store column is 384"):
        validate_embedding_dim(np.zeros((2, 1536)), model="text-embedding-3-small")
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding_dim(np.zeros(384))


def test_sentence_transformers_is_reported_unavailable() -> None:
    with pytest.raises(EmbedderUnavailable, match="'sentence-transformers' package is not installed"):
        SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    with pytest.raises(EmbedderUnavailable):
        create_embedder(EmbedderSpec(kind="sentence-transformers", model="all-MiniLM-L6-v2"))
    with pytest.raises(RerankerUnavailable, match="sentence-transformers"):
        CrossEncoderReranker()
    with pytest.raises(RerankerUnavailable):
        create_reranker(RetrievalConfig(reranker="cross-encoder"))


def test_create_embedder_validation() -> None:
    assert create_embedder().name == "hashing-v1"
    assert create_embedder(EmbedderSpec(model="hashing-word-v1")).name == "hashing-word-v1"
    with pytest.raises(EmbeddingError, match="unknown hashing embedder"):
        create_embedder(EmbedderSpec(model="bert"))
    with pytest.raises(EmbeddingError, match="needs base_url"):
        create_embedder(EmbedderSpec(kind="api", model="m"))
    with pytest.raises(ValidationError):
        EmbedderSpec(kind="word2vec")  # type: ignore[arg-type]
    assert EmbedderSpec(kind="api", model="m", dimensions=384).label == "api:m@384"


def _api(handler, **kw) -> ApiEmbedder:  # type: ignore[no-untyped-def]
    return ApiEmbedder("embed-small", "https://emb.example/v1/", transport=httpx.MockTransport(handler), **kw)


def test_api_embedder_request_shape_batching_and_ordering() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"url": str(request.url), "auth": request.headers.get("authorization"), **body})
        # return items in reverse order: the client must sort by "index"
        data = [{"index": i, "embedding": [float(len(t)), 0.0, 0.0]} for i, t in enumerate(body["input"])][::-1]
        return httpx.Response(200, json={"data": data, "model": body["model"]})

    emb = _api(handler, api_key_env="EMB_KEY", env={"EMB_KEY": "sk-test-123"}, batch_size=2, dimensions=3)
    out = emb.embed(["a", "bb", "ccc"])
    assert [s["input"] for s in seen] == [["a", "bb"], ["ccc"]]
    assert seen[0]["url"] == "https://emb.example/v1/embeddings" and seen[0]["auth"] == "Bearer sk-test-123"
    assert seen[0]["model"] == "embed-small" and seen[0]["dimensions"] == 3
    np.testing.assert_allclose(out, [[1, 0, 0]] * 3)  # L2-normalised, in input order
    assert emb.dimension == 3 and emb.is_neural is True
    assert emb.embed([]).shape == (0, 3)
    emb.close()


def test_api_embedder_failures() -> None:
    def error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key sk-secret-abcdef1234567890"}})

    with pytest.raises(EmbeddingError, match="HTTP 401"):
        _api(error).embed(["x"])

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingError, match="embedding request failed: ConnectError"):
        _api(boom).embed(["x"])
    with pytest.raises(EmbeddingError, match="unexpected payload"):
        _api(lambda r: httpx.Response(200, json={"oops": []})).embed(["x"])
    with pytest.raises(EmbeddingError, match="unexpected payload"):
        _api(lambda r: httpx.Response(200, text="<html>")).embed(["x"])
    with pytest.raises(EmbeddingError, match="1 vectors for 2 inputs"):
        _api(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})).embed(["x", "y"])
    with pytest.raises(EmbeddingDimensionError, match="2-d vectors but 3 were expected"):
        _api(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]}), dimensions=3).embed(["x"])
    with pytest.raises(EmbeddingError, match="inconsistent"):
        _api(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]})).embed(["x", "y"])
    with pytest.raises(EmbedderUnavailable, match="EMB_KEY is not set"):
        _api(error, api_key_env="EMB_KEY", env={})
    with pytest.raises(EmbeddingError, match="http"):
        ApiEmbedder("m", "ftp://x")


def test_api_embedder_drives_dense_retrieval_and_dimension_guard() -> None:
    """An API embedder plugs into the same index; its dimension is validated before persistence."""
    vocab = ["vault", "fee", "tour"]

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [t.lower().count(w) + 0.01 for w in vocab]} for i, t in enumerate(texts)]})

    emb = _api(handler)
    index = InMemoryIndex.build([doc("a", "The vault is cold."), doc("b", "The fee is due."), doc("c", "A tour of the vault.")], embedder=emb)
    hits = index.search("fee", RetrievalConfig(strategy="dense", top_k=1))
    assert hits[0].doc_key == "b" and emb.dimension == 3
    with pytest.raises(EmbeddingDimensionError, match="3-dimensional"):
        validate_embedding_dim(index.matrix, model=emb.name)


# ----------------------------------------------------------------------------------------------- BM25

BM25_CHUNKS = [chunk("d1", "the cat sat"), chunk("d2", "the dog sat on the log"), chunk("d3", "cats and dogs")]


def test_bm25_matches_hand_computed_values() -> None:
    """N=3, lengths 3/6/3, avgdl=4, k1=1.5, b=0.75.

    idf(cat) = ln(1 + 2.5/1.5) = 0.980829   (df=1)      idf(sat) = idf(the) = ln(1 + 1.5/2.5) = 0.470004  (df=2)
    length norm: d1 -> 1.5*(0.25 + 0.75*3/4) = 1.21875 ; d2 -> 1.5*(0.25 + 0.75*6/4) = 2.0625
    "cat sat":  d1 = (0.980829 + 0.470004) * 2.5/(1 + 1.21875) = 1.634741 ; d2 = 0.470004 * 2.5/(1 + 2.0625) = 0.383676
    """
    index = BM25Index(BM25_CHUNKS)
    assert index.n == 3 and index.avgdl == 4.0
    assert index.idf("cat") == pytest.approx(0.980829, abs=1e-6) and index.idf("sat") == pytest.approx(0.470004, abs=1e-6)
    assert index.idf("unseen") == pytest.approx(math.log(1 + 3.5 / 0.5))
    hits = index.search("cat sat", 5)
    assert [h[0] for h in hits] == ["d1", "d2"]  # d3 ("cats") has no exact term match and is not returned
    assert hits[0][1] == pytest.approx(1.634741, abs=1e-6) and hits[1][1] == pytest.approx(0.383676, abs=1e-6)
    # repeated query term counts twice; tf=2 saturates: "the the log" on d2
    # the: 2 * 0.470004 * (2*2.5)/(2+2.0625) = 1.156932 ; log: 0.980829 * 2.5/3.0625 = 0.800677
    hits = index.search("the the log", 5)
    assert hits[0] == ("d2", pytest.approx(1.957609, abs=1e-6)) and hits[1] == ("d1", pytest.approx(1.059163, abs=1e-6))
    assert index.search("cat sat", 1) == [("d1", pytest.approx(1.634741, abs=1e-6))]
    assert index.search("zebra", 5) == [] and index.search("", 5) == [] and index.search("CAT!", 5)[0][0] == "d1"


def test_bm25_agrees_with_independent_formula_and_parameters() -> None:
    texts = ["seed vault cold storage seed", "membership fee invoice", "cold chamber seed drawer aisle seed seed", "visitor tour"]
    chunks = [chunk(f"c{i}", t) for i, t in enumerate(texts)]
    k1, b = 0.9, 0.4
    index = BM25Index(chunks, k1=k1, b=b)
    docs = [t.split() for t in texts]
    avgdl = sum(map(len, docs)) / len(docs)

    def reference(query: str, d: list[str]) -> float:
        total = 0.0
        for term in query.split():
            df = sum(term in other for other in docs)
            tf = d.count(term)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl)) if tf else 0.0
        return total

    for query in ("seed", "cold seed", "fee tour seed"):
        expected = sorted(((f"c{i}", reference(query, d)) for i, d in enumerate(docs) if reference(query, d) > 0), key=lambda h: (-h[1], h[0]))
        got = index.search(query, 10)
        assert [h[0] for h in got] == [h[0] for h in expected]
        assert [h[1] for h in got] == pytest.approx([h[1] for h in expected])
    # b=0 removes length normalisation: score depends on tf only
    flat = BM25Index(chunks, k1=1.2, b=0.0)
    assert flat.score("seed", 0) == pytest.approx(flat.idf("seed") * 2 * 2.2 / (2 + 1.2))
    assert BM25Index([]).search("x", 3) == []
    # ties are broken by chunk id
    tied = BM25Index([chunk("b", "same text"), chunk("a", "same text")])
    assert [h[0] for h in tied.search("same", 2)] == ["a", "b"]


# ------------------------------------------------------------------------------------- dense + fusion


def test_numpy_dense_backend_cosine() -> None:
    matrix = l2_normalize(np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 0.0]]))
    backend = NumpyDenseBackend(["a", "b", "c", "d"], matrix)
    hits = backend.search(np.array([2.0, 0.0]), 4)  # query need not be normalised
    assert [h[0] for h in hits] == ["a", "b", "c", "d"]
    assert [h[1] for h in hits] == pytest.approx([1.0, math.sqrt(0.5), 0.0, -1.0], abs=1e-6)
    assert backend.search(np.array([0.0, 1.0]), 1) == [("c", pytest.approx(1.0))]
    assert backend.search(np.zeros(2), 2) == [("a", 0.0), ("b", 0.0)]  # zero query: all cosines 0, id order
    with pytest.raises(EmbeddingError, match="3 dimensions but the index has 2"):
        backend.search(np.zeros(3), 1)
    with pytest.raises(ValueError):
        NumpyDenseBackend(["a"], matrix)
    assert NumpyDenseBackend([], np.zeros((0, 2))).search(np.ones(2), 3) == []


def test_reciprocal_rank_fusion_hand_computed() -> None:
    """k=60. a: 1/61 + 1/63 ; b: 1/62 + 1/61 ; c: 1/63 (bm25 only) ; d: 1/62 (dense only)."""
    fused = reciprocal_rank_fusion({"bm25": ["a", "b", "c"], "dense": ["b", "d", "a"]})
    assert [h[0] for h in fused] == ["b", "a", "d", "c"]
    assert dict(fused) == pytest.approx({"b": 1 / 62 + 1 / 61, "a": 1 / 61 + 1 / 63, "d": 1 / 62, "c": 1 / 63})
    # weights: 3x bm25 makes its top hit win; a zero weight removes a retriever entirely
    weighted = reciprocal_rank_fusion({"bm25": ["a", "b"], "dense": ["b", "a"]}, {"bm25": 3.0, "dense": 1.0}, rrf_k=1)
    assert weighted == [("a", pytest.approx(3 / 2 + 1 / 3)), ("b", pytest.approx(3 / 3 + 1 / 2))]
    assert reciprocal_rank_fusion({"bm25": ["a"], "dense": ["b"]}, {"bm25": 0.0}) == [("b", pytest.approx(1 / 61))]
    assert reciprocal_rank_fusion({"x": ["b", "a"], "y": ["a", "b"]}, rrf_k=10) == [("a", pytest.approx(1 / 11 + 1 / 12)), ("b", pytest.approx(1 / 11 + 1 / 12))]
    assert reciprocal_rank_fusion({}) == []


def test_lexical_reranker_scores() -> None:
    reranker = LexicalReranker()
    scores = reranker.score(
        "minimum seeds per accession",  # content tokens: minimum, seed, accession ; bigrams: (minimum, seed), (seed, accession)
        ["Each accession must contain a minimum of 500 seeds.", "Seeds are stored in foil.", "Tours on Saturday.", "minimum seeds: one accession"],
    )
    assert scores == pytest.approx([1.0, 1 / 3, 0.0, 1.0 + 0.5 * 0.5])
    assert reranker.score("the of", ["anything"]) == [0.0]
    assert create_reranker(RetrievalConfig()) is None and isinstance(create_reranker(RetrievalConfig(reranker="lexical")), LexicalReranker)


# ------------------------------------------------------------------------------------------ retriever

DOCS = [
    doc("fees", "Membership fees are invoiced in January. The Grove tier costs 4,800 crowns."),
    doc("tours", "Guided tours take place on Saturday. Visitors must book ahead."),
    doc("cooling", "The cooling plant uses a refrigeration cascade. A compressor failed in 2019."),
    doc("power", "Electricity comes from a micro-hydro plant. Diesel generators are the backup."),
]


def test_retriever_strategies_and_score_components() -> None:
    index = InMemoryIndex.build(DOCS, ChunkingConfig(chunk_size=200, chunk_overlap=0))
    assert len(index.chunks) == 4 and index.config_hash == index_config_hash(index.chunking, "hashing-v1")
    assert index.chunks[0].chunk_id == f"fees#{index.config_hash}#0"

    bm25 = index.search("grove tier fees", RetrievalConfig(strategy="bm25", top_k=2))
    assert [c.doc_key for c in bm25] == ["fees"] and bm25[0].rank == 1 and bm25[0].retriever == "bm25"  # only matching chunks
    assert set(bm25[0].scores) == {"bm25", "bm25_rank"} and bm25[0].score == bm25[0].scores["bm25"] > 0

    dense = index.search("refrigeration compressor", RetrievalConfig(strategy="dense", top_k=3))
    assert len(dense) == 3 and dense[0].doc_key == "cooling" and [c.rank for c in dense] == [1, 2, 3]
    assert dense[0].score == pytest.approx(dense[0].scores["dense"]) and dense[0].score > dense[1].score >= dense[2].score
    assert dense[0].text == DOCS[2].text and (dense[0].start_char, dense[0].end_char) == (0, len(DOCS[2].text))

    hybrid = index.search("micro-hydro plant", RetrievalConfig(strategy="hybrid", top_k=4))
    top = hybrid[0]
    assert top.doc_key == "power" and top.retriever == "hybrid"
    assert top.scores["bm25_rank"] == 1 and top.scores["dense_rank"] == 1
    assert top.score == top.scores["rrf"] == pytest.approx(2 / 61)
    assert len({c.chunk_id for c in hybrid}) == 4  # dense contributes the chunks BM25 did not match
    assert "bm25" not in hybrid[-1].scores and "dense" in hybrid[-1].scores

    only_bm25 = index.search("micro-hydro plant", RetrievalConfig(strategy="hybrid", top_k=4, dense_weight=0))
    assert [c.doc_key for c in only_bm25] == [c.doc_key for c in index.search("micro-hydro plant", RetrievalConfig(strategy="bm25", top_k=4))]
    assert index.search("zzz qqq", RetrievalConfig(strategy="bm25")) == []


def test_reranking_reorders_candidates_and_records_scores() -> None:
    chunks = [chunk("a#0", "seeds seeds seeds seeds stored"), chunk("b#0", "minimum of 500 seeds per accession"), chunk("c#0", "tour schedule")]
    plain = Retriever(chunks, RetrievalConfig(strategy="bm25", top_k=2)).retrieve("minimum seeds accession")
    reranked = Retriever(chunks, RetrievalConfig(strategy="bm25", top_k=2, reranker="lexical")).retrieve("minimum seeds accession")
    assert [c.chunk_id for c in reranked] == ["b#0", "a#0"] and reranked[0].retriever == "bm25+rerank"
    assert reranked[0].score == reranked[0].scores["rerank"] == pytest.approx(1.25) and reranked[1].scores["rerank"] == pytest.approx(1 / 3)
    assert {c.chunk_id for c in plain} == {"a#0", "b#0"} and reranked[0].scores["bm25"] == next(c for c in plain if c.chunk_id == "b#0").score

    class Constant(LexicalReranker):
        def score(self, query, texts):  # type: ignore[no-untyped-def]
            return [0.5] * len(texts)

    stable = Retriever(chunks, RetrievalConfig(strategy="bm25", top_k=2), reranker=Constant()).retrieve("minimum seeds accession")
    assert [c.chunk_id for c in stable] == [c.chunk_id for c in plain]  # ties keep the first-stage order


def test_retriever_configuration_errors() -> None:
    chunks = [chunk("a#0", "text")]
    with pytest.raises(ValueError, match="needs an embedder and a dense backend"):
        Retriever(chunks, RetrievalConfig(strategy="dense"))
    with pytest.raises(ValueError, match="needs an embedder"):
        Retriever(chunks, RetrievalConfig(strategy="hybrid"))
    Retriever(chunks, RetrievalConfig(strategy="hybrid", dense_weight=0))  # keyword-only hybrid needs no embedder
    with pytest.raises(ValidationError, match="positive bm25_weight or dense_weight"):
        RetrievalConfig(strategy="hybrid", bm25_weight=0, dense_weight=0)
    with pytest.raises(ValidationError, match="candidate_k must be at least top_k"):
        RetrievalConfig(top_k=10, candidate_k=5)
    assert RetrievalConfig(top_k=3).candidates == 20 and RetrievalConfig(top_k=10).candidates == 40 and RetrievalConfig(top_k=3, candidate_k=7).candidates == 7
    with pytest.raises(ValueError, match="must be unique"):
        InMemoryIndex.build([doc("x", "a"), doc("x", "b")])
    empty = InMemoryIndex.build([])
    assert empty.search("anything") == []
