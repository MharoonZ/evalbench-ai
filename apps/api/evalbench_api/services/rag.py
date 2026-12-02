"""RAG laboratory persistence and orchestration: documents, indexes, experiments, ad-hoc queries.

Storage conventions (the tables are shared and fixed, so two things are encoded in JSON columns):

* ``rag_experiments.config['kind']`` is ``"experiment"`` or ``"index"``. Index-building jobs reuse the
  experiments table because it already carries the job columns; they never have query results.
* ``rag_query_results.retrieval_metrics['_meta']`` holds per-question facts that have no column of their
  own (correct, abstained, context accounting, latency ...). The API lifts them to top-level fields.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import numpy as np
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from eval_engine.core.cancel import CancellationToken
from eval_engine.core.types import JudgeConfig, MetricResult, ModelConfig, checksum, sha256_hex, utcnow
from eval_engine.providers.redaction import redact
from eval_engine.providers.registry import create_provider
from eval_engine.rag import (
    DEMO_COLLECTION,
    EMBEDDING_DIM,
    Chunk,
    ChunkingConfig,
    Citation,
    ComparisonInput,
    ContextInfo,
    Document,
    Embedder,
    EmbedderSpec,
    EmbedderUnavailable,
    EmbeddingError,
    ExperimentConfig,
    ExperimentSummary,
    NumpyDenseBackend,
    QueryResult,
    RagQuestion,
    RerankerUnavailable,
    Retriever,
    ScoredChunk,
    SweepComparison,
    answer_question,
    build_prompt,
    chunk_document,
    compare_experiments,
    create_embedder,
    evaluate_questions,
    index_config_hash,
    load_benchmark_corpus,
    load_benchmark_questions,
    question_metric_values,
    result_status,
    summarize_results,
    validate_embedding_dim,
)
from eval_engine.reporting.manifest import build_manifest
from eval_engine.scorers.judge import JudgeRunner
from evalbench_api.config import Settings
from evalbench_api.db import get_engine, session_scope
from evalbench_api.errors import Conflict, Unavailable, Unprocessable
from evalbench_api.models import RagChunk, RagDocument, RagExperiment, RagQueryResult, RetrievalResult

log = logging.getLogger("evalbench.rag")

KIND_EXPERIMENT, KIND_INDEX = "experiment", "index"
PREVIEW_CHARS = 600
TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"}


# ------------------------------------------------------------------------------------------ policy


def check_embedding_policy(spec: EmbedderSpec, settings: Settings) -> None:
    """Reject embedding configurations this deployment cannot or must not run, before a job is queued."""
    if spec.kind == "hashing":
        if spec.model not in ("hashing-v1", "hashing-word-v1"):
            raise Unprocessable(f"unknown hashing embedder '{spec.model}'. Available: hashing-v1, hashing-word-v1", details={"field": "embedding.model"})
        if spec.dimensions not in (None, EMBEDDING_DIM):
            raise Unprocessable(f"the vector store column is {EMBEDDING_DIM}-dimensional; 'dimensions' must be {EMBEDDING_DIM} or omitted", details={"field": "embedding.dimensions"})
        return
    if spec.kind == "sentence-transformers":
        if importlib.util.find_spec("sentence_transformers") is None:
            raise Unavailable(
                "Hugging Face embedding models need the 'sentence-transformers' package, which is not installed in this "
                "deployment. Use the offline 'hashing' embedder or an OpenAI-compatible embedding API."
            )
        return
    if not spec.base_url:
        raise Unprocessable("the API embedder needs base_url", details={"field": "embedding.base_url"})
    parsed = urlparse(spec.base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise Unprocessable("embedding base_url must be an http(s) URL", details={"field": "embedding.base_url"})
    if parsed.username or parsed.password:
        raise Unprocessable("embedding base_url must not embed credentials", details={"field": "embedding.base_url"})
    if settings.allowed_endpoint_hosts and parsed.hostname not in settings.allowed_endpoint_hosts:
        raise Unprocessable(f"endpoint host '{parsed.hostname}' is not in EVALBENCH_ALLOWED_ENDPOINT_HOSTS", details={"field": "embedding.base_url"})
    if spec.api_key_env and not settings.key_env_allowed(spec.api_key_env):
        raise Unprocessable(f"api_key_env '{spec.api_key_env}' is not allowlisted", details={"field": "embedding.api_key_env"})
    if spec.dimensions not in (None, EMBEDDING_DIM):
        raise Unprocessable(f"the vector store column is {EMBEDDING_DIM}-dimensional; request 'dimensions: {EMBEDDING_DIM}'", details={"field": "embedding.dimensions"})


def check_reranker_available(reranker: str) -> None:
    if reranker == "cross-encoder" and importlib.util.find_spec("sentence_transformers") is None:
        raise Unavailable(
            "cross-encoder reranking needs the 'sentence-transformers' package, which is not installed in this "
            "deployment. Use the deterministic 'lexical' reranker instead."
        )


# --------------------------------------------------------------------------------------- documents


def document_to_engine(row: RagDocument) -> Document:
    return Document(
        doc_key=row.doc_key,
        title=row.title,
        source_type=row.source_type,  # type: ignore[arg-type]
        text=row.text,
        content_sha256=row.content_sha256,
        metadata=row.meta or {},
        is_synthetic=row.is_synthetic,
    )


def collection_documents(db: Session, project_id: uuid.UUID, collection: str) -> list[RagDocument]:
    stmt = select(RagDocument).where(RagDocument.project_id == project_id, RagDocument.collection == collection).order_by(RagDocument.doc_key)
    return list(db.scalars(stmt))


def store_documents(
    db: Session, project_id: uuid.UUID, collection: str, documents: Sequence[Document], *, replace: bool = False
) -> list[tuple[RagDocument, str]]:
    """Insert documents; returns ``(row, state)`` with state ``created`` / ``unchanged`` / ``replaced``.

    Re-uploading identical content is a no-op. Different content under an existing ``doc_key`` is a
    conflict unless ``replace`` is set, in which case the document's chunks (every index) are deleted:
    they describe text that no longer exists, and the next index build recreates them.
    """
    existing = {d.doc_key: d for d in collection_documents(db, project_id, collection)}
    out: list[tuple[RagDocument, str]] = []
    for doc in documents:
        row = existing.get(doc.doc_key)
        if row is None:
            row = RagDocument(
                project_id=project_id,
                collection=collection,
                doc_key=doc.doc_key,
                title=doc.title,
                source_type=doc.source_type,
                content_sha256=doc.content_sha256,
                text=doc.text,
                meta=doc.metadata,
                is_synthetic=doc.is_synthetic,
            )
            db.add(row)
            existing[doc.doc_key] = row
            out.append((row, "created"))
        elif row.content_sha256 == doc.content_sha256:
            out.append((row, "unchanged"))
        elif not replace:
            raise Conflict(
                f"a document with id '{doc.doc_key}' already exists in collection '{collection}' with different content; "
                "pass replace=true to overwrite it (its chunks will be rebuilt)",
                details={"doc_key": doc.doc_key},
            )
        else:
            db.execute(delete(RagChunk).where(RagChunk.document_id == row.id))
            row.title, row.source_type, row.text = doc.title, doc.source_type, doc.text
            row.content_sha256, row.meta, row.is_synthetic = doc.content_sha256, doc.metadata, doc.is_synthetic
            out.append((row, "replaced"))
    db.flush()
    return out


def load_demo_corpus(db: Session, project_id: uuid.UUID, collection: str = DEMO_COLLECTION) -> list[tuple[RagDocument, str]]:
    """Idempotently load the bundled synthetic corpus (always flagged ``is_synthetic``)."""
    return store_documents(db, project_id, collection, load_benchmark_corpus(), replace=True)


def demo_questions() -> list[RagQuestion]:
    return load_benchmark_questions()


# ------------------------------------------------------------------------------------------- index


def index_status(db: Session, project_id: uuid.UUID, collection: str, config_hash: str) -> dict[str, Any]:
    n_docs = db.scalar(select(func.count()).select_from(RagDocument).where(RagDocument.project_id == project_id, RagDocument.collection == collection)) or 0
    row = db.execute(
        select(func.count(RagChunk.id), func.count(func.distinct(RagChunk.document_id)), func.max(RagChunk.embedding_model))
        .join(RagDocument, RagDocument.id == RagChunk.document_id)
        .where(RagDocument.project_id == project_id, RagDocument.collection == collection, RagChunk.index_config_hash == config_hash)
    ).one()
    return {
        "index_config_hash": config_hash,
        "n_documents": int(n_docs),
        "n_documents_indexed": int(row[1] or 0),
        "n_chunks": int(row[0] or 0),
        "embedding_model": row[2],
        "complete": int(n_docs) > 0 and int(row[1] or 0) == int(n_docs),
    }


_INDEX_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}
_INDEX_LOCKS_GUARD = threading.Lock()


def _index_lock(project_id: uuid.UUID, collection: str, config_hash: str) -> threading.Lock:
    key = (str(project_id), collection, config_hash)
    with _INDEX_LOCKS_GUARD:
        return _INDEX_LOCKS.setdefault(key, threading.Lock())


def ensure_index(
    db: Session, project_id: uuid.UUID, collection: str, chunking: ChunkingConfig, embedder: Embedder
) -> dict[str, Any]:
    """Chunk and embed every document of the collection that is not yet in this index.

    Idempotent and resumable: a document is skipped when it already has chunks for the index hash, so a
    job delivered twice (or two experiments of a sweep sharing an index) does the work once. Vectors are
    validated against the fixed column width *before* anything is written.
    """
    config_hash = index_config_hash(chunking, embedder.name)
    docs = collection_documents(db, project_id, collection)
    if not docs:
        raise Unprocessable(f"collection '{collection}' has no documents")
    indexed = set(
        db.scalars(
            select(RagChunk.document_id).where(RagChunk.document_id.in_([d.id for d in docs]), RagChunk.index_config_hash == config_hash).distinct()
        )
    )
    created = 0
    # Several experiments of a sweep can share one index configuration and start together. A process-wide
    # lock serializes builders inside one process (inline mode); the per-document savepoint makes a
    # concurrent builder in another worker process harmless: whoever loses the race on the unique
    # (document, index, chunk) constraint simply skips that document.
    with _index_lock(project_id, collection, config_hash):
        db.expire_all()
        indexed = set(
            db.scalars(
                select(RagChunk.document_id).where(RagChunk.document_id.in_([d.id for d in docs]), RagChunk.index_config_hash == config_hash).distinct()
            )
        )
        for row in docs:
            if row.id in indexed:
                continue
            chunks = chunk_document(document_to_engine(row), chunking, config_hash=config_hash)
            if not chunks:
                continue
            matrix = embedder.embed([c.text for c in chunks])
            validate_embedding_dim(matrix, EMBEDDING_DIM, model=embedder.name)
            try:
                with db.begin_nested():
                    for chunk, vector in zip(chunks, matrix, strict=True):
                        db.add(
                            RagChunk(
                                document_id=row.id,
                                chunk_key=chunk.chunk_id,
                                index_config_hash=config_hash,
                                chunk_index=chunk.index,
                                text=chunk.text,
                                start_char=chunk.start_char,
                                end_char=chunk.end_char,
                                token_count=chunk.token_count,
                                embedding_model=embedder.name,
                                embedding=[float(x) for x in vector],
                            )
                        )
                    db.flush()
                created += len(chunks)
            except IntegrityError:
                continue  # indexed concurrently by another worker
        db.commit()  # publish the index before releasing the lock
    status = index_status(db, project_id, collection, config_hash)
    return {**status, "n_chunks_created": created, "embedding_dimension": embedder.dimension, "embedding_note": embedder.note, "is_neural": embedder.is_neural}


def load_chunks(db: Session, project_id: uuid.UUID, collection: str, config_hash: str) -> tuple[list[Chunk], dict[str, uuid.UUID]]:
    rows = db.execute(
        select(RagChunk.id, RagChunk.chunk_key, RagDocument.doc_key, RagChunk.chunk_index, RagChunk.text, RagChunk.start_char, RagChunk.end_char, RagChunk.token_count)
        .join(RagDocument, RagDocument.id == RagChunk.document_id)
        .where(RagDocument.project_id == project_id, RagDocument.collection == collection, RagChunk.index_config_hash == config_hash)
        .order_by(RagDocument.doc_key, RagChunk.chunk_index)
    ).all()
    chunks = [Chunk(chunk_id=r[1], doc_key=r[2], index=r[3], text=r[4], start_char=r[5], end_char=r[6], token_count=r[7] or 0) for r in rows]
    return chunks, {r[1]: r[0] for r in rows}


class SqlDenseBackend:
    """Cosine nearest-neighbour search over ``rag_chunks.embedding``.

    PostgreSQL: the search runs in SQL with pgvector's cosine-distance operator ``<=>`` (``score = 1 -
    distance``), one short-lived connection per query, so it uses an HNSW/IVFFlat index when one exists.
    Other databases (SQLite in tests and single-user demos) store vectors as JSON, so the vectors are
    loaded once by :meth:`prepare` and searched exactly with NumPy.
    """

    _PG_QUERY = text(
        "SELECT c.chunk_key, 1 - (c.embedding <=> CAST(:q AS vector)) AS score "
        "FROM rag_chunks c JOIN rag_documents d ON d.id = c.document_id "
        "WHERE d.project_id = :project_id AND d.collection = :collection AND c.index_config_hash = :config_hash "
        "AND c.embedding IS NOT NULL "
        "ORDER BY c.embedding <=> CAST(:q AS vector), c.chunk_key LIMIT :k"
    )

    def __init__(self, project_id: uuid.UUID, collection: str, config_hash: str) -> None:
        self.project_id, self.collection, self.config_hash = project_id, collection, config_hash
        self.dialect = get_engine().dialect.name
        self._numpy: NumpyDenseBackend | None = None

    @property
    def engine_name(self) -> str:
        return "pgvector (SQL, cosine distance)" if self.dialect == "postgresql" else "numpy (exact, in memory)"

    def prepare(self, db: Session) -> None:
        """Load vectors for the NumPy fallback. Must be called from the thread that owns ``db`` before
        searches run in worker threads (an in-memory SQLite connection cannot be shared safely)."""
        if self.dialect == "postgresql":
            return
        rows = db.execute(
            select(RagChunk.chunk_key, RagChunk.embedding)
            .join(RagDocument, RagDocument.id == RagChunk.document_id)
            .where(RagDocument.project_id == self.project_id, RagDocument.collection == self.collection, RagChunk.index_config_hash == self.config_hash, RagChunk.embedding.is_not(None))
            .order_by(RagChunk.chunk_key)
        ).all()
        matrix = np.asarray([r[1] for r in rows], dtype=np.float32) if rows else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self._numpy = NumpyDenseBackend([r[0] for r in rows], matrix)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.dialect != "postgresql":
            if self._numpy is None:
                raise RuntimeError("SqlDenseBackend.prepare() must be called before searching")
            return self._numpy.search(query_vector, k)
        if query_vector.shape[0] != EMBEDDING_DIM:
            raise EmbeddingError(f"query vector has {query_vector.shape[0]} dimensions but the vector column has {EMBEDDING_DIM}")
        literal = "[" + ",".join(f"{float(x):.8g}" for x in query_vector) + "]"
        params = {"q": literal, "project_id": self.project_id, "collection": self.collection, "config_hash": self.config_hash, "k": k}
        with session_scope() as db:
            return [(str(r[0]), float(r[1])) for r in db.execute(self._PG_QUERY, params)]


def build_retriever(db: Session, project_id: uuid.UUID, collection: str, config: ExperimentConfig, embedder: Embedder) -> tuple[Retriever, dict[str, uuid.UUID], SqlDenseBackend]:
    config_hash = index_config_hash(config.chunking, embedder.name)
    chunks, ids = load_chunks(db, project_id, collection, config_hash)
    dense = SqlDenseBackend(project_id, collection, config_hash)
    dense.prepare(db)
    return Retriever(chunks, config.retrieval, embedder=embedder, dense=dense), ids, dense


# ------------------------------------------------------------------------------------- persistence


def _meta(result: QueryResult, category: str | None) -> dict[str, Any]:
    return {
        "correct": result.correct,
        "abstained": result.abstained,
        "answerable": result.answerable,
        "relevance_level": result.relevance_level,
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "context": result.context.model_dump(mode="json"),
        "category": category,
    }


def persist_result(db: Session, experiment_id: uuid.UUID, result: QueryResult, chunk_ids: dict[str, uuid.UUID], category: str | None = None) -> None:
    db.execute(delete(RagQueryResult).where(RagQueryResult.experiment_id == experiment_id, RagQueryResult.question_key == result.question_id))
    row = RagQueryResult(
        experiment_id=experiment_id,
        question_key=result.question_id,
        question=result.question,
        expected_answer=result.expected_answer,
        relevant_doc_keys=list(result.relevant_doc_ids),
        answer=result.answer,
        citations=[c.model_dump(mode="json") for c in result.citations],
        retrieval_metrics={**result.retrieval_metrics, "_meta": _meta(result, category)},
        generation_metrics={k: m.model_dump(mode="json") for k, m in result.generation_metrics.items()},
        failure_stage=result.failure_stage,
        diagnosis=result.diagnosis,
        error=redact(result.error) if result.error else None,
    )
    db.add(row)
    db.flush()
    for chunk in result.retrieved:
        db.add(
            RetrievalResult(
                query_result_id=row.id,
                chunk_id=chunk_ids.get(chunk.chunk_id),
                chunk_key=chunk.chunk_id,
                doc_key=chunk.doc_key,
                rank=chunk.rank,
                score=chunk.score,
                retriever=chunk.retriever[:30],
                is_relevant=chunk.is_relevant,
                in_context=chunk.in_context,
                text_preview=chunk.text[:PREVIEW_CHARS],
                scores=chunk.scores,
            )
        )


def row_to_query_result(row: RagQueryResult) -> QueryResult:
    """Rebuild the engine view of a stored question (used for summaries and comparisons)."""
    metrics = dict(row.retrieval_metrics or {})
    meta = metrics.pop("_meta", {}) or {}
    return QueryResult(
        question_id=row.question_key,
        question=row.question,
        expected_answer=row.expected_answer,
        answerable=bool(meta.get("answerable", True)),
        relevant_doc_ids=[str(k) for k in row.relevant_doc_keys or []],
        relevance_level=meta.get("relevance_level"),
        retrieved=[
            ScoredChunk(chunk_id=r.chunk_key, doc_key=r.doc_key, text=r.text_preview, rank=r.rank, score=r.score, retriever=r.retriever, scores=r.scores or {}, is_relevant=r.is_relevant, in_context=r.in_context)
            for r in row.retrievals
        ],
        context=ContextInfo.model_validate(meta.get("context") or {}),
        answer=row.answer,
        abstained=meta.get("abstained"),
        citations=[Citation.model_validate(c) for c in row.citations or []],
        retrieval_metrics=metrics,
        generation_metrics={k: MetricResult.model_validate(v) for k, v in (row.generation_metrics or {}).items()},
        correct=meta.get("correct"),
        failure_stage=row.failure_stage,  # type: ignore[arg-type]
        diagnosis=row.diagnosis,
        error=row.error,
        latency_ms=meta.get("latency_ms"),
        input_tokens=meta.get("input_tokens"),
        output_tokens=meta.get("output_tokens"),
    )


def experiment_config(row: RagExperiment) -> ExperimentConfig:
    return ExperimentConfig.model_validate((row.config or {}).get("experiment") or {})


def experiment_questions(row: RagExperiment) -> list[RagQuestion]:
    return [RagQuestion.model_validate(q) for q in (row.config or {}).get("questions") or []]


# -------------------------------------------------------------------------------------------- jobs


def _fail(job_id: uuid.UUID, message: str) -> None:
    with session_scope() as db:
        row = db.get(RagExperiment, job_id)
        if row is not None:
            # first line only: database errors append the full statement and its parameters
            row.status, row.error, row.finished_at = "FAILED", redact(message.splitlines()[0] if message else "")[:600], utcnow()


def _begin(job_id: uuid.UUID, kind: str) -> dict[str, Any] | None:
    """Move a queued job to RUNNING and return what the job needs; ``None`` if there is nothing to do
    (unknown id, already finished, or cancelled before it started). Safe under re-delivery."""
    with session_scope() as db:
        row = db.get(RagExperiment, job_id)
        if row is None or (row.config or {}).get("kind") != kind or row.status in TERMINAL:
            return None
        if row.cancel_requested:
            row.status, row.finished_at = "CANCELLED", utcnow()
            return None
        row.status, row.error = "RUNNING", None
        row.started_at = row.started_at or utcnow()
        return {"project_id": row.project_id, "collection": row.collection, "config": dict(row.config), "name": row.name}


def execute_index_job(job_id: str | uuid.UUID) -> None:
    """Background job ``rag.build_index``: chunk + embed a collection for one (chunking, embedding) pair."""
    jid = uuid.UUID(str(job_id))
    ctx = _begin(jid, KIND_INDEX)
    if ctx is None:
        return
    try:
        chunking = ChunkingConfig.model_validate(ctx["config"]["chunking"])
        spec = EmbedderSpec.model_validate(ctx["config"]["embedding"])
        embedder = create_embedder(spec)
        try:
            with session_scope() as db:
                summary = ensure_index(db, ctx["project_id"], ctx["collection"], chunking, embedder)
        finally:
            embedder.close()
        with session_scope() as db:
            row = db.get(RagExperiment, jid)
            assert row is not None
            row.summary = summary
            row.manifest = build_manifest(None, kind="rag.build_index", collection=ctx["collection"], index_config_hash=summary["index_config_hash"], embedding=spec.model_dump(mode="json"), chunking=chunking.model_dump(mode="json"))
            row.status, row.finished_at = "COMPLETED", utcnow()
    except Exception as exc:
        log.warning("rag index job %s failed: %s", jid, redact(repr(exc)))
        _fail(jid, getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}")


def _corpus_fingerprint(docs: Sequence[RagDocument]) -> str:
    return checksum(sorted((d.doc_key, d.content_sha256) for d in docs))


def execute_experiment(experiment_id: str | uuid.UUID) -> None:
    """Background job ``rag.run_experiment``.

    Resumable: questions that already have a stored result without an error are kept; missing or errored
    ones are (re)run. Results are written question by question, so progress survives a crash and a
    cancelled experiment keeps what it finished.
    """
    eid = uuid.UUID(str(experiment_id))
    ctx = _begin(eid, KIND_EXPERIMENT)
    if ctx is None:
        return
    embedder: Embedder | None = None
    try:
        config = ExperimentConfig.model_validate(ctx["config"]["experiment"])
        questions = [RagQuestion.model_validate(q) for q in ctx["config"]["questions"]]
        categories = {q.id: q.category for q in questions}
        embedder = create_embedder(config.embedding)
        project_id, collection = ctx["project_id"], ctx["collection"]
        with session_scope() as db:
            index = ensure_index(db, project_id, collection, config.chunking, embedder)
        with session_scope() as db:
            docs = collection_documents(db, project_id, collection)
            texts = {d.doc_key: d.text for d in docs}
            corpus_sha = _corpus_fingerprint(docs)
            retriever, chunk_ids, dense = build_retriever(db, project_id, collection, config, embedder)
            done = set(db.scalars(select(RagQueryResult.question_key).where(RagQueryResult.experiment_id == eid, RagQueryResult.error.is_(None))))
        todo = [q for q in questions if q.id not in done]

        last_probe = [0.0, False]

        def cancel_probe() -> bool:
            if last_probe[1]:
                return True
            now = time.monotonic()
            if now - float(last_probe[0]) < 0.5:
                return False
            last_probe[0] = now
            with session_scope() as db:
                last_probe[1] = bool(db.scalar(select(RagExperiment.cancel_requested).where(RagExperiment.id == eid)))
            return bool(last_probe[1])

        cancel = CancellationToken(cancel_probe)

        def on_result(result: QueryResult) -> None:
            with session_scope() as db:
                persist_result(db, eid, result, chunk_ids, categories.get(result.question_id))

        async def run() -> None:
            provider = create_provider(config.generator) if config.generator is not None else None
            judge = JudgeRunner(config.judge) if config.judge is not None and provider is not None else None
            try:
                await evaluate_questions(config, todo, retriever, texts, provider=provider, judge=judge, cancel=cancel, on_result=on_result)
            finally:
                if provider is not None:
                    await provider.aclose()
                if judge is not None:
                    await judge.aclose()

        asyncio.run(run())

        with session_scope() as db:
            row = db.get(RagExperiment, eid)
            assert row is not None
            order = {q.id: i for i, q in enumerate(questions)}
            stored = sorted(row.query_results, key=lambda r: order.get(r.question_key, len(order)))
            results = [row_to_query_result(r) for r in stored]
            status, reason = result_status(results, len(questions), cancelled=cancel.cancelled and len(results) < len(questions))
            summary = summarize_results(config, results, n_chunks=index["n_chunks"], n_documents=index["n_documents"], embedder=embedder)
            row.summary = {**summary.model_dump(mode="json"), "index_config_hash": index["index_config_hash"], "dense_search_engine": dense.engine_name, "status_reason": reason}
            row.manifest = build_manifest(
                None,
                kind="rag.run_experiment",
                seed=config.seed,
                config_sha256=config.config_hash(),
                collection=collection,
                corpus={"n_documents": len(texts), "sha256": corpus_sha},
                questions={"n": len(questions), "sha256": checksum([q.model_dump(mode="json") for q in questions])},
                index_config_hash=index["index_config_hash"],
                embedding={"label": config.embedding.label, "dimension": embedder.dimension, "note": embedder.note, "is_neural": embedder.is_neural},
                generator={"provider": config.generator.provider, "model_id": config.generator.model_id, "config_sha256": config.generator.checksum()} if config.generator else None,
                dense_search_engine=dense.engine_name,
            )
            row.status, row.finished_at = status, utcnow()
            row.error = redact(reason)[:4000] if status == "FAILED" and reason else None
    except (EmbedderUnavailable, RerankerUnavailable) as exc:
        _fail(eid, f"unavailable: {exc}")
    except Exception as exc:
        log.warning("rag experiment %s failed: %s", eid, redact(repr(exc)))
        _fail(eid, getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}")
    finally:
        if embedder is not None:
            embedder.close()


# ---------------------------------------------------------------------------------------- playground


def adhoc_query(
    db: Session,
    project_id: uuid.UUID,
    collection: str,
    question: RagQuestion,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Run one question against an existing index (playground). The index must already be built: building
    it is background work, never done inside a request."""
    embedder = create_embedder(config.embedding)
    try:
        config_hash = index_config_hash(config.chunking, embedder.name)
        status = index_status(db, project_id, collection, config_hash)
        if not status["complete"]:
            raise Conflict(
                f"collection '{collection}' has no complete index for this chunking/embedding configuration "
                f"({status['n_documents_indexed']} of {status['n_documents']} documents indexed). Build it with POST /rag/indexes first.",
                details=status,
            )
        retriever, chunk_ids, dense = build_retriever(db, project_id, collection, config, embedder)
        texts = {d.doc_key: d.text for d in collection_documents(db, project_id, collection)}

        async def run() -> QueryResult:
            provider = create_provider(config.generator) if config.generator is not None else None
            try:
                return await answer_question(question, config, retriever, texts, provider=provider)
            finally:
                if provider is not None:
                    await provider.aclose()

        result = asyncio.run(run())
    finally:
        embedder.close()
    context_chunks = [c for c in result.retrieved if c.in_context]
    payload = result.model_dump(mode="json")
    for item in payload["retrieved"]:
        chunk_uuid = chunk_ids.get(item["chunk_id"])
        item["chunk_key"] = item.pop("chunk_id")
        item["chunk_id"] = str(chunk_uuid) if chunk_uuid else None
    payload.update(
        {
            "index_config_hash": config_hash,
            "prompt": build_prompt(question.question, context_chunks) if config.generator is not None else None,
            "embedding": {"label": config.embedding.label, "note": embedder.note, "is_neural": embedder.is_neural},
            "dense_search_engine": dense.engine_name,
            "is_mock": config.generator is not None and config.generator.provider == "mock",
        }
    )
    return payload


# ---------------------------------------------------------------------------------------- comparison


def sweep_comparison(db: Session, experiments: Sequence[RagExperiment]) -> SweepComparison:
    inputs = []
    for row in experiments:
        summary = {k: v for k, v in (row.summary or {}).items() if k in ExperimentSummary.model_fields}
        inputs.append(
            ComparisonInput(
                experiment_id=str(row.id),
                name=row.name,
                status=row.status,
                config=experiment_config(row),
                summary=ExperimentSummary.model_validate(summary),
                per_question={r.question_key: question_metric_values(row_to_query_result(r)) for r in row.query_results},
            )
        )
    seed = inputs[0].config.seed if inputs else 0
    return compare_experiments(inputs, seed=seed)


def model_snapshot(cfg: ModelConfig) -> dict[str, Any]:
    """What is stored of a generator / judge configuration. Contains the *name* of the key variable only."""
    return cfg.model_dump(mode="json")


def judge_config(cfg: ModelConfig | None) -> JudgeConfig | None:
    return JudgeConfig(model=cfg) if cfg is not None else None


def questions_fingerprint(questions: Sequence[RagQuestion]) -> str:
    return sha256_hex(checksum([q.model_dump(mode="json") for q in questions]))[:16]
