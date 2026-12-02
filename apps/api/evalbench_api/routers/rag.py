"""RAG evaluation laboratory: collections, documents, indexes, experiments, sweeps and a playground."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from eval_engine.core.types import ModelConfig
from eval_engine.rag import (
    DEMO_COLLECTION,
    HASHING_NOTE,
    MOCK_RAG_PROFILES,
    ChunkingConfig,
    ContextConfig,
    Document,
    EmbedderSpec,
    ExperimentConfig,
    IngestionError,
    RagQuestion,
    RetrievalConfig,
    SweepError,
    expand_sweep,
    index_config_hash,
    parse_document,
    validate_question_labels,
)
from eval_engine.rag.embeddings import EmbeddingError
from eval_engine.rag.experiment import MAX_SWEEP_SIZE
from eval_engine.rag.metrics import GENERATION_METRICS, JUDGE_METRICS, RETRIEVAL_METRICS
from evalbench_api.deps import (
    DB,
    Cfg,
    CurrentUser,
    Editor,
    Paging,
    audit,
    get_or_404,
    get_project,
    make_page,
    paginate,
)
from evalbench_api.errors import Conflict, NotFound, PayloadTooLarge, Unavailable, Unprocessable
from evalbench_api.jobs import dispatch
from evalbench_api.models import ModelConfigRow, RagChunk, RagDocument, RagExperiment, RagQueryResult
from evalbench_api.routers.model_configs import check_policy
from evalbench_api.services import rag as svc
from evalbench_api.services.converters import model_row_to_config

router = APIRouter(prefix="/rag", tags=["rag"])

MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
MAX_FILES_PER_UPLOAD = 50
MAX_QUESTIONS = 2000
COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$"
Collection = Annotated[str, Field(pattern=COLLECTION_PATTERN)]


# ------------------------------------------------------------------------------------------ schemas


class DocumentOut(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    collection: str
    doc_key: str
    title: str
    source_type: str
    content_sha256: str
    n_chars: int
    preview: str
    metadata: dict[str, Any]
    is_synthetic: bool
    created_at: datetime
    state: str | None = Field(None, description="Upload responses only: created | unchanged | replaced")


class DocumentDetail(DocumentOut):
    text: str
    indexes: list[dict[str, Any]] = []


class ChunkOut(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    doc_key: str
    chunk_key: str
    index_config_hash: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    token_count: int | None
    embedding_model: str | None
    has_embedding: bool


class IndexIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: uuid.UUID
    collection: Collection
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbedderSpec = Field(default_factory=EmbedderSpec)


class JobOut(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    kind: str
    name: str
    collection: str
    group_id: uuid.UUID | None
    status: str
    error: str | None
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    config: dict[str, Any]
    summary: dict[str, Any]
    n_questions: int = 0
    sweep_params: dict[str, Any] = {}
    is_mock: bool = False


class JobDetail(JobOut):
    manifest: dict[str, Any]
    job_id: str | None


class ExperimentIn(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    project_id: uuid.UUID
    name: str = Field("", max_length=250)
    collection: Collection
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbedderSpec = Field(default_factory=EmbedderSpec)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    generator_model_config_id: uuid.UUID | None = Field(None, description="Omit for a retrieval-only experiment")
    judge_model_config_id: uuid.UUID | None = Field(None, description="Adds judge_* metrics (model-based estimates)")
    relevance_level: Literal["auto", "document", "chunk"] = "auto"
    correctness_threshold: float = Field(0.5, ge=0, le=1)
    support_threshold: float = Field(0.7, gt=0, le=1)
    seed: int = 0
    concurrency: int = Field(4, ge=1, le=64)
    questions: list[RagQuestion] | None = Field(None, max_length=MAX_QUESTIONS)
    use_demo_questions: bool = Field(False, description="Use the bundled synthetic question set (for the demo corpus)")
    sweep: dict[str, list[Any]] | None = Field(
        None,
        description="Grid of dotted config paths -> values, e.g. {'chunking.chunk_size': [200, 400], 'retrieval.strategy': ['bm25', 'hybrid'], "
        "'generator_model_config_id': ['<uuid>', '<uuid>']}. One experiment is created per combination.",
    )


class QueryIn(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    project_id: uuid.UUID
    collection: Collection
    question: str = Field(..., min_length=1, max_length=4000)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbedderSpec = Field(default_factory=EmbedderSpec)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    generator_model_config_id: uuid.UUID | None = None
    expected_answer: str | None = None
    relevant_doc_ids: list[str] = Field(default_factory=list, description="Optional labels; enables retrieval metrics for this query")


class DemoIn(BaseModel):
    project_id: uuid.UUID
    collection: Collection = DEMO_COLLECTION
    build_index: bool = Field(True, description="Also queue an index build with the default chunking and embedding")


# ------------------------------------------------------------------------------------------ helpers


def _doc_out(row: RagDocument, state: str | None = None, cls: type[DocumentOut] = DocumentOut, **extra: Any) -> DocumentOut:
    return cls(
        id=row.id,
        project_id=row.project_id,
        collection=row.collection,
        doc_key=row.doc_key,
        title=row.title,
        source_type=row.source_type,
        content_sha256=row.content_sha256,
        n_chars=len(row.text),
        preview=row.text[:300],
        metadata=row.meta or {},
        is_synthetic=row.is_synthetic,
        created_at=row.created_at,
        state=state,
        **extra,
    )


def _chunk_out(row: RagChunk, doc_key: str) -> ChunkOut:
    return ChunkOut(
        id=row.id,
        document_id=row.document_id,
        doc_key=doc_key,
        chunk_key=row.chunk_key,
        index_config_hash=row.index_config_hash,
        chunk_index=row.chunk_index,
        text=row.text,
        start_char=row.start_char,
        end_char=row.end_char,
        token_count=row.token_count,
        embedding_model=row.embedding_model,
        has_embedding=row.embedding is not None,
    )


def _job_out(row: RagExperiment, cls: type[JobOut] = JobOut) -> JobOut:
    config = row.config or {}
    kind = config.get("kind", svc.KIND_EXPERIMENT)
    public = config.get("experiment") if kind == svc.KIND_EXPERIMENT else {k: config.get(k) for k in ("chunking", "embedding")}
    generator = (public or {}).get("generator") if kind == svc.KIND_EXPERIMENT else None
    fields: dict[str, Any] = {
        "id": row.id,
        "project_id": row.project_id,
        "kind": kind,
        "name": row.name,
        "collection": row.collection,
        "group_id": row.group_id,
        "status": row.status,
        "error": row.error,
        "cancel_requested": row.cancel_requested,
        "created_at": row.created_at,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
        "config": public or {},
        "summary": row.summary or {},
        "n_questions": len(config.get("questions") or []),
        "sweep_params": config.get("sweep_params") or {},
        "is_mock": bool(generator and generator.get("provider") == "mock"),
    }
    if cls is JobDetail:
        fields.update(manifest=row.manifest or {}, job_id=row.job_id)
    return cls(**fields)


def _kind_filter(kind: str) -> Any:
    return RagExperiment.config["kind"].as_string() == kind


def _job(db: Any, job_id: uuid.UUID, kind: str) -> RagExperiment:
    row = db.get(RagExperiment, job_id)
    if row is None or (row.config or {}).get("kind") != kind:
        raise NotFound(f"RAG {kind} {job_id} not found")
    return row


def _require_documents(db: Any, project_id: uuid.UUID, collection: str) -> list[RagDocument]:
    docs = svc.collection_documents(db, project_id, collection)
    if not docs:
        raise Unprocessable(f"collection '{collection}' has no documents in this project. Upload documents or load the demo corpus first.", details={"field": "collection"})
    return docs


def _model(db: Any, model_id: uuid.UUID, project_id: uuid.UUID, settings: Any, what: str) -> ModelConfig:
    row = get_or_404(db, ModelConfigRow, model_id, f"{what} model configuration")
    if row.project_id != project_id:
        raise Unprocessable(f"{what} model '{row.name}' belongs to a different project")
    cfg = model_row_to_config(row)
    check_policy(cfg, settings)
    return cfg


def _dispatch(db: Any, rows: list[RagExperiment], job_name: str) -> None:
    for row in rows:
        job_id = dispatch(job_name, row.id)
        db.refresh(row)
        row.job_id = job_id
    db.commit()
    for row in rows:
        db.refresh(row)


# -------------------------------------------------------------------------------------- collections


@router.get("/collections")
def list_collections(db: DB, _: CurrentUser, project_id: uuid.UUID) -> Any:
    """Collections of a project with document counts and the indexes that exist for each."""
    get_project(db, project_id)
    docs = db.execute(
        select(RagDocument.collection, func.count(RagDocument.id), func.sum(func.length(RagDocument.text)), func.min(RagDocument.created_at))
        .where(RagDocument.project_id == project_id)
        .group_by(RagDocument.collection)
        .order_by(RagDocument.collection)
    ).all()
    synthetic: dict[str, int] = {
        name: int(count)
        for name, count in db.execute(
            select(RagDocument.collection, func.count(RagDocument.id)).where(RagDocument.project_id == project_id, RagDocument.is_synthetic.is_(True)).group_by(RagDocument.collection)
        )
    }
    index_rows = db.execute(
        select(RagDocument.collection, RagChunk.index_config_hash, func.max(RagChunk.embedding_model), func.count(RagChunk.id), func.count(func.distinct(RagChunk.document_id)))
        .join(RagDocument, RagDocument.id == RagChunk.document_id)
        .where(RagDocument.project_id == project_id)
        .group_by(RagDocument.collection, RagChunk.index_config_hash)
    ).all()
    # chunking parameters of an index are recorded by the job that built it
    configs: dict[tuple[str, str], dict[str, Any]] = {}
    for job in db.scalars(select(RagExperiment).where(RagExperiment.project_id == project_id).order_by(RagExperiment.created_at)):
        cfg = job.config or {}
        section = cfg.get("experiment") if cfg.get("kind") == svc.KIND_EXPERIMENT else cfg
        digest = (job.summary or {}).get("index_config_hash")
        if digest and section:
            configs[(job.collection, digest)] = {"chunking": section.get("chunking"), "embedding": section.get("embedding")}
    out = []
    for name, n_docs, n_chars, created in docs:
        indexes = [
            {
                "index_config_hash": digest,
                "embedding_model": model,
                "n_chunks": int(n_chunks),
                "n_documents_indexed": int(n_indexed),
                "complete": int(n_indexed) == int(n_docs),
                **configs.get((name, digest), {"chunking": None, "embedding": None}),
            }
            for coll, digest, model, n_chunks, n_indexed in index_rows
            if coll == name
        ]
        out.append(
            {
                "collection": name,
                "n_documents": int(n_docs),
                "n_chars": int(n_chars or 0),
                "is_synthetic": int(synthetic.get(name, 0)) == int(n_docs),
                "n_synthetic_documents": int(synthetic.get(name, 0)),
                "created_at": created,
                "indexes": sorted(indexes, key=lambda i: i["index_config_hash"]),
            }
        )
    return {"items": out, "total": len(out)}


@router.get("/options")
def options(_: CurrentUser) -> Any:
    """Static choices for building forms: strategies, embedders, metrics and what is available here."""
    import importlib.util

    st = importlib.util.find_spec("sentence_transformers") is not None
    reason = None if st else "the 'sentence-transformers' package is not installed in this deployment"
    return {
        "chunking_strategies": ["recursive", "fixed"],
        "retrieval_strategies": ["bm25", "dense", "hybrid"],
        "rerankers": [
            {"name": "none", "available": True},
            {"name": "lexical", "available": True, "note": "deterministic lexical heuristic, not a learned model"},
            {"name": "cross-encoder", "available": st, "unavailable_reason": reason},
        ],
        "embedders": [
            {"kind": "hashing", "models": ["hashing-v1", "hashing-word-v1"], "available": True, "is_neural": False, "note": HASHING_NOTE},
            {"kind": "sentence-transformers", "models": [], "available": st, "is_neural": True, "unavailable_reason": reason},
            {"kind": "api", "models": [], "available": True, "is_neural": True, "note": "OpenAI-compatible /embeddings endpoint; must return 384-d vectors"},
        ],
        "embedding_dimension": svc.EMBEDDING_DIM,
        "retrieval_metrics": list(RETRIEVAL_METRICS),
        "generation_metrics": list(GENERATION_METRICS),
        "judge_metrics": list(JUDGE_METRICS),
        "failure_stages": ["none", "retrieval", "context", "generation"],
        "sweep_paths": [
            "chunking.strategy", "chunking.chunk_size", "chunking.chunk_overlap", "embedding.model", "retrieval.strategy", "retrieval.top_k",
            "retrieval.reranker", "retrieval.bm25_weight", "retrieval.dense_weight", "context.max_chars", "generator_model_config_id",
        ],  # fmt: skip
        "max_sweep_size": MAX_SWEEP_SIZE,
        "max_document_bytes": MAX_DOCUMENT_BYTES,
        "mock_generator_profiles": MOCK_RAG_PROFILES,
        "demo_collection": DEMO_COLLECTION,
    }


# ---------------------------------------------------------------------------------------- documents


@router.post("/documents", status_code=201)
def upload_documents(
    db: DB,
    user: Editor,
    project_id: Annotated[uuid.UUID, Form()],
    collection: Annotated[str, Form(pattern=COLLECTION_PATTERN)],
    files: Annotated[list[UploadFile], File(description="PDF, TXT, Markdown or JSON files")],
    is_synthetic: Annotated[bool, Form()] = False,
    replace: Annotated[bool, Form()] = False,
) -> Any:
    """Upload documents into a collection (multipart). Each file is limited to 5 MiB.

    The whole upload is rejected if any file is invalid, so a collection never ends up half-loaded.
    """
    get_project(db, project_id)
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise Unprocessable(f"at most {MAX_FILES_PER_UPLOAD} files per upload")
    parsed: list[Document] = []
    for upload in files:
        name = upload.filename or "upload"
        data = upload.file.read(MAX_DOCUMENT_BYTES + 1)
        if len(data) > MAX_DOCUMENT_BYTES:
            raise PayloadTooLarge(f"{name}: file exceeds the {MAX_DOCUMENT_BYTES // (1024 * 1024)} MiB limit", details={"file": name})
        try:
            parsed.extend(parse_document(data, name, is_synthetic=is_synthetic))
        except IngestionError as exc:
            raise Unprocessable(str(exc), details={"file": name}) from exc
    keys = [d.doc_key for d in parsed]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise Unprocessable(f"the upload contains several documents with the same id: {dupes}")
    stored = svc.store_documents(db, project_id, collection, parsed, replace=replace)
    audit(db, user, "rag.documents.upload", "rag_collection", None, collection=collection, documents=[d.doc_key for d in parsed])
    db.commit()
    return {"collection": collection, "items": [_doc_out(row, state) for row, state in stored]}


@router.post("/demo", status_code=201)
def load_demo(body: DemoIn, db: DB, user: Editor) -> Any:
    """Load the bundled **synthetic** corpus (a fictional organisation) and optionally queue its index."""
    get_project(db, body.project_id)
    try:
        stored = svc.load_demo_corpus(db, body.project_id, body.collection)
        questions = svc.demo_questions()
    except (IngestionError, ValueError) as exc:
        raise Unavailable(f"the bundled RAG demo corpus is not available: {exc}") from exc
    audit(db, user, "rag.demo.load", "rag_collection", None, collection=body.collection)
    db.commit()
    index_job = None
    if body.build_index:
        index_job = _create_index_job(db, body.project_id, body.collection, ChunkingConfig(), EmbedderSpec())
    return {
        "collection": body.collection,
        "is_synthetic": True,
        "n_documents": len(stored),
        "n_created": sum(state == "created" for _, state in stored),
        "n_questions": len(questions),
        "documents": [_doc_out(row, state) for row, state in stored],
        "index_job": index_job,
        "notice": "Synthetic demo data: the Kestrel Ridge Seed Vault Consortium does not exist.",
    }


@router.get("/demo/questions")
def get_demo_questions(_: CurrentUser) -> Any:
    """The bundled synthetic question set (labels included), e.g. to prefill an experiment form."""
    try:
        questions = svc.demo_questions()
    except ValueError as exc:
        raise Unavailable(f"the bundled RAG demo questions are not available: {exc}") from exc
    return {"is_synthetic": True, "collection": DEMO_COLLECTION, "total": len(questions), "items": [q.model_dump(mode="json") for q in questions]}


@router.get("/documents")
def list_documents(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID, collection: str | None = None, q: str | None = None) -> Any:
    stmt = select(RagDocument).where(RagDocument.project_id == project_id).order_by(RagDocument.collection, RagDocument.doc_key)
    if collection:
        stmt = stmt.where(RagDocument.collection == collection)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(RagDocument.title.ilike(like) | RagDocument.doc_key.ilike(like) | RagDocument.text.ilike(like))
    rows, total = paginate(db, stmt, paging)
    return make_page([_doc_out(r) for r in rows], total, paging)


@router.get("/documents/{document_id}", response_model=DocumentDetail)
def get_document(document_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    row = get_or_404(db, RagDocument, document_id, "document")
    indexes = db.execute(
        select(RagChunk.index_config_hash, func.max(RagChunk.embedding_model), func.count(RagChunk.id)).where(RagChunk.document_id == row.id).group_by(RagChunk.index_config_hash)
    ).all()
    return _doc_out(row, cls=DocumentDetail, text=row.text, indexes=[{"index_config_hash": h, "embedding_model": m, "n_chunks": int(n)} for h, m, n in indexes])


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, db: DB, user: Editor) -> None:
    """Delete a document and its chunks. Stored experiment results keep their text previews."""
    row = get_or_404(db, RagDocument, document_id, "document")
    audit(db, user, "rag.documents.delete", "rag_document", row.id, collection=row.collection, doc_key=row.doc_key)
    db.delete(row)
    db.commit()


@router.get("/chunks")
def list_chunks(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID,
    collection: str | None = None,
    document_id: uuid.UUID | None = None,
    index_config_hash: str | None = None,
    q: str | None = None,
) -> Any:
    """Browse chunks, ordered by document and position. Filter by index to see one chunking of a document."""
    stmt = (
        select(RagChunk, RagDocument.doc_key)
        .join(RagDocument, RagDocument.id == RagChunk.document_id)
        .where(RagDocument.project_id == project_id)
        .order_by(RagDocument.doc_key, RagChunk.index_config_hash, RagChunk.chunk_index)
    )
    if collection:
        stmt = stmt.where(RagDocument.collection == collection)
    if document_id:
        stmt = stmt.where(RagChunk.document_id == document_id)
    if index_config_hash:
        stmt = stmt.where(RagChunk.index_config_hash == index_config_hash)
    if q:
        stmt = stmt.where(RagChunk.text.ilike(f"%{q}%"))
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    rows = db.execute(stmt.limit(paging.limit).offset(paging.offset)).all()
    return make_page([_chunk_out(chunk, doc_key) for chunk, doc_key in rows], int(total), paging)


@router.get("/chunks/{chunk_id}", response_model=ChunkOut)
def get_chunk(chunk_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    row = get_or_404(db, RagChunk, chunk_id, "chunk")
    return _chunk_out(row, row.document.doc_key)


# ------------------------------------------------------------------------------------------ indexes


def _create_index_job(db: Any, project_id: uuid.UUID, collection: str, chunking: ChunkingConfig, embedding: EmbedderSpec) -> JobOut:
    row = RagExperiment(
        project_id=project_id,
        name=f"index {collection} · {chunking.strategy} {chunking.chunk_size}/{chunking.chunk_overlap} · {embedding.label}"[:300],
        collection=collection,
        status="QUEUED",
        config={"kind": svc.KIND_INDEX, "chunking": chunking.model_dump(mode="json"), "embedding": embedding.model_dump(mode="json")},
    )
    db.add(row)
    db.commit()
    _dispatch(db, [row], "rag.build_index")
    return _job_out(row)


@router.post("/indexes", response_model=JobOut, status_code=202)
def build_index(body: IndexIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Queue a background job that chunks and embeds a collection. Poll ``GET /rag/indexes/{id}``.

    Building is idempotent: documents already in the index (same chunking + embedding) are skipped.
    """
    get_project(db, body.project_id)
    svc.check_embedding_policy(body.embedding, settings)
    _require_documents(db, body.project_id, body.collection)
    audit(db, user, "rag.index.build", "rag_collection", None, collection=body.collection, embedding=body.embedding.label)
    return _create_index_job(db, body.project_id, body.collection, body.chunking, body.embedding)


@router.get("/indexes")
def list_index_jobs(db: DB, _: CurrentUser, paging: Paging, project_id: uuid.UUID, collection: str | None = None) -> Any:
    stmt = select(RagExperiment).where(RagExperiment.project_id == project_id, _kind_filter(svc.KIND_INDEX)).order_by(RagExperiment.created_at.desc())
    if collection:
        stmt = stmt.where(RagExperiment.collection == collection)
    rows, total = paginate(db, stmt, paging)
    return make_page([_job_out(r) for r in rows], total, paging)


@router.get("/indexes/{job_id}", response_model=JobDetail)
def get_index_job(job_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    return _job_out(_job(db, job_id, svc.KIND_INDEX), JobDetail)


# -------------------------------------------------------------------------------------- experiments


@router.post("/experiments", status_code=201)
def create_experiments(body: ExperimentIn, db: DB, user: Editor, settings: Cfg) -> Any:
    """Create one experiment, or one per combination of ``sweep`` (sharing a ``group_id``), and queue them.

    Each experiment builds its index if needed, runs every question and stores per-question results.
    """
    get_project(db, body.project_id)
    docs = _require_documents(db, body.project_id, body.collection)
    if body.questions and body.use_demo_questions:
        raise Unprocessable("send either 'questions' or 'use_demo_questions', not both")
    if body.use_demo_questions:
        try:
            questions = svc.demo_questions()
        except ValueError as exc:
            raise Unavailable(f"the bundled RAG demo questions are not available: {exc}") from exc
    elif body.questions:
        questions = body.questions
    else:
        raise Unprocessable("an experiment needs questions: send 'questions' or set 'use_demo_questions'", details={"field": "questions"})
    ids = [q.id for q in questions]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise Unprocessable(f"duplicate question ids: {dupes}", details={"field": "questions"})
    problems = validate_question_labels(questions, {d.doc_key for d in docs})
    if problems:
        raise Unprocessable("question labels refer to documents that are not in the collection", details={"field": "questions", "problems": problems[:50]})

    generator = _model(db, body.generator_model_config_id, body.project_id, settings, "generator") if body.generator_model_config_id else None
    judge = _model(db, body.judge_model_config_id, body.project_id, settings, "judge") if body.judge_model_config_id else None
    if judge is not None and generator is None:
        raise Unprocessable("a judge model needs a generator model: there are no answers to judge in a retrieval-only experiment")
    base = ExperimentConfig(
        name=body.name,
        chunking=body.chunking,
        embedding=body.embedding,
        retrieval=body.retrieval,
        context=body.context,
        generator=generator,
        judge=svc.judge_config(judge),
        relevance_level=body.relevance_level,
        correctness_threshold=body.correctness_threshold,
        support_threshold=body.support_threshold,
        seed=body.seed,
        concurrency=min(body.concurrency, settings.max_concurrency),
    )
    grid: dict[str, list[Any]] = {}
    for key, values in (body.sweep or {}).items():
        if key == "generator_model_config_id":
            try:
                grid["generator"] = [svc.model_snapshot(_model(db, uuid.UUID(str(v)), body.project_id, settings, "generator")) for v in values]
            except ValueError as exc:
                raise Unprocessable("sweep.generator_model_config_id must be a list of model configuration ids") from exc
        elif key in ("generator", "judge", "name", "concurrency") or key.startswith(("generator.", "judge.")):
            raise Unprocessable(f"sweep parameter '{key}' is not allowed; vary generators with 'generator_model_config_id'")
        else:
            grid[key] = values
    try:
        configs = expand_sweep(base, grid)
    except SweepError as exc:
        raise Unprocessable(str(exc), details={"field": "sweep"}) from exc
    for cfg in configs:
        svc.check_embedding_policy(cfg.embedding, settings)
        svc.check_reranker_available(cfg.retrieval.reranker)

    group_id = uuid.uuid4() if grid else None
    payload_questions = [q.model_dump(mode="json") for q in questions]
    rows = []
    for cfg in configs:
        flat = cfg.model_dump(mode="json")
        sweep_params: dict[str, Any] = {}
        for key in grid:
            node: Any = flat
            for part in key.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            sweep_params[key] = (node or {}).get("name") if key == "generator" else node
        default_name = f"{body.collection} · {cfg.retrieval.strategy} k={cfg.retrieval.top_k} · chunk {cfg.chunking.chunk_size}"
        row = RagExperiment(
            project_id=body.project_id,
            name=(cfg.name or default_name)[:300],
            collection=body.collection,
            group_id=group_id,
            status="QUEUED",
            config={
                "kind": svc.KIND_EXPERIMENT,
                "experiment": flat,
                "questions": payload_questions,
                "question_source": "demo" if body.use_demo_questions else "inline",
                "sweep_params": sweep_params,
            },
        )
        db.add(row)
        rows.append(row)
    audit(db, user, "rag.experiment.create", "rag_experiment", rows[0].id if len(rows) == 1 else None, collection=body.collection, n_experiments=len(rows), group_id=str(group_id) if group_id else None)
    db.commit()
    _dispatch(db, rows, "rag.run_experiment")
    return {"group_id": group_id, "experiments": [_job_out(r) for r in rows]}


@router.get("/experiments")
def list_experiments(
    db: DB,
    _: CurrentUser,
    paging: Paging,
    project_id: uuid.UUID,
    collection: str | None = None,
    group_id: uuid.UUID | None = None,
    status: str | None = None,
) -> Any:
    stmt = select(RagExperiment).where(RagExperiment.project_id == project_id, _kind_filter(svc.KIND_EXPERIMENT)).order_by(RagExperiment.created_at.desc(), RagExperiment.name)
    if collection:
        stmt = stmt.where(RagExperiment.collection == collection)
    if group_id:
        stmt = stmt.where(RagExperiment.group_id == group_id)
    if status:
        stmt = stmt.where(RagExperiment.status == status.upper())
    rows, total = paginate(db, stmt, paging)
    return make_page([_job_out(r) for r in rows], total, paging)


@router.get("/experiments/{experiment_id}", response_model=JobDetail)
def get_experiment(experiment_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Configuration, status, summary (means with bootstrap CIs, failure-stage counts) and manifest."""
    return _job_out(_job(db, experiment_id, svc.KIND_EXPERIMENT), JobDetail)


def _result_out(row: RagQueryResult) -> dict[str, Any]:
    metrics = dict(row.retrieval_metrics or {})
    meta = metrics.pop("_meta", {}) or {}
    return {
        "id": str(row.id),
        "question_key": row.question_key,
        "question": row.question,
        "category": meta.get("category"),
        "answerable": meta.get("answerable", True),
        "expected_answer": row.expected_answer,
        "relevant_doc_keys": row.relevant_doc_keys or [],
        "relevance_level": meta.get("relevance_level"),
        "answer": row.answer,
        "abstained": meta.get("abstained"),
        "correct": meta.get("correct"),
        "citations": row.citations or [],
        "retrieval_metrics": metrics,
        "generation_metrics": row.generation_metrics or {},
        "failure_stage": row.failure_stage,
        "diagnosis": row.diagnosis,
        "error": row.error,
        "latency_ms": meta.get("latency_ms"),
        "input_tokens": meta.get("input_tokens"),
        "output_tokens": meta.get("output_tokens"),
        "context": meta.get("context") or {},
        "retrievals": [
            {
                "rank": r.rank,
                "score": r.score,
                "retriever": r.retriever,
                "chunk_id": str(r.chunk_id) if r.chunk_id else None,
                "chunk_key": r.chunk_key,
                "doc_key": r.doc_key,
                "is_relevant": r.is_relevant,
                "in_context": r.in_context,
                "text_preview": r.text_preview,
                "scores": r.scores or {},
            }
            for r in row.retrievals
        ],
    }


@router.get("/experiments/{experiment_id}/results")
def list_results(
    experiment_id: uuid.UUID,
    db: DB,
    _: CurrentUser,
    paging: Paging,
    failure_stage: Annotated[str | None, Query(pattern="^(none|retrieval|context|generation|unclassified)$")] = None,
    has_error: bool | None = None,
    q: str | None = None,
) -> Any:
    """Per-question results with the ranked retrieved chunks (score, rank, relevant?, in context?)."""
    _job(db, experiment_id, svc.KIND_EXPERIMENT)
    stmt = select(RagQueryResult).where(RagQueryResult.experiment_id == experiment_id).order_by(RagQueryResult.question_key)
    if failure_stage == "unclassified":
        stmt = stmt.where(RagQueryResult.failure_stage.is_(None), RagQueryResult.error.is_(None))
    elif failure_stage:
        stmt = stmt.where(RagQueryResult.failure_stage == failure_stage)
    if has_error is not None:
        stmt = stmt.where(RagQueryResult.error.is_not(None) if has_error else RagQueryResult.error.is_(None))
    if q:
        like = f"%{q}%"
        stmt = stmt.where(RagQueryResult.question.ilike(like) | RagQueryResult.answer.ilike(like) | RagQueryResult.question_key.ilike(like))
    rows, total = paginate(db, stmt, paging)
    return make_page([_result_out(r) for r in rows], total, paging)


@router.get("/experiments/{experiment_id}/results/{question_key}")
def get_result(experiment_id: uuid.UUID, question_key: str, db: DB, _: CurrentUser) -> Any:
    _job(db, experiment_id, svc.KIND_EXPERIMENT)
    row = db.scalar(select(RagQueryResult).where(RagQueryResult.experiment_id == experiment_id, RagQueryResult.question_key == question_key))
    if row is None:
        raise NotFound(f"question '{question_key}' has no result in this experiment")
    return _result_out(row)


@router.post("/experiments/{experiment_id}/cancel", response_model=JobOut)
def cancel_experiment(experiment_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Request cancellation; questions already answered are kept."""
    row = _job(db, experiment_id, svc.KIND_EXPERIMENT)
    if row.status in svc.TERMINAL:
        raise Conflict(f"experiment is already {row.status}")
    row.cancel_requested = True
    audit(db, user, "rag.experiment.cancel", "rag_experiment", row.id)
    db.commit()
    return _job_out(row)


@router.post("/experiments/{experiment_id}/retry", response_model=JobOut)
def retry_experiment(experiment_id: uuid.UUID, db: DB, user: Editor) -> Any:
    """Re-queue a failed, partially completed or cancelled experiment. Questions that already have a
    result without an error are kept; only missing or errored questions run again."""
    row = _job(db, experiment_id, svc.KIND_EXPERIMENT)
    if row.status == "COMPLETED":
        raise Conflict("experiment already completed; create a new one to run it again")
    if row.status not in svc.TERMINAL:
        raise Conflict(f"experiment is {row.status}; cancel it first")
    row.status, row.error, row.cancel_requested, row.finished_at = "QUEUED", None, False, None
    audit(db, user, "rag.experiment.retry", "rag_experiment", row.id)
    db.commit()
    _dispatch(db, [row], "rag.run_experiment")
    return _job_out(row)


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: uuid.UUID, db: DB, user: Editor) -> None:
    row = _job(db, experiment_id, svc.KIND_EXPERIMENT)
    if row.status not in svc.TERMINAL:
        raise Conflict("cancel the experiment before deleting it")
    audit(db, user, "rag.experiment.delete", "rag_experiment", row.id, name=row.name)
    db.delete(row)
    db.commit()


@router.get("/sweeps/{group_id}/comparison")
def sweep_comparison(group_id: uuid.UUID, db: DB, _: CurrentUser) -> Any:
    """Comparison table of a sweep: varied parameters, metric means with CIs, paired deltas vs the first
    experiment, failure-stage counts and the best configuration per metric."""
    rows = list(db.scalars(select(RagExperiment).where(RagExperiment.group_id == group_id, _kind_filter(svc.KIND_EXPERIMENT)).order_by(RagExperiment.created_at, RagExperiment.name)))
    if not rows:
        raise NotFound(f"sweep {group_id} not found")
    return _comparison(db, rows, group_id)


@router.get("/experiments-comparison")
def compare_selected(db: DB, _: CurrentUser, ids: Annotated[list[uuid.UUID], Query(min_length=2, max_length=MAX_SWEEP_SIZE)]) -> Any:
    """Same table for an arbitrary selection of experiments (``?ids=..&ids=..``); the first is the baseline."""
    rows = [_job(db, i, svc.KIND_EXPERIMENT) for i in ids]
    if len({r.project_id for r in rows}) > 1:
        raise Unprocessable("experiments must belong to the same project")
    return _comparison(db, rows, None)


def _comparison(db: Any, rows: list[RagExperiment], group_id: uuid.UUID | None) -> dict[str, Any]:
    finished = [r for r in rows if r.status in ("COMPLETED", "PARTIALLY_COMPLETED")]
    table = svc.sweep_comparison(db, finished).model_dump(mode="json")
    return {
        "group_id": str(group_id) if group_id else None,
        "n_experiments": len(rows),
        "n_finished": len(finished),
        "pending": [{"id": str(r.id), "name": r.name, "status": r.status, "error": r.error} for r in rows if r not in finished],
        **table,
    }


# --------------------------------------------------------------------------------------- playground


@router.post("/query")
def query(body: QueryIn, db: DB, _: Editor, settings: Cfg) -> Any:
    """Ad-hoc question against an existing index: ranked chunks, assembled context, prompt and (with a
    generator) the answer with parsed citations and heuristic metrics. Nothing is stored."""
    get_project(db, body.project_id)
    _require_documents(db, body.project_id, body.collection)
    svc.check_embedding_policy(body.embedding, settings)
    svc.check_reranker_available(body.retrieval.reranker)
    generator = _model(db, body.generator_model_config_id, body.project_id, settings, "generator") if body.generator_model_config_id else None
    config = ExperimentConfig(chunking=body.chunking, embedding=body.embedding, retrieval=body.retrieval, context=body.context, generator=generator)
    question = RagQuestion(id="adhoc", question=body.question, expected_answer=body.expected_answer, relevant_doc_ids=body.relevant_doc_ids)
    try:
        return svc.adhoc_query(db, body.project_id, body.collection, question, config)
    except EmbeddingError as exc:
        raise Unavailable(f"embedding the query failed: {exc}") from exc


@router.get("/index-hash")
def get_index_hash(
    _: CurrentUser, chunk_size: int = 400, chunk_overlap: int = 50, strategy: Literal["fixed", "recursive"] = "recursive", embedding_model: str = "hashing-v1"
) -> Any:
    """The ``index_config_hash`` a chunking + embedding choice maps to (to look up chunks of that index)."""
    try:
        chunking = ChunkingConfig(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except ValueError as exc:
        raise Unprocessable(str(exc)) from exc
    return {"index_config_hash": index_config_hash(chunking, embedding_model), "chunking": chunking.model_dump(), "embedding_model": embedding_model}

