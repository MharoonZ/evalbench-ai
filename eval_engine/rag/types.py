"""Data model of the RAG laboratory. Plain pydantic so results serialise into JSON columns unchanged."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval_engine.core.types import JudgeConfig, MetricResult, ModelConfig, checksum

EMBEDDING_DIM = 384
"""Dimension of the persisted vector column (``rag_chunks.embedding``). In-memory indexes accept any
dimension; persistence validates against this value."""

DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]

FailureStage = Literal["none", "retrieval", "context", "generation"]


class Document(BaseModel):
    """One ingested source document. ``text`` is the *cleaned* text all chunk offsets refer to."""

    doc_key: str = Field(..., min_length=1, max_length=300, description="Stable provenance id")
    title: str = ""
    source_type: Literal["pdf", "txt", "md", "json"]
    text: str
    content_sha256: str = Field(..., description="SHA-256 of the cleaned text")
    metadata: dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = False


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["fixed", "recursive"] = "recursive"
    chunk_size: int = Field(400, ge=20, le=20_000, description="Maximum chunk length in characters")
    chunk_overlap: int = Field(50, ge=0, description="Characters shared by consecutive chunks (upper bound)")
    separators: list[str] = Field(default_factory=lambda: list(DEFAULT_SEPARATORS), description="Recursive strategy only, coarse to fine")

    @model_validator(mode="after")
    def _check(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.strategy == "recursive" and not self.separators:
            raise ValueError("the recursive strategy needs at least one separator")
        return self

    def config_hash(self) -> str:
        """16 hex chars identifying this chunking configuration (separators only count when used)."""
        payload = self.model_dump(mode="json")
        if self.strategy == "fixed":
            payload.pop("separators")
        return checksum(payload)[:16]


class Chunk(BaseModel):
    chunk_id: str = Field(..., description="'{doc_key}#{config_hash}#{index}' - stable across runs")
    doc_key: str
    index: int
    text: str
    start_char: int = Field(..., description="Offset of the chunk in Document.text (inclusive)")
    end_char: int = Field(..., description="Offset of the chunk end in Document.text (exclusive)")
    token_count: int = Field(..., description="Estimated tokens (~4 characters per token)")


class EmbedderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["hashing", "sentence-transformers", "api"] = "hashing"
    model: str = Field("hashing-v1", min_length=1, max_length=200, description="'hashing-v1' (words + character n-grams), 'hashing-word-v1' (words only), a Hugging Face id, or an API model name")
    base_url: str | None = Field(None, description="API embedder: OpenAI-compatible base URL (…/v1)")
    api_key_env: str | None = Field(None, description="API embedder: NAME of the environment variable holding the key")
    dimensions: int | None = Field(None, ge=1, le=8192, description="API embedder: requested output dimension")
    batch_size: int = Field(64, ge=1, le=2048)
    timeout_s: float = Field(30.0, gt=0, le=600)

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.model}" + (f"@{self.dimensions}" if self.dimensions else "")


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(5, ge=1, le=100)
    candidate_k: int | None = Field(None, ge=1, le=1000, description="Candidates fetched per retriever before fusion / reranking (default: max(4*top_k, 20))")
    rrf_k: int = Field(60, ge=1, le=10_000, description="Reciprocal rank fusion constant")
    bm25_weight: float = Field(1.0, ge=0)
    dense_weight: float = Field(1.0, ge=0)
    bm25_k1: float = Field(1.5, ge=0, le=10)
    bm25_b: float = Field(0.75, ge=0, le=1)
    reranker: Literal["none", "lexical", "cross-encoder"] = "none"
    reranker_model: str | None = Field(None, description="cross-encoder only: Hugging Face model id")

    @model_validator(mode="after")
    def _check(self) -> RetrievalConfig:
        if self.strategy == "hybrid" and self.bm25_weight == 0 and self.dense_weight == 0:
            raise ValueError("hybrid retrieval needs a positive bm25_weight or dense_weight")
        if self.candidate_k is not None and self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        return self

    @property
    def candidates(self) -> int:
        return self.candidate_k or max(4 * self.top_k, 20)


class ContextConfig(BaseModel):
    """Budget of the prompt context. Chunks are added whole, in rank order, until the next one would
    exceed a budget; everything after that point is left out (and recorded as such)."""

    model_config = ConfigDict(extra="forbid")

    max_chars: int | None = Field(4000, ge=1)
    max_tokens: int | None = Field(None, ge=1, description="Estimated tokens (~4 chars/token)")


class Evidence(BaseModel):
    doc_id: str
    text: str = Field(..., min_length=1, description="Verbatim passage of the document that contains the answer")


class RagQuestion(BaseModel):
    id: str = Field(..., min_length=1, max_length=200)
    question: str = Field(..., min_length=1)
    expected_answer: str | None = None
    acceptable_answers: list[str] = Field(default_factory=list, description="Alternative phrasings that also count as correct")
    relevant_doc_ids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    answerable: bool = Field(True, description="False: the corpus does not contain the answer; abstaining is correct")
    category: str | None = None

    @model_validator(mode="after")
    def _check(self) -> RagQuestion:
        if not self.answerable and (self.relevant_doc_ids or self.evidence):
            raise ValueError(f"question '{self.id}': an unanswerable question cannot list relevant documents or evidence")
        missing = sorted({e.doc_id for e in self.evidence} - set(self.relevant_doc_ids))
        if missing:
            raise ValueError(f"question '{self.id}': evidence refers to documents not in relevant_doc_ids: {missing}")
        return self


class ScoredChunk(BaseModel):
    """A retrieved chunk with everything needed to visualise the ranking."""

    chunk_id: str
    doc_key: str
    text: str
    start_char: int = 0
    end_char: int = 0
    rank: int = Field(..., ge=1)
    score: float
    retriever: str = Field(..., description="bm25 | dense | hybrid, with '+rerank' when reranked")
    scores: dict[str, float | int | None] = Field(default_factory=dict, description="Component scores and ranks (bm25, dense, rrf, rerank)")
    is_relevant: bool | None = Field(None, description="None when the question has no relevance labels")
    in_context: bool = False


class Citation(BaseModel):
    marker: int = Field(..., description="The number n of a '[n]' marker in the answer")
    valid: bool = Field(..., description="False when n does not refer to a source in the context")
    chunk_id: str | None = None
    doc_key: str | None = None


class ContextInfo(BaseModel):
    chunk_ids: list[str] = Field(default_factory=list, description="Chunks in the prompt; source [n] is chunk_ids[n-1]")
    dropped_chunk_ids: list[str] = Field(default_factory=list, description="Retrieved but cut by the budget")
    chars: int = 0
    tokens_estimated: int = 0
    max_chars: int | None = None
    max_tokens: int | None = None


class QueryResult(BaseModel):
    question_id: str
    question: str
    expected_answer: str | None = None
    answerable: bool = True
    relevant_doc_ids: list[str] = Field(default_factory=list)
    relevance_level: Literal["document", "chunk"] | None = None
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    context: ContextInfo = Field(default_factory=ContextInfo)
    answer: str | None = None
    abstained: bool | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieval_metrics: dict[str, float | None] = Field(default_factory=dict)
    generation_metrics: dict[str, MetricResult] = Field(default_factory=dict)
    correct: bool | None = Field(None, description="None when correctness could not be determined")
    failure_stage: FailureStage | None = Field(None, description="None when the question could not be classified")
    diagnosis: str | None = None
    error: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class ExperimentConfig(BaseModel):
    """One point in the RAG design space. The hash of this object identifies an experiment."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    name: str = ""
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbedderSpec = Field(default_factory=EmbedderSpec)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    generator: ModelConfig | None = Field(None, description="None = retrieval-only experiment")
    judge: JudgeConfig | None = Field(None, description="Adds judge_* metrics (model-based estimates)")
    relevance_level: Literal["auto", "document", "chunk"] = Field("auto", description="auto = chunk level when the question has evidence passages, else document level")
    correctness_threshold: float = Field(0.5, ge=0, le=1, description="answer_correctness needed to count as correct")
    support_threshold: float = Field(0.7, gt=0, le=1, description="Token coverage needed for a claim to count as supported (lexical faithfulness)")
    seed: int = 0
    concurrency: int = Field(4, ge=1, le=64)

    def config_hash(self) -> str:
        return checksum(self.model_dump(mode="json", exclude={"name", "concurrency"}))[:16]


class MetricSummary(BaseModel):
    metric: str
    kind: str = "deterministic"
    higher_is_better: bool = True
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = Field(0, description="Questions with a measured value")
    n_not_measured: int = Field(0, description="Questions where the metric failed or does not apply (never counted as 0)")


class ExperimentSummary(BaseModel):
    n_questions: int = 0
    n_answerable: int = 0
    n_errors: int = Field(0, description="Questions whose pipeline failed (excluded from every mean)")
    n_correct: int | None = None
    accuracy: float | None = None
    retrieval: dict[str, MetricSummary] = Field(default_factory=dict)
    generation: dict[str, MetricSummary] = Field(default_factory=dict)
    failure_stages: dict[str, int] = Field(default_factory=dict)
    k: int = 0
    n_chunks: int = 0
    n_documents: int = 0
    embedding_label: str = ""
    embedding_note: str = ""
    latency_ms_mean: float | None = None
    is_mock: bool = False
    confidence: float = 0.95


class ExperimentResult(BaseModel):
    config: ExperimentConfig
    config_hash: str
    status: Literal["COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"]
    results: list[QueryResult] = Field(default_factory=list)
    summary: ExperimentSummary = Field(default_factory=ExperimentSummary)
    status_reason: str | None = None
