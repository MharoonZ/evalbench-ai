"""``evalbench rag``: local RAG evaluation with an in-memory index (no database, no server)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.table import Table

from eval_engine.core.types import JudgeConfig, ModelConfig
from eval_engine.providers.registry import UnknownProviderError, create_provider
from eval_engine.rag import (
    ChunkingConfig,
    ComparisonInput,
    ContextConfig,
    Document,
    EmbedderSpec,
    EmbedderUnavailable,
    EmbeddingError,
    ExperimentConfig,
    ExperimentResult,
    IngestionError,
    InMemoryIndex,
    QuestionFileError,
    RagQuestion,
    RerankerUnavailable,
    RetrievalConfig,
    SweepError,
    answer_question,
    arun_sweep,
    compare_experiments,
    create_embedder,
    expand_sweep,
    load_documents,
    load_questions,
    validate_question_labels,
)
from evalbench.cli.common import config_error, console, emit_json, fail
from evalbench.config import ConfigError, load_yaml
from evalbench.exit_codes import ExitCode

NAME = "rag"
HELP = "RAG evaluation laboratory (local, in-memory index)."
app = typer.Typer(help=HELP, no_args_is_help=True)

JsonOpt = Annotated[bool, typer.Option("--json", help="Machine-readable JSON output")]


class PathRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    is_synthetic: bool = False


class RagConfigFile(BaseModel):
    """Format of ``evalbench rag evaluate --config``. Relative paths resolve against the config file."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    name: str = ""
    seed: int = 0
    concurrency: int = Field(4, ge=1, le=64)
    corpus: PathRef
    questions: PathRef
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbedderSpec = Field(default_factory=EmbedderSpec)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    generator: ModelConfig | None = None
    judge: JudgeConfig | None = None
    relevance_level: str = "auto"
    correctness_threshold: float = Field(0.5, ge=0, le=1)
    support_threshold: float = Field(0.7, gt=0, le=1)
    sweep: dict[str, list[Any]] = Field(default_factory=dict)


def load_rag_config(path: Path) -> tuple[ExperimentConfig, dict[str, list[Any]], list[Document], list[RagQuestion]]:
    """Parse and validate a RAG config file and load what it points at. Raises :class:`ConfigError`."""
    raw = load_yaml(path)
    try:
        cfg = RagConfigFile.model_validate(raw)
        base = ExperimentConfig(**cfg.model_dump(exclude={"corpus", "questions", "sweep"}))
    except ValidationError as exc:
        errors = [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{path}: invalid RAG configuration", errors) from exc
    root = Path(path).resolve().parent
    try:
        documents = load_documents(root / cfg.corpus.path, is_synthetic=cfg.corpus.is_synthetic)
        questions = load_questions(root / cfg.questions.path)
        expand_sweep(base, cfg.sweep)
    except (IngestionError, QuestionFileError, SweepError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    problems = validate_question_labels(questions, {d.doc_key for d in documents})
    if problems:
        raise ConfigError(f"{path}: question labels refer to documents that are not in the corpus", problems)
    return base, cfg.sweep, documents, questions


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _cell(result: ExperimentResult, section: str, metric: str) -> str:
    summary = getattr(result.summary, section).get(metric)
    if summary is None or summary.mean is None:
        return "n/a"
    return f"{summary.mean:.2f} [{_fmt(summary.ci_low, 2)}, {_fmt(summary.ci_high, 2)}]"


def _param_values(result: ExperimentResult, params: list[str]) -> list[str]:
    flat = result.config.model_dump(mode="json")
    values = []
    for path in params:
        node: Any = flat
        for part in path.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        values.append(str(node))
    return values


def _tables(results: list[ExperimentResult], varied: list[str]) -> list[Table]:
    """Two narrow tables (retrieval, generation) instead of one that does not fit a terminal."""
    params = varied or ["name"]
    heads = [p.split(".", 1)[-1] for p in params]
    retrieval = Table(title="Retrieval - mean [95% bootstrap CI]")
    for col in (*heads, "recall@k", "MRR", "nDCG@k"):
        retrieval.add_column(col)
    for result in results:
        retrieval.add_row(*_param_values(result, params), *(_cell(result, "retrieval", m) for m in ("recall_at_k", "mrr", "ndcg_at_k")))
    tables = [retrieval]
    if any(r.config.generator is not None for r in results):
        generation = Table(title="Generation - mean [95% bootstrap CI]; failures = retrieval/context/generation")
        for col in (*heads, "correctness", "faithfulness", "citations", "failures", "status"):
            generation.add_column(col)
        for result in results:
            stages = result.summary.failure_stages
            failures = f"{stages.get('retrieval', 0)}/{stages.get('context', 0)}/{stages.get('generation', 0)}" if stages else "n/a"
            cells = (_cell(result, "generation", m) for m in ("answer_correctness", "faithfulness", "citation_correctness"))
            generation.add_row(*_param_values(result, params), *cells, failures, result.status)
        tables.append(generation)
    return tables


@app.command("evaluate")
def evaluate(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML RAG configuration (see examples/rag.yaml)")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write full per-question results to this JSON file")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Run a RAG experiment (or sweep) fully locally and print retrieval / generation metrics."""
    try:
        base, grid, documents, questions = load_rag_config(config)
    except ConfigError as exc:
        config_error(exc, as_json)
    try:
        results = asyncio.run(arun_sweep(base, grid, documents, questions))
    except (EmbedderUnavailable, RerankerUnavailable) as exc:
        fail(str(exc), ExitCode.UNAVAILABLE, as_json=as_json)
    except (EmbeddingError, UnknownProviderError) as exc:
        fail(str(exc).strip("'\""), ExitCode.INVALID_CONFIG, as_json=as_json)
    comparison = compare_experiments([ComparisonInput.from_result(r, experiment_id=f"{i}-{r.config_hash}") for i, r in enumerate(results)], seed=base.seed)
    is_mock = any(r.summary.is_mock for r in results)
    notes = [
        f"Embedding: {results[0].summary.embedding_label} - {results[0].summary.embedding_note or 'no description'}.",
        "Lexical generation metrics are heuristics; judge_* metrics are model-based estimates.",
        *(["The generator is the deterministic mock provider (synthetic answers), not a language model."] if is_mock else []),
        *(["The corpus is flagged synthetic."] if any(d.is_synthetic for d in documents) else []),
    ]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([r.model_dump(mode="json") for r in results], indent=2), encoding="utf-8")
    failed = [r for r in results if r.status == "FAILED"]
    if as_json:
        emit_json(
            {
                "ok": not failed,
                "n_documents": len(documents),
                "n_questions": len(questions),
                "is_mock": is_mock,
                "experiments": [
                    {"name": r.config.name, "config_hash": r.config_hash, "status": r.status, "status_reason": r.status_reason, "config": r.config.model_dump(mode="json"), "summary": r.summary.model_dump(mode="json")}
                    for r in results
                ],
                "comparison": comparison.model_dump(mode="json"),
                "notes": notes,
                "out": str(out) if out else None,
            }
        )
    else:
        console.print(f"[bold]{base.name or config.stem}[/bold]: {len(documents)} documents, {len(questions)} questions, {len(results)} configuration(s)")
        for table in _tables(results, comparison.varied):
            console.print(table)
        for r in results:
            if r.status_reason:
                console.print(f"  [yellow]{r.config.name or r.config_hash}[/yellow]: {r.status_reason}")
        for note in notes:
            console.print(f"[dim]{note}[/dim]")
        if out is not None:
            console.print(f"per-question results written to {out}")
    if failed:
        raise typer.Exit(int(ExitCode.EVALUATION_FAILED))


def _build_index(path: Path, chunk_size: int, chunk_overlap: int, strategy: str, as_json: bool) -> InMemoryIndex:
    try:
        documents = load_documents(path)
        chunking = ChunkingConfig(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)  # type: ignore[arg-type]
    except IngestionError as exc:
        fail(str(exc), ExitCode.INVALID_CONFIG, as_json=as_json)
    except ValidationError as exc:
        fail("invalid chunking options", ExitCode.INVALID_CONFIG, [e["msg"] for e in exc.errors()], as_json)
    return InMemoryIndex.build(documents, chunking, create_embedder(EmbedderSpec()))


ChunkSize = Annotated[int, typer.Option(help="Maximum chunk length in characters")]
ChunkOverlap = Annotated[int, typer.Option(help="Characters shared by consecutive chunks")]
Strategy = Annotated[str, typer.Option(help="Chunking strategy: recursive or fixed")]


@app.command("ingest")
def ingest(
    path: Annotated[Path, typer.Argument(help="A document or a directory of PDF / TXT / MD / JSON files")],
    chunk_size: ChunkSize = 400,
    chunk_overlap: ChunkOverlap = 50,
    strategy: Strategy = "recursive",
    as_json: JsonOpt = False,
) -> None:
    """Parse and chunk documents and report stable ids, content hashes and chunk counts (nothing is stored)."""
    index = _build_index(path, chunk_size, chunk_overlap, strategy, as_json)
    rows: list[dict[str, Any]] = []
    for doc in index.documents.values():
        chunks = [c for c in index.chunks if c.doc_key == doc.doc_key]
        rows.append({"doc_key": doc.doc_key, "title": doc.title, "source_type": doc.source_type, "n_chars": len(doc.text), "content_sha256": doc.content_sha256, "n_chunks": len(chunks)})
    if as_json:
        emit_json({"ok": True, "index_config_hash": index.config_hash, "n_documents": len(rows), "n_chunks": len(index.chunks), "embedding": index.embedder.name, "documents": rows})
        return
    table = Table(title=f"{len(rows)} documents, {len(index.chunks)} chunks (index {index.config_hash})")
    for col in ("doc_key", "type", "chars", "chunks", "sha256", "title"):
        table.add_column(col)
    for row in rows:
        table.add_row(row["doc_key"], row["source_type"], str(row["n_chars"]), str(row["n_chunks"]), row["content_sha256"][:12], row["title"][:50])
    console.print(table)


@app.command("query")
def query(
    path: Annotated[Path, typer.Argument(help="A document or a directory of documents to search")],
    question: Annotated[str, typer.Argument(help="The question to ask")],
    strategy: Annotated[str, typer.Option(help="Retrieval strategy: bm25, dense or hybrid")] = "hybrid",
    top_k: Annotated[int, typer.Option(help="Number of chunks to retrieve")] = 3,
    reranker: Annotated[str, typer.Option(help="none or lexical")] = "none",
    generator: Annotated[str | None, typer.Option(help="Mock generator profile to answer with (e.g. mock-strong); omit for retrieval only")] = None,
    chunk_size: ChunkSize = 400,
    chunk_overlap: ChunkOverlap = 50,
    as_json: JsonOpt = False,
) -> None:
    """Ask one question against local documents: ranked chunks and, optionally, a mock-generated answer."""
    index = _build_index(path, chunk_size, chunk_overlap, "recursive", as_json)
    try:
        cfg = ExperimentConfig(
            retrieval=RetrievalConfig(strategy=strategy, top_k=top_k, reranker=reranker),  # type: ignore[arg-type]
            chunking=index.chunking,
            generator=ModelConfig(name=generator, provider="mock", model_id=generator) if generator else None,
        )
    except ValidationError as exc:
        fail("invalid query options", ExitCode.INVALID_CONFIG, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()], as_json)
    try:
        retriever = index.retriever(cfg.retrieval)
    except RerankerUnavailable as exc:
        fail(str(exc), ExitCode.UNAVAILABLE, as_json=as_json)
    provider = create_provider(cfg.generator) if cfg.generator else None
    texts = {k: d.text for k, d in index.documents.items()}
    result = asyncio.run(answer_question(RagQuestion(id="adhoc", question=question), cfg, retriever, texts, provider=provider))
    if as_json:
        emit_json({"ok": result.error is None, "is_mock": provider is not None, **result.model_dump(mode="json")})
    else:
        table = Table(title=f"Top {len(result.retrieved)} chunks ({cfg.retrieval.strategy})")
        for col in ("rank", "score", "document", "in context", "text"):
            table.add_column(col)
        for chunk in result.retrieved:
            table.add_row(str(chunk.rank), f"{chunk.score:.4f}", chunk.doc_key, "yes" if chunk.in_context else "no", " ".join(chunk.text.split())[:90])
        console.print(table)
        if result.answer is not None:
            console.print(f"[bold]answer[/bold] (mock generator, synthetic): {result.answer}")
        if result.error:
            console.print(f"[red]{result.error}[/red]")
    if result.error is not None:
        raise typer.Exit(int(ExitCode.EVALUATION_FAILED))
