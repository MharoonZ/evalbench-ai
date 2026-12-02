"""Access to the bundled synthetic RAG benchmark (``benchmarks/rag``) and question-file loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval_engine.rag.ingest import IngestionError, load_documents
from eval_engine.rag.types import Document, RagQuestion

DEMO_COLLECTION = "kestrel-ridge-demo"


class QuestionFileError(ValueError):
    pass


def benchmark_dir() -> Path:
    """Location of the bundled benchmark: the repository checkout, or the installed wheel's data package."""
    repo = Path(__file__).resolve().parents[2] / "benchmarks" / "rag"
    if repo.is_dir():
        return repo
    try:
        import evalbench_benchmarks

        return Path(next(iter(evalbench_benchmarks.__path__))) / "rag"
    except ImportError:
        return repo


def load_benchmark_corpus() -> list[Document]:
    """The bundled, original, **synthetic** document collection (a fictional organisation)."""
    corpus = benchmark_dir() / "corpus"
    if not corpus.is_dir():
        raise IngestionError(f"bundled RAG corpus not found at {corpus}")
    return load_documents(corpus, is_synthetic=True)


def parse_questions(items: Any, source: str = "questions") -> list[RagQuestion]:
    if isinstance(items, dict) and isinstance(items.get("questions"), list):
        items = items["questions"]
    if not isinstance(items, list) or not items:
        raise QuestionFileError(f"{source}: expected a non-empty list of questions")
    out: list[RagQuestion] = []
    errors: list[str] = []
    for n, item in enumerate(items, start=1):
        try:
            out.append(RagQuestion.model_validate(item))
        except ValidationError as exc:
            errors.append(f"question {n}: " + "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    ids = [q.id for q in out]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"duplicate question ids: {dupes}")
    if errors:
        raise QuestionFileError(f"{source}: " + " | ".join(errors[:20]))
    return out


def load_questions(path: str | Path) -> list[RagQuestion]:
    """Load questions from ``.json`` (a list, or ``{"questions": [...]}``) or ``.jsonl``."""
    p = Path(path)
    if not p.exists():
        raise QuestionFileError(f"question file not found: {p}")
    try:
        text = p.read_text(encoding="utf-8")
        items = [json.loads(line) for line in text.splitlines() if line.strip()] if p.suffix.lower() == ".jsonl" else json.loads(text)
    except (ValueError, UnicodeDecodeError) as exc:
        raise QuestionFileError(f"{p}: invalid JSON: {exc}") from exc
    return parse_questions(items, str(p))


def load_benchmark_questions() -> list[RagQuestion]:
    return load_questions(benchmark_dir() / "questions.json")


def validate_question_labels(questions: list[RagQuestion], doc_keys: set[str]) -> list[str]:
    """Problems that would silently distort retrieval metrics: labels pointing at unknown documents."""
    problems = []
    for q in questions:
        unknown = sorted(set(q.relevant_doc_ids) - doc_keys)
        if unknown:
            problems.append(f"question '{q.id}' lists relevant documents that are not in the collection: {unknown}")
    return problems
