"""``evalbench rag`` commands: evaluate / ingest / query, JSON output and exit codes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from typer.testing import CliRunner

from evalbench.cli.main import app
from evalbench.exit_codes import ExitCode

REPO = Path(__file__).resolve().parents[3]
CORPUS = REPO / "benchmarks" / "rag" / "corpus"
runner = CliRunner()


def write_config(tmp_path: Path, **overrides: Any) -> Path:
    cfg: dict[str, Any] = {
        "name": "cli-rag",
        "seed": 1,
        "corpus": {"path": str(CORPUS), "is_synthetic": True},
        "questions": {"path": str(REPO / "benchmarks" / "rag" / "questions.json")},
        "retrieval": {"strategy": "bm25", "top_k": 3},
        "generator": {"name": "mock-strong", "provider": "mock", "model_id": "mock-strong"},
    }
    cfg.update(overrides)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    path = tmp_path / "rag.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_example_config_runs_offline_and_emits_json(tmp_path: Path) -> None:
    out = tmp_path / "results" / "full.json"
    result = runner.invoke(app, ["rag", "evaluate", "--config", str(REPO / "examples" / "rag.yaml"), "--json", "--out", str(out)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["is_mock"] is True and payload["n_documents"] == 14 and payload["n_questions"] == 25
    assert len(payload["experiments"]) == 6 and all(e["status"] == "COMPLETED" for e in payload["experiments"])
    first = payload["experiments"][0]
    assert first["config"]["chunking"]["chunk_size"] == 150 and first["config"]["retrieval"]["strategy"] == "bm25"
    assert first["summary"]["retrieval"]["recall_at_k"]["n"] == 22 and first["summary"]["generation"]["judge_faithfulness"]["kind"] == "model_based"
    assert payload["comparison"]["varied"] == ["chunking.chunk_size", "retrieval.strategy"] and len(payload["comparison"]["rows"]) == 6
    assert any("not a neural model" in n for n in payload["notes"]) and any("mock provider" in n for n in payload["notes"])
    stored = json.loads(out.read_text())
    assert len(stored) == 6 and len(stored[0]["results"]) == 25 and stored[0]["results"][0]["retrieved"][0]["rank"] == 1


def test_evaluate_table_output_and_single_configuration(tmp_path: Path) -> None:
    result = runner.invoke(app, ["rag", "evaluate", "-c", str(write_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "Retrieval - mean [95% bootstrap CI]" in result.output and "Generation" in result.output and "COMPLETED" in result.output
    flat = " ".join(result.output.split())
    assert "not a language model" in flat and "The corpus is flagged synthetic" in flat

    retrieval_only = runner.invoke(app, ["rag", "evaluate", "-c", str(write_config(tmp_path, generator=None)), "--json"])
    payload = json.loads(retrieval_only.stdout)
    assert retrieval_only.exit_code == 0 and payload["is_mock"] is False and payload["experiments"][0]["summary"]["generation"] == {}


def test_evaluate_reports_configuration_errors(tmp_path: Path) -> None:
    def run(path: Path) -> tuple[int, dict[str, Any]]:
        result = runner.invoke(app, ["rag", "evaluate", "--config", str(path), "--json"])
        return result.exit_code, json.loads(result.stdout)

    code, payload = run(tmp_path / "missing.yaml")
    assert code == ExitCode.INVALID_CONFIG and payload["ok"] is False and "not found" in payload["error"]
    code, payload = run(write_config(tmp_path, chunking={"chunk_size": 50, "chunk_overlap": 80}, typo_key=1))
    assert code == ExitCode.INVALID_CONFIG and any("chunk_overlap must be smaller" in e for e in payload["errors"]) and any(e.startswith("typo_key") for e in payload["errors"])
    code, payload = run(write_config(tmp_path, corpus={"path": str(tmp_path / "no-such-dir")}))
    assert code == ExitCode.INVALID_CONFIG and "path not found" in payload["error"]
    code, payload = run(write_config(tmp_path, sweep={"retrieval.strategy": ["bm25", "psychic"]}))
    assert code == ExitCode.INVALID_CONFIG and "invalid sweep combination" in payload["error"]
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([{"id": "x", "question": "?", "expected_answer": "a", "relevant_doc_ids": ["ghost-doc"]}]))
    code, payload = run(write_config(tmp_path, questions={"path": str(questions)}))
    assert code == ExitCode.INVALID_CONFIG and "ghost-doc" in payload["errors"][0]
    code, payload = run(write_config(tmp_path, generator={"name": "g", "provider": "no-such-provider", "model_id": "m"}))
    assert code == ExitCode.INVALID_CONFIG and "unknown provider" in payload["error"]


def test_evaluate_exit_codes_for_unavailable_and_failed_runs(tmp_path: Path) -> None:
    unavailable = runner.invoke(app, ["rag", "evaluate", "-c", str(write_config(tmp_path, embedding={"kind": "sentence-transformers", "model": "all-MiniLM-L6-v2"})), "--json"])
    assert unavailable.exit_code == ExitCode.UNAVAILABLE and "sentence-transformers" in json.loads(unavailable.stdout)["error"]
    rerank = runner.invoke(app, ["rag", "evaluate", "-c", str(write_config(tmp_path, retrieval={"reranker": "cross-encoder"})), "--json"])
    assert rerank.exit_code == ExitCode.UNAVAILABLE

    down = {"name": "down", "provider": "mock", "model_id": "mock-strong", "extra": {"hard_error_rate": 1.0}, "retry": {"max_retries": 0}}
    failed = runner.invoke(app, ["rag", "evaluate", "-c", str(write_config(tmp_path, generator=down)), "--json"])
    payload = json.loads(failed.stdout)
    assert failed.exit_code == ExitCode.EVALUATION_FAILED and payload["ok"] is False
    summary = payload["experiments"][0]["summary"]
    assert payload["experiments"][0]["status"] == "FAILED" and summary["n_errors"] == 25
    assert summary["generation"]["answer_correctness"]["mean"] is None  # a failed run has no score, not a score of 0


def test_ingest_command(tmp_path: Path) -> None:
    result = runner.invoke(app, ["rag", "ingest", str(CORPUS), "--chunk-size", "300", "--chunk-overlap", "30", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["n_documents"] == 14 and payload["n_chunks"] == sum(d["n_chunks"] for d in payload["documents"]) > 30
    assert payload["embedding"] == "hashing-v1" and len(payload["index_config_hash"]) == 16
    pdf = next(d for d in payload["documents"] if d["doc_key"] == "collection-statistics")
    assert pdf["source_type"] == "pdf" and len(pdf["content_sha256"]) == 64
    again = json.loads(runner.invoke(app, ["rag", "ingest", str(CORPUS), "--chunk-size", "300", "--chunk-overlap", "30", "--json"]).stdout)
    assert again == payload  # stable ids and hashes
    assert "14 documents" in runner.invoke(app, ["rag", "ingest", str(CORPUS)]).output
    assert runner.invoke(app, ["rag", "ingest", str(tmp_path / "nope"), "--json"]).exit_code == ExitCode.INVALID_CONFIG
    assert runner.invoke(app, ["rag", "ingest", str(CORPUS), "--chunk-size", "10", "--json"]).exit_code == ExitCode.INVALID_CONFIG


def test_query_command() -> None:
    result = runner.invoke(app, ["rag", "query", str(CORPUS), "How many delegates ratified the founding charter?", "--strategy", "bm25", "--top-k", "2", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True and payload["is_mock"] is False and payload["answer"] is None
    assert len(payload["retrieved"]) == 2 and payload["retrieved"][0]["doc_key"] == "founding-charter" and payload["retrieved"][0]["retriever"] == "bm25"

    answered = runner.invoke(app, ["rag", "query", str(CORPUS), "How many delegates ratified the founding charter?", "--generator", "mock-strong", "--reranker", "lexical"])
    assert answered.exit_code == 0 and "41 delegates" in answered.output.replace("\n", " ") and "mock generator, synthetic" in answered.output
    assert runner.invoke(app, ["rag", "query", str(CORPUS), "q", "--strategy", "nope", "--json"]).exit_code == ExitCode.INVALID_CONFIG
    assert runner.invoke(app, ["rag", "query", str(CORPUS), "q", "--reranker", "cross-encoder", "--json"]).exit_code == ExitCode.UNAVAILABLE
