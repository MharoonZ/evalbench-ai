"""Ingestion (PDF/TXT/MD/JSON, cleaning, stable ids) and chunking (offsets, overlap, stable chunk ids)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval_engine.core.types import sha256_hex
from eval_engine.rag import (
    ChunkingConfig,
    IngestionError,
    chunk_document,
    clean_text,
    fixed_spans,
    load_documents,
    parse_document,
    recursive_spans,
    slugify,
)
from eval_engine.rag.ingest import clean_markdown, flatten_json
from eval_engine.rag.lexical import content_tokens, coverage, numbers, split_sentences

CORPUS = Path(__file__).resolve().parents[3] / "benchmarks" / "rag" / "corpus"


def test_slugify_and_clean_text() -> None:
    assert slugify("Vault Facilities (v2)") == "vault-facilities-v2"
    assert slugify("Résumé_final") == "resume-final"
    raw = "Title\r\n\r\n\r\n\r\nline  with\ttabs  \x00and​ zero-width \nnext line"
    assert clean_text(raw) == "Title\n\nline with tabs and zero-width\nnext line"
    # PDF mode: hyphenated line breaks are joined, single newlines become spaces, paragraphs survive
    assert clean_text("A refrig-\neration plant\nruns.\n\nNext para.", unwrap_lines=True) == "A refrigeration plant runs.\n\nNext para."
    assert clean_text("well-\nKnown") == "well-\nKnown"


def test_markdown_cleaning_keeps_structure_drops_markup() -> None:
    md = "# Title\n\n<!-- hidden -->\nSome **bold** and *italic* and `code` with a [link](http://x.test) and ![img](a.png).\n\n- item one\n- item two\n```python\nx = 1\n```"
    assert clean_markdown(md) == "# Title\n\nSome bold and italic and code with a link and img.\n\n- item one\n- item two\n\nx = 1"


def test_parse_txt_md_and_stable_identity() -> None:
    (doc,) = parse_document(b"\xef\xbb\xbfMy Title\n\nBody text here.", "My Notes.TXT")
    assert doc.doc_key == "my-notes" and doc.source_type == "txt" and doc.title == "My Title"
    assert doc.text == "My Title\n\nBody text here." and doc.content_sha256 == sha256_hex(doc.text)
    assert doc.metadata == {"filename": "My Notes.TXT"} and doc.is_synthetic is False
    # identity does not depend on the directory, and the hash only on the cleaned content
    (same,) = parse_document(b"My Title\r\n\r\n\r\nBody text  here.  ", "some/dir/My Notes.TXT", is_synthetic=True)
    assert (same.doc_key, same.content_sha256, same.is_synthetic) == (doc.doc_key, doc.content_sha256, True)
    (md,) = parse_document(b"intro\n\n## The Heading ##\n\ntext", "guide.markdown")
    assert md.source_type == "md" and md.title == "The Heading"


def test_parse_json_layouts() -> None:
    (one,) = parse_document(json.dumps({"id": "Fee Table", "title": "Fees", "text": "Fees are  due.", "metadata": {"topic": "x"}}).encode(), "whatever.json")
    assert one.doc_key == "fee-table" and one.title == "Fees" and one.text == "Fees are due."
    assert one.metadata == {"filename": "whatever.json", "json_layout": "text_field", "topic": "x"}

    many = parse_document(json.dumps([{"content": "first"}, {"id": "b", "body": "second"}]).encode(), "records.json")
    assert [(d.doc_key, d.text) for d in many] == [("records-1", "first"), ("b", "second")]

    structured = {"title": "Staff", "staff": [{"name": "Ada", "role": "Lead", "skip": None}, {"name": "Bo", "role": "Tech"}], "tags": ["a", "b"], "count": {"total": 2}, "nested": {"deep": {"x": 1}}}
    (flat,) = parse_document(json.dumps(structured).encode(), "staff.json")
    assert flat.doc_key == "staff" and flat.title == "Staff" and flat.metadata["json_layout"] == "flattened"
    assert flat.text == "staff 1: name: Ada; role: Lead\n\nstaff 2: name: Bo; role: Tech\n\ntags: a, b\ncount: total: 2\nnested.deep: x: 1"
    assert flatten_json([1, 2]) == [": 1, 2"] and flatten_json({"a": ""}) == []
    (scalars,) = parse_document(b"[1, 2, 3]", "nums.json")
    assert scalars.text == ": 1, 2, 3"


def test_parse_pdf_extracts_text_layer() -> None:
    (doc,) = parse_document((CORPUS / "collection-statistics.pdf").read_bytes(), "collection-statistics.pdf")
    assert doc.source_type == "pdf" and doc.title == "Collection Statistics 2023" and doc.metadata["pages"] == 1
    assert "held 1,137,400 accessions representing 5,912 species" in doc.text  # line wraps were removed
    assert "\n" not in doc.text.split("fictional.)")[1][:200]


def test_pdf_generator_is_reproducible() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_pdf", CORPUS.parent / "make_pdf.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build_pdf() == (CORPUS / "collection-statistics.pdf").read_bytes()


@pytest.mark.parametrize(
    ("data", "name", "message"),
    [
        (b"x", "file.docx", "unsupported file type"),
        (b"x", "noextension", "unsupported file type"),
        (b"", "empty.txt", "empty"),
        (b"   \n\n  ", "blank.txt", "no extractable text"),
        (b"\xff\xfe\x00bad", "latin.txt", "not valid UTF-8"),
        (b"{broken", "bad.json", "invalid JSON"),
        (b'"just a string"', "str.json", "must be an object or an array"),
        (b'{"text": "  "}', "blank.json", "no extractable text"),
        (b"%PDF-1.4\nnot really a pdf", "broken.pdf", "could not read PDF"),
        (b"hello", "---.txt", "could not derive a document id"),
    ],
)
def test_ingestion_errors(data: bytes, name: str, message: str) -> None:
    with pytest.raises(IngestionError, match=message):
        parse_document(data, name)


def test_load_documents_directory(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("B text")
    (tmp_path / "a.md").write_text("# A\n\ntext")
    (tmp_path / "ignored.csv").write_text("x,y")
    assert [d.doc_key for d in load_documents(tmp_path)] == ["a", "b"]
    assert [d.doc_key for d in load_documents(tmp_path / "b.txt")] == ["b"]
    (tmp_path / "a.txt").write_text("clash")
    with pytest.raises(IngestionError, match="duplicate document id 'a'"):
        load_documents(tmp_path)
    with pytest.raises(IngestionError, match="path not found"):
        load_documents(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(IngestionError, match="no supported documents"):
        load_documents(empty)


# ------------------------------------------------------------------------------------------ chunking


def test_fixed_spans_reference_values() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"  # 26 chars
    assert fixed_spans(text, 10, 0) == [(0, 10), (10, 20), (20, 26)]
    assert fixed_spans(text, 10, 4) == [(0, 10), (6, 16), (12, 22), (18, 26)]
    assert fixed_spans(text, 26, 5) == [(0, 26)] and fixed_spans(text, 100, 10) == [(0, 26)]
    assert fixed_spans("", 10, 0) == []


def test_recursive_spans_prefer_coarse_separators() -> None:
    text = "Alpha one. Alpha two.\n\nBeta one. Beta two.\n\nGamma."
    # everything fits -> one chunk
    assert recursive_spans(text, 100, 0, ["\n\n", ". ", " ", ""]) == [(0, len(text))]
    # paragraphs are kept whole when they fit
    spans = recursive_spans(text, 25, 0, ["\n\n", ". ", " ", ""])
    assert [text[s:e] for s, e in spans] == ["Alpha one. Alpha two.\n\n", "Beta one. Beta two.\n\n", "Gamma."]
    # too small for a paragraph -> falls back to sentences
    spans = recursive_spans(text, 12, 0, ["\n\n", ". ", " ", ""])
    assert [text[s:e] for s, e in spans] == ["Alpha one. ", "Alpha two.\n\n", "Beta one. ", "Beta two.\n\n", "Gamma."]
    # no separator applies -> hard cut
    assert recursive_spans("x" * 25, 10, 0, ["\n\n", " ", ""]) == [(0, 10), (10, 20), (20, 25)]
    assert recursive_spans("x" * 25, 10, 0, ["\n\n"]) == [(0, 10), (10, 20), (20, 25)]


def test_recursive_overlap_respects_piece_boundaries() -> None:
    text = "aa bb cc dd ee ff gg hh"
    spans = recursive_spans(text, 9, 3, [" ", ""])
    chunks = [text[s:e] for s, e in spans]
    assert chunks == ["aa bb cc ", "cc dd ee ", "ee ff gg ", "gg hh"]
    assert all(e - s <= 9 for s, e in spans)
    # an overlap smaller than the last piece yields no overlap rather than a cut word
    assert [text[s:e] for s, e in recursive_spans(text, 9, 2, [" ", ""])] == ["aa bb cc ", "dd ee ff ", "gg hh"]


@pytest.mark.parametrize("config", [ChunkingConfig(strategy="fixed", chunk_size=120, chunk_overlap=30), ChunkingConfig(chunk_size=200, chunk_overlap=40), ChunkingConfig(chunk_size=60, chunk_overlap=0)])
def test_chunks_are_exact_spans_and_cover_the_document(config: ChunkingConfig) -> None:
    for doc in load_documents(CORPUS):
        chunks = chunk_document(doc, config)
        assert chunks and [c.index for c in chunks] == list(range(len(chunks)))
        covered = set()
        for c in chunks:
            assert doc.text[c.start_char : c.end_char] == c.text and c.text == c.text.strip()
            assert 0 < len(c.text) <= config.chunk_size and c.token_count == max(1, round(len(c.text) / 4))
            assert c.chunk_id == f"{doc.doc_key}#{config.config_hash()}#{c.index}"
            covered.update(range(c.start_char, c.end_char))
        missing = [doc.text[i] for i in range(len(doc.text)) if i not in covered]
        assert all(ch.isspace() for ch in missing)  # only whitespace between chunks is ever dropped


def test_chunk_ids_are_stable_and_config_sensitive() -> None:
    (doc,) = parse_document(b"One sentence here. Another sentence there. And a third one to finish.", "d.txt")
    a = ChunkingConfig(chunk_size=30, chunk_overlap=0)
    assert [c.chunk_id for c in chunk_document(doc, a)] == [c.chunk_id for c in chunk_document(doc, ChunkingConfig(chunk_size=30, chunk_overlap=0))]
    assert a.config_hash() != ChunkingConfig(chunk_size=31, chunk_overlap=0).config_hash()
    assert a.config_hash() != ChunkingConfig(chunk_size=30, chunk_overlap=5).config_hash()
    assert a.config_hash() != ChunkingConfig(strategy="fixed", chunk_size=30, chunk_overlap=0).config_hash()
    # separators are irrelevant to the fixed strategy and must not change its identity
    fixed = ChunkingConfig(strategy="fixed", chunk_size=30, chunk_overlap=0)
    assert fixed.config_hash() == ChunkingConfig(strategy="fixed", chunk_size=30, chunk_overlap=0, separators=["|"]).config_hash()
    assert chunk_document(doc, a, config_hash="abc")[1].chunk_id == "d#abc#1"
    assert len(a.config_hash()) == 16


def test_chunking_config_validation() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap must be smaller"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValidationError):
        ChunkingConfig(chunk_size=5)
    with pytest.raises(ValidationError, match="at least one separator"):
        ChunkingConfig(separators=[])
    with pytest.raises(ValidationError):
        ChunkingConfig(strategy="semantic")  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------- lexical


def test_lexical_helpers() -> None:
    assert content_tokens("How many members does the Stewards' Council have?") == ["member", "steward", "council"]
    assert content_tokens("glass class 2019s") == ["glass", "class", "2019"]
    assert split_sentences("The chair is Dr. Anneke Solheim. She was elected (in 2022.) Next! Then e.g. This stays. J. R. Smith left.\n# Heading\n- bullet") == [
        "The chair is Dr. Anneke Solheim.",
        "She was elected (in 2022.)",
        "Next!",
        "Then e.g. This stays.",
        "J. R. Smith left.",
        "# Heading",
        "- bullet",
    ]
    assert coverage("minimum seeds", "the minimum of 500 seed") == 1.0 and coverage("alpha beta", "beta gamma") == 0.5
    assert coverage("the of and", "anything") is None
    assert numbers("held 1,137,400 packets in 2023, about 22.5%") == {"1137400", "2023", "22", "5"}
