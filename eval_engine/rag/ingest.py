"""Document ingestion: PDF, plain text, Markdown and JSON -> cleaned :class:`Document` objects.

Stable identity
---------------
* ``doc_key`` is the explicit ``id`` of a JSON record when present, otherwise a slug of the file stem
  (``Vault Facilities.txt`` -> ``vault-facilities``). It does not depend on upload time or on the content,
  so labelled evaluation questions keep pointing at the same document after it is edited.
* ``content_sha256`` hashes the *cleaned* text, which is exactly what gets chunked. Two uploads with the
  same hash produce identical chunks for identical chunking configurations.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from eval_engine.core.types import sha256_hex
from eval_engine.rag.types import Document

SUPPORTED_EXTENSIONS: dict[str, str] = {".pdf": "pdf", ".txt": "txt", ".md": "md", ".markdown": "md", ".json": "json"}
_TEXT_FIELDS = ("text", "content", "body")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿]")


class IngestionError(ValueError):
    """The file cannot be turned into a document (unsupported type, undecodable, empty, corrupt)."""


def slugify(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def clean_text(text: str, *, unwrap_lines: bool = False) -> str:
    """Normalise extracted text.

    NFC unicode, unified newlines, control characters removed, runs of spaces collapsed, trailing spaces
    stripped and at most one blank line between paragraphs. With ``unwrap_lines`` (PDF extraction) words
    hyphenated across a line break are re-joined and single line breaks inside a paragraph become spaces,
    because PDF line breaks are layout, not structure.
    """
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text).replace("\t", " ").replace("\u00a0", " ")
    text = "\n".join(re.sub(r" {2,}", " ", line).strip() for line in text.split("\n"))
    if unwrap_lines:
        text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r" {2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_markdown(text: str) -> str:
    """Drop markup that is noise for retrieval but keep headings and lists (they are useful separators)."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"^```.*$", "", text, flags=re.M)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)
    text = text.replace("`", "")
    return clean_text(text)


def _markdown_title(text: str) -> str:
    match = re.search(r"^#{1,6}\s+(.+?)\s*#*$", text, flags=re.M)
    return match.group(1).strip() if match else ""


def extract_pdf_text(data: bytes) -> tuple[str, dict[str, Any]]:
    """Text of every page (pypdf). Scanned PDFs without a text layer yield no text and are rejected."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as exc:  # pragma: no cover - pypdf is a core dependency
        raise IngestionError("PDF ingestion needs the 'pypdf' package") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("encrypted PDFs are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
        info = reader.metadata
        title = str(info.title) if info is not None and info.title else ""
    except IngestionError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError, RecursionError) as exc:
        raise IngestionError(f"could not read PDF: {type(exc).__name__}: {exc}") from exc
    return "\n\n".join(pages), {"pages": len(pages), "pdf_title": title}


def flatten_json(value: Any, prefix: str = "") -> list[str]:
    """Render arbitrary JSON as ``path: value`` lines so that structured records become searchable text.

    A nested object whose values are all scalars is rendered on a single line
    (``staff 2: name: ...; role: ...``): the fields of one record belong together.
    """
    lines: list[str] = []
    if isinstance(value, dict):
        if prefix and value and all(not isinstance(v, dict | list) for v in value.values()):
            # a flat record stays on one line so that chunking and sentence splitting keep it together
            return [f"{prefix}: " + "; ".join(f"{k}: {v}" for k, v in value.items() if v not in (None, ""))]
        for key, item in value.items():
            lines.extend(flatten_json(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        if all(not isinstance(v, dict | list) for v in value):
            if value:
                lines.append(f"{prefix}: {', '.join(str(v) for v in value)}")
        else:
            for i, item in enumerate(value, start=1):
                block = flatten_json(item, f"{prefix} {i}" if prefix else str(i))
                if block:
                    lines.extend([*block, ""])
    elif value is not None and value != "":
        lines.append(f"{prefix}: {value}" if prefix else str(value))
    return lines


def _make(doc_key: str, title: str, source_type: str, text: str, metadata: dict[str, Any], is_synthetic: bool) -> Document:
    if not doc_key:
        raise IngestionError("could not derive a document id (empty file name)")
    if not text.strip():
        raise IngestionError(f"document '{doc_key}' contains no extractable text")
    return Document(
        doc_key=doc_key[:300],
        title=(title or doc_key)[:500],
        source_type=source_type,
        text=text,
        content_sha256=sha256_hex(text),
        metadata=metadata,
        is_synthetic=is_synthetic,
    )


def _json_documents(data: bytes, stem_key: str, filename: str, is_synthetic: bool) -> list[Document]:
    try:
        payload = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise IngestionError(f"{filename}: invalid JSON: {exc}") from exc

    def record(item: dict[str, Any], fallback_key: str) -> Document:
        field = next((f for f in _TEXT_FIELDS if isinstance(item.get(f), str)), None)
        if field is not None:
            text = clean_text(item[field])
            extra = item.get("metadata")
            meta = {"filename": filename, "json_layout": "text_field", **(extra if isinstance(extra, dict) else {})}
        else:
            body = {k: v for k, v in item.items() if k not in ("id", "title")}
            text = clean_text("\n".join(flatten_json(body)))
            meta = {"filename": filename, "json_layout": "flattened"}
        key = slugify(str(item["id"])) if item.get("id") not in (None, "") else fallback_key
        return _make(key, str(item.get("title") or ""), "json", text, meta, is_synthetic)

    if isinstance(payload, dict):
        return [record(payload, stem_key)]
    if isinstance(payload, list) and payload and all(isinstance(i, dict) for i in payload):
        return [record(item, f"{stem_key}-{n}") for n, item in enumerate(payload, start=1)]
    if isinstance(payload, list):
        return [_make(stem_key, "", "json", clean_text("\n".join(flatten_json(payload))), {"filename": filename, "json_layout": "flattened"}, is_synthetic)]
    raise IngestionError(f"{filename}: JSON documents must be an object or an array")


def parse_document(data: bytes, filename: str, *, is_synthetic: bool = False) -> list[Document]:
    """Parse one uploaded file. JSON arrays of objects produce one document per record."""
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    source_type = SUPPORTED_EXTENSIONS.get(suffix)
    if source_type is None:
        raise IngestionError(f"unsupported file type '{suffix or name}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    if not data:
        raise IngestionError(f"{name}: file is empty")
    key = slugify(Path(name).stem)
    if source_type == "json":
        return _json_documents(data, key, name, is_synthetic)
    if source_type == "pdf":
        raw, meta = extract_pdf_text(data)
        title = meta.pop("pdf_title")
        return [_make(key, title, "pdf", clean_text(raw, unwrap_lines=True), {"filename": name, **meta}, is_synthetic)]
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError(f"{name}: not valid UTF-8 text") from exc
    if source_type == "md":
        return [_make(key, _markdown_title(raw), "md", clean_markdown(raw), {"filename": name}, is_synthetic)]
    text = clean_text(raw)
    first_line = text.split("\n", 1)[0].strip()
    return [_make(key, first_line if len(first_line) <= 120 else "", "txt", text, {"filename": name}, is_synthetic)]


def load_documents(path: str | Path, *, is_synthetic: bool = False) -> list[Document]:
    """Load a file, or every supported file of a directory (sorted by name, non-recursive).

    Raises :class:`IngestionError` when two files map to the same ``doc_key``.
    """
    root = Path(path)
    if not root.exists():
        raise IngestionError(f"path not found: {root}")
    files = [root] if root.is_file() else sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise IngestionError(f"no supported documents found in {root}")
    docs: list[Document] = []
    seen: dict[str, str] = {}
    for file in files:
        for doc in parse_document(file.read_bytes(), file.name, is_synthetic=is_synthetic):
            if doc.doc_key in seen:
                raise IngestionError(f"duplicate document id '{doc.doc_key}' ({seen[doc.doc_key]} and {file.name})")
            seen[doc.doc_key] = file.name
            docs.append(doc)
    return docs
