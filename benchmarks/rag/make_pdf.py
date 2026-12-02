"""Regenerate ``corpus/collection-statistics.pdf`` (the one PDF of the synthetic RAG corpus).

A dependency-free writer for a minimal single-page PDF with a text layer, so the benchmark's PDF is
reproducible from source and contains no third-party material. Run: ``python benchmarks/rag/make_pdf.py``.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

TITLE = "Collection Statistics 2023"
PARAGRAPHS = [
    "Collection Statistics 2023",
    "(Synthetic document - the Kestrel Ridge Seed Vault Consortium is fictional.)",
    "As of 31 December 2023 the vault held 1,137,400 accessions representing 5,912 species. During 2023 the vault "
    "received 31,250 new accessions and regenerated 1,480 ageing ones.",
    "Legumes are the largest crop group and make up 22 percent of all accessions, followed by cereals at 19 percent "
    "and vegetables at 17 percent. Flax and other fibre crops account for 6 percent.",
    "The oldest accession in the vault is a 1961 sample of Orrendal black rye, which was donated by the family of a "
    "retired miller. It was germinated successfully in the most recent round of the Longevity Trial.",
    "At the end of 2023, 68 percent of accessions had a duplicate stored in Chamber Clary. The Stewards' Council "
    "has set a target of 80 percent duplication by 2027.",
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf() -> bytes:
    lines: list[str] = ["BT", "/F1 11 Tf", "72 760 Td", "14 TL"]
    for paragraph in PARAGRAPHS:
        for line in textwrap.wrap(paragraph, width=88):
            lines.append(f"({_escape(line)}) Tj T*")
        lines.append("T*")  # blank line between paragraphs
    lines.append("ET")
    stream = "\n".join(lines).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Title ({_escape(TITLE)}) /Producer (EvalBench synthetic corpus generator) >>".encode("latin-1"),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    target = Path(__file__).parent / "corpus" / "collection-statistics.pdf"
    target.write_bytes(build_pdf())
    print(f"wrote {target} ({target.stat().st_size} bytes)")
