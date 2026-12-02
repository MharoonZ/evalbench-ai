# RAG benchmark: the Kestrel Ridge Seed Vault Consortium (synthetic)

**Everything in this directory is synthetic and original.** The "Kestrel Ridge Seed Vault Consortium",
its staff, places, numbers, incidents and publications were invented for EvalBench. Nothing was copied
from, or is meant to describe, a real organisation; any resemblance is coincidental. The data exists to
exercise a retrieval-augmented-generation pipeline offline – it is not evidence about any real model.

## Contents

| Path | What |
| --- | --- |
| `corpus/` | 14 short documents (roughly 100–200 words each): 6 Markdown, 5 plain text, 2 JSON, 1 PDF |
| `questions.json` | 25 labelled evaluation questions |
| `make_pdf.py` | Dependency-free generator of `corpus/collection-statistics.pdf` (byte-reproducible) |

The corpus deliberately mixes formats and layouts:

* Markdown with headings, lists, emphasis, a block quote and an HTML comment (tests cleaning);
* plain text reports, one of them a year-by-year timeline that overlaps with facts in other documents
  (a natural *distractor* for retrieval);
* `membership-fees.json` – a `{"id", "title", "text", "metadata"}` record;
* `staff-directory.json` – structured records that ingestion flattens to `path: value` lines;
* `collection-statistics.pdf` – a one-page PDF with a text layer and hard line wraps.

Every document states in its own text that it is synthetic, so the label survives chunking.

## Question format

```json
{
  "id": "q21",
  "category": "multi-document",
  "question": "Which chamber suffered the 2019 cooling failure, and in which year was that chamber opened?",
  "expected_answer": "Chamber Borage, opened in 2005",
  "acceptable_answers": ["Chamber Borage, 2005"],
  "relevant_doc_ids": ["incident-2019-cooling", "history-timeline"],
  "evidence": [{"doc_id": "incident-2019-cooling", "text": "On 7 August 2019 a compressor ..."}],
  "answerable": true
}
```

* `relevant_doc_ids` are document ids (`doc_key` = slug of the file stem, or the JSON `id`).
* `evidence` passages are verbatim excerpts (compared ignoring case and whitespace); they enable
  chunk-level relevance: a chunk counts as relevant only if it contains a whole passage.
* 22 questions are answerable – 20 single-fact questions and 2 that need two documents.
* 3 questions (`q23`–`q25`) are **unanswerable on purpose** (`"answerable": false`): the corpus does not
  contain the answer and the correct behaviour is to abstain. They have no relevance labels, so retrieval
  metrics are undefined (not zero) for them.

## Known properties (useful when reading results)

* The hashing embedding and BM25 are both lexical, so questions that paraphrase their evidence (e.g. "Who
  leads …" vs "is led by") are hard for *every* offline retrieval strategy. A neural embedding model would
  be expected to behave differently; that is not measured here.
* With chunks of ~150 characters several evidence sentences are split across chunks, which caps
  chunk-level recall regardless of ranking.
* 25 questions give wide confidence intervals (typically ±0.15–0.2 on a proportion). Differences between
  configurations on this benchmark are illustrations, not findings.

## Use

```bash
evalbench rag evaluate --config examples/rag.yaml          # local, in-memory, offline
evalbench rag query benchmarks/rag/corpus "Who chairs the Stewards' Council?" --generator mock-strong
python benchmarks/rag/make_pdf.py                          # regenerate the PDF
```

Through the API: `POST /api/v1/rag/demo` loads the corpus into a project (flagged `is_synthetic`), and
experiments can use the bundled questions with `"use_demo_questions": true`.

## Licence

Written for this repository and distributed under the repository's licence.
