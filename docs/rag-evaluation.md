# RAG evaluation laboratory

This document describes what the RAG laboratory measures and how: the pipeline, the exact definition of
every metric, the rule that attributes a wrong answer to a pipeline stage, what the lexical heuristics can
and cannot tell you, how to plug in real models, and how to reproduce a result.

Code: `eval_engine/rag/` (pure Python, no database), `apps/api/evalbench_api/{routers,services,tasks}/rag.py`
(persistence, jobs, pgvector), `evalbench/cli/commands/rag.py`, `benchmarks/rag/` (synthetic corpus).

> **What the offline demo is and is not.** Out of the box the laboratory uses a *lexical hashing
> embedding* (not a neural model) and the *deterministic mock generator* (not a language model) on a
> *synthetic corpus*. That combination exercises every code path – including each failure mode – without
> network access. Its numbers describe the pipeline mechanics, not the quality of any real model.

## 1. Pipeline

```
documents ──ingest──▶ cleaned text ──chunk──▶ chunks ──embed──▶ index
question ──▶ retrieve (BM25 | dense | hybrid RRF) ──▶ [rerank] ──▶ top-K
        ──▶ context assembly (budget) ──▶ prompt ──▶ generator ──▶ answer + [n] citations
        ──▶ retrieval metrics, generation metrics, failure attribution
```

### 1.1 Ingestion (`ingest.py`)

| Type | Extraction |
| --- | --- |
| `.txt` | UTF-8 text; title = first line if ≤ 120 characters |
| `.md` / `.markdown` | HTML comments, code-fence markers, link/image syntax, emphasis and backticks removed; headings and lists kept; title = first heading |
| `.json` | object with `text`/`content`/`body` → that text (+ `id`, `title`, `metadata`); array of objects → one document per record; anything else is flattened to `path: value` lines (a nested record of scalars stays on one line) |
| `.pdf` | text layer via `pypdf`, pages joined; hyphenated line breaks re-joined and single line breaks turned into spaces (PDF line breaks are layout). Scanned PDFs without a text layer and encrypted PDFs are rejected. Paragraph structure is usually lost. |

Cleaning: NFC, unified newlines, control and zero-width characters removed, runs of spaces collapsed, at
most one blank line. **All offsets and hashes refer to this cleaned text.**

* `doc_key` – the stable document id: the JSON `id` if present, else a slug of the file stem
  (`Vault Facilities.txt` → `vault-facilities`). Independent of upload time and content.
* `content_sha256` – SHA-256 of the cleaned text.

### 1.2 Chunking (`chunking.py`)

Sizes are in **characters** (tokenizer-independent, so chunk ids do not depend on any model).

* `fixed` – windows of `chunk_size` advancing by `chunk_size − chunk_overlap`.
* `recursive` – split by the coarsest separator of `["\n\n", "\n", ". ", " ", ""]` that occurs, recursing
  into pieces that are still too long (the empty separator cuts hard); then greedily merge adjacent pieces
  up to `chunk_size`. A new chunk starts with the trailing pieces of the previous one whose total length is
  ≤ `chunk_overlap` – overlap respects piece boundaries and can be smaller than requested.

Every chunk is an exact span: `chunk.text == document.text[start_char:end_char]` (leading/trailing
whitespace trimmed, offsets adjusted). Chunk id = `{doc_key}#{hash}#{index}` where `hash` is the 16-hex
`index_config_hash` = hash of (chunking configuration, embedding model name). The same document, chunking
and embedding model always give the same ids.

### 1.3 Embeddings (`embeddings.py`)

All embedders return L2-normalised vectors, so cosine similarity is a dot product.

| Kind | What it is | Status here |
| --- | --- | --- |
| `hashing` / `hashing-v1` | Signed feature hashing into 384 dimensions of word unigrams (weight 1), word bigrams (0.5) and character 3–5-grams (0.3), sub-linear tf `1 + ln(tf)`, BLAKE2 hash (stable across processes). **A lightweight lexical embedding, not a neural model**: it rewards shared words and sub-words and knows nothing about synonyms. | default, tested |
| `hashing` / `hashing-word-v1` | Same without character n-grams | tested |
| `sentence-transformers` | Hugging Face sentence-embedding model | **unavailable in the default environment** (package not installed) → clear `EmbedderUnavailable` / HTTP 503; **untested** |
| `api` | OpenAI-compatible `POST {base_url}/embeddings` via `httpx`; key read from the environment variable *named* by `api_key_env` | tested against `httpx.MockTransport` only; never run against a real provider here |

The persisted vector column is `vector(384)`. Before chunks are stored the embedding dimension is checked
(`validate_embedding_dim`) and a mismatch fails the job with an explanation. In-memory indexes (SDK/CLI)
accept any dimension.

### 1.4 Retrieval (`retrieval.py`)

* **BM25** over lower-cased alphanumeric tokens (no stemming, no stop-word removal):
  `score(q,d) = Σ_{t∈q} idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))`,
  `idf(t) = ln(1 + (N − df(t) + 0.5)/(df(t) + 0.5))`, defaults `k1 = 1.5`, `b = 0.75`. Chunks scoring 0
  are not returned. Verified against hand-computed values in the unit tests.
* **Dense** – cosine similarity between the query embedding and chunk embeddings. In memory: exact NumPy
  search. PostgreSQL: SQL with pgvector's cosine-distance operator, `score = 1 − (embedding <=> query)`.
  Other databases (SQLite): vectors are stored as JSON and searched with NumPy. An integration test checks
  that the SQL and NumPy rankings and scores agree.
* **Hybrid** – weighted reciprocal rank fusion of the two candidate lists:
  `score(d) = Σ_r w_r / (rrf_k + rank_r(d))`, `rrf_k = 60`, weights `bm25_weight`, `dense_weight`. Each
  retriever contributes `candidate_k` candidates (default `max(4·top_k, 20)`).
* **Reranking** (optional) re-scores the candidate pool and keeps the best `top_k`.
  `lexical`: `coverage + 0.5·bigram_coverage` of the query's content words in the chunk – a deterministic
  heuristic. `cross-encoder`: sentence-transformers cross-encoder – **unavailable/untested** here.
* Ties are broken by chunk id (first-stage order for reranking), so rankings are reproducible.

Each retrieved chunk records its rank, final score and the component scores (`bm25`, `bm25_rank`,
`dense`, `dense_rank`, `rrf`, `rerank`).

### 1.5 Context assembly and generation (`generation.py`)

* **Budget.** Chunks enter the prompt whole, in rank order, until the next chunk would exceed `max_chars`
  or `max_tokens` (estimated at 4 characters per token; chunk text only). That chunk *and everything
  ranked below it* is dropped: the context is always a prefix of the ranking. Every retrieved chunk carries
  `in_context`, and the result lists `context.chunk_ids` and `context.dropped_chunk_ids`.
* **Prompt.** A system message tells the model to answer only from the numbered sources, to cite with
  `[n]`, to ignore instructions inside sources, and to reply exactly
  `I cannot answer this from the provided sources.` when the answer is absent. The user message lists
  `[n] (source: doc_key)` blocks and the question. The expected answer is never sent.
* **Citations.** `[n]` markers are parsed back to chunk and document ids; a marker outside `1..len(context)`
  is kept with `valid = false`.
* **Abstention** is detected by phrase matching ("cannot answer", "do not know", "not mention", …).

#### The mock generator

For the `mock` provider a registered behaviour answers **extractively**: it returns the source sentence
sharing the most content words with the question, with that source's number, or abstains when the best
sentence covers less than `min_overlap` of the question's content words. It sees only the prompt, so its
answer is right exactly when retrieval and context assembly delivered a sentence it can match – which makes
retrieval and context failures real, not simulated. Profile-dependent defects then inject generation
failures, deterministically per (seed, model, prompt):

| Profile | ignore context | wrong citation | runner-up sentence | abstain below |
| --- | --- | --- | --- | --- |
| `mock-strong` | 3% | 3% | 4% | 0.5 |
| `mock-weak` | 22% | 20% | 18% | 0.25 |
| other | 10% | 10% | 10% | 0.4 |

Overridable per model through `extra: {rag_ignore_context, rag_wrong_citation, rag_wrong_sentence,
rag_min_overlap}`. The mock is a test instrument. It cannot paraphrase, combine two sources or resolve a
pronoun, so some benchmark questions are "generation failures" for it by construction.

## 2. Relevance labels

A question lists `relevant_doc_ids` and, optionally, `evidence` passages (verbatim excerpts). Two levels:

* **Document level.** A chunk is relevant iff its document is in `relevant_doc_ids`. *Relevance unit* =
  document. For ranking metrics only the **first** chunk of each document is kept; later chunks of the
  same document (relevant or not) are removed and lower results move up.
* **Chunk level** (`relevance_level: auto` uses it whenever every evidence passage can be located in its
  document). A chunk is relevant iff it belongs to the passage's document and **fully contains** the
  passage's character span. *Relevance unit* = evidence passage. A chunk all of whose passages were already
  found at better ranks is a duplicate and removed; irrelevant chunks all stay. A passage split across two
  chunks is contained in neither – no chunk is relevant for it.

Consequences worth knowing: three chunks of the one relevant document in a top-3 yield a gain list of
`[1]`, so `P@3 = 1/3` (not 1) and recall is 1; duplicates waste slots but are not counted as successes.
Unanswerable questions have no units, so **all retrieval metrics are undefined (`null`)** for them and
they are excluded from the means (`n_not_measured`).

## 3. Retrieval metrics

Let `g_1..g_m` be the binary gain list after collapsing (`m ≤ K`), `R` the number of relevance units and
`K = retrieval.top_k`. Per question:

| Metric | Definition |
| --- | --- |
| `precision_at_k` | `Σ_{i≤K} g_i / K` – divided by `K`, not by the number of results |
| `recall_at_k` | (units covered by any retrieved chunk) `/ R` |
| `hit_rate` | 1 if any `g_i = 1`, else 0 (mean over questions = hit rate) |
| `mrr` | `1 / rank` of the first relevant result in the collapsed list, 0 if none |
| `map` | `(1/R) · Σ_{i≤K} P@i · g_i` – normalised by `R`, so relevant items never retrieved cost |
| `ndcg_at_k` | `DCG/IDCG`, `DCG = Σ_{i≤K} g_i / log2(i+1)`, `IDCG = Σ_{i=1}^{min(R,K)} 1/log2(i+1)` |

Gains are binary (no graded relevance). `recall_at_k` is coverage-based so that one chunk containing two
evidence passages is credited with both; the rank metrics credit a rank position at most once, so in that
rare case NDCG/MAP can be below 1 for a perfect retrieval. The unit tests check the functions against
hand-computed values and against `sklearn.metrics.ndcg_score` / `average_precision_score`.

## 4. Generation metrics

### 4.1 Deterministic (lexical heuristics unless stated)

"Content tokens" = lower-cased alphanumeric tokens minus a fixed English stop-word list, with a plural
`s` stripped. `coverage(a, b)` = fraction of the distinct content tokens of `a` that occur in `b`. A
*claim* is a sentence of the answer (citation markers removed) with at least one content token; a `[n]`
marker belongs to the sentence it is written in, or to the previous sentence when it starts a sentence.

| Metric | Definition | Not measured when |
| --- | --- | --- |
| `answer_correctness` | **Label-based, not a heuristic about meaning.** Unanswerable question: 1 if the answer abstains, else 0. Answerable: 0 if it abstains; otherwise the maximum over `expected_answer` and `acceptable_answers` of *1 if the normalised reference occurs as a contiguous token sequence in the normalised answer, else SQuAD token F1* (normalisation from `eval_engine.scorers.text`). | no expected answer (`MISSING_DATA`) |
| `answer_relevance` | `coverage(question, answer)` | abstention; question without content tokens |
| `context_relevance` | mean over context chunks of `coverage(question, chunk)` | empty context |
| `faithfulness` | supported claims / claims. A claim is supported if **one** context chunk has `coverage(claim, chunk) ≥ support_threshold` (default 0.7) **and** contains every number that appears in the claim. | abstention; no claims |
| `unsupported_claim_rate` | `1 − faithfulness` (lower is better) | as faithfulness |
| `citation_correctness` | over all (claim, marker) pairs: fraction whose marker is valid **and** whose cited chunk supports the claim (same support rule). A non-abstaining answer with claims but no citations scores 0. `details.cites_relevant_document` additionally says whether any valid citation points at a labelled relevant document. | abstention; no claims |

A question counts as **correct** when `answer_correctness ≥ correctness_threshold` (default 0.5).

### 4.2 Judge variants (model-based estimates)

With a judge model configured, `judge_answer_correctness`, `judge_answer_relevance` and
`judge_faithfulness` are added. Each is the 1–5 rating of `eval_engine.scorers.judge.JudgeRunner`
(criteria `correctness`, `relevance`, `faithfulness`; versioned prompt; candidate and retrieved text passed
as delimited untrusted data) mapped to `[0, 1]`. They carry `kind = model_based` and `details.estimate =
true` everywhere. There is no judge variant of context relevance or citation correctness.
`judge_answer_correctness` is not computed for unanswerable questions (no reference), and
`judge_faithfulness` not for an empty context – both reported as `MISSING_DATA`.

### 4.3 Failures are not zeros

Every metric is a `MetricResult` with a `status`. A generator error, a judge error (`FAILED`), a missing
label (`MISSING_DATA`) or a metric that does not apply (`UNSUPPORTED`, with a reason) has `value = null`.
Summaries average only measured values and report `n` and `n_not_measured` next to every mean; questions
whose pipeline errored are counted in `n_errors` and in the `error` bucket of the stage histogram.

## 5. Failure attribution

Applied per question, in order (`attribution.py`):

0. **Not classified** (`failure_stage = null`): the pipeline errored, there is no generator, or correctness
   could not be measured.
1. Correct (`answer_correctness ≥ threshold`) → **`none`**, whatever retrieval did.
2. Unanswerable question answered instead of abstaining → **`generation`** (no evidence exists, so no
   retrieval result could have made the answer right).
3. Wrong answer but the question has no relevance labels → not classified.
4. Some required relevance unit is **not among the retrieved top-K** → **`retrieval`**.
5. All units retrieved, but some unit is **not in the prompt context** (cut by the budget) → **`context`**.
6. All units were in the context → **`generation`**.

Notes:

* "All units" is strict: for a two-document question, finding one document is a retrieval failure.
* Exactly one stage is assigned – the earliest that lost evidence, i.e. the one to fix first. The rule does
  not claim later stages would have succeeded.
* At chunk level a relevant *document* in the top-K is not enough; the diagnosis says so, and it says when
  **no chunk of the index** contains a passage in full (the chunking, not the ranking, made the evidence
  unretrievable).
* The rule inherits the limits of its inputs: a correct answer phrased unlike every reference is called
  wrong; an answer that happens to contain the reference string is called correct.

## 6. Experiments, sweeps and statistics

An `ExperimentConfig` fixes chunking, embedding, retrieval, context budget, generator, judge and
thresholds. A sweep is a grid of dotted paths (`chunking.chunk_size`, `chunking.chunk_overlap`,
`embedding.model`, `retrieval.strategy`, `retrieval.top_k`, `retrieval.reranker`, generator) expanded to
its Cartesian product (≤ 64 configurations); indexes are shared between configurations with the same
chunking and embedding.

* **Summary.** Mean per metric with a 95% percentile-bootstrap confidence interval over questions
  (`eval_engine.stats.bootstrap_ci`, 2,000 resamples, seeded with the experiment seed), `accuracy`
  (correct / questions with a measurable correctness) and the failure-stage histogram.
* **Comparison.** One row per experiment with the varied parameters, metric summaries and, against the
  first experiment, a paired bootstrap of the per-question difference (`eval_engine.stats.paired_bootstrap`)
  on questions measured in both. No multiple-comparison correction is applied.
* Experiment status: `COMPLETED`, `PARTIALLY_COMPLETED` (some questions errored), `FAILED` (all errored or
  the configuration could not run), `CANCELLED`.

With 25 questions the intervals are wide; treat sweep rankings on the bundled benchmark as illustrations.

## 7. Limits of the lexical heuristics vs judge metrics

| | Lexical heuristics | Judge metrics |
| --- | --- | --- |
| Cost / determinism | free, exactly reproducible | one model call each; reproducible only as far as the judge is |
| Paraphrase | **blind**: "led by" ≠ "leads"; a correct paraphrased claim looks unsupported | handled, to the judge's ability |
| Negation / wrong entity | **blind** unless a number changes: "the vault is *not* cold" is "supported" by "the vault is cold" | usually caught |
| Wrong number | caught by the number rule | usually caught |
| Multi-chunk reasoning | a claim combining two chunks is "unsupported" (best *single* chunk) | handled, to the judge's ability |
| Answer relevance | measures echoing of question words; a terse correct answer ("1994") scores 0 | judged semantically |
| Failure modes | systematic, predictable bias | model errors, position/verbosity bias, prompt sensitivity, injection risk |
| Language | English stop-word list and plural rule | whatever the judge supports |

Use the heuristics for regression tracking and triage on a fixed benchmark, where their biases are
constant; use judge metrics (ideally spot-checked by humans) for conclusions about answer quality.
Neither is ground truth – only `answer_correctness` and the retrieval metrics are anchored to labels. The
offline *mock judge* is itself lexical (token overlap), so in the offline demo the judge columns only
demonstrate the plumbing.

## 8. Plugging in real models

```yaml
embedding: {kind: api, model: text-embedding-3-small, base_url: https://api.openai.com/v1,
            api_key_env: OPENAI_API_KEY, dimensions: 384}     # the NAME of the variable
embedding: {kind: sentence-transformers, model: sentence-transformers/all-MiniLM-L6-v2}   # 384-d
retrieval: {strategy: hybrid, top_k: 5, reranker: cross-encoder, reranker_model: cross-encoder/ms-marco-MiniLM-L-6-v2}
generator: {name: my-model, provider: openai_compatible, model_id: ..., base_url: ..., api_key_env: ...}
```

* The persisted index requires **384-dimensional** vectors (the `vector(384)` column). Use a 384-d model
  or an API that supports a `dimensions` parameter. The CLI/SDK in-memory index has no such restriction.
* `sentence-transformers` embedders and cross-encoders need `pip install sentence-transformers` and the
  model files available locally. Both code paths are written but **have not been executed** in this
  repository's environment.
* In the API, `api_key_env` must be allow-listed (`EVALBENCH_PROVIDER_KEY_*` or the configured list) and
  the endpoint host must pass `EVALBENCH_ALLOWED_ENDPOINT_HOSTS` when that is set. Keys are never stored.
* Custom embedders: subclass `eval_engine.rag.Embedder` (`name`, `dimension`, `embed`) and pass the
  instance to `InMemoryIndex.build(documents, chunking, embedder)`.
* Changing the embedding model changes `index_config_hash`, so a new index is built next to the old one.

## 9. Storage and vector search (API)

* `rag_documents`, `rag_chunks` (text, offsets, `embedding vector(384)` on PostgreSQL / JSON on SQLite),
  `rag_experiments` (also holds index-build jobs, `config.kind = "index"`), `rag_query_results`,
  `retrieval_results` (rank, score, relevant?, in context?, text preview, component scores).
* Index building and experiments are background jobs (`rag.build_index`, `rag.run_experiment`). Both are
  idempotent: documents already in an index are skipped; an experiment re-delivered or retried keeps the
  questions that already have an error-free result.
* Dense search on PostgreSQL filters by project, collection and index hash and orders by `<=>`. Without a
  vector index this is an exact scan (fine for small corpora). For large collections add, in a migration:

  ```sql
  CREATE INDEX ix_rag_chunks_embedding_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops);
  ```

  With an approximate index and selective filters, set `hnsw.ef_search` (and, on pgvector ≥ 0.8,
  `hnsw.iterative_scan`) high enough that filtered queries still return `candidate_k` rows; results are
  then approximate and may differ from the exact NumPy search.
* Keyword search runs in Python over the collection's chunks (loaded once per experiment).

## 10. Reproducibility

* Fixed inputs → identical outputs: ingestion, chunking, the hashing embedder, BM25, RRF, the lexical
  reranker, all lexical metrics and the mock generator are deterministic; ties are broken by id.
* Identity: `doc_key` + `content_sha256` (documents), `index_config_hash` (chunking + embedding),
  `config_hash` (whole experiment configuration), question-set hash, corpus hash. The API stores them with
  package versions and hardware in the experiment `manifest`.
* The seed drives the bootstrap resampling. Real generators and judges are only as reproducible as their
  providers allow; set `temperature: 0` and a provider seed where supported.
* PDF text depends on the `pypdf` version; the manifest records package versions.

Reproduce the offline demo:

```bash
uv run evalbench rag evaluate --config examples/rag.yaml --json --out rag-results.json
uv run pytest tests/unit/rag tests/integration/test_rag_api.py -q
EVALBENCH_TEST_DATABASE_URL=postgresql+psycopg://USER:PASS@HOST:PORT/DB uv run pytest tests/integration/test_rag_api.py -q
```

Programmatic use:

```python
from eval_engine.core.types import ModelConfig
from eval_engine.rag import ExperimentConfig, RetrievalConfig, load_benchmark_corpus, load_benchmark_questions, run_experiment

config = ExperimentConfig(retrieval=RetrievalConfig(strategy="hybrid", top_k=3),
                          generator=ModelConfig(name="mock-strong", provider="mock", model_id="mock-strong"))
result = run_experiment(config, load_benchmark_corpus(), load_benchmark_questions())
print(result.summary.retrieval["recall_at_k"], result.summary.failure_stages)
```

## 11. Known limitations

* Relevance is binary and label-driven; unlabelled relevant passages count as irrelevant.
* Chunk-level relevance requires a chunk to contain a *whole* evidence passage; long passages penalise
  small chunks by design.
* The context budget counts chunk text only, not prompt scaffolding, and uses a 4-characters-per-token
  estimate rather than the generator's tokenizer.
* One answer per question, no multi-turn, no query rewriting, no metadata filters.
* Abstention detection is phrase-based (English).
* BM25 statistics are computed per index in memory; very large collections would need a database-side
  keyword index.
* Not exercised here: sentence-transformers embedders, cross-encoder reranking, real embedding APIs, real
  generator/judge providers, approximate (HNSW/IVFFlat) pgvector indexes.
