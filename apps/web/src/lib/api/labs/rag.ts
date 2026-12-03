"use client";

import { keepPreviousData } from "@tanstack/react-query";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page } from "../types";
import { useJobPolling } from "../use-job-polling";

/** RAG laboratory — shapes of apps/api/evalbench_api/routers/rag.py. */

export interface RagOptions {
  chunking_strategies: string[];
  retrieval_strategies: string[];
  rerankers: { name: string; available: boolean; note?: string; unavailable_reason?: string }[];
  embedders: { kind: string; models: string[]; available: boolean; is_neural: boolean; note?: string; unavailable_reason?: string }[];
  embedding_dimension: number;
  retrieval_metrics: string[];
  generation_metrics: string[];
  judge_metrics: string[];
  failure_stages: string[];
  sweep_paths: string[];
  max_sweep_size: number;
  max_document_bytes: number;
  demo_collection: string;
}
export interface RagIndexInfo {
  index_config_hash: string;
  embedding_model: string;
  n_chunks: number;
  n_documents_indexed: number;
  complete: boolean;
  /** null while the index is still being built, or when its job record no longer exists */
  chunking: ({ strategy: string; chunk_size: number; chunk_overlap: number } & JsonObject) | null;
  embedding: { kind: string; model: string } & JsonObject;
}
export interface RagCollection {
  collection: string;
  n_documents: number;
  n_chars: number;
  is_synthetic: boolean;
  n_synthetic_documents: number;
  created_at: string;
  indexes: RagIndexInfo[];
}
export interface RagDocument {
  id: string;
  collection: string;
  doc_key: string;
  title: string | null;
  source_type: string;
  content_sha256: string;
  n_chars: number;
  preview: string;
  metadata: JsonObject;
  is_synthetic: boolean;
  created_at: string;
  state?: string | null;
  text?: string | null;
}
export interface RagChunk {
  id: string;
  document_id: string;
  doc_key: string;
  chunk_key: string;
  index_config_hash: string;
  chunk_index: number;
  text: string;
  start_char: number;
  end_char: number;
  token_count: number;
  embedding_model: string | null;
  has_embedding: boolean;
}
export interface RagAggregate {
  metric: string;
  kind: string;
  higher_is_better: boolean;
  mean: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
  n_not_measured: number;
}
export interface RagSummary {
  n_questions: number;
  n_answerable: number;
  n_errors: number;
  n_correct: number | null;
  accuracy: number | null;
  retrieval: Record<string, RagAggregate>;
  generation: Record<string, RagAggregate>;
  failure_stages: Record<string, number>;
  k: number;
  n_chunks: number;
  n_documents: number;
  embedding_label: string;
  embedding_note: string | null;
  latency_ms_mean: number | null;
  is_mock: boolean;
  confidence: number;
  index_config_hash: string;
  dense_search_engine: string | null;
  status_reason: string | null;
  // index jobs
  n_documents_indexed?: number;
  n_chunks_created?: number;
  complete?: boolean;
}
export interface RagJob {
  id: string;
  project_id: string;
  kind: "experiment" | "index";
  name: string;
  collection: string;
  group_id: string | null;
  status: string;
  error: string | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  config: JsonObject & { chunking?: JsonObject; embedding?: JsonObject; retrieval?: { strategy: string; top_k: number; reranker: string } & JsonObject; generator?: (JsonObject & { name?: string; provider?: string }) | null; judge?: (JsonObject & { name?: string }) | null };
  summary: Partial<RagSummary>;
  n_questions: number | null;
  sweep_params: Record<string, unknown> | null;
  is_mock: boolean;
  manifest?: JsonObject | null;
}
export interface RagMetricResult {
  metric: string;
  status: string;
  value: number | null;
  kind: string;
  details?: JsonObject | null;
  error?: string | null;
}
export interface RagRetrieval {
  rank: number;
  score: number | null;
  retriever: string;
  chunk_id: string | null;
  chunk_key: string;
  doc_key: string;
  is_relevant: boolean | null;
  in_context: boolean;
  text_preview?: string;
  text?: string;
  start_char?: number;
  end_char?: number;
  scores: Record<string, number | null>;
}
export interface RagCitation {
  marker: number | string;
  valid: boolean;
  chunk_id: string | null;
  doc_key: string | null;
}
export interface RagResult {
  id: string;
  question_key: string;
  question: string;
  category: string | null;
  answerable: boolean;
  expected_answer: string | null;
  relevant_doc_keys: string[];
  relevance_level: string | null;
  answer: string | null;
  abstained: boolean | null;
  correct: boolean | null;
  citations: RagCitation[];
  retrieval_metrics: Record<string, number | null>;
  generation_metrics: Record<string, RagMetricResult>;
  failure_stage: string | null;
  diagnosis: string | null;
  error: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  context: { chunk_ids: string[]; dropped_chunk_ids: string[]; chars: number; tokens_estimated: number | null; max_chars: number | null; max_tokens: number | null } | null;
  retrievals: RagRetrieval[];
}
export interface RagPaired {
  n_pairs: number;
  mean_a: number | null;
  mean_b: number | null;
  mean_delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  p_value: number | null;
  test: string;
  significant: boolean | null;
  wins_b: number;
  wins_a: number;
  ties: number;
}
export interface RagSweepComparison {
  group_id?: string;
  n_experiments: number;
  n_finished: number;
  pending: { id: string; name: string; status: string; error: string | null }[];
  varied: string[];
  metrics: string[];
  baseline_id: string | null;
  rows: { experiment_id: string; name: string; status: string; params: Record<string, unknown>; metrics: Record<string, RagAggregate>; accuracy: number | null; n_questions: number; n_errors: number; failure_stages: Record<string, number>; is_mock: boolean; vs_baseline: Record<string, RagPaired> }[];
  best: Record<string, string | null>;
  notes: string[];
}
export interface RagQueryResult {
  question: string;
  retrieved: RagRetrieval[];
  context: RagResult["context"];
  answer: string | null;
  abstained: boolean | null;
  citations: RagCitation[];
  retrieval_metrics: Record<string, number | null>;
  generation_metrics: Record<string, RagMetricResult>;
  correct: boolean | null;
  failure_stage?: string | null;
  diagnosis?: string | null;
  error?: string | null;
  latency_ms?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  tokens_estimated?: boolean | null;
  is_mock?: boolean | null;
  notes?: string[] | null;
}

export const METRIC_LABEL: Record<string, string> = {
  precision_at_k: "Precision@K",
  recall_at_k: "Recall@K",
  hit_rate: "Hit rate",
  mrr: "MRR",
  map: "MAP",
  ndcg_at_k: "NDCG@K",
  answer_correctness: "Answer correctness",
  answer_relevance: "Answer relevance",
  context_relevance: "Context relevance",
  faithfulness: "Faithfulness",
  citation_correctness: "Citation correctness",
  unsupported_claim_rate: "Unsupported-claim rate",
  judge_answer_correctness: "Judge · answer correctness",
  judge_answer_relevance: "Judge · answer relevance",
  judge_faithfulness: "Judge · faithfulness",
};
export const ragMetricLabel = (m: string) => METRIC_LABEL[m] ?? m.replace(/_/g, " ");

export const useRagOptions = () => useApiQuery<RagOptions>(["rag", "options"], "/rag/options", undefined, { staleTime: 300_000 });
/** `watch`: keep polling while a collection has no complete index (an index job was just started). */
export const useRagCollections = (projectId: string, watch = false) =>
  useApiQuery<{ items: RagCollection[]; total: number }>(["rag", "collections", projectId], "/rag/collections", { project_id: projectId }, {
    enabled: !!projectId,
    refetchInterval: (q) => (watch && (!q.state.data || q.state.data.items.some((c) => !c.indexes.some((i) => i.complete))) ? 1500 : false),
  });
export const useRagDocuments = (projectId: string, params: { collection?: string; q?: string; limit: number; offset: number }) =>
  useApiQuery<Page<RagDocument>>(["rag", "documents", projectId, params], "/rag/documents", { project_id: projectId, ...params }, { enabled: !!projectId, placeholderData: keepPreviousData });
export const useRagDocument = (id: string | null) => useApiQuery<RagDocument>(["rag", "document", id], `/rag/documents/${id}`, undefined, { enabled: !!id });
export const useRagChunks = (projectId: string, params: { collection?: string; document_id?: string; index_config_hash?: string; q?: string; limit: number; offset: number }, enabled = true) =>
  useApiQuery<Page<RagChunk>>(["rag", "chunks", projectId, params], "/rag/chunks", { project_id: projectId, ...params }, { enabled: enabled && !!projectId, placeholderData: keepPreviousData });
export const useRagIndexJobs = (projectId: string, collection: string) =>
  useApiQuery<Page<RagJob>>(["rag", "indexes", projectId, collection], "/rag/indexes", { project_id: projectId, collection, limit: 50 }, {
    enabled: !!projectId && !!collection,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 1500 : false),
  });
export const useRagExperiments = (projectId: string, params: { group_id?: string; status?: string; limit: number; offset: number }) =>
  useApiQuery<Page<RagJob>>(["rag", "list", projectId, params], "/rag/experiments", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useRagExperiment = (id: string) => useJobPolling<RagJob>(["rag", "detail", id], `/rag/experiments/${id}`, { enabled: !!id });
/** `live`: the experiment is still running — poll, and refetch once more when it stops (the key changes). */
export const useRagResults = (id: string, params: { failure_stage?: string; has_error?: string; q?: string; limit: number; offset: number }, live = false) =>
  useApiQuery<Page<RagResult>>(["rag", "results", id, params, live], `/rag/experiments/${id}/results`, params, { enabled: !!id, placeholderData: keepPreviousData, refetchInterval: live ? 2000 : false });
export const useRagResult = (id: string, questionKey: string) => useApiQuery<RagResult>(["rag", "result", id, questionKey], `/rag/experiments/${id}/results/${encodeURIComponent(questionKey)}`, undefined, { enabled: !!id && !!questionKey });
export const useRagSweep = (groupId: string) => useApiQuery<RagSweepComparison>(["rag", "sweep", groupId], `/rag/sweeps/${groupId}/comparison`, undefined, { enabled: !!groupId, refetchInterval: (q) => (q.state.data && q.state.data.pending.some((p) => isActiveStatus(p.status)) ? 2000 : false) });
export const useRagDemoQuestions = (enabled: boolean) => useApiQuery<{ is_synthetic: boolean; collection: string; total: number; items: { id: string; question: string; expected_answer: string | null; answerable: boolean; category: string | null }[] }>(["rag", "demo-questions"], "/rag/demo/questions", undefined, { enabled, staleTime: 300_000, retry: false });
