"use client";

import { keepPreviousData } from "@tanstack/react-query";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page } from "../types";
import { useJobPolling } from "../use-job-polling";

/** Fine-tuning — shapes of apps/api/evalbench_api/routers/finetuning.py. */

export interface FtMethodCapability {
  method: string;
  runnable: boolean;
  description: string;
  requirements: string[];
  missing: string[];
  reason: string | null;
  tested_here: boolean;
}
export interface FtCapabilities {
  torch: boolean;
  cuda: boolean;
  cuda_device_count: number;
  device: string;
  versions: Record<string, string | null>;
  gpu: { available: boolean; devices: JsonObject[]; reason: string | null };
  mixed_precision: { supported: boolean; reason: string | null };
  methods: Record<string, FtMethodCapability>;
  notes: string[];
  demo?: { disclaimer: string } & JsonObject;
}
export interface FtDefaultConfig {
  method: string;
  is_synthetic_demo: boolean;
  disclaimer: string;
  config: JsonObject & {
    seed: number;
    model: { kind: string; tiny?: { pretrain_steps: number } & JsonObject } & JsonObject;
    data: { max_length: number } & JsonObject;
    training: { learning_rate: number; batch_size: number; num_epochs: number; max_steps: number | null; lr_scheduler: string; warmup_ratio: number; weight_decay: number; mixed_precision: string; eval_steps: number; save_steps: number; early_stopping_patience: number | null } & JsonObject;
    lora: { r: number; alpha: number; dropout: number } & JsonObject;
    dpo: { beta: number } & JsonObject;
  };
}
export interface FtEstimate {
  estimate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
}
export interface FtEval {
  kind: string;
  label: string;
  n_examples: number;
  n_tokens?: number;
  loss?: number | null;
  perplexity?: number | null;
  example_loss?: FtEstimate;
  exact_match?: FtEstimate;
  token_f1?: FtEstimate;
  preference_accuracy?: FtEstimate;
  preference_margin?: FtEstimate;
  chosen_logprob?: number | null;
  rejected_logprob?: number | null;
  generated?: boolean;
  examples?: { id: string; loss: number | null; n_tokens: number; reference: string | null; prediction: string | null; exact_match: number | null; token_f1: number | null }[];
  notes?: string[];
}
export interface FtComparisonMetric {
  metric: string;
  higher_is_better: boolean;
  n_pairs: number;
  base: number | null;
  tuned: number | null;
  delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  confidence: number;
  p_value: number | null;
  test: string;
  improved: boolean | null;
  wins_tuned: number;
  wins_base: number;
}
export interface FtHistoryPoint {
  step: number;
  epoch: number | null;
  train_loss: number | null;
  eval_loss: number | null;
  learning_rate: number | null;
  elapsed_s: number | null;
  extra: Record<string, number>;
}
export interface FtCheckpoint {
  id: string;
  step: number;
  epoch: number | null;
  path: string;
  size_bytes: number | null;
  sha256: string | null;
  metrics: Record<string, number | null>;
  is_best: boolean;
  created_at: string;
  exists: boolean;
}
export interface FtRun {
  id: string;
  project_id: string;
  name: string;
  method: string;
  base_model: string | null;
  status: string;
  error: string | null;
  cancel_requested: boolean;
  executed_on: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  is_synthetic_demo: boolean;
  disclaimer: string | null;
  progress: { stage: string | null; step: number | null; total_steps: number | null; percent: number | null; history_points: number; terminal: boolean } | null;
  summary: (JsonObject & { last_train_loss?: number | null; best_eval_loss?: number | null; train_duration_s?: number | null; trainable_parameters?: number; total_parameters?: number; comparison_summary?: string | null; base?: Record<string, number | null>; tuned?: Record<string, number | null> }) | null;
}
export interface FtRunDetail extends FtRun {
  config: JsonObject;
  history: FtHistoryPoint[];
  metrics: (JsonObject & {
    best_step?: number | null;
    steps?: number;
    planned_steps?: number;
    epochs?: number;
    effective_batch_size?: number;
    warmup_steps?: number;
    stopped_early?: boolean;
    stop_reason?: string | null;
    train_duration_s?: number | null;
    total_duration_s?: number | null;
    loaded_best_checkpoint?: boolean;
    mixed_precision?: { requested: string; applied: boolean; dtype: string | null; reason: string | null };
    memory?: { peak_rss_mb: number | null; rss_reason: string | null; gpu_peak_memory_mb: number | null; gpu_memory_reason: string | null };
    model?: JsonObject & { kind?: string; is_synthetic?: boolean; architecture?: string };
    dpo?: JsonObject | null;
    dpo_backend?: { backend: string; reason: string } | null;
    lora_base_weights_unchanged?: boolean | null;
  }) | null;
  parameters: { total: number; trainable: number; trainable_percent: number; base_total: number; adapter: number } | null;
  data_report: (JsonObject & {
    is_synthetic: boolean;
    kind: string;
    n_records: number;
    split_source: string;
    splits: Record<string, number>;
    duplicates: Record<string, { exact_rows_removed: number; exact_rows_found: number; duplicate_prompt_groups: number }>;
    contamination: { total: number; action: string; dropped_from_training: number; checks: JsonObject[] };
    template: (JsonObject & { ok: boolean; template_source: string; renders: boolean; rendered_example?: string; issues?: string[] }) | null;
    tokenization: Record<string, { n_examples: number; n_kept: number; n_truncated: number; n_dropped: number; max_length: number; token_length: { min: number; mean: number; p95: number; max: number }; completion_tokens_truncated: number; unk_token_rate: number | null }> | null;
    warnings: string[];
  }) | null;
  base_eval: FtEval | null;
  tuned_eval: FtEval | null;
  comparison: { n_pairs: number; metrics: FtComparisonMetric[]; mcnemar: { only_a_correct: number; only_b_correct: number; discordant: number; p_value: number | null } | null; mcnemar_metric: string | null; summary: string; notes: string[] } | null;
  hardware: JsonObject | null;
  manifest: JsonObject | null;
  checkpoints: FtCheckpoint[];
}

export const useFtCapabilities = () => useApiQuery<FtCapabilities>(["finetuning", "capabilities"], "/finetuning/capabilities");
export const useFtDefaultConfig = (method: string) => useApiQuery<FtDefaultConfig>(["finetuning", "default-config", method], "/finetuning/default-config", { method }, { enabled: !!method, staleTime: 300_000 });
export const useFtRuns = (projectId: string, params: { status?: string; method?: string; limit: number; offset: number }) =>
  useApiQuery<Page<FtRun>>(["finetuning", "list", projectId, params], "/finetuning/runs", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useFtRun = (id: string) => useJobPolling<FtRunDetail>(["finetuning", "detail", id], `/finetuning/runs/${id}`, { enabled: !!id });
