"use client";

import { keepPreviousData } from "@tanstack/react-query";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page } from "../types";
import { isTerminalJobStatus, useJobPolling } from "../use-job-polling";

/** Inference benchmarks — shapes of apps/api/evalbench_api/routers/inference.py. */

export interface InferenceCapabilities {
  mock_target: { available: boolean; mode: string; url: string | null; is_synthetic: boolean };
  supported_providers: string[];
  sweep_parameters: string[];
  batch_size_note: string;
  gpu: { available: boolean; device_count: number; reason: string | null };
  precision: { available: boolean; reason: string | null; variants: string[]; is_synthetic: boolean; note: string | null };
  limits: { max_total_requests: number; max_concurrency: number; max_sweep_points: number };
}
export interface Dist {
  n: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  p50: number | null;
  p90: number | null;
  p95: number | null;
  p99: number | null;
  max: number | null;
}
export interface BenchmarkSummary {
  mode: string;
  streaming: boolean;
  duration_s: number | null;
  attempted: number;
  successful: number;
  errors: number;
  timeouts: number;
  cancelled: number;
  warmup_requests: number;
  error_rate: number | null;
  timeout_rate: number | null;
  requests_per_second: number | null;
  target_request_rate: number | null;
  input_tokens_per_second: number | null;
  output_tokens_per_second: number | null;
  total_input_tokens: number | null;
  total_output_tokens: number | null;
  token_count_source: string | null;
  token_counts_estimated: boolean;
  token_source_counts: Record<string, number>;
  latency_ms: Dist | null;
  service_latency_ms: Dist | null;
  client_queue_ms: Dist | null;
  ttft_ms: Dist | null;
  ttft_unavailable_reason: string | null;
  inter_token_ms: Dist | null;
  time_per_output_token_ms: Dist | null;
  in_flight: Dist | null;
  client_queued: Dist | null;
  server_queue: { available: boolean; reason: string | null; metric: string | null; url: string | null; waiting: Dist | null; running: Dist | null } | null;
  gpu: { available: boolean; reason: string | null; devices: JsonObject[] } | null;
  cost: { available: boolean; reason: string | null; currency: string; mean_per_successful_request: number | null; total: number | null; estimated: boolean } | null;
  error_samples: (string | JsonObject)[];
  repetitions: { repetition: number; duration_s: number; attempted: number; successful: number; requests_per_second: number | null; output_tokens_per_second: number | null; latency_p50_ms: number | null; latency_p95_ms: number | null }[];
  notes: string[];
}
export interface PrecisionVariant {
  name: string;
  status: string;
  reason: string | null;
  is_baseline: boolean;
  latency_ms_median: number | null;
  latency_ms_min: number | null;
  tokens_per_second: number | null;
  speedup_vs_baseline: number | null;
  parameter_bytes: number | null;
  parameter_bytes_ratio: number | null;
  state_dict_bytes: number | null;
  gpu_peak_memory_bytes: number | null;
  gpu_memory_reason: string | null;
  max_abs_logit_diff: number | null;
  mean_abs_logit_diff: number | null;
  top1_agreement: number | null;
  perplexity: number | null;
  perplexity_delta: number | null;
  task_quality: Record<string, number> | null;
  task_quality_reason: string | null;
}
export interface PrecisionSummary {
  is_synthetic: boolean;
  device: string;
  model_description: string;
  n_parameters: number;
  eval_tokens: number;
  torch_version: string;
  num_threads: number | null;
  variants: PrecisionVariant[];
  notes: string[];
  untested_paths: string[];
}
export interface RequestRow {
  index: number;
  repetition: number;
  warmup: boolean;
  status: string;
  http_status: number | null;
  sent_s: number | null;
  latency_ms: number | null;
  client_queue_ms: number | null;
  ttft_ms: number | null;
  time_per_output_token_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  token_source: string | null;
  cost_usd: number | null;
  error: string | null;
}
export interface Benchmark {
  id: string;
  project_id: string;
  model_config_id: string | null;
  name: string;
  kind: "benchmark" | "sweep_point" | "precision";
  group_id: string | null;
  status: string;
  status_reason: string | null;
  error: string | null;
  cancel_requested: boolean;
  is_mock_target: boolean;
  is_synthetic: boolean;
  target: "mock" | "model" | null;
  sweep: { parameter: string; value: number; position: number } | null;
  config: JsonObject & { load?: Record<string, unknown>; model?: JsonObject | null };
  summary: Partial<BenchmarkSummary> & Partial<PrecisionSummary>;
  progress: { phase: string; repetition: number; completed: number; total: number; failed: number } | null;
  requests_artifact_id: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}
export interface BenchmarkDetail extends Benchmark {
  series: {
    latency_histogram?: { edges: number[]; counts: number[] } | null;
    ttft_histogram?: { edges: number[]; counts: number[] } | null;
    latency_over_time?: { t_s: number; latency_ms: number | null; ttft_ms: number | null; status: string }[];
    in_flight?: { t_s: number; in_flight: number; client_queued: number }[];
    server_queue?: { t_s: number; waiting: number | null; running: number | null }[];
    requests?: RequestRow[];
    requests_total?: number;
    requests_truncated?: boolean;
    gpu?: JsonObject[];
  } | null;
  manifest: JsonObject | null;
}
export interface Sweep {
  group_id: string;
  parameter: string;
  is_mock_target: boolean;
  status: string;
  columns: string[];
  table: ({ value: number; status: string; reason: string | null; benchmark_id: string; name: string; token_count_source: string | null } & Record<string, number | string | null>)[];
  items: Benchmark[];
  notes: string[];
}

export const useInferenceCapabilities = () => useApiQuery<InferenceCapabilities>(["inference", "capabilities"], "/inference/capabilities");
export const useBenchmarks = (projectId: string, params: { status?: string; kind?: string; limit: number; offset: number }) =>
  useApiQuery<Page<Benchmark>>(["inference", "list", projectId, params], "/inference/benchmarks", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useBenchmark = (id: string) => useJobPolling<BenchmarkDetail>(["inference", "detail", id], `/inference/benchmarks/${id}`, { enabled: !!id, intervalMs: 1000 });
export const useSweep = (groupId: string) => useJobPolling<Sweep>(["inference", "sweep", groupId], `/inference/sweeps/${groupId}`, { enabled: !!groupId, isTerminal: (d) => isTerminalJobStatus(d.status) && d.items.every((i) => isTerminalJobStatus(i.status)) });
