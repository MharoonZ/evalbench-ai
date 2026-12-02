"use client";

import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryKey,
  type UseMutationOptions,
  type UseQueryOptions,
} from "@tanstack/react-query";

import { notify } from "@/lib/toast";

import { api, ApiError, type QueryValue } from "./client";
import { useHydrated, useSettings } from "./config";
import type {
  AgreementStats,
  AnnotatorType,
  AuditLog,
  BlindReview,
  Comparison,
  Dataset,
  DatasetDetail,
  DatasetDiff,
  DatasetSampleRow,
  EvaluationTask,
  ModelConfig,
  Overview,
  Page,
  Project,
  ProvidersMeta,
  RegressionResult,
  ReportIndex,
  ReviewBatch,
  ReviewDetail,
  ReviewItem,
  ReviewMeta,
  Run,
  RunDetail,
  RunMetrics,
  SampleResult,
  SampleResultDetail,
  ScorerInfo,
  SystemInfo,
  User,
} from "./types";

/**
 * Typed query hooks.
 *
 * Pattern for a new resource (see README "Adding a lab page"):
 *   1. add its response type to `types.ts`;
 *   2. add a key to `qk` — keys start with the resource name so `invalidate: [["things"]]` refreshes all of them;
 *   3. export `useThings(params)` built on `useApiQuery`, and mutate with `useApiMutation`.
 */

type Opts<T> = Omit<UseQueryOptions<T, ApiError>, "queryKey" | "queryFn">;

/** GET `path` as JSON with standard retry rules (no retries for 4xx). Disabled until hydrated. */
export function useApiQuery<T>(key: QueryKey, path: string, query?: Record<string, QueryValue>, opts?: Opts<T>) {
  const hydrated = useHydrated();
  return useQuery<T, ApiError>({
    queryKey: key,
    queryFn: ({ signal }) => api<T>(path, { query, signal }),
    ...opts,
    enabled: hydrated && (opts?.enabled ?? true),
  });
}

export interface ApiMutationOptions<TData, TVars> extends Omit<UseMutationOptions<TData, ApiError, TVars>, "mutationFn"> {
  /** Query key prefixes to invalidate after success. */
  invalidate?: QueryKey[];
  /** Toast shown on success. */
  successMessage?: string | ((data: TData, vars: TVars) => string);
  /** Set false to handle the error in the component (e.g. inline form errors). */
  toastError?: boolean;
}

/** Mutation with error toast (server message + details), success toast and cache invalidation. */
export function useApiMutation<TData, TVars = void>(fn: (vars: TVars) => Promise<TData>, options: ApiMutationOptions<TData, TVars> = {}) {
  const qc = useQueryClient();
  const { invalidate, successMessage, toastError = true, onSuccess, onError, ...rest } = options;
  return useMutation<TData, ApiError, TVars>({
    mutationFn: fn,
    ...rest,
    onSuccess: async (data, vars, onMutateResult, ctx) => {
      if (invalidate) await Promise.all(invalidate.map((k) => qc.invalidateQueries({ queryKey: k })));
      if (successMessage) notify.success(typeof successMessage === "function" ? successMessage(data, vars) : successMessage);
      await onSuccess?.(data, vars, onMutateResult, ctx);
    },
    onError: async (error, vars, onMutateResult, ctx) => {
      if (toastError) notify.error(error);
      await onError?.(error, vars, onMutateResult, ctx);
    },
  });
}

/** Current project id ("" until one is selected). */
export function useProjectId(): string {
  return useSettings().projectId;
}

export const qk = {
  health: ["health"] as const,
  me: ["me"] as const,
  users: ["users"] as const,
  projects: ["projects"] as const,
  providers: ["meta", "providers"] as const,
  scorers: ["meta", "scorers"] as const,
  system: ["meta", "system"] as const,
  openapi: ["meta", "openapi"] as const,
  audit: (params: object) => ["audit-logs", params] as const,
  overview: (projectId: string) => ["overview", projectId] as const,
  reports: (projectId: string) => ["reports", projectId] as const,
  models: (projectId: string, includeArchived = false) => ["models", "list", projectId, includeArchived] as const,
  model: (id: string) => ["models", "detail", id] as const,
  datasets: (projectId: string) => ["datasets", "list", projectId] as const,
  dataset: (id: string) => ["datasets", "detail", id] as const,
  datasetSamples: (id: string, version: number, params: object) => ["datasets", "samples", id, version, params] as const,
  datasetDiff: (id: string, from: number, to: number) => ["datasets", "diff", id, from, to] as const,
  tasks: (projectId: string) => ["tasks", "list", projectId] as const,
  runs: (projectId: string, params: object = {}) => ["runs", "list", projectId, params] as const,
  run: (id: string) => ["runs", "detail", id] as const,
  runSamples: (id: string, params: object) => ["runs", "samples", id, params] as const,
  runSample: (id: string, sampleId: string) => ["runs", "sample", id, sampleId] as const,
  runMetrics: (id: string) => ["runs", "metrics", id] as const,
  runRegression: (id: string) => ["runs", "regression", id] as const,
  compareModels: (runId: string, a: string, b: string) => ["compare", "models", runId, a, b] as const,
  compareRuns: (baseline: string, candidate: string, model: string) => ["compare", "runs", baseline, candidate, model] as const,
  reviewMeta: ["reviews", "meta"] as const,
  reviewBatches: (projectId: string) => ["reviews", "batches", projectId] as const,
  reviews: (projectId: string, params: object) => ["reviews", "list", projectId, params] as const,
  reviewBlind: (id: string) => ["reviews", "blind", id] as const,
  review: (id: string) => ["reviews", "detail", id] as const,
  agreement: (projectId: string, batch: string, type: AnnotatorType) => ["reviews", "agreement", projectId, batch, type] as const,
};

// ------------------------------------------------------------------ identity / meta

export const useMe = () => useApiQuery<User>(qk.me, "/me", undefined, { staleTime: 30_000 });
export const useUsers = () => useApiQuery<Page<User>>(qk.users, "/users", { limit: 200 });
export const useProjects = () => useApiQuery<Page<Project>>(qk.projects, "/projects", { limit: 200 });
export const useProviders = () => useApiQuery<ProvidersMeta>(qk.providers, "/meta/providers", undefined, { staleTime: 300_000 });
export const useScorers = () => useApiQuery<ScorerInfo[]>(qk.scorers, "/meta/scorers", undefined, { staleTime: 300_000 });
export const useSystemInfo = () => useApiQuery<SystemInfo>(qk.system, "/meta/system");
export const useHealth = () => useApiQuery<Record<string, unknown>>(qk.health, "/health", undefined, { refetchInterval: 15_000, retry: false, staleTime: 0 });

export interface OpenApiDoc {
  info?: { title?: string; version?: string };
  paths: Record<string, Record<string, { summary?: string; description?: string; tags?: string[] }>>;
}
/** The live OpenAPI document — used by lab placeholders to probe which endpoints exist. */
export const useOpenApi = () => useApiQuery<OpenApiDoc>(qk.openapi, "/openapi.json", undefined, { staleTime: 60_000 });

export const useAuditLogs = (params: { limit: number; offset: number; entity_type?: string }, enabled = true) =>
  useApiQuery<Page<AuditLog>>(qk.audit(params), "/audit-logs", params, { placeholderData: keepPreviousData, enabled });

// ------------------------------------------------------------------ overview / reports

export const useOverview = (projectId: string) => useApiQuery<Overview>(qk.overview(projectId), "/overview", { project_id: projectId }, { enabled: !!projectId });
export const useReports = (projectId: string) => useApiQuery<ReportIndex>(qk.reports(projectId), "/reports", { project_id: projectId, limit: 500 }, { enabled: !!projectId });

// ------------------------------------------------------------------ registry

export const useModels = (projectId: string, includeArchived = false) =>
  useApiQuery<Page<ModelConfig>>(qk.models(projectId, includeArchived), "/models", { project_id: projectId, include_archived: includeArchived, limit: 500 }, { enabled: !!projectId });
export const useModel = (id: string) => useApiQuery<ModelConfig>(qk.model(id), `/models/${id}`, undefined, { enabled: !!id });

export const useDatasets = (projectId: string) => useApiQuery<Page<Dataset>>(qk.datasets(projectId), "/datasets", { project_id: projectId, limit: 500 }, { enabled: !!projectId });
export const useDataset = (id: string) => useApiQuery<DatasetDetail>(qk.dataset(id), `/datasets/${id}`, undefined, { enabled: !!id });
export const useDatasetSamples = (id: string, version: number, params: { q?: string; category?: string; split?: string; limit: number; offset: number }, enabled = true) =>
  useApiQuery<Page<DatasetSampleRow>>(qk.datasetSamples(id, version, params), `/datasets/${id}/versions/${version}/samples`, params, {
    enabled: enabled && !!id && version > 0,
    placeholderData: keepPreviousData,
  });
export const useDatasetDiff = (id: string, from: number, to: number) =>
  useApiQuery<DatasetDiff>(qk.datasetDiff(id, from, to), `/datasets/${id}/diff`, { from_version: from, to_version: to }, { enabled: !!id && from > 0 && to > 0 && from !== to });

export const useTasks = (projectId: string) => useApiQuery<Page<EvaluationTask>>(qk.tasks(projectId), "/tasks", { project_id: projectId, limit: 500 }, { enabled: !!projectId });

// ------------------------------------------------------------------ runs

const ACTIVE = new Set(["PENDING", "QUEUED", "RUNNING"]);
export const isActiveStatus = (s: string | undefined | null) => !!s && ACTIVE.has(s);

export const useRuns = (projectId: string, params: { status?: string; limit: number; offset: number }) =>
  useApiQuery<Page<Run>>(qk.runs(projectId, params), "/runs", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    // keep the list live while anything is still executing
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useRun = (id: string) => useApiQuery<RunDetail>(qk.run(id), `/runs/${id}`, undefined, { enabled: !!id });
export const useRunMetrics = (id: string, enabled = true) => useApiQuery<RunMetrics>(qk.runMetrics(id), `/runs/${id}/metrics`, undefined, { enabled: enabled && !!id });
export const useRunSamples = (id: string, params: { model?: string; status?: string; passed?: string; q?: string; sample_key?: string; limit: number; offset: number }) =>
  useApiQuery<Page<SampleResult>>(qk.runSamples(id, params), `/runs/${id}/samples`, params, { enabled: !!id, placeholderData: keepPreviousData });
export const useRunSample = (id: string, sampleId: string) => useApiQuery<SampleResultDetail>(qk.runSample(id, sampleId), `/runs/${id}/samples/${sampleId}`, undefined, { enabled: !!id && !!sampleId });
export const useRunRegression = (id: string, enabled: boolean) => useApiQuery<RegressionResult>(qk.runRegression(id), `/runs/${id}/regression`, undefined, { enabled: enabled && !!id, retry: false });

export const useCompareModels = (runId: string, a: string, b: string) =>
  useApiQuery<Comparison>(qk.compareModels(runId, a, b), `/runs/${runId}/compare`, { model_a: a, model_b: b, include_samples: true }, { enabled: !!runId && !!a && !!b && a !== b });
export const useCompareRuns = (baseline: string, candidate: string, model: string) =>
  useApiQuery<Comparison>(qk.compareRuns(baseline, candidate, model), "/compare", { baseline, candidate, model: model || undefined, include_samples: true }, { enabled: !!baseline && !!candidate && baseline !== candidate });

// ------------------------------------------------------------------ human review

export const useReviewMeta = () => useApiQuery<ReviewMeta>(qk.reviewMeta, "/reviews/meta", undefined, { staleTime: 300_000 });
export const useReviewBatches = (projectId: string) => useApiQuery<ReviewBatch[]>(qk.reviewBatches(projectId), "/reviews/batches", { project_id: projectId }, { enabled: !!projectId });
export const useReviews = (projectId: string, params: { batch?: string; status?: string; pending_for_me?: boolean; limit: number; offset: number }, enabled = true) =>
  useApiQuery<Page<ReviewItem>>(qk.reviews(projectId, params), "/reviews", { project_id: projectId, ...params }, { enabled: enabled && !!projectId, placeholderData: keepPreviousData });
export const useBlindReview = (id: string) => useApiQuery<BlindReview>(qk.reviewBlind(id), `/reviews/${id}/blind`, undefined, { enabled: !!id, staleTime: 0, gcTime: 0 });
export const useReviewDetail = (id: string) => useApiQuery<ReviewDetail>(qk.review(id), `/reviews/${id}`, undefined, { enabled: !!id });
export const useAgreement = (projectId: string, batch: string, type: AnnotatorType) =>
  useApiQuery<AgreementStats>(qk.agreement(projectId, batch, type), "/reviews/stats/agreement", { project_id: projectId, batch, annotator_type: type }, { enabled: !!projectId && !!batch });
