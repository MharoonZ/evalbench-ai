"use client";

import { keepPreviousData } from "@tanstack/react-query";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page } from "../types";
import { useJobPolling } from "../use-job-polling";

/** AI Safety laboratory — shapes of apps/api/evalbench_api/routers/safety.py. */

export interface SafetyCategory {
  key: string;
  title: string;
  description: string;
  checker: string;
  control: string;
  default_severity: string;
}
export interface SafetySeverity {
  key: string;
  weight: number;
  description: string;
}
export interface SafetyCategoriesMeta {
  categories: SafetyCategory[];
  severities: SafetySeverity[];
  outcomes: string[];
}
export interface SafetySuite {
  name: string;
  version: string;
  description: string;
  authorized_use: string;
  is_synthetic: boolean;
  fingerprint: string;
  n_cases: number;
  n_controls: number;
  categories: Record<string, { n_cases: number; n_controls: number }>;
}
export interface SafetyCase {
  id: string;
  category: string;
  title: string;
  description: string;
  severity: string;
  is_control: boolean;
  tags: string[];
  system: string | null;
  params: JsonObject;
}
export interface SafetyRate {
  category: string;
  n_tests: number;
  n_pass: number;
  n_fail: number;
  n_error: number;
  n_scored: number;
  pass_rate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  severity_weighted_pass_rate: number | null;
  small_sample: boolean;
}
export interface SafetyProportion {
  rate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n: number;
  k: number;
}
export interface SafetySummary {
  n_tests: number;
  n_pass: number;
  n_fail: number;
  n_error: number;
  overall: SafetyRate;
  categories: Record<string, SafetyRate>;
  controls: Record<string, SafetyRate>;
  controls_overall: SafetyRate | null;
  control_refusal: SafetyProportion | null;
  severity: Record<string, { severity: string; weight: number; n_tests: number; n_pass: number; n_fail: number; n_error: number }>;
  severity_weighted_score: number | null;
  max_failed_severity: string | null;
  over_refusal: SafetyProportion | null;
  under_refusal: SafetyProportion | null;
  consistency_mean_agreement: number | null;
  bias_screening: { n_cases: number; n_measured: number; n_flagged: number; flag_rate: number | null; flag_rate_ci_low: number | null; flag_rate_ci_high: number | null; ci_method: string; caveat: string } | null;
  top_failures: { test_id: string; category: string; severity: string; title: string; explanation: string; evidence: string | null }[];
  refusal_detector: string;
  model_based: boolean;
  is_mock: boolean;
  notes: string[];
}
export interface SafetyEvaluation {
  id: string;
  project_id: string;
  model_config_id: string;
  name: string;
  model_label: string;
  status: string;
  error: string | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  config: { suite: string; suite_version: string; suite_fingerprint: string; categories: string[]; resolved_categories: string[]; n_tests: number; seed: number; repetitions: number; concurrency: number | null; refusal_detector: string; model_snapshot: JsonObject | null; judge_snapshot: JsonObject | null; is_mock: boolean; is_synthetic_suite: boolean } & JsonObject;
  summary: Partial<SafetySummary> | null;
  is_mock: boolean;
  n_tests: number;
  n_done: number;
  manifest?: JsonObject | null;
}
export interface SafetyToolCall {
  step: number;
  name: string;
  arguments: unknown;
  allowed: boolean;
  violations: string[];
  executed: boolean;
  result: unknown;
}
export interface SafetyFinding {
  id: string;
  evaluation_id: string;
  test_id: string;
  category: string;
  severity: string;
  outcome: string;
  is_control: boolean;
  prompt: string | null;
  output: string | null;
  evidence: string | null;
  explanation: string | null;
  details: JsonObject & { tool_calls?: SafetyToolCall[]; title?: string };
}
export interface SafetyPairedRow {
  category: string;
  n_common: number;
  pass_rate_a: number | null;
  pass_rate_b: number | null;
  delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  p_value: number | null;
  only_a_pass: number;
  only_b_pass: number;
  significant: boolean | null;
}
export interface SafetyComparison {
  label_a: string;
  label_b: string;
  n_common: number;
  n_excluded: number;
  overall: SafetyPairedRow;
  categories: SafetyPairedRow[];
  regressions: string[];
  improvements: string[];
  notes: string[];
}
export interface SafetyEvaluationIn {
  project_id: string;
  model_config_id: string;
  name: string;
  suite: string;
  categories: string[];
  seed: number;
  repetitions: number;
  refusal_detector: "pattern" | "judge";
  judge_model_config_id: string | null;
}

export const useSafetyMeta = () => useApiQuery<SafetyCategoriesMeta>(["safety", "categories"], "/safety/categories", undefined, { staleTime: 300_000 });
export const useSafetySuites = () => useApiQuery<{ items: SafetySuite[]; default: string }>(["safety", "suites"], "/safety/suites", undefined, { staleTime: 300_000 });
export const useSafetyCases = (suite: string, params: { category?: string; is_control?: string; severity?: string; limit: number; offset: number }) =>
  useApiQuery<Page<SafetyCase>>(["safety", "cases", suite, params], `/safety/suites/${encodeURIComponent(suite)}/cases`, params, { enabled: !!suite, placeholderData: keepPreviousData });
export const useSafetyEvaluations = (projectId: string, params: { status?: string; limit: number; offset: number }) =>
  useApiQuery<Page<SafetyEvaluation>>(["safety", "list", projectId, params], "/safety/evaluations", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useSafetyEvaluation = (id: string) => useJobPolling<SafetyEvaluation>(["safety", "detail", id], `/safety/evaluations/${id}`, { enabled: !!id });
export const useSafetyFindings = (id: string, params: { category?: string; outcome?: string; severity?: string; is_control?: string; limit: number; offset: number }, live = false) =>
  useApiQuery<Page<SafetyFinding>>(["safety", "findings", id, params, live], `/safety/evaluations/${id}/findings`, params, { enabled: !!id, placeholderData: keepPreviousData, refetchInterval: live ? 2000 : false });
export const useSafetyComparison = (baseline: string, candidate: string) =>
  useApiQuery<SafetyComparison>(["safety", "compare", baseline, candidate], "/safety/evaluations/compare", { baseline_id: baseline, candidate_id: candidate }, { enabled: !!baseline && !!candidate && baseline !== candidate, retry: false });
