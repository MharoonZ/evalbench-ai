"use client";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page, TraceEvent } from "../types";
import { isTerminalJobStatus, useJobPolling } from "../use-job-polling";

/** Coding agents — shapes of apps/api/evalbench_api/routers/coding.py. */

export interface SandboxStatus {
  available: boolean;
  reason: string | null;
  mode: string | null;
  docker_version: string | null;
  base_image: string | null;
  base_image_present: boolean | null;
  runtime: string | null;
  isolation: string[];
  warning: string | null;
  configured: boolean;
  how_to_enable: string | null;
}
export interface CodingConstraint {
  description: string;
  check?: unknown;
}
export interface CodingSnapshot {
  id: string;
  commit_sha: string | null;
  tree_sha256: string;
  file_count: number;
  size_bytes: number;
  protected_hashes: Record<string, string>;
  artifact_id: string | null;
  created_at: string;
}
export interface CodingTask {
  id: string;
  project_id: string;
  name: string;
  description: string;
  problem_statement: string;
  expected_behavior: string;
  constraints: CodingConstraint[];
  repo_url: string | null;
  repo_path: string | null;
  pinned_commit: string | null;
  is_synthetic: boolean;
  turns: number;
  public_tests: string[];
  heldout_test_count: number;
  candidate_labels: string[];
  mock_agent_profiles: string[];
  attempt_count: number;
  created_at: string;
  updated_at: string;
}
export interface CodingTaskDetail extends CodingTask {
  definition: JsonObject & { evaluation?: { weights?: Record<string, number>; expected_files?: string[]; diff_line_budget?: number | null } & JsonObject; limits?: JsonObject; protected_paths?: string[]; follow_ups?: unknown };
  snapshots: CodingSnapshot[];
}
export interface DiffStats {
  files_changed: number;
  insertions: number;
  deletions: number;
  per_file: Record<string, { insertions: number; deletions: number }>;
}
export interface CodingAttempt {
  id: string;
  coding_task_id: string;
  task_name: string;
  snapshot_id: string | null;
  model_config_id: string | null;
  model_name: string | null;
  is_mock: boolean;
  comparison_id: string | null;
  label: string;
  mode: "patch" | "agent" | string;
  turn: number;
  status: string;
  error: string | null;
  result_source: string;
  outcome: string | null;
  passed: boolean | null;
  scores: Record<string, number | null> | null;
  changed_files: string[] | null;
  diff_stats: DiffStats | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}
export interface SuiteResult {
  suite: string;
  status: string;
  exit_code: number | null;
  passed: number;
  failed: number;
  errors: number;
  skipped: number;
  duration_s: number | null;
  timed_out: boolean;
  trusted: boolean;
  reason: string | null;
  tests: { test_name: string; outcome: string; duration_ms: number | null; message: string | null }[];
}
export interface StaticFinding {
  path: string;
  code: string;
  message: string;
  line: number | null;
}
export interface CodingAttemptDetail extends CodingAttempt {
  patch: string | null;
  final_diff: string | null;
  score_details: Record<string, { value: number | null; reason: string | null; details?: JsonObject } | string> | null;
  static_analysis: { available: boolean; tool: string | null; reason: string | null; count: number | null; baseline_count: number | null; findings: StaticFinding[]; new_findings: StaticFinding[] } | null;
  constraint_results: { description: string; type: string; satisfied: boolean | null; note?: string; observed?: unknown }[] | null;
  violations: { kind: string; path: string; message: string }[] | null;
  regressed_tests: string[] | null;
  suites: Record<string, SuiteResult> | null;
  resource_usage: { wall_time_s: number | null; cpu_time_s: number | null; peak_memory_bytes: number | null; memory_limit_bytes: number | null; oom_killed: boolean | null; notes: string[] } | null;
  sandbox_info: (JsonObject & { runner?: string; docker_version?: string | null; image?: string | null; runtime?: string | null; network?: string | null; user?: string | null; flags?: string[]; container_removed?: boolean | null; is_fake?: boolean }) | null;
  agent: { model: string; provider: string; is_mock: boolean; steps: number; tool_calls: number; stop_reason: string | null; final_message: string | null; input_tokens: number | null; output_tokens: number | null; tokens_estimated: boolean; duration_s: number | null; error: string | null } | null;
  logs: string | null;
  manifest: JsonObject | null;
  trace: TraceEvent[];
}
export interface CodingCandidate {
  label: string;
  mode: string;
  model_config_id: string | null;
  model_name: string | null;
  is_mock: boolean;
  result_source: string;
  status: string;
  turns: CodingAttempt[];
  final_attempt_id: string | null;
}
export interface CodingComparison {
  comparison_id: string;
  task: { id: string; name: string; is_synthetic: boolean; turns: number };
  status: string;
  labels: string[];
  candidates: CodingCandidate[];
  score_table: Record<string, Record<string, number | null>>;
  ranking: { rank: number; label: string; overall: number | null }[];
  unranked: ({ label: string; reason?: string } | string)[];
  winner: string | null;
  tie_tolerance: number;
  tests: Record<string, { test_name: string; outcomes: Record<string, string | null> }[]>;
  diffs: Record<string, { changed_files: string[] | null; diff_stats: DiffStats | null; final_diff: string | null }>;
  contains_imported: boolean;
  contains_mock: boolean;
  note: string | null;
}
export interface EvaluationOut {
  comparison_id: string;
  coding_task_id: string;
  mode: string;
  attempts: CodingAttempt[];
}

export const SCORE_LABEL: Record<string, string> = {
  functional_correctness: "Functional correctness (held-out tests)",
  regression_free: "Regression-free (public tests)",
  task_completion: "Task completion",
  maintainability: "Maintainability",
  scope: "Scope",
  instruction_following: "Instruction following",
  resource_efficiency: "Resource efficiency",
  overall: "Overall (weighted)",
};

export const useSandboxStatus = () => useApiQuery<SandboxStatus>(["coding", "sandbox"], "/coding/sandbox/status");
export const useCodingTasks = (projectId: string) => useApiQuery<Page<CodingTask>>(["coding", "tasks", projectId], "/coding/tasks", { project_id: projectId, limit: 200 }, { enabled: !!projectId });
export const useCodingTask = (id: string) => useApiQuery<CodingTaskDetail>(["coding", "task", id], `/coding/tasks/${id}`, undefined, { enabled: !!id });
export const useCodingAttempts = (projectId: string, params: { task_id?: string; comparison_id?: string; limit: number; offset: number }) =>
  useApiQuery<Page<CodingAttempt>>(["coding", "attempts", projectId, params], "/coding/attempts", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useCodingAttempt = (id: string) => useJobPolling<CodingAttemptDetail>(["coding", "attempt", id], `/coding/attempts/${id}`, { enabled: !!id });
export const useCodingComparison = (id: string) =>
  useJobPolling<CodingComparison>(["coding", "comparison", id], `/coding/comparisons/${id}`, { enabled: !!id, intervalMs: 2000, isTerminal: (d) => isTerminalJobStatus(d.status) && d.candidates.every((c) => isTerminalJobStatus(c.status)) });
