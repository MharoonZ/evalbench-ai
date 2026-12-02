/** Response/request shapes of the EvalBench API (apps/api/evalbench_api/routers). */

export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };
export type JsonObject = Record<string, unknown>;

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

// ---------------------------------------------------------------- identity / meta

export interface Project {
  id: string;
  name: string;
  slug: string;
  description: string;
  is_demo: boolean;
  created_at: string;
}

export type Role = "admin" | "editor" | "reviewer" | "viewer";

export interface User {
  id: string;
  email: string;
  display_name: string;
  role: Role;
  is_active: boolean;
  api_key_prefix: string | null;
  created_at: string;
}

export interface UserCreated extends User {
  api_key: string;
}

export interface ProviderCapabilities {
  provider: string;
  supports_temperature: boolean;
  supports_top_p: boolean;
  supports_seed: boolean;
  supports_system_prompt: boolean;
  supports_structured_output: boolean;
  supports_streaming: boolean;
  supports_tools: boolean;
  reports_usage: boolean;
  requires_api_key: boolean;
  requires_base_url: boolean;
  is_local: boolean;
  is_mock: boolean;
  default_base_url: string | null;
  default_api_key_env: string | null;
  notes: string[];
}

export interface ProvidersMeta {
  providers: Record<string, ProviderCapabilities>;
  api_key_env_allowlist: string[];
  api_key_env_prefix: string;
  allowed_endpoint_hosts: string[];
}

export type MetricKind = "deterministic" | "model_based";

export interface ScorerInfo {
  name: string;
  kind: MetricKind;
  description: string;
  normalized: boolean;
  higher_is_better: boolean;
  requires: string[];
  params: Record<string, string>;
  aggregate_only: boolean;
}

export interface GpuInfo {
  available: boolean;
  devices: unknown[];
  reason?: string | null;
}

export interface SystemInfo {
  execution_mode: string;
  auth_mode: string;
  artifact_backend: string;
  sandbox: { configured: boolean; mode: string };
  provider_keys_present: Record<string, boolean>;
  hardware: { platform?: string; machine?: string; processor?: string; cpu_count?: number; memory_gb?: number; python?: string; gpu?: GpuInfo } & JsonObject;
  packages: Record<string, string | null>;
  capabilities: Record<string, unknown>;
}

export interface AuditLog {
  id: string;
  actor_id: string | null;
  action: string;
  entity_type: string;
  entity_id: string | null;
  details: JsonObject;
  created_at: string;
}

// ---------------------------------------------------------------- models

export interface RetryPolicy {
  max_retries: number;
  base_delay_s: number;
  max_delay_s: number;
  jitter: boolean;
}

export interface Pricing {
  input_per_mtok: number | null;
  output_per_mtok: number | null;
  currency: string;
}

export interface ModelParams {
  temperature: number | null;
  top_p: number | null;
  max_output_tokens: number;
  timeout_s: number;
  retry: RetryPolicy;
  seed: number | null;
  system_prompt: string | null;
  structured_output: boolean;
  streaming: boolean;
  context_window: number | null;
  pricing: Pricing;
  extra: JsonObject;
}

export interface ModelIssue {
  level: "error" | "warning" | "info" | string;
  field: string | null;
  message: string;
}

export interface ModelConfig {
  id: string;
  project_id: string;
  name: string;
  provider: string;
  model_id: string;
  revision: string | null;
  base_url: string | null;
  api_key_env: string | null;
  api_key_present: boolean | null;
  params: ModelParams;
  config_checksum: string;
  is_mock: boolean;
  archived: boolean;
  capabilities: ProviderCapabilities;
  issues: ModelIssue[];
  created_at: string;
  updated_at: string;
}

export interface ModelIn extends Partial<ModelParams> {
  project_id: string;
  name: string;
  provider: string;
  model_id: string;
  revision?: string | null;
  base_url?: string | null;
  api_key_env?: string | null;
}

export interface ModelValidation {
  valid: boolean;
  issues: ModelIssue[];
  capabilities: ProviderCapabilities;
}

export interface ModelTestResult {
  ok: boolean;
  is_mock?: boolean;
  issues?: ModelIssue[];
  output_text?: string | null;
  error?: { category?: string; message?: string } & JsonObject | null;
  latency_ms?: number | null;
  usage?: { input_tokens?: number | null; output_tokens?: number | null; estimated?: boolean } & JsonObject;
  finish_reason?: string | null;
}

// ---------------------------------------------------------------- datasets

export interface EvaluationSample {
  id: string;
  input: string;
  expected_output: string | null;
  context_documents: string[];
  ground_truth_evidence: string[];
  category: string | null;
  difficulty: string | null;
  tags: string[];
  metadata: JsonObject;
  rubric: JsonObject | null;
  expected_tool_behavior: JsonObject | null;
  split: string | null;
}

export interface DatasetStats {
  field_coverage?: Record<string, number>;
  categories?: Record<string, number>;
  difficulties?: Record<string, number>;
  splits?: Record<string, number>;
  warnings?: unknown[];
}

export interface DatasetVersion {
  id: string;
  version: number;
  fingerprint: string;
  sample_count: number;
  changelog: string;
  stats: DatasetStats;
  source_filename: string | null;
  created_at: string;
}

export interface Dataset {
  id: string;
  project_id: string;
  name: string;
  description: string;
  task_type: string;
  is_synthetic: boolean;
  latest_version: number;
  created_at: string;
  updated_at: string;
}

export interface DatasetDetail extends Dataset {
  versions: DatasetVersion[];
}

export interface DatasetSampleRow {
  row_id: string;
  position: number;
  content_hash: string;
  sample: EvaluationSample;
}

export interface ValidationIssue {
  level: "error" | "warning" | string;
  code: string;
  message: string;
  sample_ids?: string[];
}

export interface DatasetValidation {
  valid: boolean;
  format: string;
  fingerprint?: string;
  message?: string;
  parse_errors?: unknown[];
  report?: {
    sample_count: number;
    issues: ValidationIssue[];
    field_coverage: Record<string, number>;
    categories: Record<string, number>;
    difficulties: Record<string, number>;
  };
  preview?: EvaluationSample[];
}

export interface DatasetDiff {
  added: unknown[];
  removed: unknown[];
  changed: unknown[];
  unchanged: number;
  from: { version: number; fingerprint: string };
  to: { version: number; fingerprint: string };
}

// ---------------------------------------------------------------- tasks

export interface ScorerSpec {
  name: string;
  params: JsonObject;
  weight: number;
  alias: string | null;
}

export interface TaskDefinition {
  name: string;
  description: string;
  task_type: string;
  prompt_template: string;
  scorers: ScorerSpec[];
  pass_threshold: number;
  primary_metric: string | null;
}

export interface EvaluationTask {
  id: string;
  project_id: string;
  name: string;
  version: number;
  description: string;
  task_type: string;
  definition: TaskDefinition;
  judge_model_config_id: string | null;
  archived: boolean;
  created_at: string;
}

// ---------------------------------------------------------------- runs

export type RunStatus = "PENDING" | "QUEUED" | "RUNNING" | "COMPLETED" | "PARTIALLY_COMPLETED" | "FAILED" | "CANCELLED";
export type MetricStatus = "OK" | "FAILED" | "UNSUPPORTED" | "MISSING_DATA";

export interface MetricAggregate {
  metric: string;
  kind: MetricKind;
  mean: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n_ok: number;
  n_failed: number;
  n_unsupported: number;
  n_missing: number;
  pass_rate: number | null;
  normalized: boolean;
  higher_is_better: boolean;
  status?: MetricStatus;
  value?: number | null;
}

export interface ModelSummary {
  model_name?: string;
  n_samples?: number;
  n_completed?: number;
  n_failed?: number;
  n_cancelled?: number;
  n_skipped?: number;
  pass_rate?: number | null;
  metrics?: Record<string, MetricAggregate>;
  composite_score?: number | null;
  composite_note?: string | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  tokens_estimated?: boolean;
  cost_usd?: number | null;
  latency_ms_mean?: number | null;
  latency_ms_p50?: number | null;
  latency_ms_p95?: number | null;
  failure_categories?: Record<string, number>;
}

export interface RunSummary {
  models?: Record<string, ModelSummary>;
  primary_metric?: string | null;
}

export interface RunDatasetRef {
  id?: string;
  name?: string;
  version?: number;
  fingerprint?: string;
  is_synthetic?: boolean;
}

export interface Run {
  id: string;
  project_id: string;
  task_id: string | null;
  dataset_version_id: string;
  baseline_run_id: string | null;
  name: string;
  status: RunStatus;
  status_reason: string | null;
  seed: number;
  concurrency: number;
  total_cells: number;
  completed_cells: number;
  failed_cells: number;
  cancel_requested: boolean;
  attempt: number;
  config_checksum: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  summary: RunSummary;
  is_mock: boolean;
  dataset: RunDatasetRef;
}

export interface RunModel {
  id: string;
  model_config_id: string | null;
  label: string;
  position: number;
  model_snapshot: JsonObject;
  summary: ModelSummary;
}

export interface RegressionThreshold {
  metric: string;
  max_drop: number | null;
  min_value: number | null;
}

export interface RunDetail extends Run {
  config_snapshot: JsonObject;
  manifest: JsonObject;
  regression_thresholds: RegressionThreshold[];
  run_models: RunModel[];
}

export interface RunProgress {
  run_id: string;
  status: RunStatus;
  status_reason: string | null;
  total_cells: number;
  completed_cells: number;
  failed_cells: number;
  percent: number;
  cancel_requested: boolean;
  terminal: boolean;
  updated_at: string | null;
}

export interface RunIn {
  project_id: string;
  name: string;
  task_id: string;
  dataset_id: string;
  dataset_version: number | null;
  model_config_ids: string[];
  seed: number;
  concurrency: number | null;
  max_sample_retries: number;
  budget: { max_cost_usd: number | null; max_total_tokens: number | null };
  sample_limit: number | null;
  baseline_run_id: string | null;
  regression_thresholds: RegressionThreshold[];
}

export interface MetricResult {
  metric: string;
  status: MetricStatus;
  value: number | null;
  passed: boolean | null;
  kind: MetricKind;
  normalized: boolean;
  higher_is_better: boolean;
  details: JsonObject;
}

export type CellStatus = "COMPLETED" | "FAILED" | "CANCELLED" | "SKIPPED" | "PENDING" | string;

export interface SampleResult {
  id: string;
  model: string;
  sample_key: string;
  status: CellStatus;
  passed: boolean | null;
  output_text: string | null;
  failure_category: string | null;
  error: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  tokens_estimated: boolean;
  cost_usd: number | null;
  attempts: number;
  metrics: MetricResult[];
  input_preview: string;
  category: string | null;
}

export interface TraceEvent {
  seq: number;
  type: string;
  name: string | null;
  timestamp?: string | null;
  duration_ms?: number | null;
  payload?: unknown;
  error?: string | null;
}

export interface SampleResultDetail {
  id: string;
  run_id: string;
  model: string;
  sample: EvaluationSample | null;
  status: CellStatus;
  passed: boolean | null;
  prompt: string | null;
  output_text: string | null;
  structured_output: unknown;
  tool_calls: unknown[] | null;
  failure_category: string | null;
  error: string | null;
  finish_reason: string | null;
  request_id: string | null;
  usage: { input_tokens: number | null; output_tokens: number | null; estimated: boolean };
  latency_ms: number | null;
  ttft_ms: number | null;
  cost_usd: number | null;
  attempts: number;
  metrics: MetricResult[];
  trace: TraceEvent[];
  other_models: { id: string; model: string; status: CellStatus; passed: boolean | null }[];
}

export interface RunMetrics {
  run_id: string;
  status: RunStatus;
  models: { model: string; summary: ModelSummary; metrics: MetricAggregate[] }[];
}

// ---------------------------------------------------------------- comparison

export interface PairedComparison {
  n_pairs: number;
  mean_a: number | null;
  mean_b: number | null;
  mean_delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  p_value: number | null;
  test: string;
  significant: boolean;
  wins_a: number;
  wins_b: number;
  ties: number;
}

export interface McNemar {
  only_a_correct: number;
  only_b_correct: number;
  discordant: number;
  p_value: number | null;
}

export interface MetricComparison {
  metric: string;
  higher_is_better: boolean;
  comparison: PairedComparison | null;
  mcnemar: McNemar | null;
  verdict: string;
}

export type CompareOutcome = "both_pass" | "only_a" | "only_b" | "both_fail" | "incomparable" | string;

export interface ComparedSample {
  sample_id: string;
  status_a: string | null;
  status_b: string | null;
  output_a: string | null;
  output_b: string | null;
  values: Record<string, [number | null, number | null]>;
  outcome: CompareOutcome;
}

export interface Comparison {
  label_a: string;
  label_b: string;
  n_common: number;
  n_only_a: number;
  n_only_b: number;
  metrics: MetricComparison[];
  outcomes: Record<string, number>;
  samples: ComparedSample[];
  notes: string[];
}

export interface RegressionViolation {
  metric: string;
  rule: string;
  baseline: number | null;
  candidate: number | null;
  limit: number | null;
  message: string;
}

export interface RegressionResult {
  baseline_run_id: string;
  comparison: Comparison;
  gate: { passed: boolean; violations: RegressionViolation[]; checked: string[]; skipped: unknown[] };
}

// ---------------------------------------------------------------- overview / reports

export interface OverviewRecentRun {
  id: string;
  name: string;
  status: RunStatus;
  created_at: string;
  finished_at: string | null;
  completed_cells: number;
  total_cells: number;
  failed_cells: number;
  is_mock: boolean;
  models: { name: string; pass_rate: number | null; composite_score: number | null; latency_ms_p50: number | null }[];
}

export interface OverviewHistoryPoint {
  run_id: string;
  run_name: string;
  finished_at: string | null;
  model: string;
  pass_rate: number | null;
  composite_score: number | null;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  cells_per_second: number | null;
}

export interface Overview {
  runs: { total: number; by_status: Record<string, number> };
  models: { registered: number; evaluated: number };
  datasets: { total: number; versions: number; samples_latest: number; synthetic: number };
  results: {
    cells: number;
    completed: number;
    failed: number;
    passed: number;
    not_passed: number;
    input_tokens: number;
    output_tokens: number;
    cost_usd: number | null;
    pass_rate: number | null;
    failure_rate: number | null;
    mean_latency_ms: number | null;
  };
  tokens_note: string;
  recent_runs: OverviewRecentRun[];
  history: OverviewHistoryPoint[];
  model_quality: { model: string; runs: number; is_mock: boolean; mean_pass_rate: number | null; mean_latency_ms_p50: number | null }[];
  labs: Record<string, number>;
}

export interface ReportItem {
  kind: string;
  id: string;
  name: string;
  status: RunStatus;
  finished_at: string | null;
  config_checksum: string;
  has_baseline: boolean;
  report_url: string;
  log_url: string;
}

export interface ReportIndex {
  formats: string[];
  optional_formats: Record<string, string>;
  items: ReportItem[];
}

// ---------------------------------------------------------------- human review

export type AnnotatorType = "human" | "automated" | "synthetic";
export type ReviewStatus = "open" | "needs_adjudication" | "resolved" | "invalid";
export type ReviewOutcome = "preference" | "tie" | "insufficient_evidence" | "invalid_comparison";

export interface RubricCriterion {
  key: string;
  label: string;
  description?: string;
  requires_rationale?: boolean;
}

export interface ReviewMeta {
  scale: { value: number; canonical_label: string }[];
  blind_scale_labels: Record<string, string>;
  outcomes: ReviewOutcome[];
  default_rubric: RubricCriterion[];
  min_rationale_chars: number;
}

export interface ReviewBatch {
  batch: string;
  total: number;
  open: number;
  needs_adjudication: number;
  resolved: number;
  invalid: number;
  annotated_by_me?: number;
}

export interface ReviewItem {
  id: string;
  project_id: string;
  batch: string;
  kind: "response" | "coding";
  status: ReviewStatus;
  task_prompt_preview: string;
  required_reviews: number;
  annotation_counts: Record<AnnotatorType, number>;
  annotated_by_me: boolean;
  is_calibration: boolean;
  data_origin: "synthetic" | "real";
  source_type: string;
  adjudicated: boolean;
  created_at: string;
}

export interface CandidateMetric {
  value: number | null;
  status?: MetricStatus;
  kind?: MetricKind;
}

export interface TestResultItem {
  suite?: string | null;
  name?: string | null;
  outcome?: string | null;
  message?: string | null;
}

export interface BlindResponse {
  output_text?: string;
  diff?: string | null;
  test_results?: TestResultItem[] | null;
  metrics?: Record<string, CandidateMetric | number | string | null> | null;
  trace?: TraceEvent[] | null;
  extra?: JsonObject;
}

export interface Candidate extends BlindResponse {
  label: string;
  sample_result_id?: string;
  attempt_id?: string;
}

export interface CriterionRating {
  winner: "1" | "2" | "tie" | "na";
  rationale: string;
}

export interface BlindReview {
  id: string;
  batch: string;
  kind: "response" | "coding";
  status: ReviewStatus;
  task_prompt: string;
  reference: string | null;
  response_1: BlindResponse;
  response_2: BlindResponse;
  rubric: RubricCriterion[];
  data_origin: "synthetic" | "real";
  is_calibration: boolean;
  my_annotation: {
    outcome: ReviewOutcome;
    preference: number | null;
    criteria: Record<string, CriterionRating>;
    rationale: string;
    revision: number;
  } | null;
}

export interface AnnotationIn {
  outcome: ReviewOutcome;
  preference: number | null;
  criteria: Record<string, CriterionRating>;
  rationale: string;
  time_spent_s: number | null;
}

export interface Annotation {
  id: string;
  review_id: string;
  reviewer: string;
  annotator_type: AnnotatorType;
  revision: number;
  is_current: boolean;
  outcome: ReviewOutcome;
  preference: number | null;
  preference_label: string | null;
  a_shown_first: boolean;
  criteria: Record<string, { winner: string; rationale?: string }>;
  rationale: string;
  time_spent_s: number | null;
  created_at: string;
}

export interface ReviewDetail extends ReviewItem {
  task_prompt: string;
  reference: string | null;
  candidate_a: Candidate;
  candidate_b: Candidate;
  rubric: RubricCriterion[];
  gold_preference: number | null;
  consensus: { status: string; direction: string | null; mean_preference: number | null; n_annotations: number; spread: number | null };
  adjudication: { outcome: ReviewOutcome; preference: number | null; note: string } | null;
  annotations: Annotation[];
  history: Annotation[];
}

export interface AgreementPair {
  reviewer_a: string;
  reviewer_b: string;
  n_common: number;
  percent_agreement_direction: number | null;
  percent_agreement_exact: number | null;
  cohen_kappa_direction: number | null;
  weighted_kappa_ordinal: number | null;
  n_ordinal: number;
}

export interface AgreementStats {
  annotator_type: AnnotatorType;
  agreement: {
    n_items: number;
    n_annotations: number;
    reviewers: string[];
    pairs: AgreementPair[];
    mean_percent_agreement: number | null;
    mean_cohen_kappa: number | null;
    mean_weighted_kappa: number | null;
    krippendorff_alpha_ordinal: number | null;
    krippendorff_alpha_nominal: number | null;
    notes: string[];
  };
  position_bias: { n: number; first_position_preferred: number; first_position_rate: number | null; p_value: number | null };
  calibration: JsonObject[];
  status_counts: Record<ReviewStatus, number>;
}
