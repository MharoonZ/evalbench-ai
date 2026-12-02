"use client";

import { keepPreviousData } from "@tanstack/react-query";

import { isActiveStatus, useApiQuery } from "../hooks";
import type { JsonObject, Page } from "../types";
import { useJobPolling } from "../use-job-polling";

/** ML laboratory — shapes of apps/api/evalbench_api/routers/ml.py (results come from eval_engine.ml). */

export type MlTaskType = "classification" | "regression" | "clustering";

export interface MlEda {
  n_rows: number;
  n_features: number;
  n_numeric: number;
  n_categorical: number;
  target: string | null;
  missing_cells: number;
  missing_fraction: number;
  missing_by_feature: Record<string, number>;
  duplicate_rows: number;
  numeric_stats: { feature: string; count: number; missing: number; n_unique: number; mean: number | null; std: number | null; min: number | null; q25: number | null; median: number | null; q75: number | null; max: number | null; skew: number | null }[];
  categorical_stats: JsonObject[];
  class_distribution: { label: string; count: number; fraction: number }[] | null;
  imbalance_ratio: number | null;
  target_stats: JsonObject | null;
  top_correlations: { feature_a: string; feature_b: string; pearson: number }[];
  target_correlations: { feature: string; pearson: number }[] | JsonObject[];
  truncated_features: number;
  issues: (string | { level?: string; message: string; field?: string })[];
}
export interface MlDataset {
  id: string;
  kind: "bundled" | "custom";
  name: string;
  display_name: string;
  task_type: MlTaskType;
  source: string;
  is_synthetic: boolean;
  description: string;
  provenance: string | null;
  license: string | null;
  target: string | null;
  n_rows: number;
  n_features: number;
  class_names: string[] | null;
  fingerprint: string | null;
  artifact_id: string | null;
  created_at: string | null;
  eda?: MlEda | null;
}
export interface MlHyperparameter {
  name: string;
  type: string;
  default: unknown;
  low: number | null;
  high: number | null;
  log: boolean;
  choices: unknown[] | null;
  nullable: boolean;
  description: string;
}
export interface MlAlgorithm {
  name: string;
  display_name: string;
  family: string;
  task_types: MlTaskType[];
  description: string;
  hyperparameters: MlHyperparameter[];
  default_search_grid: Record<string, unknown[]>;
  supports_probability: boolean;
  native_importance: string | null;
  requires: string | null;
  available: boolean;
  unavailable_reason: string | null;
}
export interface MlAlgorithms {
  items: MlAlgorithm[];
  total: number;
  primary_metric: Record<string, string>;
  higher_is_better: Record<string, boolean>;
  search_methods: string[];
}
export interface MlGroup {
  group_id: string;
  name: string;
  dataset_name: string;
  task_type: MlTaskType;
  seed: number;
  created_at: string;
  n_experiments: number;
  status_counts: Record<string, number>;
  algorithms: string[];
  primary_metric: string | null;
  best: { experiment_id: string; algorithm: string; metric: string; value: number | null } | null;
}
export interface MlExperiment {
  id: string;
  project_id: string;
  group_id: string;
  name: string;
  status: string;
  error: string | null;
  cancel_requested: boolean;
  task_type: MlTaskType;
  algorithm: string;
  dataset_name: string;
  dataset_is_synthetic: boolean;
  seed: number;
  primary_metric: string | null;
  metrics: Record<string, number | null>;
  model_artifact_id: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}
export type MlSplitMetrics = { n: number; labels?: string[]; confusion_matrix?: number[][]; per_class?: { label: string; precision: number | null; recall: number | null; f1: number | null; support: number; roc_auc: number | null; pr_auc: number | null }[]; unavailable?: Record<string, string> } & Record<string, unknown>;
export interface MlCurve {
  label: string;
  x: number[];
  y: number[];
  area: number | null;
  n_points_original: number;
}
export interface MlCalibration {
  kind: string;
  label: string | null;
  n_bins: number;
  ece: number | null;
  mce: number | null;
  bins: { lower: number; upper: number; count: number; mean_confidence: number | null; observed_frequency: number | null }[];
}
export interface MlSlice {
  feature: string;
  slice: string;
  kind: string;
  support: number;
  metric: number | null;
  overall: number | null;
  gap: number | null;
  ci_low: number | null;
  ci_high: number | null;
}
export interface MlResults {
  params: JsonObject;
  config_checksum: string;
  dataset: { name: string; source: string; is_synthetic: boolean; n_rows: number; n_features: number; target: string | null; class_names: string[] | null; fingerprint: string };
  split: { n_train: number; n_validation: number; n_development?: number; n_test: number; test_size: number; val_size: number; stratified: boolean; seed: number; test_fingerprint: string } & JsonObject;
  metrics: { train: MlSplitMetrics | null; validation: MlSplitMetrics | null; test: MlSplitMetrics | null; clustering: ({ n: number; n_clusters: number; silhouette: number | null; davies_bouldin: number | null; inertia: number | null; cluster_sizes: number[]; adjusted_rand_index: number | null; unavailable?: Record<string, string> } & JsonObject) | null };
  confidence_intervals: Record<string, { estimate: number; ci_low: number; ci_high: number; n: number; confidence: number; n_resamples: number }>;
  cv: { folds: number; stratified: boolean; fingerprint: string; metrics_mean: Record<string, number>; metrics_std: Record<string, number>; fold_results: { fold: number; n_train: number; n_test: number; metrics: Record<string, number | null> }[]; selection_bias_note: string | null } | null;
  search: { method: string; strategy: string; scoring: string; n_candidates: number; n_failed: number; best_params: JsonObject; best_score: number | null; candidates: { rank: number | null; params: JsonObject; mean_score: number | null; std_score: number | null; failed: boolean; error?: string | null }[] } | null;
  diagnostics: {
    roc_curves: MlCurve[];
    pr_curves: MlCurve[];
    calibration: MlCalibration[];
    residuals: ({ n: number; mean: number; std: number; min: number; median: number; max: number; skewness: number | null; excess_kurtosis: number | null; normality: { test: string; statistic: number | null; p_value: number | null; normal_at_5pct: boolean | null; reason: string | null } | null; heteroscedasticity_spearman: number | null; heteroscedasticity_p_value: number | null; predicted: number[]; residuals: number[]; histogram_edges: number[]; histogram_counts: number[] } & JsonObject) | null;
    error_slices: { metric: string; overall: number | null; min_support: number; n_slices_evaluated: number; n_slices_below_support: number; worst: MlSlice[] } | null;
    learning_curve: { scoring: string; folds: number; train_sizes: number[]; train_mean: (number | null)[]; train_std: (number | null)[]; validation_mean: (number | null)[]; validation_std: (number | null)[] } | null;
    cluster_scan: { n_clusters: number; inertia: number | null; silhouette: number | null; davies_bouldin: number | null }[] | null;
    cluster_projection: { x: number[]; y: number[]; cluster: number[]; explained_variance_ratio: number[] | null } | null;
    unavailable: Record<string, string>;
  } | null;
  feature_importance: { native_kind: string | null; native: { feature: string; importance: number; signed: number | null }[]; native_unavailable_reason: string | null; permutation_scoring: string | null; permutation_repeats: number | null; permutation: { feature: string; mean: number; std: number }[]; permutation_unavailable_reason: string | null; truncated: number } | null;
  training_history: { epoch: number; train_loss: number | null; val_loss: number | null; val_metric: number | null; lr: number | null; is_best: boolean }[];
  training_summary: ({ device: string; gpu_path_tested: boolean; epochs_run: number; max_epochs: number; best_epoch: number; stopped_early: boolean; patience: number; val_metric: string; n_parameters: number; loss: string } & JsonObject) | null;
  model: ({ algorithm: string; model_sha256?: string; model_size_bytes?: number } & JsonObject) | null;
  notes: string[];
  warnings: string[];
  timing_seconds: Record<string, number>;
}
export interface MlExperimentDetail extends MlExperiment {
  config: JsonObject;
  results: Partial<MlResults> | null;
  manifest: JsonObject | null;
}
export interface MlPairwise {
  a: string;
  b: string;
  same_test_set: boolean;
  same_cv_folds: boolean;
  test_set: { loss: string; n: number; mean_loss_a: number; mean_loss_b: number; mean_delta: number; ci_low: number | null; ci_high: number | null; p_value_bootstrap: number | null; p_value_permutation: number | null; mcnemar: { only_a_correct: number; only_b_correct: number; discordant: number; p_value: number | null } | null } | null;
  primary_test: string | null;
  p_value: number | null;
  p_value_holm: number | null;
  significant: boolean | null;
  better: string | null;
  cv_metric: string | null;
  cv_ttest: { n_folds: number; mean_delta: number | null; t_statistic: number | null; p_value: number | null; df: number | null; reason: string | null } | null;
  notes: string[];
}
export interface MlComparison {
  group_id?: string;
  experiments: { id: string; name: string; algorithm: string; status: string }[];
  excluded: ({ id?: string; name?: string; reason?: string } & JsonObject)[];
  comparison: {
    task_type: MlTaskType;
    primary_metric: string;
    higher_is_better: Record<string, boolean>;
    metric_names: string[];
    rows: { key: string; name: string; algorithm: string; params: JsonObject; metrics: Record<string, number | null>; confidence_intervals: Record<string, [number, number]>; cv_mean: Record<string, number> | null; cv_std: Record<string, number> | null; rank: number | null }[];
    best: Record<string, string | null>;
    pairwise: MlPairwise[];
    alpha: number;
    notes: string[];
  } | null;
}
export interface MlAlgorithmSpecIn {
  algorithm: string;
  params: JsonObject;
  search: { method: "none" | "grid" | "random"; param_grid: JsonObject; n_iter: number; use_default_grid: boolean };
}

export const useMlDatasets = (projectId: string, includeEda = false) => useApiQuery<{ items: MlDataset[]; total: number }>(["ml", "datasets", projectId, includeEda], "/ml/datasets", { project_id: projectId, include_eda: includeEda }, { enabled: !!projectId });
export const useMlAlgorithms = () => useApiQuery<MlAlgorithms>(["ml", "algorithms"], "/ml/algorithms", undefined, { staleTime: 300_000 });
export const useMlGroups = (projectId: string) =>
  useApiQuery<{ items: MlGroup[]; total: number }>(["ml", "groups", projectId], "/ml/groups", { project_id: projectId, limit: 200 }, {
    enabled: !!projectId,
    refetchInterval: (q) => (q.state.data?.items.some((g) => Object.keys(g.status_counts).some(isActiveStatus)) ? 2000 : false),
  });
export const useMlExperiments = (projectId: string, params: { group_id?: string; status?: string; task_type?: string; limit: number; offset: number }) =>
  useApiQuery<Page<MlExperiment>>(["ml", "list", projectId, params], "/ml/experiments", { project_id: projectId, ...params }, {
    enabled: !!projectId,
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => isActiveStatus(r.status)) ? 2000 : false),
  });
export const useMlExperiment = (id: string) => useJobPolling<MlExperimentDetail>(["ml", "detail", id], `/ml/experiments/${id}`, { enabled: !!id });
export const useMlGroupComparison = (groupId: string, enabled = true) => useApiQuery<MlComparison>(["ml", "comparison", groupId], `/ml/groups/${groupId}/comparison`, undefined, { enabled: enabled && !!groupId, retry: false });
