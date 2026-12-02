"""Classical machine-learning laboratory (CPU): datasets, leakage-safe pipelines, a strict
train/validation/test protocol, metrics, diagnostics, statistics and a PyTorch MLP reference loop.

See ``docs/ml-training-and-validation.md`` for the methodology.
"""

from eval_engine.classical_ml.algorithms import (
    AlgorithmInfo,
    HyperparameterSpec,
    build_estimator,
    build_pipeline,
    build_preprocessor,
    get_algorithm,
    list_algorithms,
    resolved_params,
    transformed_feature_names,
    validate_params,
)
from eval_engine.classical_ml.compare import (
    ComparisonResult,
    ComparisonRow,
    PairwiseComparison,
    compare_experiments,
)
from eval_engine.classical_ml.config import (
    AlgorithmSpec,
    BootstrapConfig,
    CVConfig,
    DatasetSpec,
    DiagnosticsConfig,
    ExperimentCancelled,
    ExperimentConfig,
    ExperimentGroupConfig,
    MLConfigError,
    MLError,
    MLUnavailableError,
    SearchConfig,
    SplitConfig,
    load_experiment_config,
    parse_group_config,
)
from eval_engine.classical_ml.data import (
    DatasetError,
    DatasetInfo,
    DatasetIssue,
    DatasetValidation,
    EDASummary,
    TabularDataset,
    dataset_from_frame,
    eda_summary,
    list_bundled_datasets,
    load_bundled_dataset,
    load_csv_dataset,
    load_dataset,
    validate_csv,
)
from eval_engine.classical_ml.diagnostics import (
    CalibrationCurve,
    CurveSeries,
    ErrorSliceAnalysis,
    LearningCurve,
    ResidualAnalysis,
    calibration_curve,
    error_slice_analysis,
    expected_calibration_error,
    residual_analysis,
    roc_pr_curves,
)
from eval_engine.classical_ml.experiment import (
    DataSplit,
    TrainedExperiment,
    cross_validate_pipeline,
    make_split,
    run_experiment,
    run_group,
    run_search,
    save_experiment,
    train_experiment,
)
from eval_engine.classical_ml.importance import (
    FeatureImportance,
    native_importance,
    permutation_feature_importance,
)
from eval_engine.classical_ml.metrics import (
    ClassificationMetrics,
    ClusteringMetrics,
    RegressionMetrics,
    brier_score,
    classification_metrics,
    clustering_metrics,
    regression_metrics,
)
from eval_engine.classical_ml.persistence import (
    ModelLoadError,
    ModelMetadata,
    dump_model_bytes,
    load_model,
    load_model_bytes,
    predict_records,
    save_model,
)
from eval_engine.classical_ml.results import ExperimentResult
from eval_engine.classical_ml.stats import (
    CorrectedTTest,
    PairedTestSetComparison,
    bootstrap_metric_ci,
    compare_on_test_set,
    corrected_resampled_ttest,
    holm_adjust,
)
from eval_engine.classical_ml.torch_mlp import TorchMLPClassifier, TorchMLPRegressor, select_device

__all__ = [
    "AlgorithmInfo", "AlgorithmSpec", "BootstrapConfig", "CVConfig", "CalibrationCurve", "ClassificationMetrics",
    "ClusteringMetrics", "ComparisonResult", "ComparisonRow", "CorrectedTTest", "CurveSeries", "DataSplit",
    "DatasetError", "DatasetInfo", "DatasetIssue", "DatasetSpec", "DatasetValidation", "DiagnosticsConfig",
    "EDASummary", "ErrorSliceAnalysis", "ExperimentCancelled", "ExperimentConfig", "ExperimentGroupConfig",
    "ExperimentResult", "FeatureImportance", "HyperparameterSpec", "LearningCurve", "MLConfigError", "MLError",
    "MLUnavailableError", "ModelLoadError", "ModelMetadata", "PairedTestSetComparison", "PairwiseComparison",
    "RegressionMetrics", "ResidualAnalysis", "SearchConfig", "SplitConfig", "TabularDataset", "TorchMLPClassifier",
    "TorchMLPRegressor", "TrainedExperiment", "bootstrap_metric_ci", "brier_score", "build_estimator",
    "build_pipeline", "build_preprocessor", "calibration_curve", "classification_metrics", "clustering_metrics",
    "compare_experiments", "compare_on_test_set", "corrected_resampled_ttest", "cross_validate_pipeline",
    "dataset_from_frame", "dump_model_bytes", "eda_summary", "error_slice_analysis", "expected_calibration_error",
    "get_algorithm", "holm_adjust", "list_algorithms", "list_bundled_datasets", "load_bundled_dataset",
    "load_csv_dataset", "load_dataset", "load_experiment_config", "load_model", "load_model_bytes", "make_split",
    "native_importance", "parse_group_config", "permutation_feature_importance", "predict_records",
    "regression_metrics", "residual_analysis", "resolved_params", "roc_pr_curves", "run_experiment", "run_group",
    "run_search", "save_experiment", "save_model", "select_device", "train_experiment", "transformed_feature_names",
    "validate_csv", "validate_params",
]  # fmt: skip
