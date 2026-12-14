"""Central configuration shared by all project scripts.

Paths are resolved relative to the project root, so scripts can be run from
any working directory without changing folder.
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

LABELS_CSV = ANNOTATIONS_DIR / "labels.csv"
DATASET_REPORT_MD = REPORTS_DIR / "dataset_inventory.md"
DATASET_REPORT_JSON = REPORTS_DIR / "dataset_inventory.json"
SPLITS_JSON = PROCESSED_DIR / "splits.json"
SPLITS_CSV = PROCESSED_DIR / "splits.csv"
SPLIT_REPORT_MD = REPORTS_DIR / "split_report.md"
ENVIRONMENT_TXT = REPORTS_DIR / "environment.txt"

# The archives were already extracted into these two top-level folders.
# The extra nesting (normal/normal, shoplifting/shoplifting) is expected.
RAW_CLASS_DIRS = {
    "Normal": PROJECT_ROOT / "normal",
    "Shoplifting": PROJECT_ROOT / "shoplifting",
}

CLASS_NAMES = ("Normal", "Shoplifting")
LABEL_SOURCE = "Zenodo_dataset"
DATASET_DOI = "https://doi.org/10.5281/zenodo.10149996"

# Counts reported on the Zenodo landing page. Kept only for comparison.
PUBLISHED_COUNTS = {
    "Normal": 360,
    "Shoplifting": 460,
    "Total": 790,
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".wmv",
    ".flv",
}

# Filenames look like "main282_Trim7.mp4". "main282" is the original
# recording ID. All clips from one recording must stay in the same split.
GROUP_PATTERN = re.compile(r"^(main\d+)", re.IGNORECASE)

SPLIT_NAMES = ("train", "validation", "test")
RANDOM_SEED = 42
N_SPLITS = 7
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Feature extraction settings (used from Phase 3 onward).
FEATURE_MODEL = "resnet18"
FEATURE_WEIGHTS = "IMAGENET1K_V1"
FRAMES_PER_VIDEO = 8
FRAME_SIZE = 224
RESIZE_SIZE = 256
FEATURE_BATCH_SIZE = 16
FEATURE_DIM = 512 * 2  # mean + standard deviation of 512-d ResNet-18 features
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_CACHE_VERSION = 1

FEATURES_DIR = PROCESSED_DIR / "features"
FEATURES_NPZ = PROCESSED_DIR / "features.npz"
# The public manifest is the portable copy tracked by Git. The original
# Phase 3 manifest remains on disk for the frozen Phase 5 hash check, but it
# contains local absolute paths and is intentionally ignored by Git.
FEATURES_MANIFEST = PROCESSED_DIR / "features_manifest.public.json"
FROZEN_FEATURES_MANIFEST = PROCESSED_DIR / "features_manifest.json"
FEATURE_INDEX_CSV = PROCESSED_DIR / "features_index.csv"
FEATURE_REPORT_MD = REPORTS_DIR / "feature_extraction_report.md"
FEATURE_FAILURES_CSV = REPORTS_DIR / "feature_extraction_failures.csv"

# Phase 4 baseline training outputs.
MODEL_PIPELINE = MODELS_DIR / "baseline_pipeline.joblib"
MODEL_METADATA = MODELS_DIR / "model_metadata.json"
TRAINING_DATA_CHECK_JSON = PROCESSED_DIR / "training_data_check.json"
VALIDATION_RESULTS_JSON = REPORTS_DIR / "validation_results.json"
VALIDATION_RESULTS_CSV = REPORTS_DIR / "validation_results.csv"
VALIDATION_PER_CLASS_CSV = REPORTS_DIR / "validation_per_class_metrics.csv"
VALIDATION_PREDICTIONS_CSV = REPORTS_DIR / "validation_predictions_selected.csv"
VALIDATION_CONFUSION_PNG = REPORTS_DIR / "validation_confusion_matrices.png"
VALIDATION_REPORT_MD = REPORTS_DIR / "validation_report.md"

# Phase 5 final held-out test evaluation outputs.
TEST_PREDICTIONS_CSV = REPORTS_DIR / "test_predictions.csv"
TEST_EVALUATION_JSON = REPORTS_DIR / "test_evaluation.json"
TEST_EVALUATION_SUMMARY_CSV = REPORTS_DIR / "test_vs_validation_metrics.csv"
TEST_PER_CLASS_CSV = REPORTS_DIR / "test_per_class_metrics.csv"
TEST_CONFUSION_PNG = REPORTS_DIR / "test_confusion_matrix.png"
TEST_REPORT_MD = REPORTS_DIR / "test_evaluation_report.md"

# Phase 6 error analysis and local review outputs.
PHASE6_REPORT_MD = REPORTS_DIR / "phase6_error_analysis.md"
VALIDATION_ERROR_CSV = REPORTS_DIR / "validation_error_analysis.csv"
TEST_ERROR_CSV = REPORTS_DIR / "test_error_analysis.csv"
PHASE6_VIDEO_METRICS_CSV = REPORTS_DIR / "phase6_video_metrics.csv"
PHASE6_GROUP_SUMMARY_CSV = REPORTS_DIR / "phase6_group_summary.csv"
PHASE6_ANALYSIS_JSON = REPORTS_DIR / "phase6_analysis_data.json"
ERROR_REVIEW_DIR = REPORTS_DIR / "error_review"

# Phase 7 validation-only temporal-pooling experiment outputs.
PHASE7_PLAN_MD = REPORTS_DIR / "phase7_experiment_plan.md"
PHASE7_TEMPORAL_DIR = PROCESSED_DIR / "phase7_temporal"
PHASE7_TEMPORAL_FEATURES_NPZ = PHASE7_TEMPORAL_DIR / "temporal_features.npz"
PHASE7_TEMPORAL_MANIFEST = PHASE7_TEMPORAL_DIR / "temporal_features_manifest.json"
PHASE7_FEATURE_DIM = 512 * 3
PHASE7_BASELINE_ARTIFACTS_JSON = REPORTS_DIR / "phase7_baseline_artifacts.json"
PHASE7_COMPARISON_JSON = REPORTS_DIR / "phase7_validation_comparison.json"
PHASE7_COMPARISON_CSV = REPORTS_DIR / "phase7_validation_comparison.csv"
PHASE7_PREDICTIONS_CSV = REPORTS_DIR / "phase7_validation_predictions.csv"
PHASE7_BOOTSTRAP_CSV = REPORTS_DIR / "phase7_bootstrap_differences.csv"
PHASE7_CONFUSION_PNG = REPORTS_DIR / "phase7_confusion_matrices.png"
PHASE7_REPORT_MD = REPORTS_DIR / "phase7_experiment_report.md"

# Phase 8 readiness, reproducibility, and local demonstration outputs.
PHASE8_READINESS_REPORT_MD = REPORTS_DIR / "phase8_readiness_report.md"
PHASE8_READINESS_JSON = REPORTS_DIR / "phase8_readiness.json"
PHASE8_PYTEST_TXT = REPORTS_DIR / "phase8_pytest.txt"

SPLIT_ALGORITHM = "StratifiedGroupKFold + exhaustive val/test fold-pair search"

# Phase 9 per-frame temporal features and group-aware neural classifier.
TEMPORAL_FRAMES_PER_VIDEO = 24
TEMPORAL_MIN_FRAMES = 16
TEMPORAL_MAX_FRAMES = 32
TEMPORAL_FRAME_DIM = 512
TEMPORAL_FEATURE_CACHE_VERSION = 1
TEMPORAL_CACHE_SCHEMA_VERSION = 1
TEMPORAL_DIR = FEATURES_DIR / "temporal"
TEMPORAL_CACHE_DIR = TEMPORAL_DIR / "cache"
TEMPORAL_FEATURES_NPZ = TEMPORAL_DIR / "temporal_features.npz"
TEMPORAL_MANIFEST = TEMPORAL_DIR / "temporal_features_manifest.json"
TEMPORAL_INDEX_CSV = TEMPORAL_DIR / "temporal_features_index.csv"
TEMPORAL_FAILURES_CSV = TEMPORAL_DIR / "temporal_features_failures.csv"
TEMPORAL_FEATURE_REPORT_MD = REPORTS_DIR / "temporal_feature_extraction_report.md"
TEMPORAL_GROUP_FOLDS_CSV = TEMPORAL_DIR / "temporal_group_folds.csv"

TEMPORAL_MODEL_DIR = MODELS_DIR / "temporal"
TEMPORAL_MODEL_PATH = TEMPORAL_MODEL_DIR / "temporal_classifier.pt"
TEMPORAL_SCALER_PATH = TEMPORAL_MODEL_DIR / "temporal_scaler.joblib"
TEMPORAL_MODEL_METADATA = TEMPORAL_MODEL_DIR / "temporal_model_metadata.json"
TEMPORAL_VALIDATION_RESULTS_JSON = REPORTS_DIR / "temporal_validation_results.json"
TEMPORAL_VALIDATION_RESULTS_CSV = REPORTS_DIR / "temporal_validation_results.csv"
TEMPORAL_VALIDATION_PREDICTIONS_CSV = REPORTS_DIR / "temporal_validation_predictions.csv"
TEMPORAL_OOF_PREDICTIONS_CSV = REPORTS_DIR / "temporal_oof_predictions.csv"
TEMPORAL_TRAINING_REPORT_MD = REPORTS_DIR / "temporal_training_report.md"


def source_group_from_filename(filename: str) -> str:
    """Derive the original recording ID from a clip filename.

    Falls back to the filename stem for the four non-standard names in the
    dataset (for example main301_Trim.mp4 -> main301, which still matches).
    """
    name = Path(filename).name
    match = GROUP_PATTERN.match(name)
    if match:
        return match.group(1).lower()
    return Path(name).stem.lower()


def relative_posix(path: Path) -> str:
    """Return a stable, OS-independent path relative to the project root.

    Directory compatibility links must not be resolved to their external
    targets, otherwise the returned path would leave the project tree.
    """
    return path.absolute().relative_to(PROJECT_ROOT.absolute()).as_posix()
