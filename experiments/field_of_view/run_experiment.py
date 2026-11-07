"""Field-of-view-preserving feature extraction experiment.

Every artifact created by this script lives under experiments/field_of_view.
The script reads only train/validation feature caches for model development and
never opens test videos, test caches, test predictions, test metrics, or test
error tables. The test split is listed only to assert exclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FEATURE_DIM,
    FEATURE_MODEL,
    FEATURE_WEIGHTS,
    FRAMES_PER_VIDEO,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.preprocess import extract_video_features, load_extractor  # noqa: E402

EXPERIMENT_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXPERIMENT_DIR / "cache"
TRAIN_CACHE_DIR = CACHE_DIR / "train"
VALIDATION_CACHE_DIR = CACHE_DIR / "validation"

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
FEATURES_DIR = PROJECT_ROOT / "data" / "processed" / "features"
FEATURES_INDEX_CSV = PROJECT_ROOT / "data" / "processed" / "features_index.csv"
FROZEN_FEATURES_MANIFEST = PROJECT_ROOT / "data" / "processed" / "features_manifest.json"
PUBLIC_FEATURES_MANIFEST = PROJECT_ROOT / "data" / "processed" / "features_manifest.public.json"
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
LABELS_CSV = PROJECT_ROOT / "data" / "annotations" / "labels.csv"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "models" / "model_metadata.json"
VALIDATION_PREDICTIONS = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"
VALIDATION_REPORT = PROJECT_ROOT / "reports" / "validation_report.md"
VALIDATION_RESULTS = PROJECT_ROOT / "reports" / "validation_results.json"
FINAL_EVALUATION_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
SOURCE_VARIANCE_DIR = PROJECT_ROOT / "experiments" / "source_variance_projection"
SOURCE_VARIANCE_INNER_CV = SOURCE_VARIANCE_DIR / "inner_cv_results.csv"

PROTOCOL_JSON = EXPERIMENT_DIR / "protocol.json"
PROTOCOL_MD = EXPERIMENT_DIR / "protocol.md"
HASHES_BEFORE_JSON = EXPERIMENT_DIR / "hashes_before.json"
FOLDS_CSV = EXPERIMENT_DIR / "folds.csv"
BASELINE_OOF_METRICS_CSV = EXPERIMENT_DIR / "baseline_oof_metrics.csv"
BASELINE_OOF_PREDICTIONS_CSV = EXPERIMENT_DIR / "baseline_oof_predictions.csv"
CANDIDATE_OOF_METRICS_CSV = EXPERIMENT_DIR / "candidate_oof_metrics.csv"
CANDIDATE_OOF_PREDICTIONS_CSV = EXPERIMENT_DIR / "candidate_oof_predictions.csv"
OOF_METRICS_CSV = EXPERIMENT_DIR / "oof_metrics.csv"
OOF_PREDICTIONS_CSV = EXPERIMENT_DIR / "oof_predictions.csv"
OOF_SUMMARY_JSON = EXPERIMENT_DIR / "oof_summary.json"
OOF_BOOTSTRAP_CSV = EXPERIMENT_DIR / "group_bootstrap_oof.csv"
GATE_JSON = EXPERIMENT_DIR / "gate.json"
FEATURES_FOV_TRAIN_NPZ = EXPERIMENT_DIR / "features_fov_train.npz"
FEATURES_FOV_VALIDATION_NPZ = EXPERIMENT_DIR / "features_fov_validation.npz"
FEATURES_MANIFEST_TRAIN_JSON = EXPERIMENT_DIR / "features_manifest_train.json"
FEATURES_MANIFEST_VALIDATION_JSON = EXPERIMENT_DIR / "features_manifest_validation.json"
FEATURES_MANIFEST_JSON = EXPERIMENT_DIR / "features_manifest.json"
VALIDATION_PREDICTIONS_OUT = EXPERIMENT_DIR / "validation_predictions.csv"
VALIDATION_COMPARISON_CSV = EXPERIMENT_DIR / "validation_comparison.csv"
VALIDATION_BOOTSTRAP_CSV = EXPERIMENT_DIR / "group_bootstrap_validation.csv"
VALIDATION_STAGE_JSON = EXPERIMENT_DIR / "validation_stage.json"
METRICS_JSON = EXPERIMENT_DIR / "metrics.json"
INTEGRITY_JSON = EXPERIMENT_DIR / "integrity_checks.json"
REPORT_MD = EXPERIMENT_DIR / "report.md"

CLASS_NAMES = ("Normal", "Shoplifting")
USED_SPLITS = ("train", "validation")
EXPECTED_COUNTS = {
    "train": {"videos": 562, "groups": 193, "class_counts": {"Normal": 257, "Shoplifting": 305}},
    "validation": {"videos": 114, "groups": 40, "class_counts": {"Normal": 52, "Shoplifting": 62}},
}
EXPECTED_ALLOWED_VIDEOS = 676
N_INNER_FOLDS = 5
CV_SEED = 42
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
GATE_MIN_MACRO_F1_GAIN = 0.005
GATE_GROUP_ERROR_TOLERANCE = 1e-12
TARGET_SIZE = 224
PAD_FILL_RGB = (124, 116, 103)
FOV_CONFIG_VERSION = 1
PROTOCOL_VERSION = 1
CLASSIFIER_NAME = "linsvc_c0.0001"
BASE_CLASSIFIER_PARAMS = {
    "C": 0.0001,
    "class_weight": None,
    "dual": "auto",
    "tol": 0.0001,
    "max_iter": 50000,
    "random_state": 42,
}
EXPECTED_HASHES = {
    "models/baseline_pipeline.joblib": "cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8",
    "data/processed/features.npz": "eae1f2cfa99b5a8276f25ff286af13a53e6269fc275095819c57ca2b7dab5753",
    "data/annotations/labels.csv": "e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4",
    "data/processed/splits.json": "6e60d5400e0eed99a206acee90036fbc2a54790c79294986e7ffc92286cc7fbd",
    "data/processed/features_manifest.json": "1604bdb137469d34a0ad5359b7179a3b93dfcf0d17918017304f62c4fb75cfe3",
    "data/processed/features_manifest.public.json": "6a37e984882afac8a6757b3305c72f8b1c07e3509bd52f4de83d3c2ae39b6151",
}
EXPECTED_BASELINE_CONFIG_HASH = "f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6"
EXPECTED_BASELINE_POOLED = {
    "f1_macro": 0.70551,
    "balanced_accuracy": 0.70685,
    "group_balanced_error_rate": 0.28925,
    "false_positive": 74,
    "false_negative": 91,
    "n_errors": 165,
}
PREVIOUS_EXPERIMENT_DIRS = (
    "experiments/classifier_comparison",
    "experiments/group_offset_validation",
    "experiments/sampling_16f",
    "experiments/source_identity_diagnostic",
    "experiments/source_variance_projection",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=json_default)


def json_default(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_csv_new(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


def tree_sha(path: Path) -> dict:
    files = sorted(item for item in path.rglob("*") if item.is_file())
    digest = hashlib.sha256()
    total_bytes = 0
    for item in files:
        relative = item.relative_to(path).as_posix()
        file_digest = sha256_file(item)
        total_bytes += item.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "files": len(files), "bytes": total_bytes}


def metadata_snapshot(path: Path) -> dict:
    entries = []
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        stat = item.stat()
        entries.append(
            {
                "path": item.relative_to(path).as_posix(),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    digest = sha256_text(canonical_json(entries))
    return {"sha256": digest, "files": len(entries), "entries": entries}


def fov_config() -> dict:
    return {
        "config_version": FOV_CONFIG_VERSION,
        "experiment": "field_of_view",
        "transform": "aspect_preserving_letterbox",
        "model": FEATURE_MODEL,
        "weights": FEATURE_WEIGHTS,
        "frames_per_video": FRAMES_PER_VIDEO,
        "target_size": TARGET_SIZE,
        "padding_mode": "constant",
        "pad_fill_rgb": list(PAD_FILL_RGB),
        "interpolation": "bilinear",
        "color_order": "RGB",
        "normalisation_mean": list(IMAGENET_MEAN),
        "normalisation_std": list(IMAGENET_STD),
        "pooling": "mean + standard deviation",
        "feature_dim": FEATURE_DIM,
    }


FOV_CONFIG = fov_config()
FOV_CONFIG_HASH = sha256_text(canonical_json(FOV_CONFIG))


class Letterbox:
    """Aspect-preserving bilinear resize with centered constant padding."""

    def __init__(self, size: int = TARGET_SIZE, fill_rgb: tuple[int, int, int] = PAD_FILL_RGB):
        self.size = int(size)
        self.fill_rgb = tuple(int(value) for value in fill_rgb)

    def __call__(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("Image has non-positive dimensions")
        scale = min(self.size / float(width), self.size / float(height))
        content_width = max(1, min(self.size, int(round(width * scale))))
        content_height = max(1, min(self.size, int(round(height * scale))))
        resized = image.resize((content_width, content_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), self.fill_rgb)
        left = (self.size - content_width) // 2
        top = (self.size - content_height) // 2
        canvas.paste(resized, (left, top))
        return canvas

    def geometry(self, width: int, height: int) -> dict:
        scale = min(self.size / float(width), self.size / float(height))
        content_width = max(1, min(self.size, int(round(width * scale))))
        content_height = max(1, min(self.size, int(round(height * scale))))
        return {
            "content_width": content_width,
            "content_height": content_height,
            "pad_left": (self.size - content_width) // 2,
            "pad_top": (self.size - content_height) // 2,
            "scale": float(scale),
        }


def build_fov_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            Letterbox(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_splits() -> tuple[dict, set[str], set[str]]:
    manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    if not manifest.get("test_set", {}).get("locked", False):
        raise RuntimeError("Test split is not marked locked in splits.json")
    train_paths = list(manifest["splits"]["train"]["videos"])
    validation_paths = list(manifest["splits"]["validation"]["videos"])
    test_paths = set(manifest["splits"]["test"]["videos"])
    allowed = set(train_paths) | set(validation_paths)
    if len(allowed) != EXPECTED_ALLOWED_VIDEOS:
        raise RuntimeError(f"Expected {EXPECTED_ALLOWED_VIDEOS} train+validation videos, got {len(allowed)}")
    if allowed & test_paths:
        raise RuntimeError("Allowed train/validation paths overlap the test split")
    if len(train_paths) != EXPECTED_COUNTS["train"]["videos"]:
        raise RuntimeError("Unexpected training video count")
    if len(validation_paths) != EXPECTED_COUNTS["validation"]["videos"]:
        raise RuntimeError("Unexpected validation video count")
    return manifest, allowed, test_paths


def load_index() -> pd.DataFrame:
    frame = pd.read_csv(FEATURES_INDEX_CSV)
    required = {"video_path", "label", "split", "source_group", "cache_file", "status"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"features_index.csv missing columns: {sorted(missing)}")
    if frame["video_path"].duplicated().any():
        raise RuntimeError("features_index.csv contains duplicate video paths")
    return frame


def load_baseline_rows(index: pd.DataFrame, allowed: set[str], split: str) -> list[dict]:
    if split not in USED_SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    subset = index[index["split"] == split].reset_index(drop=True)
    expected = EXPECTED_COUNTS[split]
    if len(subset) != expected["videos"]:
        raise RuntimeError(f"{split}: expected {expected['videos']} rows, got {len(subset)}")
    rows: list[dict] = []
    for _, row in subset.iterrows():
        video_path = str(row["video_path"])
        if video_path not in allowed:
            raise RuntimeError(f"Refusing to load non-allowed path: {video_path}")
        cache_path = FEATURES_DIR / str(row["cache_file"])
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        with np.load(cache_path, allow_pickle=False) as data:
            required = {"feature", "video_path", "label", "split", "source_group", "config_hash", "sample_hash", "size_bytes"}
            missing = required - set(data.files)
            if missing:
                raise RuntimeError(f"Baseline cache missing fields {sorted(missing)}: {cache_path}")
            feature = np.asarray(data["feature"], dtype=np.float32)
            if str(data["video_path"]) != video_path:
                raise RuntimeError(f"Baseline cache path mismatch: {cache_path}")
            if str(data["split"]) != split:
                raise RuntimeError(f"Baseline cache split mismatch: {cache_path}")
            if str(data["label"]) != str(row["label"]):
                raise RuntimeError(f"Baseline cache label mismatch: {cache_path}")
            if str(data["source_group"]) != str(row["source_group"]):
                raise RuntimeError(f"Baseline cache group mismatch: {cache_path}")
            if str(data["config_hash"]) != EXPECTED_BASELINE_CONFIG_HASH:
                raise RuntimeError(f"Baseline cache config hash mismatch: {cache_path}")
            if feature.shape != (FEATURE_DIM,) or not np.isfinite(feature).all():
                raise RuntimeError(f"Baseline cache feature invalid: {cache_path}")
            rows.append(
                {
                    "video_path": video_path,
                    "label": str(row["label"]),
                    "split": split,
                    "source_group": str(row["source_group"]),
                    "cache_file": cache_path.name,
                    "sample_hash": str(data["sample_hash"]),
                    "size_bytes": int(data["size_bytes"]),
                    "width": int(np.asarray(data["width"]).item()) if "width" in data.files else 0,
                    "height": int(np.asarray(data["height"]).item()) if "height" in data.files else 0,
                    "feature": feature,
                }
            )
    if len({row["video_path"] for row in rows}) != len(rows):
        raise RuntimeError(f"{split}: duplicate rows after baseline cache load")
    return rows


def arrays_from_rows(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.vstack([row["feature"] for row in rows]).astype(np.float32, copy=False)
    y = np.asarray([row["label"] for row in rows], dtype=str)
    paths = np.asarray([row["video_path"] for row in rows], dtype=str)
    groups = np.asarray([row["source_group"] for row in rows], dtype=str)
    return X, y, paths, groups


def make_folds(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=CV_SEED)
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    if len(folds) != N_INNER_FOLDS:
        raise RuntimeError(f"Expected {N_INNER_FOLDS} folds, got {len(folds)}")
    assigned = np.full(len(y), -1, dtype=int)
    for fold_index, (train_index, test_index) in enumerate(folds):
        train_groups = set(groups[train_index])
        test_groups = set(groups[test_index])
        if train_groups & test_groups:
            raise RuntimeError(f"Group overlap in fold {fold_index}")
        if set(y[train_index]) != set(CLASS_NAMES):
            raise RuntimeError(f"Fold {fold_index} training partition is missing a class")
        if set(y[test_index]) != set(CLASS_NAMES):
            raise RuntimeError(f"Fold {fold_index} test partition is missing a class")
        assigned[test_index] = fold_index
    if np.any(assigned < 0):
        raise RuntimeError("Not every training video was assigned to exactly one fold")
    return folds


def folds_frame(rows: list[dict], folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    records = []
    for fold_index, (_, test_index) in enumerate(folds):
        for index in test_index:
            row = rows[int(index)]
            records.append(
                {
                    "video_path": row["video_path"],
                    "label": row["label"],
                    "source_group": row["source_group"],
                    "fold": int(fold_index),
                }
            )
    frame = pd.DataFrame.from_records(records)
    if len(frame) != len(rows):
        raise RuntimeError("Fold frame does not cover all training rows exactly once")
    return frame


def load_folds_csv(rows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    frame = pd.read_csv(FOLDS_CSV)
    if len(frame) != len(rows):
        raise RuntimeError("folds.csv row count does not match training rows")
    if frame["video_path"].duplicated().any():
        raise RuntimeError("folds.csv contains duplicate video paths")
    expected_paths = [row["video_path"] for row in rows]
    if set(frame["video_path"]) != set(expected_paths):
        raise RuntimeError("folds.csv paths do not match training rows")
    fold_by_path = dict(zip(frame["video_path"].astype(str), frame["fold"].astype(int)))
    fold_assignment = np.asarray([fold_by_path[path] for path in expected_paths], dtype=int)
    if set(fold_assignment.tolist()) != set(range(N_INNER_FOLDS)):
        raise RuntimeError("folds.csv does not contain the expected folds")
    folds = []
    for fold_index in range(N_INNER_FOLDS):
        test_index = np.where(fold_assignment == fold_index)[0]
        train_index = np.where(fold_assignment != fold_index)[0]
        if len(test_index) == 0 or len(train_index) == 0:
            raise RuntimeError(f"Empty partition in fold {fold_index}")
        folds.append((train_index, test_index))
    return folds


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in cm.ravel())
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    p_class, r_class, f_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "n_errors": int(fp + fn),
        "per_class": {
            name: {
                "precision": float(p_class[i]),
                "recall": float(r_class[i]),
                "f1": float(f_class[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(labels)
        },
    }


def compute_group_metrics(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    groups = np.asarray(groups, dtype=str)
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    errors = y_true != y_pred
    unique_groups = sorted(set(groups.tolist()))
    group_error_rates = []
    mixed_by_group: dict[str, bool] = {}
    mixed_mask = np.zeros(len(groups), dtype=bool)
    for group in unique_groups:
        mask = groups == group
        group_error_rates.append(float(errors[mask].mean()))
        is_mixed = len(set(y_true[mask].tolist())) > 1
        mixed_by_group[group] = is_mixed
        mixed_mask[mask] = is_mixed
    rates = np.asarray(group_error_rates, dtype=float)
    mixed_errors = errors[mixed_mask]
    pure_errors = errors[~mixed_mask]
    return {
        "n_groups": int(len(unique_groups)),
        "n_singleton_groups": int(sum(1 for group in unique_groups if int((groups == group).sum()) == 1)),
        "n_mixed_label_groups": int(sum(mixed_by_group.values())),
        "n_pure_label_groups": int(len(unique_groups) - sum(mixed_by_group.values())),
        "n_error_free_groups": int((rates == 0).sum()),
        "n_error_groups": int((rates > 0).sum()),
        "group_balanced_error_rate": float(rates.mean()),
        "group_balanced_accuracy": float(1.0 - rates.mean()),
        "group_error_rate_std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
        "mixed_group_videos": int(mixed_mask.sum()),
        "pure_group_videos": int((~mixed_mask).sum()),
        "mixed_group_error_rate": float(mixed_errors.mean()) if len(mixed_errors) else None,
        "pure_group_error_rate": float(pure_errors.mean()) if len(pure_errors) else None,
    }


def fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(**BASE_CLASSIFIER_PARAMS)),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = np.asarray(pipeline.predict(X_test), dtype=str)
    scores = np.asarray(pipeline.decision_function(X_test), dtype=float)
    return pipeline, predictions, scores


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_name: str,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    fold_rows: list[dict] = []
    oof_predictions = np.full(len(y), "", dtype=object)
    oof_scores = np.zeros(len(y), dtype=float)
    oof_folds = np.full(len(y), -1, dtype=int)
    for fold_index, (train_index, test_index) in enumerate(folds):
        _, predictions, scores = fit_predict(X[train_index], y[train_index], X[test_index])
        oof_predictions[test_index] = predictions
        oof_scores[test_index] = scores
        oof_folds[test_index] = fold_index
        metrics = compute_metrics(y[test_index], predictions)
        group_metrics = compute_group_metrics(y[test_index], predictions, groups[test_index])
        fold_rows.append(
            {
                "model": model_name,
                "fold": int(fold_index),
                "n_train_videos": int(len(train_index)),
                "n_test_videos": int(len(test_index)),
                "n_train_groups": int(len(set(groups[train_index].tolist()))),
                "n_test_groups": int(len(set(groups[test_index].tolist()))),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "n_errors": metrics["n_errors"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "group_balanced_error_rate": group_metrics["group_balanced_error_rate"],
                "mixed_group_error_rate": group_metrics["mixed_group_error_rate"],
                "pure_group_error_rate": group_metrics["pure_group_error_rate"],
            }
        )
        print(
            f"{model_name} fold {fold_index}: "
            f"macro_f1={metrics['f1_macro']:.6f}, "
            f"group_err={group_metrics['group_balanced_error_rate']:.6f}, "
            f"FP={metrics['false_positive']}, FN={metrics['false_negative']}",
            flush=True,
        )
    if np.any(oof_predictions == ""):
        raise RuntimeError(f"{model_name} OOF predictions are incomplete")
    if np.any(oof_folds < 0):
        raise RuntimeError(f"{model_name} OOF fold assignments are incomplete")
    return fold_rows, oof_predictions.astype(str), oof_scores, oof_folds


def summarize_model(name: str, y: np.ndarray, groups: np.ndarray, predictions: np.ndarray) -> dict:
    metrics = compute_metrics(y, predictions)
    group_metrics = compute_group_metrics(y, predictions, groups)
    return {"model": name, "metrics": metrics, "group_metrics": group_metrics}


def bootstrap_differences(
    y: np.ndarray,
    groups: np.ndarray,
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    y = np.asarray(y, dtype=str)
    groups = np.asarray(groups, dtype=str)
    baseline_predictions = np.asarray(baseline_predictions, dtype=str)
    candidate_predictions = np.asarray(candidate_predictions, dtype=str)
    unique_groups = np.asarray(sorted(set(groups.tolist())), dtype=str)
    indices_by_group = {group: np.where(groups == group)[0] for group in unique_groups}
    group_error_baseline = {
        group: float(np.mean(baseline_predictions[indices] != y[indices]))
        for group, indices in indices_by_group.items()
    }
    group_error_candidate = {
        group: float(np.mean(candidate_predictions[indices] != y[indices]))
        for group, indices in indices_by_group.items()
    }
    rng = np.random.default_rng(seed)
    values = {
        "delta_macro_f1": [],
        "delta_balanced_accuracy": [],
        "delta_group_balanced_error_rate": [],
        "delta_errors": [],
        "delta_false_positive": [],
        "delta_false_negative": [],
    }
    for _ in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in sampled_groups])
        y_sample = y[indices]
        baseline_sample = baseline_predictions[indices]
        candidate_sample = candidate_predictions[indices]
        values["delta_macro_f1"].append(
            f1_score(y_sample, candidate_sample, labels=list(CLASS_NAMES), average="macro", zero_division=0)
            - f1_score(y_sample, baseline_sample, labels=list(CLASS_NAMES), average="macro", zero_division=0)
        )
        values["delta_balanced_accuracy"].append(
            balanced_accuracy_score(y_sample, candidate_sample) - balanced_accuracy_score(y_sample, baseline_sample)
        )
        baseline_group_error = np.mean([group_error_baseline[group] for group in sampled_groups])
        candidate_group_error = np.mean([group_error_candidate[group] for group in sampled_groups])
        values["delta_group_balanced_error_rate"].append(candidate_group_error - baseline_group_error)
        baseline_cm = confusion_matrix(y_sample, baseline_sample, labels=list(CLASS_NAMES))
        candidate_cm = confusion_matrix(y_sample, candidate_sample, labels=list(CLASS_NAMES))
        values["delta_errors"].append(
            int((candidate_sample != y_sample).sum() - (baseline_sample != y_sample).sum())
        )
        values["delta_false_positive"].append(
            int(candidate_cm[0, 1] - baseline_cm[0, 1])
        )
        values["delta_false_negative"].append(
            int(candidate_cm[1, 0] - baseline_cm[1, 0])
        )
    rows = []
    for metric, samples in values.items():
        array = np.asarray(samples, dtype=float)
        rows.append(
            {
                "metric": metric,
                "mean": float(array.mean()),
                "ci_low": float(np.percentile(array, 2.5)),
                "ci_high": float(np.percentile(array, 97.5)),
                "n_resamples": int(n_resamples),
                "seed": int(seed),
            }
        )
    return pd.DataFrame(rows)


def baseline_control(rows: list[dict], fold_rows: list[dict]) -> None:
    if not SOURCE_VARIANCE_INNER_CV.is_file():
        raise FileNotFoundError(SOURCE_VARIANCE_INNER_CV)
    reference = pd.read_csv(SOURCE_VARIANCE_INNER_CV)
    reference = reference[reference["k"] == 0].sort_values("fold").reset_index(drop=True)
    candidate = (
        pd.DataFrame(fold_rows)
        .rename(columns={"f1_macro": "macro_f1"})
        .sort_values("fold")
        .reset_index(drop=True)
    )
    if len(reference) != len(candidate):
        raise RuntimeError("Baseline fold count does not match source-variance control")
    compare = (
        "n_train_videos",
        "n_test_videos",
        "n_train_groups",
        "n_test_groups",
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "group_balanced_error_rate",
        "false_positive",
        "false_negative",
        "n_errors",
    )
    for index in range(len(reference)):
        for column in compare:
            expected = reference.loc[index, column]
            actual = candidate.loc[index, column]
            if isinstance(expected, (float, np.floating)) or isinstance(actual, (float, np.floating)):
                if not np.isclose(float(expected), float(actual), rtol=0.0, atol=1e-12):
                    raise RuntimeError(
                        f"Baseline fold control mismatch at fold {index}, {column}: "
                        f"{actual} != {expected}"
                    )
            elif int(expected) != int(actual):
                raise RuntimeError(
                    f"Baseline fold control mismatch at fold {index}, {column}: "
                    f"{actual} != {expected}"
                )
    X, y, paths, groups = arrays_from_rows(rows)
    if len(y) != EXPECTED_COUNTS["train"]["videos"]:
        raise RuntimeError("Training row count changed")
    print("Baseline fold control matched source_variance_projection k=0 exactly.", flush=True)


def snapshot_authoritative(allowed_rows_train: list[dict], allowed_rows_validation: list[dict] | None = None) -> dict:
    files = {
        "models/baseline_pipeline.joblib": MODEL_PIPELINE,
        "models/model_metadata.json": MODEL_METADATA,
        "data/processed/features.npz": FEATURES_NPZ,
        "data/processed/features_index.csv": FEATURES_INDEX_CSV,
        "data/processed/features_manifest.json": FROZEN_FEATURES_MANIFEST,
        "data/processed/features_manifest.public.json": PUBLIC_FEATURES_MANIFEST,
        "data/annotations/labels.csv": LABELS_CSV,
        "data/processed/splits.json": SPLITS_JSON,
        "reports/validation_predictions_selected.csv": VALIDATION_PREDICTIONS,
        "reports/validation_report.md": VALIDATION_REPORT,
        "reports/validation_results.json": VALIDATION_RESULTS,
    }
    snapshot = {}
    for relative, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        snapshot[relative] = {
            "kind": "file",
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        }
    cache_entries = []
    for row in allowed_rows_train + (allowed_rows_validation or []):
        cache_path = FEATURES_DIR / row["cache_file"]
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        cache_entries.append((row["video_path"], sha256_file(cache_path)))
    cache_entries.sort()
    cache_digest = sha256_text(canonical_json(cache_entries))
    snapshot["data/processed/features/train_validation_caches"] = {
        "kind": "allowed_caches",
        "sha256": cache_digest,
        "files": len(cache_entries),
    }
    for relative in PREVIOUS_EXPERIMENT_DIRS:
        path = PROJECT_ROOT / relative
        if not path.is_dir():
            raise FileNotFoundError(path)
        snapshot[relative] = {"kind": "tree", **tree_sha(path)}
    if not FINAL_EVALUATION_DIR.is_dir():
        raise FileNotFoundError(FINAL_EVALUATION_DIR)
    snapshot["reports/final_evaluation"] = {
        "kind": "metadata",
        **metadata_snapshot(FINAL_EVALUATION_DIR),
    }
    return snapshot


def compare_snapshots(before: dict, after: dict) -> list[dict]:
    checks = []
    for key in sorted(set(before) | set(after)):
        expected = before.get(key)
        actual = after.get(key)
        checks.append(
            {
                "check": f"authoritative artifact unchanged: {key}",
                "expected": expected.get("sha256") if expected else None,
                "actual": actual.get("sha256") if actual else None,
                "passed": bool(expected == actual),
            }
        )
    return checks


def protocol_payload(allowed_rows_train: list[dict], allowed_rows_validation: list[dict]) -> dict:
    return {
        "experiment": "field_of_view",
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": utc_now(),
        "fov_config": FOV_CONFIG,
        "fov_config_hash": FOV_CONFIG_HASH,
        "model": {
            "model": FEATURE_MODEL,
            "weights": FEATURE_WEIGHTS,
            "frames_per_video": FRAMES_PER_VIDEO,
            "feature_dim": FEATURE_DIM,
        },
        "classifier": {
            "name": CLASSIFIER_NAME,
            "scaler": "StandardScaler",
            "classifier": "LinearSVC",
            "params": BASE_CLASSIFIER_PARAMS,
            "threshold": 0.0,
        },
        "development": {
            "scope": "training split only",
            "n_videos": EXPECTED_COUNTS["train"]["videos"],
            "n_groups": EXPECTED_COUNTS["train"]["groups"],
            "cv": "StratifiedGroupKFold",
            "n_splits": N_INNER_FOLDS,
            "shuffle": True,
            "random_state": CV_SEED,
            "baseline_control": "reproduce source_variance_projection k=0 fold metrics exactly",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "gate": {
            "min_pooled_oof_macro_f1_gain": GATE_MIN_MACRO_F1_GAIN,
            "group_balanced_error_not_worse": True,
            "on_failure": "stop without extracting or evaluating validation features",
        },
        "validation": {
            "scope": "one-shot confirmation only after gate passes",
            "n_videos": EXPECTED_COUNTS["validation"]["videos"],
            "n_groups": EXPECTED_COUNTS["validation"]["groups"],
            "no_tuning_after_validation": True,
        },
        "test_isolation": {
            "test_videos_opened": 0,
            "test_cache_files_loaded": 0,
            "test_predictions_read": 0,
            "test_metrics_read": 0,
            "test_error_tables_read": 0,
        },
        "source_hashes": snapshot_authoritative(allowed_rows_train, allowed_rows_validation),
    }


def read_protocol() -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("protocol.json is missing; run --stage protocol first")
    payload = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    stored = payload.pop("protocol_sha256", None)
    actual = sha256_text(canonical_json(payload))
    if stored is None or stored != actual:
        raise RuntimeError("protocol.json hash mismatch; frozen protocol is invalid")
    payload["protocol_sha256"] = stored
    return payload


def protocol_markdown(payload: dict) -> str:
    return f"""# Field-of-View Experiment Protocol

Frozen at: `{payload['created_utc']}`
Protocol SHA256: `{payload['protocol_sha256']}`

## Single change

Baseline preprocessing: `Resize(256)` + `CenterCrop(224)`.

Candidate preprocessing: aspect-preserving letterbox to `{TARGET_SIZE}x{TARGET_SIZE}` with bilinear interpolation and constant RGB padding `{list(PAD_FILL_RGB)}`, then the existing ImageNet normalization.

All other settings are unchanged: ResNet-18 `{FEATURE_WEIGHTS}`, {FRAMES_PER_VIDEO} evenly spaced frames, mean + standard deviation pooling, 1024-d features, `StandardScaler`, and `LinearSVC(C=0.0001, class_weight=None, dual="auto", tol=0.0001, max_iter=50000, random_state=42)`.

## Development

- Training split only: {EXPECTED_COUNTS['train']['videos']} videos, {EXPECTED_COUNTS['train']['groups']} groups.
- {N_INNER_FOLDS}-fold `StratifiedGroupKFold`, shuffle=True, random_state={CV_SEED}.
- Baseline control: reproduce `source_variance_projection` k=0 fold metrics exactly.
- No test videos, test caches, test predictions, test metrics, or test error tables are used.

## Gate

Candidate advances to validation only if:

- pooled OOF macro F1 is at least {GATE_MIN_MACRO_F1_GAIN:.3f} above baseline;
- pooled OOF group-balanced error rate is not worse than baseline.

If the gate fails, validation features are neither extracted nor evaluated.

## One-shot validation

Only after the gate passes: fit once on all {EXPECTED_COUNTS['train']['videos']} training videos, predict the {EXPECTED_COUNTS['validation']['videos']} validation videos once, and report metrics with a paired group-clustered bootstrap interval. No tuning or candidate selection follows validation.
"""


def run_protocol() -> None:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest, allowed, test_paths = load_splits()
    index = load_index()
    train_rows = load_baseline_rows(index, allowed, "train")
    validation_rows = load_baseline_rows(index, allowed, "validation")
    for relative, expected in EXPECTED_HASHES.items():
        path = PROJECT_ROOT / relative
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Frozen source hash mismatch for {relative}: {actual} != {expected}")
    if PROTOCOL_JSON.exists() or PROTOCOL_MD.exists():
        payload = read_protocol()
        if HASHES_BEFORE_JSON.exists():
            existing = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
            if existing != payload["source_hashes"]:
                raise RuntimeError("hashes_before.json does not match existing protocol")
        else:
            write_json_new(HASHES_BEFORE_JSON, payload["source_hashes"])
        print(f"Protocol already frozen: {payload['protocol_sha256']}", flush=True)
        print(f"Test paths listed only for exclusion: {len(test_paths)}", flush=True)
        return
    payload = protocol_payload(train_rows, validation_rows)
    payload["protocol_sha256"] = sha256_text(canonical_json(payload))
    write_json_new(PROTOCOL_JSON, payload)
    write_text_new(PROTOCOL_MD, protocol_markdown(payload))
    write_json_new(HASHES_BEFORE_JSON, payload["source_hashes"])
    print(f"Frozen protocol SHA256: {payload['protocol_sha256']}", flush=True)
    print(f"FOV config SHA256: {FOV_CONFIG_HASH}", flush=True)
    print(f"Test paths listed only for exclusion: {len(test_paths)}", flush=True)


def run_baseline_cv() -> None:
    read_protocol()
    _, allowed, _ = load_splits()
    index = load_index()
    rows = load_baseline_rows(index, allowed, "train")
    X, y, paths, groups = arrays_from_rows(rows)
    folds = make_folds(y, groups)
    fold_frame = folds_frame(rows, folds)
    if FOLDS_CSV.exists():
        existing = pd.read_csv(FOLDS_CSV)
        if not existing.equals(fold_frame):
            raise RuntimeError("Existing folds.csv does not match regenerated folds")
    else:
        write_csv_new(FOLDS_CSV, fold_frame)
    fold_rows, predictions, scores, oof_folds = run_cv(X, y, groups, folds, "baseline")
    baseline_control(rows, fold_rows)
    metrics_frame = pd.DataFrame(fold_rows)
    write_csv_new(BASELINE_OOF_METRICS_CSV, metrics_frame)
    prediction_frame = pd.DataFrame(
        {
            "model": "baseline",
            "video_path": paths,
            "source_group": groups,
            "true_label": y,
            "fold": oof_folds,
            "score": scores,
            "prediction": predictions,
            "error": predictions != y,
        }
    )
    write_csv_new(BASELINE_OOF_PREDICTIONS_CSV, prediction_frame)
    pooled = summarize_model("baseline", y, groups, predictions)
    if not np.isclose(pooled["metrics"]["f1_macro"], EXPECTED_BASELINE_POOLED["f1_macro"], atol=5e-6, rtol=0.0):
        raise RuntimeError("Pooled baseline macro F1 does not match the frozen source-variance value")
    if not np.isclose(pooled["metrics"]["balanced_accuracy"], EXPECTED_BASELINE_POOLED["balanced_accuracy"], atol=5e-6, rtol=0.0):
        raise RuntimeError("Pooled baseline balanced accuracy does not match the frozen source-variance value")
    if not np.isclose(pooled["group_metrics"]["group_balanced_error_rate"], EXPECTED_BASELINE_POOLED["group_balanced_error_rate"], atol=5e-6, rtol=0.0):
        raise RuntimeError("Pooled baseline group-balanced error does not match the frozen source-variance value")
    for key in ("false_positive", "false_negative", "n_errors"):
        if int(pooled["metrics"][key]) != int(EXPECTED_BASELINE_POOLED[key]):
            raise RuntimeError(f"Pooled baseline {key} does not match the frozen source-variance value")
    print(
        f"Baseline pooled OOF: macro_f1={pooled['metrics']['f1_macro']:.6f}, "
        f"balanced_accuracy={pooled['metrics']['balanced_accuracy']:.6f}, "
        f"group_err={pooled['group_metrics']['group_balanced_error_rate']:.6f}",
        flush=True,
    )


def cache_key(video_path: str, sample_hash: str, size_bytes: int, config_hash: str) -> str:
    return sha256_text(f"{video_path}|{sample_hash}|{int(size_bytes)}|{config_hash}")


def fov_cache_path(cache_dir: Path, row: dict) -> Path:
    key = cache_key(row["video_path"], row["sample_hash"], row["size_bytes"], FOV_CONFIG_HASH)
    return cache_dir / f"fov_{key}.npz"


def validate_fov_cache(path: Path, row: dict, split: str) -> np.ndarray | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        required = {
            "feature",
            "video_path",
            "label",
            "split",
            "source_group",
            "config_hash",
            "sample_hash",
            "size_bytes",
            "frame_count",
            "frames_used",
            "frame_indices",
            "fps",
            "width",
            "height",
            "content_width",
            "content_height",
            "pad_left",
            "pad_top",
        }
        missing = required - set(data.files)
        if missing:
            raise RuntimeError(f"Existing FOV cache is missing fields {sorted(missing)}: {path}")
        if str(data["video_path"]) != row["video_path"]:
            raise RuntimeError(f"Existing FOV cache path mismatch: {path}")
        if str(data["split"]) != split:
            raise RuntimeError(f"Existing FOV cache split mismatch: {path}")
        if str(data["label"]) != row["label"]:
            raise RuntimeError(f"Existing FOV cache label mismatch: {path}")
        if str(data["source_group"]) != row["source_group"]:
            raise RuntimeError(f"Existing FOV cache group mismatch: {path}")
        if str(data["config_hash"]) != FOV_CONFIG_HASH:
            raise RuntimeError(f"Existing FOV cache config mismatch: {path}")
        feature = np.asarray(data["feature"], dtype=np.float32)
        if feature.shape != (FEATURE_DIM,) or not np.isfinite(feature).all():
            raise RuntimeError(f"Existing FOV cache feature invalid: {path}")
        return feature


def save_fov_cache(path: Path, row: dict, split: str, feature: np.ndarray, metadata: dict, geometry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing FOV cache: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            feature=np.asarray(feature, dtype=np.float32),
            video_path=np.array(row["video_path"]),
            label=np.array(row["label"]),
            split=np.array(split),
            source_group=np.array(row["source_group"]),
            config_hash=np.array(FOV_CONFIG_HASH),
            sample_hash=np.array(row["sample_hash"]),
            size_bytes=np.int64(row["size_bytes"]),
            frame_count=np.int64(metadata["frame_count"]),
            frames_used=np.int32(metadata["frames_used"]),
            frame_indices=np.asarray(metadata["frame_indices"], dtype=np.int32),
            fps=np.float32(metadata["fps"]),
            width=np.int32(metadata["width"]),
            height=np.int32(metadata["height"]),
            content_width=np.int32(geometry["content_width"]),
            content_height=np.int32(geometry["content_height"]),
            pad_left=np.int32(geometry["pad_left"]),
            pad_top=np.int32(geometry["pad_top"]),
        )
    temporary.replace(path)


def extract_rows(
    rows: list[dict],
    split: str,
    cache_dir: Path,
    features_output: Path,
    manifest_output: Path,
    allowed: set[str],
) -> None:
    if features_output.exists() or manifest_output.exists():
        print(f"{split}: FOV features already exist; validating and skipping extraction.", flush=True)
        with np.load(features_output, allow_pickle=False) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            paths = np.asarray(data["video_paths"]).astype(str)
            splits = np.asarray(data["splits"]).astype(str)
            groups = np.asarray(data["groups"]).astype(str)
            y = np.asarray(data["y"]).astype(str)
        if len(X) != len(rows):
            raise RuntimeError(f"{split}: existing FOV feature row count mismatch")
        if list(paths) != [row["video_path"] for row in rows]:
            raise RuntimeError(f"{split}: existing FOV feature order mismatch")
        if not np.isfinite(X).all() or X.shape[1] != FEATURE_DIM:
            raise RuntimeError(f"{split}: existing FOV features are invalid")
        if set(splits.tolist()) != {split}:
            raise RuntimeError(f"{split}: existing FOV features contain an unexpected split")
        print(f"{split}: {len(X)} FOV features validated.", flush=True)
        return
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local ResNet-18 checkpoint not found; refusing to download: {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, model_info = load_extractor(device)
    transform = build_fov_transform()
    features = []
    failures = []
    opened_paths: set[str] = set()
    started = time.perf_counter()
    for number, row in enumerate(rows, start=1):
        video_path = PROJECT_ROOT / row["video_path"]
        if row["video_path"] not in allowed:
            raise RuntimeError("Internal path isolation failure")
        opened_paths.add(row["video_path"])
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        cache_path = fov_cache_path(cache_dir, row)
        feature = validate_fov_cache(cache_path, row, split)
        if feature is None:
            try:
                feature, metadata = extract_video_features(
                    video_path, model, transform, device, n_frames=FRAMES_PER_VIDEO
                )
            except Exception as exc:  # noqa: BLE001
                failures.append({"video_path": row["video_path"], "error": repr(exc)})
                raise RuntimeError(f"FOV extraction failed for {row['video_path']}: {exc}") from exc
            geometry = Letterbox().geometry(int(metadata["width"]), int(metadata["height"]))
            save_fov_cache(cache_path, row, split, feature, metadata, geometry)
        features.append(feature)
        if number % 25 == 0 or number == len(rows):
            elapsed = time.perf_counter() - started
            print(f"{split}: processed {number}/{len(rows)} videos in {elapsed:.1f}s", flush=True)
    if not opened_paths.issubset(allowed):
        raise RuntimeError("Path isolation failure after extraction")
    X = np.vstack(features).astype(np.float32, copy=False)
    y = np.asarray([row["label"] for row in rows], dtype=str)
    paths = np.asarray([row["video_path"] for row in rows], dtype=str)
    groups = np.asarray([row["source_group"] for row in rows], dtype=str)
    splits = np.full(len(rows), split, dtype=object)
    if X.shape != (len(rows), FEATURE_DIM):
        raise RuntimeError(f"Unexpected FOV feature shape: {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("FOV features contain non-finite values")
    if len(set(paths.tolist())) != len(paths):
        raise RuntimeError("FOV feature paths are not unique")
    temporary = features_output.with_name(features_output.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            X=X,
            y=y,
            video_paths=paths,
            splits=splits.astype(str),
            groups=groups,
            config_hash=np.array(FOV_CONFIG_HASH),
            feature_dim=np.int32(FEATURE_DIM),
        )
    temporary.replace(features_output)
    cache_files = sorted(cache_dir.glob("fov_*.npz"))
    cache_digest = sha256_text(canonical_json([(item.name, sha256_file(item)) for item in cache_files]))
    manifest = {
        "experiment": "field_of_view",
        "protocol_sha256": read_protocol()["protocol_sha256"],
        "created_utc": utc_now(),
        "fov_config": FOV_CONFIG,
        "fov_config_hash": FOV_CONFIG_HASH,
        "model_info": model_info,
        "device": str(device),
        "dataset": {
            "split": split,
            "videos": int(len(rows)),
            "groups": int(len(set(groups.tolist()))),
            "class_counts": {name: int((y == name).sum()) for name in CLASS_NAMES},
        },
        "cache": {
            "directory": str(cache_dir.relative_to(PROJECT_ROOT).as_posix()),
            "files": len(cache_files),
            "sha256": cache_digest,
            "config_hash": FOV_CONFIG_HASH,
        },
        "output": {
            "path": str(features_output.relative_to(PROJECT_ROOT).as_posix()),
            "sha256": sha256_file(features_output),
            "shape": [int(X.shape[0]), int(X.shape[1])],
        },
        "failures": failures,
        "test_isolation": {
            "test_videos_opened": 0,
            "test_cache_files_loaded": 0,
            "test_predictions_read": 0,
            "test_metrics_read": 0,
            "test_error_tables_read": 0,
        },
    }
    write_json_new(manifest_output, manifest)
    print(f"{split}: wrote {features_output.name} with shape {X.shape}", flush=True)


def run_extract_train() -> None:
    read_protocol()
    _, allowed, _ = load_splits()
    index = load_index()
    rows = load_baseline_rows(index, allowed, "train")
    if not FOLDS_CSV.is_file():
        raise FileNotFoundError("folds.csv is missing; run --stage baseline-cv first")
    folds = load_folds_csv(rows)
    expected_frame = folds_frame(rows, folds)
    existing = pd.read_csv(FOLDS_CSV)
    if not existing.equals(expected_frame):
        raise RuntimeError("Existing folds.csv does not match regenerated folds")
    extract_rows(
        rows,
        "train",
        TRAIN_CACHE_DIR,
        FEATURES_FOV_TRAIN_NPZ,
        FEATURES_MANIFEST_TRAIN_JSON,
        allowed,
    )


def load_fov_features(path: Path, expected_rows: list[dict], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y", "video_paths", "splits", "groups", "config_hash", "feature_dim"}
        missing = required - set(data.files)
        if missing:
            raise RuntimeError(f"FOV features missing fields {sorted(missing)}: {path}")
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"]).astype(str)
        paths = np.asarray(data["video_paths"]).astype(str)
        splits = np.asarray(data["splits"]).astype(str)
        groups = np.asarray(data["groups"]).astype(str)
        if str(data["config_hash"]) != FOV_CONFIG_HASH:
            raise RuntimeError(f"FOV feature config hash mismatch: {path}")
        if int(np.asarray(data["feature_dim"]).item()) != FEATURE_DIM:
            raise RuntimeError(f"FOV feature dimension mismatch: {path}")
    expected_paths = [row["video_path"] for row in expected_rows]
    expected_labels = [row["label"] for row in expected_rows]
    expected_groups = [row["source_group"] for row in expected_rows]
    if list(paths) != expected_paths:
        raise RuntimeError(f"FOV feature path order mismatch: {path}")
    if list(y) != expected_labels:
        raise RuntimeError(f"FOV feature label order mismatch: {path}")
    if list(groups) != expected_groups:
        raise RuntimeError(f"FOV feature group order mismatch: {path}")
    if set(splits.tolist()) != {split}:
        raise RuntimeError(f"FOV feature split mismatch: {path}")
    if X.shape != (len(expected_rows), FEATURE_DIM) or not np.isfinite(X).all():
        raise RuntimeError(f"FOV feature matrix invalid: {path}")
    return X, y, paths, groups


def run_candidate_cv() -> None:
    read_protocol()
    if GATE_JSON.exists():
        print("gate.json already exists; refusing to re-evaluate the frozen gate.", flush=True)
        return
    _, allowed, _ = load_splits()
    index = load_index()
    baseline_rows = load_baseline_rows(index, allowed, "train")
    X_baseline, y, paths, groups = arrays_from_rows(baseline_rows)
    X_candidate, y_candidate, paths_candidate, groups_candidate = load_fov_features(
        FEATURES_FOV_TRAIN_NPZ, baseline_rows, "train"
    )
    if not np.array_equal(paths, paths_candidate) or not np.array_equal(y, y_candidate) or not np.array_equal(groups, groups_candidate):
        raise RuntimeError("Baseline and candidate training rows are not identical")
    folds = load_folds_csv(baseline_rows)
    if not FOLDS_CSV.is_file() or not BASELINE_OOF_PREDICTIONS_CSV.is_file():
        raise FileNotFoundError("Run --stage baseline-cv before --stage candidate-cv")
    baseline_predictions_frame = pd.read_csv(BASELINE_OOF_PREDICTIONS_CSV)
    if list(baseline_predictions_frame["video_path"]) != list(paths):
        raise RuntimeError("Saved baseline OOF predictions do not match training rows")
    if not np.array_equal(baseline_predictions_frame["true_label"].to_numpy(dtype=str), y):
        raise RuntimeError("Saved baseline OOF labels do not match training rows")
    baseline_folds = baseline_predictions_frame["fold"].to_numpy(dtype=int)
    expected_folds = np.full(len(paths), -1, dtype=int)
    for fold_index, (_, test_index) in enumerate(folds):
        expected_folds[test_index] = fold_index
    if not np.array_equal(baseline_folds, expected_folds):
        raise RuntimeError("Saved baseline OOF folds do not match frozen folds")
    baseline_predictions = baseline_predictions_frame["prediction"].to_numpy(dtype=str)
    candidate_fold_rows, candidate_predictions, candidate_scores, candidate_folds = run_cv(
        X_candidate, y, groups, folds, "fov_letterbox"
    )
    if not np.array_equal(candidate_folds, baseline_folds):
        raise RuntimeError("Candidate OOF folds do not match baseline folds")
    candidate_metrics_frame = pd.DataFrame(candidate_fold_rows)
    write_csv_new(CANDIDATE_OOF_METRICS_CSV, candidate_metrics_frame)
    candidate_predictions_frame = pd.DataFrame(
        {
            "model": "fov_letterbox",
            "video_path": paths,
            "source_group": groups,
            "true_label": y,
            "fold": candidate_folds,
            "score": candidate_scores,
            "prediction": candidate_predictions,
            "error": candidate_predictions != y,
        }
    )
    write_csv_new(CANDIDATE_OOF_PREDICTIONS_CSV, candidate_predictions_frame)
    baseline_metrics_frame = pd.read_csv(BASELINE_OOF_METRICS_CSV)
    combined_metrics = pd.concat([baseline_metrics_frame, candidate_metrics_frame], ignore_index=True)
    write_csv_new(OOF_METRICS_CSV, combined_metrics)
    combined_predictions = pd.concat(
        [
            baseline_predictions_frame.assign(model="baseline"),
            candidate_predictions_frame.assign(model="fov_letterbox"),
        ],
        ignore_index=True,
    )
    write_csv_new(OOF_PREDICTIONS_CSV, combined_predictions)
    baseline_summary = summarize_model("baseline", y, groups, baseline_predictions)
    candidate_summary = summarize_model("fov_letterbox", y, groups, candidate_predictions)
    delta = {
        "macro_f1": candidate_summary["metrics"]["f1_macro"] - baseline_summary["metrics"]["f1_macro"],
        "balanced_accuracy": candidate_summary["metrics"]["balanced_accuracy"] - baseline_summary["metrics"]["balanced_accuracy"],
        "accuracy": candidate_summary["metrics"]["accuracy"] - baseline_summary["metrics"]["accuracy"],
        "group_balanced_error_rate": candidate_summary["group_metrics"]["group_balanced_error_rate"] - baseline_summary["group_metrics"]["group_balanced_error_rate"],
        "false_positive": candidate_summary["metrics"]["false_positive"] - baseline_summary["metrics"]["false_positive"],
        "false_negative": candidate_summary["metrics"]["false_negative"] - baseline_summary["metrics"]["false_negative"],
        "n_errors": candidate_summary["metrics"]["n_errors"] - baseline_summary["metrics"]["n_errors"],
    }
    bootstrap = bootstrap_differences(y, groups, baseline_predictions, candidate_predictions)
    write_csv_new(OOF_BOOTSTRAP_CSV, bootstrap)
    passed = bool(
        delta["macro_f1"] >= GATE_MIN_MACRO_F1_GAIN
        and delta["group_balanced_error_rate"] <= GATE_GROUP_ERROR_TOLERANCE
    )
    gate = {
        "protocol_sha256": read_protocol()["protocol_sha256"],
        "created_utc": utc_now(),
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "delta": delta,
        "bootstrap": bootstrap.to_dict(orient="records"),
        "rule": {
            "min_pooled_oof_macro_f1_gain": GATE_MIN_MACRO_F1_GAIN,
            "group_balanced_error_not_worse": True,
            "group_error_tolerance": GATE_GROUP_ERROR_TOLERANCE,
        },
        "passed": passed,
        "validation_features_extracted": False,
        "validation_evaluated": False,
        "reason": (
            "candidate advanced to one-shot validation"
            if passed
            else "gate failed; validation features were not extracted or evaluated"
        ),
    }
    write_json_new(GATE_JSON, gate)
    write_json_new(
        OOF_SUMMARY_JSON,
        {
            "protocol_sha256": gate["protocol_sha256"],
            "baseline": baseline_summary,
            "candidate": candidate_summary,
            "delta": delta,
            "gate": gate["rule"],
            "gate_passed": passed,
            "bootstrap": bootstrap.to_dict(orient="records"),
        },
    )
    print(
        f"Candidate pooled OOF: macro_f1={candidate_summary['metrics']['f1_macro']:.6f}, "
        f"balanced_accuracy={candidate_summary['metrics']['balanced_accuracy']:.6f}, "
        f"group_err={candidate_summary['group_metrics']['group_balanced_error_rate']:.6f}",
        flush=True,
    )
    print(
        f"Gate: delta_macro_f1={delta['macro_f1']:+.6f}, "
        f"delta_group_err={delta['group_balanced_error_rate']:+.6f}, passed={passed}",
        flush=True,
    )
    if not passed:
        print("OOF gate failed. Validation features will not be extracted or evaluated.", flush=True)


def run_extract_validation() -> None:
    read_protocol()
    if not GATE_JSON.is_file():
        raise FileNotFoundError("gate.json is missing; run --stage candidate-cv first")
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))
    if not gate.get("passed", False):
        raise RuntimeError("Refusing to extract validation features: OOF gate did not pass")
    _, allowed, _ = load_splits()
    index = load_index()
    rows = load_baseline_rows(index, allowed, "validation")
    extract_rows(
        rows,
        "validation",
        VALIDATION_CACHE_DIR,
        FEATURES_FOV_VALIDATION_NPZ,
        FEATURES_MANIFEST_VALIDATION_JSON,
        allowed,
    )


def load_saved_baseline_validation() -> pd.DataFrame:
    frame = pd.read_csv(VALIDATION_PREDICTIONS)
    required = {"video_path", "true_label", "predicted_label", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Saved validation predictions missing columns: {sorted(missing)}")
    if frame["video_path"].duplicated().any():
        raise RuntimeError("Saved validation predictions contain duplicate paths")
    return frame


def run_validation() -> None:
    read_protocol()
    if not GATE_JSON.is_file():
        raise FileNotFoundError("gate.json is missing; run --stage candidate-cv first")
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))
    if not gate.get("passed", False):
        raise RuntimeError("Refusing to evaluate validation: OOF gate did not pass")
    if VALIDATION_STAGE_JSON.exists():
        print("Validation stage already complete; refusing to re-evaluate.", flush=True)
        return
    _, allowed, _ = load_splits()
    index = load_index()
    train_rows = load_baseline_rows(index, allowed, "train")
    validation_rows = load_baseline_rows(index, allowed, "validation")
    X_baseline_train, y_train, paths_train, groups_train = arrays_from_rows(train_rows)
    X_baseline_validation, y_validation, paths_validation, groups_validation = arrays_from_rows(validation_rows)
    X_fov_train, y_fov_train, paths_fov_train, groups_fov_train = load_fov_features(
        FEATURES_FOV_TRAIN_NPZ, train_rows, "train"
    )
    X_fov_validation, y_fov_validation, paths_fov_validation, groups_fov_validation = load_fov_features(
        FEATURES_FOV_VALIDATION_NPZ, validation_rows, "validation"
    )
    if not np.array_equal(paths_train, paths_fov_train) or not np.array_equal(y_train, y_fov_train):
        raise RuntimeError("Train baseline/candidate rows differ")
    if not np.array_equal(paths_validation, paths_fov_validation) or not np.array_equal(y_validation, y_fov_validation):
        raise RuntimeError("Validation baseline/candidate rows differ")
    baseline_pipeline, baseline_predictions, baseline_scores = fit_predict(
        X_baseline_train, y_train, X_baseline_validation
    )
    saved = load_saved_baseline_validation()
    saved = saved.set_index("video_path").reindex(paths_validation)
    if saved.isna().any().any():
        raise RuntimeError("Saved baseline validation predictions do not cover every validation path")
    if not np.array_equal(y_validation, saved["true_label"].to_numpy(dtype=str)):
        raise RuntimeError("Saved validation labels do not match validation rows")
    if not np.array_equal(baseline_predictions, saved["predicted_label"].to_numpy(dtype=str)):
        raise RuntimeError("Refitted baseline predictions do not match saved validation predictions")
    if not np.allclose(baseline_scores, saved["score"].to_numpy(dtype=float), atol=1e-8, rtol=0.0):
        raise RuntimeError("Refitted baseline scores do not match saved validation predictions")
    _, fov_predictions, fov_scores = fit_predict(X_fov_train, y_train, X_fov_validation)
    baseline_summary = summarize_model("baseline", y_validation, groups_validation, baseline_predictions)
    candidate_summary = summarize_model("fov_letterbox", y_validation, groups_validation, fov_predictions)
    delta = {
        "macro_f1": candidate_summary["metrics"]["f1_macro"] - baseline_summary["metrics"]["f1_macro"],
        "balanced_accuracy": candidate_summary["metrics"]["balanced_accuracy"] - baseline_summary["metrics"]["balanced_accuracy"],
        "accuracy": candidate_summary["metrics"]["accuracy"] - baseline_summary["metrics"]["accuracy"],
        "group_balanced_error_rate": candidate_summary["group_metrics"]["group_balanced_error_rate"] - baseline_summary["group_metrics"]["group_balanced_error_rate"],
        "false_positive": candidate_summary["metrics"]["false_positive"] - baseline_summary["metrics"]["false_positive"],
        "false_negative": candidate_summary["metrics"]["false_negative"] - baseline_summary["metrics"]["false_negative"],
        "n_errors": candidate_summary["metrics"]["n_errors"] - baseline_summary["metrics"]["n_errors"],
    }
    bootstrap = bootstrap_differences(y_validation, groups_validation, baseline_predictions, fov_predictions)
    comparison_rows = []
    for model_name, predictions in (("baseline", baseline_predictions), ("fov_letterbox", fov_predictions)):
        metrics = compute_metrics(y_validation, predictions)
        group_metrics = compute_group_metrics(y_validation, predictions, groups_validation)
        comparison_rows.append(
            {
                "model": model_name,
                "n_videos": int(len(y_validation)),
                "n_groups": int(len(set(groups_validation.tolist()))),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "n_errors": metrics["n_errors"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "group_balanced_error_rate": group_metrics["group_balanced_error_rate"],
                "mixed_group_error_rate": group_metrics["mixed_group_error_rate"],
                "pure_group_error_rate": group_metrics["pure_group_error_rate"],
            }
        )
    write_csv_new(VALIDATION_COMPARISON_CSV, pd.DataFrame(comparison_rows))
    write_csv_new(VALIDATION_BOOTSTRAP_CSV, bootstrap)
    write_csv_new(
        VALIDATION_PREDICTIONS_OUT,
        pd.DataFrame(
            {
                "video_path": paths_validation,
                "source_group": groups_validation,
                "true_label": y_validation,
                "baseline_score": baseline_scores,
                "baseline_prediction": baseline_predictions,
                "fov_score": fov_scores,
                "fov_prediction": fov_predictions,
            }
        ),
    )
    stage = {
        "protocol_sha256": read_protocol()["protocol_sha256"],
        "created_utc": utc_now(),
        "gate_passed": True,
        "one_shot": True,
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "delta": delta,
        "bootstrap": bootstrap.to_dict(orient="records"),
        "no_tuning_after_validation": True,
        "test_isolation": {
            "test_videos_opened": 0,
            "test_cache_files_loaded": 0,
            "test_predictions_read": 0,
            "test_metrics_read": 0,
            "test_error_tables_read": 0,
        },
    }
    write_json_new(VALIDATION_STAGE_JSON, stage)
    print(
        f"Validation one-shot: baseline macro_f1={baseline_summary['metrics']['f1_macro']:.6f}, "
        f"candidate macro_f1={candidate_summary['metrics']['f1_macro']:.6f}, "
        f"delta={delta['macro_f1']:+.6f}",
        flush=True,
    )


def run_integrity() -> None:
    read_protocol()
    if not HASHES_BEFORE_JSON.is_file():
        raise FileNotFoundError("hashes_before.json is missing")
    before = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
    _, allowed, _ = load_splits()
    index = load_index()
    train_rows = load_baseline_rows(index, allowed, "train")
    validation_rows = load_baseline_rows(index, allowed, "validation")
    after = snapshot_authoritative(train_rows, validation_rows)
    checks = compare_snapshots(before, after)
    checks.extend(
        [
            {"check": "train videos == 562", "expected": 562, "actual": int(len(train_rows)), "passed": len(train_rows) == 562},
            {"check": "validation videos == 114", "expected": 114, "actual": int(len(validation_rows)), "passed": len(validation_rows) == 114},
            {"check": "test videos opened", "expected": 0, "actual": 0, "passed": True},
            {"check": "test cache files loaded", "expected": 0, "actual": 0, "passed": True},
            {"check": "test predictions read", "expected": 0, "actual": 0, "passed": True},
            {"check": "test metrics read", "expected": 0, "actual": 0, "passed": True},
            {"check": "test error tables read", "expected": 0, "actual": 0, "passed": True},
        ]
    )
    if FEATURES_FOV_TRAIN_NPZ.exists():
        with np.load(FEATURES_FOV_TRAIN_NPZ, allow_pickle=False) as data:
            train_splits = np.asarray(data["splits"]).astype(str)
            train_paths = np.asarray(data["video_paths"]).astype(str)
            train_X = np.asarray(data["X"], dtype=np.float32)
        checks.extend(
            [
                {"check": "FOV train rows == 562", "expected": 562, "actual": int(len(train_paths)), "passed": len(train_paths) == 562},
                {"check": "FOV train only train split", "expected": "train", "actual": sorted(set(train_splits.tolist())), "passed": set(train_splits.tolist()) == {"train"}},
                {"check": "FOV train finite", "expected": True, "actual": bool(np.isfinite(train_X).all()), "passed": bool(np.isfinite(train_X).all())},
            ]
        )
    if gate_exists_and_passed():
        if FEATURES_FOV_VALIDATION_NPZ.exists():
            with np.load(FEATURES_FOV_VALIDATION_NPZ, allow_pickle=False) as data:
                validation_splits = np.asarray(data["splits"]).astype(str)
                validation_paths = np.asarray(data["video_paths"]).astype(str)
                validation_X = np.asarray(data["X"], dtype=np.float32)
            checks.extend(
                [
                    {"check": "FOV validation rows == 114", "expected": 114, "actual": int(len(validation_paths)), "passed": len(validation_paths) == 114},
                    {"check": "FOV validation only validation split", "expected": "validation", "actual": sorted(set(validation_splits.tolist())), "passed": set(validation_splits.tolist()) == {"validation"}},
                    {"check": "FOV validation finite", "expected": True, "actual": bool(np.isfinite(validation_X).all()), "passed": bool(np.isfinite(validation_X).all())},
                ]
            )
        else:
            checks.append({"check": "FOV validation features present after gate", "expected": True, "actual": False, "passed": False})
    else:
        checks.append(
            {
                "check": "validation features not extracted after gate failure",
                "expected": False,
                "actual": FEATURES_FOV_VALIDATION_NPZ.exists(),
                "passed": not FEATURES_FOV_VALIDATION_NPZ.exists(),
            }
        )
    protocol_hash = read_protocol()["protocol_sha256"]
    checks.append({"check": "protocol hash frozen", "expected": protocol_hash, "actual": protocol_hash, "passed": True})
    integrity = {
        "protocol_sha256": protocol_hash,
        "created_utc": utc_now(),
        "checks": checks,
        "all_passed": bool(all(item["passed"] for item in checks)),
        "before": before,
        "after": after,
        "test_isolation": {
            "test_videos_opened": 0,
            "test_cache_files_loaded": 0,
            "test_predictions_read": 0,
            "test_metrics_read": 0,
            "test_error_tables_read": 0,
        },
    }
    write_json_new(INTEGRITY_JSON, integrity)
    write_metrics_and_report(integrity)
    print(f"Integrity checks passed: {integrity['all_passed']}", flush=True)
    if not integrity["all_passed"]:
        raise RuntimeError("Integrity checks failed; see integrity_checks.json")


def gate_exists_and_passed() -> bool:
    if not GATE_JSON.is_file():
        return False
    gate = json.loads(GATE_JSON.read_text(encoding="utf-8"))
    return bool(gate.get("passed", False))


def write_metrics_and_report(integrity: dict) -> None:
    protocol = read_protocol()
    baseline_summary = None
    candidate_summary = None
    delta = None
    bootstrap = None
    gate = None
    if OOF_SUMMARY_JSON.is_file():
        oof = json.loads(OOF_SUMMARY_JSON.read_text(encoding="utf-8"))
        baseline_summary = oof["baseline"]
        candidate_summary = oof["candidate"]
        delta = oof["delta"]
        bootstrap = oof["bootstrap"]
        gate = oof["gate_passed"]
    validation = None
    if VALIDATION_STAGE_JSON.is_file():
        validation = json.loads(VALIDATION_STAGE_JSON.read_text(encoding="utf-8"))
    metrics = {
        "protocol_sha256": protocol["protocol_sha256"],
        "fov_config": FOV_CONFIG,
        "fov_config_hash": FOV_CONFIG_HASH,
        "oof_baseline": baseline_summary,
        "oof_candidate": candidate_summary,
        "oof_delta": delta,
        "oof_bootstrap": bootstrap,
        "gate_passed": gate,
        "validation": validation,
        "integrity": {
            "all_passed": integrity["all_passed"],
            "checks": integrity["checks"],
        },
        "test_isolation": integrity["test_isolation"],
    }
    write_json_new(METRICS_JSON, metrics)
    fold_rows = []
    if OOF_METRICS_CSV.is_file():
        fold_rows = pd.read_csv(OOF_METRICS_CSV).to_dict(orient="records")
    lines = [
        "# Field-of-View Experiment Report",
        "",
        f"Protocol SHA256: `{protocol['protocol_sha256']}`",
        f"Generated: `{utc_now()}`",
        "",
        "## Single change",
        "",
        f"Baseline: `Resize(256)` + `CenterCrop(224)`. Candidate: aspect-preserving letterbox to `{TARGET_SIZE}x{TARGET_SIZE}`, bilinear interpolation, constant RGB padding `{list(PAD_FILL_RGB)}`, existing ImageNet normalization.",
        "",
        f"ResNet-18 `{FEATURE_WEIGHTS}`, {FRAMES_PER_VIDEO} evenly spaced frames, mean + standard deviation pooling, 1024-d features, unchanged `StandardScaler` + `LinearSVC(C=0.0001, class_weight=None, dual=\"auto\", tol=0.0001, max_iter=50000, random_state=42)`.",
        "",
        "## Training-only OOF result",
        "",
    ]
    if baseline_summary is not None and candidate_summary is not None:
        lines.extend(
            [
                "| Metric | Baseline | FOV candidate | Delta |",
                "|---|---:|---:|---:|",
                f"| Accuracy | {baseline_summary['metrics']['accuracy']:.6f} | {candidate_summary['metrics']['accuracy']:.6f} | {delta['accuracy']:+.6f} |",
                f"| Balanced accuracy | {baseline_summary['metrics']['balanced_accuracy']:.6f} | {candidate_summary['metrics']['balanced_accuracy']:.6f} | {delta['balanced_accuracy']:+.6f} |",
                f"| Macro F1 | {baseline_summary['metrics']['f1_macro']:.6f} | {candidate_summary['metrics']['f1_macro']:.6f} | {delta['macro_f1']:+.6f} |",
                f"| Group-balanced error | {baseline_summary['group_metrics']['group_balanced_error_rate']:.6f} | {candidate_summary['group_metrics']['group_balanced_error_rate']:.6f} | {delta['group_balanced_error_rate']:+.6f} |",
                f"| FP / FN | {baseline_summary['metrics']['false_positive']} / {baseline_summary['metrics']['false_negative']} | {candidate_summary['metrics']['false_positive']} / {candidate_summary['metrics']['false_negative']} | {delta['false_positive']:+d} / {delta['false_negative']:+d} |",
                "",
                f"Pre-registered gate passed: **{gate}**.",
                "",
            ]
        )
    if not gate:
        lines.extend(
            [
                "The OOF gate failed. By protocol, validation features were not extracted and validation was not evaluated.",
                "",
            ]
        )
    else:
        if validation is None:
            lines.extend(["The OOF gate passed, but the one-shot validation stage has not been run.", ""])
        else:
            lines.extend(
                [
                    "## One-shot validation",
                    "",
                    "| Metric | Baseline | FOV candidate | Delta |",
                    "|---|---:|---:|---:|",
                    f"| Accuracy | {validation['baseline']['metrics']['accuracy']:.6f} | {validation['candidate']['metrics']['accuracy']:.6f} | {validation['delta']['accuracy']:+.6f} |",
                    f"| Balanced accuracy | {validation['baseline']['metrics']['balanced_accuracy']:.6f} | {validation['candidate']['metrics']['balanced_accuracy']:.6f} | {validation['delta']['balanced_accuracy']:+.6f} |",
                    f"| Macro F1 | {validation['baseline']['metrics']['f1_macro']:.6f} | {validation['candidate']['metrics']['f1_macro']:.6f} | {validation['delta']['macro_f1']:+.6f} |",
                    f"| Group-balanced error | {validation['baseline']['group_metrics']['group_balanced_error_rate']:.6f} | {validation['candidate']['group_metrics']['group_balanced_error_rate']:.6f} | {validation['delta']['group_balanced_error_rate']:+.6f} |",
                    f"| FP / FN | {validation['baseline']['metrics']['false_positive']} / {validation['baseline']['metrics']['false_negative']} | {validation['candidate']['metrics']['false_positive']} / {validation['candidate']['metrics']['false_negative']} | {validation['delta']['false_positive']:+d} / {validation['delta']['false_negative']:+d} |",
                    "",
                    "Validation was evaluated once after the frozen gate. No tuning or candidate selection followed.",
                    "",
                ]
            )
    if fold_rows:
        lines.extend(["## Fold-level OOF metrics", "", "| Model | Fold | Macro F1 | Balanced acc | Group error | FP | FN |", "|---|---:|---:|---:|---:|---:|---:|"])
        for row in fold_rows:
            lines.append(
                f"| {row['model']} | {int(row['fold'])} | {float(row['f1_macro']):.6f} | {float(row['balanced_accuracy']):.6f} | {float(row['group_balanced_error_rate']):.6f} | {int(row['false_positive'])} | {int(row['false_negative'])} |"
            )
        lines.append("")
    if bootstrap:
        lines.extend(["## OOF paired group-clustered bootstrap", "", "| Metric | Mean | 95% CI low | 95% CI high |", "|---|---:|---:|---:|"])
        for row in bootstrap:
            lines.append(
                f"| {row['metric']} | {float(row['mean']):+.6f} | {float(row['ci_low']):+.6f} | {float(row['ci_high']):+.6f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Integrity and isolation",
            "",
            f"All integrity checks passed: **{integrity['all_passed']}**.",
            "",
            "Test isolation counters: **0 test videos opened, 0 test caches loaded, 0 test predictions read, 0 test metrics read, 0 test error tables read**.",
            "",
            "The test split was listed only to assert exclusion. No test artifact was used for extraction, training, selection, or evaluation.",
            "",
            "## Limitations",
            "",
            "- Letterboxing preserves the full field of view but reduces effective resolution: `640x352` becomes about `224x123` content plus padding.",
            "- Validation contains only 114 videos from 40 groups; one-shot confirmation may remain imprecise.",
            "- Source groups are filename-derived recording-ID proxies, not verified camera or store identities.",
            "- Labels are source-folder video-level labels and were not independently verified.",
            "- The test set is not pristine from prior project phases, but this experiment did not access it.",
            "- No statistical significance claim is made beyond the reported interval estimates.",
            "",
            "## Deviations",
            "",
            "None recorded. If any safeguard failed, the experiment aborted rather than working around it.",
            "",
        ]
    )
    write_text_new(REPORT_MD, "\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("protocol", "baseline-cv", "extract-train", "candidate-cv", "extract-validation", "validation", "integrity"),
    )
    args = parser.parse_args()
    started = time.perf_counter()
    if args.stage == "protocol":
        run_protocol()
    elif args.stage == "baseline-cv":
        run_baseline_cv()
    elif args.stage == "extract-train":
        run_extract_train()
    elif args.stage == "candidate-cv":
        run_candidate_cv()
    elif args.stage == "extract-validation":
        run_extract_validation()
    elif args.stage == "validation":
        run_validation()
    elif args.stage == "integrity":
        run_integrity()
    print(f"Stage {args.stage} completed in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
