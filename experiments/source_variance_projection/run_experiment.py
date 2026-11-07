"""Validation-only source-variance projection experiment.

The experiment removes training-estimated source-variance directions from the
frozen feature space and compares the resulting classifier with the frozen
baseline. All fitting and model selection use training rows only. Validation
rows are used once for the final comparison and for group-level summaries.
No test row is selected, scored, inspected, or reported.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
FEATURES_MANIFEST = PROJECT_ROOT / "data" / "processed" / "features_manifest.public.json"
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
LABELS_CSV = PROJECT_ROOT / "data" / "annotations" / "labels.csv"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "models" / "model_metadata.json"
BASELINE_PREDICTIONS_CSV = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"

EXPECTED_MODEL_SHA256 = (
    "cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8"
)
EXPECTED_LABELS_SHA256 = (
    "e61d4f036d0ecec9c8d421030d40a0b399a0d11ad9ff6ed9b14d2565e17449b4"
)
EXPECTED_FEATURES_CONFIG_HASH = (
    "f87b4d5d2873e9c5d6a3b27eb01b9cf845eea23301476791621b7b7faa4438c6"
)
CLASS_NAMES = ("Normal", "Shoplifting")
USED_SPLITS = ("train", "validation")
EXPECTED_COUNTS = {
    "train": {"videos": 562, "groups": 193},
    "validation": {"videos": 114, "groups": 40},
}
K_VALUES = (0, 1, 2, 4, 8, 16, 32)
N_INNER_FOLDS = 5
CV_SEED = 42
CONTROL_REPETITIONS = 200
CONTROL_SEED = 42
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
SELECTION_F1_TOLERANCE = 0.005
MIN_OOF_GAIN = 0.005

SUCCESS_MACRO_F1 = 0.79055
SUCCESS_BALANCED_ACCURACY = 0.78443
SUCCESS_MAX_ERRORS = 23
SUCCESS_MAX_FP = 10
SUCCESS_MAX_FN = 17
SUCCESS_MAX_GROUP_ERROR = 0.18208
SUCCESS_MAX_MIXED_ERROR = 0.40909
SUCCESS_MAX_PURE_ERROR = 0.10000

REJECT_MACRO_F1 = 0.78555
REJECT_BALANCED_ACCURACY = 0.77443
REJECT_MAX_FP = 11
REJECT_MAX_FN = 18
REJECT_MAX_ERRORS = 27
REJECT_MAX_GROUP_ERROR = 0.22208


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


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
    if value is pd.NA:
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_and_validate_data() -> dict:
    features_sha_before = sha256_file(FEATURES_NPZ)
    labels_sha_before = sha256_file(LABELS_CSV)
    splits_sha_before = sha256_file(SPLITS_JSON)

    if labels_sha_before != EXPECTED_LABELS_SHA256:
        raise RuntimeError(
            f"Labels hash mismatch before experiment: {labels_sha_before}"
        )

    split_manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    feature_manifest = json.loads(FEATURES_MANIFEST.read_text(encoding="utf-8"))

    if labels_sha_before != split_manifest["dataset"]["labels_sha256"]:
        raise RuntimeError("Labels hash does not match splits.json metadata")
    if not split_manifest.get("test_set", {}).get("locked", False):
        raise RuntimeError("Test split is not marked locked in splits.json")

    with np.load(FEATURES_NPZ, allow_pickle=False) as features:
        required = {"X", "y", "video_paths", "splits", "groups", "feature_dim", "config_hash"}
        missing = sorted(required.difference(features.files))
        if missing:
            raise RuntimeError(f"features.npz missing arrays: {missing}")

        all_features = np.asarray(features["X"], dtype=np.float32)
        all_labels = np.asarray(features["y"]).astype(str)
        all_paths = np.asarray(features["video_paths"]).astype(str)
        all_splits = np.asarray(features["splits"]).astype(str)
        all_groups = np.asarray(features["groups"]).astype(str)
        feature_dim = int(np.asarray(features["feature_dim"]).item())
        feature_config_hash = str(np.asarray(features["config_hash"]).item())

    if feature_config_hash != EXPECTED_FEATURES_CONFIG_HASH:
        raise RuntimeError(
            f"Feature config hash mismatch: {feature_config_hash}"
        )
    if feature_config_hash != feature_manifest["config_hash"]:
        raise RuntimeError("Feature config hash does not match public manifest")
    if len(all_features) != len(all_labels) or len(all_features) != len(all_paths):
        raise RuntimeError("Feature arrays have inconsistent lengths")
    if len(all_features) != len(all_splits) or len(all_features) != len(all_groups):
        raise RuntimeError("Feature split/group arrays have inconsistent lengths")
    if all_features.shape[1] != feature_dim:
        raise RuntimeError(
            f"Feature dimension mismatch: {all_features.shape[1]} != {feature_dim}"
        )
    if not np.isfinite(all_features).all():
        raise RuntimeError("Features contain non-finite values")

    keep = np.isin(all_splits, USED_SPLITS)
    selected_splits = set(all_splits[keep])
    if selected_splits != set(USED_SPLITS):
        raise RuntimeError(f"Unexpected selected splits: {sorted(selected_splits)}")
    test_videos_selected = int((all_splits[keep] == "test").sum())
    if test_videos_selected != 0:
        raise RuntimeError("A test row was selected")

    split_data = {}
    for split in USED_SPLITS:
        mask = all_splits == split
        split_paths = all_paths[mask]
        split_groups = all_groups[mask]
        split_labels = all_labels[mask]
        split_features = all_features[mask]

        expected_videos = EXPECTED_COUNTS[split]["videos"]
        expected_groups = EXPECTED_COUNTS[split]["groups"]
        manifest_split = split_manifest["splits"][split]

        if len(split_paths) != expected_videos:
            raise RuntimeError(
                f"{split}: expected {expected_videos} videos, found {len(split_paths)}"
            )
        if len(set(split_paths)) != len(split_paths):
            raise RuntimeError(f"{split}: duplicate video paths")
        if set(split_paths) != set(manifest_split["videos"]):
            raise RuntimeError(f"{split}: paths do not match splits.json")
        if set(split_groups) != set(manifest_split["groups"]):
            raise RuntimeError(f"{split}: groups do not match splits.json")
        if len(set(split_groups)) != expected_groups:
            raise RuntimeError(
                f"{split}: expected {expected_groups} groups, "
                f"found {len(set(split_groups))}"
            )
        if set(split_labels) != set(CLASS_NAMES):
            raise RuntimeError(f"{split}: unexpected labels {sorted(set(split_labels))}")
        if split_features.shape != (expected_videos, feature_dim):
            raise RuntimeError(f"{split}: unexpected feature shape {split_features.shape}")
        if not np.isfinite(split_features).all():
            raise RuntimeError(f"{split}: non-finite features")

        split_data[split] = {
            "X": split_features,
            "y": split_labels,
            "paths": split_paths,
            "groups": split_groups,
        }

    train_groups = set(split_data["train"]["groups"])
    validation_groups = set(split_data["validation"]["groups"])
    test_groups = set(split_manifest["splits"]["test"]["groups"])
    overlaps = {
        "train_vs_validation": len(train_groups & validation_groups),
        "train_vs_test": len(train_groups & test_groups),
        "validation_vs_test": len(validation_groups & test_groups),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Split group overlap detected: {overlaps}")

    return {
        "splits": split_data,
        "feature_dim": feature_dim,
        "hashes_before": {
            "features_sha256": features_sha_before,
            "labels_sha256": labels_sha_before,
            "splits_sha256": splits_sha_before,
        },
        "test_videos_selected": test_videos_selected,
        "test_videos_scored": 0,
        "split_group_overlap": overlaps,
        "split_manifest": split_manifest,
        "feature_manifest": feature_manifest,
    }


def load_baseline() -> tuple[Pipeline, LinearSVC, dict]:
    pipeline = joblib.load(MODEL_PIPELINE)
    if not isinstance(pipeline, Pipeline):
        raise RuntimeError(f"Unexpected baseline type: {type(pipeline).__name__}")
    if list(pipeline.named_steps) != ["scaler", "classifier"]:
        raise RuntimeError(f"Unexpected pipeline steps: {list(pipeline.named_steps)}")
    if not isinstance(pipeline.named_steps["scaler"], StandardScaler):
        raise RuntimeError("Baseline scaler is not StandardScaler")
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(classifier, LinearSVC):
        raise RuntimeError("Baseline classifier is not LinearSVC")
    if list(pipeline.classes_) != list(CLASS_NAMES):
        raise RuntimeError(f"Unexpected baseline classes: {pipeline.classes_.tolist()}")

    params = classifier.get_params()
    expected = {
        "C": 0.0001,
        "class_weight": None,
        "dual": "auto",
        "tol": 0.0001,
        "max_iter": 50000,
        "random_state": 42,
    }
    for key, expected_value in expected.items():
        actual = params[key]
        if isinstance(expected_value, float):
            matches = np.isclose(actual, expected_value, atol=0.0, rtol=0.0)
        else:
            matches = actual == expected_value
        if not matches:
            raise RuntimeError(
                f"Unexpected baseline classifier parameter {key}: {actual}"
            )
    return pipeline, classifier, params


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
    precision_per_class, recall_per_class, f1_per_class, support = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "n_videos": int(len(y_true)),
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
        "specificity": float(specificity),
        "n_errors": int(fp + fn),
        "per_class": {
            label: {
                "precision": float(precision_per_class[index]),
                "recall": float(recall_per_class[index]),
                "f1": float(f1_per_class[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }


def compute_group_metrics(
    frame: pd.DataFrame,
    group_col: str = "source_group",
    label_col: str = "true_label",
    error_col: str = "error",
) -> dict:
    if frame.empty:
        raise ValueError("Cannot compute group metrics on an empty frame")
    group_errors = frame.groupby(group_col)[error_col].mean()
    mixed_by_group = frame.groupby(group_col)[label_col].nunique() > 1
    mixed_mask = frame[group_col].map(mixed_by_group).astype(bool)
    group_sizes = frame.groupby(group_col).size()
    return {
        "n_groups": int(len(group_errors)),
        "n_singleton_groups": int((group_sizes == 1).sum()),
        "n_mixed_label_groups": int(mixed_by_group.sum()),
        "n_pure_label_groups": int((~mixed_by_group).sum()),
        "n_error_free_groups": int((group_errors == 0).sum()),
        "n_error_groups": int((group_errors > 0).sum()),
        "group_balanced_error_rate": float(group_errors.mean()),
        "group_balanced_accuracy": float(1.0 - group_errors.mean()),
        "group_error_rate_std": (
            float(np.std(group_errors.to_numpy(dtype=float), ddof=1))
            if len(group_errors) > 1
            else 0.0
        ),
        "mixed_group_videos": int(mixed_mask.sum()),
        "pure_group_videos": int((~mixed_mask).sum()),
        "mixed_group_error_rate": (
            float(frame.loc[mixed_mask, error_col].mean()) if mixed_mask.any() else None
        ),
        "pure_group_error_rate": (
            float(frame.loc[~mixed_mask, error_col].mean())
            if (~mixed_mask).any()
            else None
        ),
    }


def reproduce_baseline(
    pipeline: Pipeline, validation: dict
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    scores = np.asarray(pipeline.decision_function(validation["X"]), dtype=float)
    predictions = np.asarray(pipeline.predict(validation["X"])).astype(str)

    saved = pd.read_csv(BASELINE_PREDICTIONS_CSV)
    required_columns = {"video_path", "true_label", "predicted_label", "score"}
    if not required_columns.issubset(saved.columns):
        raise RuntimeError("Saved baseline predictions have unexpected columns")
    if saved["video_path"].duplicated().any():
        raise RuntimeError("Saved baseline predictions contain duplicate paths")
    saved = saved.set_index("video_path").reindex(validation["paths"])
    if saved.isna().any().any():
        raise RuntimeError("Saved baseline predictions are missing a validation path")

    if not np.allclose(
        scores, saved["score"].to_numpy(dtype=float), atol=1e-8, rtol=0
    ):
        raise RuntimeError("Reproduced scores do not match saved baseline predictions")
    if not np.array_equal(predictions, saved["predicted_label"].to_numpy()):
        raise RuntimeError("Reproduced predictions do not match saved baseline predictions")
    if not np.array_equal(validation["y"], saved["true_label"].to_numpy()):
        raise RuntimeError("Validation labels do not match saved baseline predictions")

    metrics = compute_metrics(validation["y"], predictions)
    frame = pd.DataFrame(
        {
            "video_path": validation["paths"],
            "source_group": validation["groups"],
            "true_label": validation["y"],
            "baseline_score": scores,
            "baseline_prediction": predictions,
        }
    )
    frame["baseline_error"] = frame["baseline_prediction"] != frame["true_label"]
    group_metrics = compute_group_metrics(
        frame.assign(error=frame["baseline_error"])
    )

    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    saved_metrics = metadata["validation_metrics"]
    compare_keys = (
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "false_positive",
        "false_negative",
    )
    for key in compare_keys:
        if not np.isclose(metrics[key], saved_metrics[key], atol=1e-12, rtol=0):
            raise RuntimeError(f"Reproduced baseline {key} does not match metadata")
    if metrics["confusion_matrix"] != saved_metrics["confusion_matrix"]:
        raise RuntimeError("Reproduced baseline confusion matrix does not match metadata")

    return scores, predictions, metrics, group_metrics


def fit_projection(X_scaled: np.ndarray, groups: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    unique_groups, inverse, counts = np.unique(
        groups, return_inverse=True, return_counts=True
    )
    sums = np.zeros((len(unique_groups), X_scaled.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, np.asarray(X_scaled, dtype=np.float64))
    eligible = counts >= 2
    if eligible.sum() < 2:
        raise RuntimeError("Fewer than two training groups have at least two videos")
    centroids = sums[eligible] / counts[eligible, None]
    centered = centroids - centroids.mean(axis=0, keepdims=True)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    total_variance = float(np.sum(singular_values**2))
    if total_variance <= 0.0:
        raise RuntimeError("Between-group variance is zero")
    n_components = min(k, len(singular_values))
    components = right_vectors[:n_components]
    removed = float(np.sum(singular_values[:n_components] ** 2) / total_variance)
    diagnostics = {
        "requested_k": int(k),
        "n_groups_total": int(len(unique_groups)),
        "n_groups_used": int(eligible.sum()),
        "n_components": int(n_components),
        "n_singular_values": int(len(singular_values)),
        "total_between_group_variance": total_variance,
        "removed_variance_fraction": removed,
        "top_singular_value": float(singular_values[0]),
    }
    return components, diagnostics


def project_features(X_scaled: np.ndarray, components: np.ndarray) -> np.ndarray:
    values = np.asarray(X_scaled, dtype=np.float64)
    coefficients = values @ components.T
    return values - coefficients @ components


def fit_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    k: int,
    classifier_params: dict,
) -> dict:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    if k == 0:
        classifier = LinearSVC(**classifier_params)
        classifier.fit(X_scaled, y_train)
        return {
            "k": 0,
            "scaler": scaler,
            "projection": None,
            "second_scaler": None,
            "classifier": classifier,
            "projection_diagnostics": {
                "requested_k": 0,
                "n_groups_total": int(len(set(groups_train))),
                "n_groups_used": 0,
                "n_components": 0,
                "n_singular_values": 0,
                "total_between_group_variance": 0.0,
                "removed_variance_fraction": 0.0,
                "top_singular_value": 0.0,
            },
        }

    components, diagnostics = fit_projection(X_scaled, groups_train, k)
    projected = project_features(X_scaled, components)
    second_scaler = StandardScaler()
    transformed = second_scaler.fit_transform(projected)
    classifier = LinearSVC(**classifier_params)
    classifier.fit(transformed, y_train)
    return {
        "k": int(k),
        "scaler": scaler,
        "projection": components,
        "second_scaler": second_scaler,
        "classifier": classifier,
        "projection_diagnostics": diagnostics,
    }


def predict_candidate(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_scaled = model["scaler"].transform(X)
    if model["k"] > 0:
        X_scaled = project_features(X_scaled, model["projection"])
        X_scaled = model["second_scaler"].transform(X_scaled)
    predictions = np.asarray(model["classifier"].predict(X_scaled)).astype(str)
    scores = np.asarray(model["classifier"].decision_function(X_scaled), dtype=float)
    return predictions, scores


def run_inner_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    classifier_params: dict,
) -> tuple[pd.DataFrame, list[dict], list[dict], list[dict]]:
    splitter = StratifiedGroupKFold(
        n_splits=N_INNER_FOLDS, shuffle=True, random_state=CV_SEED
    )
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    if len(folds) != N_INNER_FOLDS:
        raise RuntimeError("Unexpected number of inner folds")

    for index, (train_index, test_index) in enumerate(folds):
        train_group_set = set(groups[train_index])
        test_group_set = set(groups[test_index])
        if train_group_set & test_group_set:
            raise RuntimeError(f"Inner fold {index} has group overlap")
        if set(y[train_index]) != set(CLASS_NAMES):
            raise RuntimeError(f"Inner fold {index} training partition has one class")
        if set(y[test_index]) != set(CLASS_NAMES):
            raise RuntimeError(f"Inner fold {index} test partition has one class")

    fold_rows = []
    summary_rows = []
    diagnostics_rows = []

    for k in K_VALUES:
        print(f"Running inner CV for k={k}...", flush=True)
        oof_predictions = np.full(len(y), "", dtype=object)
        oof_scores = np.zeros(len(y), dtype=float)

        for fold_index, (train_index, test_index) in enumerate(folds):
            model = fit_candidate(
                X[train_index],
                y[train_index],
                groups[train_index],
                k,
                classifier_params,
            )
            predictions, scores = predict_candidate(model, X[test_index])
            oof_predictions[test_index] = predictions
            oof_scores[test_index] = scores

            metrics = compute_metrics(y[test_index], predictions)
            fold_frame = pd.DataFrame(
                {
                    "source_group": groups[test_index],
                    "true_label": y[test_index],
                    "prediction": predictions,
                    "error": predictions != y[test_index],
                }
            )
            group_metrics = compute_group_metrics(fold_frame)
            fold_rows.append(
                {
                    "k": int(k),
                    "fold": int(fold_index),
                    "n_train_videos": int(len(train_index)),
                    "n_test_videos": int(len(test_index)),
                    "n_train_groups": int(len(set(groups[train_index]))),
                    "n_test_groups": int(len(set(groups[test_index]))),
                    "macro_f1": metrics["f1_macro"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "accuracy": metrics["accuracy"],
                    "group_balanced_error_rate": group_metrics[
                        "group_balanced_error_rate"
                    ],
                    "mixed_group_error_rate": group_metrics["mixed_group_error_rate"],
                    "pure_group_error_rate": group_metrics["pure_group_error_rate"],
                    "false_positive": metrics["false_positive"],
                    "false_negative": metrics["false_negative"],
                    "n_errors": metrics["n_errors"],
                }
            )
            diagnostics = dict(model["projection_diagnostics"])
            diagnostics.update({"scope": "inner_cv_fold", "fold": int(fold_index)})
            diagnostics_rows.append(diagnostics)
            print(
                f"  k={k}, fold={fold_index}: "
                f"macro_f1={metrics['f1_macro']:.4f}, "
                f"group_err={group_metrics['group_balanced_error_rate']:.4f}",
                flush=True,
            )

        if np.any(oof_predictions == ""):
            raise RuntimeError(f"k={k} inner CV did not produce all OOF predictions")

        pooled_metrics = compute_metrics(y, oof_predictions.astype(str))
        pooled_frame = pd.DataFrame(
            {
                "source_group": groups,
                "true_label": y,
                "prediction": oof_predictions.astype(str),
                "error": oof_predictions.astype(str) != y,
            }
        )
        pooled_group_metrics = compute_group_metrics(pooled_frame)
        summary_rows.append(
            {
                "k": int(k),
                "macro_f1": pooled_metrics["f1_macro"],
                "balanced_accuracy": pooled_metrics["balanced_accuracy"],
                "accuracy": pooled_metrics["accuracy"],
                "group_balanced_error_rate": pooled_group_metrics[
                    "group_balanced_error_rate"
                ],
                "mixed_group_error_rate": pooled_group_metrics[
                    "mixed_group_error_rate"
                ],
                "pure_group_error_rate": pooled_group_metrics["pure_group_error_rate"],
                "false_positive": pooled_metrics["false_positive"],
                "false_negative": pooled_metrics["false_negative"],
                "n_errors": pooled_metrics["n_errors"],
                "n_groups": pooled_group_metrics["n_groups"],
                "mean_fold_macro_f1": float(
                    np.mean(
                        [
                            row["macro_f1"]
                            for row in fold_rows
                            if row["k"] == int(k)
                        ]
                    )
                ),
                "mean_fold_group_balanced_error_rate": float(
                    np.mean(
                        [
                            row["group_balanced_error_rate"]
                            for row in fold_rows
                            if row["k"] == int(k)
                        ]
                    )
                ),
            }
        )
        print(
            f"  k={k} pooled OOF: macro_f1={pooled_metrics['f1_macro']:.4f}, "
            f"group_err={pooled_group_metrics['group_balanced_error_rate']:.4f}",
            flush=True,
        )

    return pd.DataFrame(fold_rows), summary_rows, diagnostics_rows, folds


def select_k(summary_rows: list[dict]) -> dict:
    by_k = {row["k"]: row for row in summary_rows}
    if set(by_k) != set(K_VALUES):
        raise RuntimeError("Inner-CV summaries are missing a candidate k")

    best_f1 = max(row["macro_f1"] for row in summary_rows)
    shortlist = [
        row
        for row in summary_rows
        if row["macro_f1"] >= best_f1 - SELECTION_F1_TOLERANCE
    ]
    chosen = min(
        shortlist, key=lambda row: (row["group_balanced_error_rate"], row["k"])
    )
    baseline = by_k[0]
    gain = float(chosen["macro_f1"] - baseline["macro_f1"])
    fallback = bool(chosen["k"] > 0 and gain < MIN_OOF_GAIN)
    selected_k = 0 if (chosen["k"] == 0 or fallback) else int(chosen["k"])

    return {
        "rule": (
            "Pooled OOF macro F1 shortlist within 0.005 of the best; "
            "then lowest pooled OOF group-balanced error rate; "
            "ties by smaller k; require >=0.005 OOF macro-F1 gain over k=0."
        ),
        "n_folds": N_INNER_FOLDS,
        "cv_seed": CV_SEED,
        "metric": "pooled out-of-fold predictions",
        "f1_tolerance": SELECTION_F1_TOLERANCE,
        "minimum_gain_over_k0": MIN_OOF_GAIN,
        "best_oof_macro_f1": float(best_f1),
        "shortlist_k": [int(row["k"]) for row in sorted(shortlist, key=lambda row: row["k"])],
        "chosen_k_before_gain_rule": int(chosen["k"]),
        "chosen_oof_macro_f1": float(chosen["macro_f1"]),
        "chosen_oof_group_balanced_error_rate": float(
            chosen["group_balanced_error_rate"]
        ),
        "gain_over_k0": gain,
        "fallback_to_k0": fallback,
        "selected_k": int(selected_k),
    }


def fit_full_projection_diagnostics(
    X_train: np.ndarray, groups_train: np.ndarray
) -> list[dict]:
    rows = []
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    for k in K_VALUES:
        if k == 0:
            rows.append(
                {
                    "scope": "full_train",
                    "fold": "",
                    "requested_k": 0,
                    "n_groups_total": int(len(set(groups_train))),
                    "n_groups_used": 0,
                    "n_components": 0,
                    "n_singular_values": 0,
                    "total_between_group_variance": 0.0,
                    "removed_variance_fraction": 0.0,
                    "top_singular_value": 0.0,
                }
            )
            continue
        _, diagnostics = fit_projection(X_scaled, groups_train, k)
        diagnostics.update({"scope": "full_train", "fold": ""})
        rows.append(diagnostics)
    return rows


def run_shuffled_controls(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    groups_validation: np.ndarray,
    selected_k: int,
    classifier_params: dict,
    candidate_metrics: dict,
    candidate_group_metrics: dict,
) -> tuple[pd.DataFrame, dict]:
    columns = [
        "repetition",
        "macro_f1",
        "balanced_accuracy",
        "group_balanced_error_rate",
        "false_positive",
        "false_negative",
        "n_errors",
        "n_groups_used",
        "removed_variance_fraction",
    ]
    if selected_k == 0:
        return pd.DataFrame(columns=columns), {
            "applicable": False,
            "reason": "Selected k=0; no projection was fitted.",
            "source_specific_evidence": False,
            "macro_f1_exceeds_control_p95": False,
            "group_error_below_control_p5": False,
        }

    rng = np.random.default_rng(CONTROL_SEED)
    rows = []
    print(
        f"Running {CONTROL_REPETITIONS} shuffled-group projection controls...",
        flush=True,
    )
    for repetition in range(CONTROL_REPETITIONS):
        permutation = rng.permutation(len(groups_train))
        shuffled_groups = groups_train[permutation]
        model = fit_candidate(
            X_train,
            y_train,
            shuffled_groups,
            selected_k,
            classifier_params,
        )
        predictions, _ = predict_candidate(model, X_validation)
        metrics = compute_metrics(y_validation, predictions)
        control_frame = pd.DataFrame(
            {
                "source_group": groups_validation,
                "true_label": y_validation,
                "prediction": predictions,
                "error": predictions != y_validation,
            }
        )
        group_metrics = compute_group_metrics(control_frame)
        rows.append(
            {
                "repetition": int(repetition),
                "macro_f1": metrics["f1_macro"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "group_balanced_error_rate": group_metrics[
                    "group_balanced_error_rate"
                ],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "n_errors": metrics["n_errors"],
                "n_groups_used": int(model["projection_diagnostics"]["n_groups_used"]),
                "removed_variance_fraction": float(
                    model["projection_diagnostics"]["removed_variance_fraction"]
                ),
            }
        )
        if (repetition + 1) % 20 == 0 or repetition == CONTROL_REPETITIONS - 1:
            print(f"  control {repetition + 1}/{CONTROL_REPETITIONS}", flush=True)

    control_frame = pd.DataFrame(rows, columns=columns)
    macro_f1_p95 = float(np.percentile(control_frame["macro_f1"], 95))
    group_error_p5 = float(
        np.percentile(control_frame["group_balanced_error_rate"], 5)
    )
    real_macro_f1 = float(candidate_metrics["f1_macro"])
    real_group_error = float(candidate_group_metrics["group_balanced_error_rate"])
    macro_f1_exceeds_p95 = bool(real_macro_f1 > macro_f1_p95)
    group_error_below_p5 = bool(real_group_error < group_error_p5)

    summary = {
        "applicable": True,
        "randomization": (
            "Training group labels permuted across training videos, preserving "
            "the empirical group-size multiset; all preprocessing, projection, "
            "and classifier fitting remain training-only."
        ),
        "n_repetitions": CONTROL_REPETITIONS,
        "seed": CONTROL_SEED,
        "selected_k": int(selected_k),
        "macro_f1_percentile95": macro_f1_p95,
        "macro_f1_mean": float(control_frame["macro_f1"].mean()),
        "macro_f1_std": float(control_frame["macro_f1"].std(ddof=1)),
        "macro_f1_min": float(control_frame["macro_f1"].min()),
        "macro_f1_max": float(control_frame["macro_f1"].max()),
        "group_balanced_error_percentile5": group_error_p5,
        "group_balanced_error_mean": float(
            control_frame["group_balanced_error_rate"].mean()
        ),
        "group_balanced_error_std": float(
            control_frame["group_balanced_error_rate"].std(ddof=1)
        ),
        "group_balanced_error_min": float(
            control_frame["group_balanced_error_rate"].min()
        ),
        "group_balanced_error_max": float(
            control_frame["group_balanced_error_rate"].max()
        ),
        "real_macro_f1": real_macro_f1,
        "real_group_balanced_error_rate": real_group_error,
        "macro_f1_exceeds_control_p95": macro_f1_exceeds_p95,
        "group_error_below_control_p5": group_error_below_p5,
        "empirical_percentile_macro_f1": float(
            100.0 * np.mean(control_frame["macro_f1"] < real_macro_f1)
        ),
        "empirical_percentile_group_balanced_error": float(
            100.0 * np.mean(control_frame["group_balanced_error_rate"] > real_group_error)
        ),
        "source_specific_evidence": bool(
            macro_f1_exceeds_p95 and group_error_below_p5
        ),
    }
    return control_frame, summary


def bootstrap_group_differences(
    frame: pd.DataFrame, resamples: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    group_ids = np.array(sorted(frame["source_group"].unique()))
    group_frames = {
        group: frame.loc[frame["source_group"] == group].reset_index(drop=True)
        for group in group_ids
    }
    rng = np.random.default_rng(seed)
    rows = []
    invalid = 0

    for resample_index in range(resamples):
        sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
        sample = pd.concat(
            [group_frames[group] for group in sampled_groups], ignore_index=True
        )
        if set(sample["true_label"]) != set(CLASS_NAMES):
            invalid += 1
            continue
        baseline = compute_metrics(
            sample["true_label"].to_numpy(),
            sample["baseline_prediction"].to_numpy(),
        )
        candidate = compute_metrics(
            sample["true_label"].to_numpy(),
            sample["candidate_prediction"].to_numpy(),
        )
        baseline_group_error = float(
            np.mean([group_frames[group]["baseline_error"].mean() for group in sampled_groups])
        )
        candidate_group_error = float(
            np.mean([group_frames[group]["candidate_error"].mean() for group in sampled_groups])
        )
        rows.append(
            {
                "resample": int(resample_index),
                "n_rows": int(len(sample)),
                "baseline_macro_f1": baseline["f1_macro"],
                "candidate_macro_f1": candidate["f1_macro"],
                "delta_macro_f1": candidate["f1_macro"] - baseline["f1_macro"],
                "baseline_balanced_accuracy": baseline["balanced_accuracy"],
                "candidate_balanced_accuracy": candidate["balanced_accuracy"],
                "delta_balanced_accuracy": (
                    candidate["balanced_accuracy"] - baseline["balanced_accuracy"]
                ),
                "baseline_group_balanced_error_rate": baseline_group_error,
                "candidate_group_balanced_error_rate": candidate_group_error,
                "delta_group_balanced_error_rate": (
                    candidate_group_error - baseline_group_error
                ),
                "baseline_errors": baseline["n_errors"],
                "candidate_errors": candidate["n_errors"],
                "delta_errors": candidate["n_errors"] - baseline["n_errors"],
                "baseline_false_positive": baseline["false_positive"],
                "candidate_false_positive": candidate["false_positive"],
                "delta_false_positive": (
                    candidate["false_positive"] - baseline["false_positive"]
                ),
                "baseline_false_negative": baseline["false_negative"],
                "candidate_false_negative": candidate["false_negative"],
                "delta_false_negative": (
                    candidate["false_negative"] - baseline["false_negative"]
                ),
            }
        )

    bootstrap = pd.DataFrame(rows)
    if bootstrap.empty:
        raise RuntimeError("All group-bootstrap resamples were invalid")

    summary = {
        "method": "paired group-clustered percentile bootstrap",
        "unit": "source_group",
        "n_groups": int(len(group_ids)),
        "n_resamples_requested": int(resamples),
        "n_resamples_valid": int(len(bootstrap)),
        "n_resamples_invalid_single_class": int(invalid),
        "seed": int(seed),
        "note": (
            "Fixed baseline and candidate predictions were resampled by whole "
            "source_group; no model was refitted inside a resample."
        ),
    }
    for metric in (
        "delta_macro_f1",
        "delta_balanced_accuracy",
        "delta_group_balanced_error_rate",
        "delta_errors",
        "delta_false_positive",
        "delta_false_negative",
    ):
        values = bootstrap[metric].to_numpy(dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
    return bootstrap, summary


def build_validation_group_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, group_frame in frame.groupby("source_group"):
        rows.append(
            {
                "source_group": group,
                "n_videos": int(len(group_frame)),
                "n_normal": int((group_frame["true_label"] == "Normal").sum()),
                "n_shoplifting": int(
                    (group_frame["true_label"] == "Shoplifting").sum()
                ),
                "mixed_label_group": bool(group_frame["true_label"].nunique() > 1),
                "baseline_errors": int(group_frame["baseline_error"].sum()),
                "baseline_error_rate": float(group_frame["baseline_error"].mean()),
                "candidate_errors": int(group_frame["candidate_error"].sum()),
                "candidate_error_rate": float(group_frame["candidate_error"].mean()),
                "delta_errors": int(
                    group_frame["candidate_error"].sum()
                    - group_frame["baseline_error"].sum()
                ),
                "delta_error_rate": float(
                    group_frame["candidate_error"].mean()
                    - group_frame["baseline_error"].mean()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("source_group").reset_index(drop=True)


def build_validation_comparison(
    baseline_metrics: dict,
    candidate_metrics: dict,
    baseline_group_metrics: dict,
    candidate_group_metrics: dict,
) -> pd.DataFrame:
    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "n_errors",
    ]
    rows = []
    for metric in metric_names:
        baseline_value = baseline_metrics[metric]
        candidate_value = candidate_metrics[metric]
        rows.append(
            {
                "metric": metric,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "difference": candidate_value - baseline_value,
            }
        )
    group_metric_names = [
        "group_balanced_error_rate",
        "group_balanced_accuracy",
        "mixed_group_error_rate",
        "pure_group_error_rate",
        "n_error_free_groups",
        "n_error_groups",
    ]
    for metric in group_metric_names:
        baseline_value = baseline_group_metrics[metric]
        candidate_value = candidate_group_metrics[metric]
        difference = (
            None
            if baseline_value is None or candidate_value is None
            else candidate_value - baseline_value
        )
        rows.append(
            {
                "metric": metric,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "difference": difference,
            }
        )
    return pd.DataFrame(rows)


def evaluate_outcome(
    selected_k: int,
    baseline_metrics: dict,
    candidate_metrics: dict,
    baseline_group_metrics: dict,
    candidate_group_metrics: dict,
    bootstrap_summary: dict,
    control_summary: dict,
) -> dict:
    delta_group = bootstrap_summary["delta_group_balanced_error_rate"]
    delta_f1 = bootstrap_summary["delta_macro_f1"]
    candidate_mixed = candidate_group_metrics["mixed_group_error_rate"]
    candidate_pure = candidate_group_metrics["pure_group_error_rate"]

    success_criteria = {
        "macro_f1_at_least_0.79055": bool(
            candidate_metrics["f1_macro"] >= SUCCESS_MACRO_F1
        ),
        "balanced_accuracy_at_least_0.78443": bool(
            candidate_metrics["balanced_accuracy"] >= SUCCESS_BALANCED_ACCURACY
        ),
        "errors_at_most_23": bool(
            candidate_metrics["n_errors"] <= SUCCESS_MAX_ERRORS
        ),
        "false_positive_at_most_10": bool(
            candidate_metrics["false_positive"] <= SUCCESS_MAX_FP
        ),
        "false_negative_at_most_17": bool(
            candidate_metrics["false_negative"] <= SUCCESS_MAX_FN
        ),
        "group_balanced_error_at_most_0.18208": bool(
            candidate_group_metrics["group_balanced_error_rate"]
            <= SUCCESS_MAX_GROUP_ERROR
        ),
        "group_balanced_error_delta_ci_entirely_below_zero": bool(
            delta_group["ci95_high"] < 0.0
        ),
        "mixed_group_error_at_most_0.40909": bool(
            candidate_mixed is not None and candidate_mixed <= SUCCESS_MAX_MIXED_ERROR
        ),
        "pure_group_error_at_most_0.10000": bool(
            candidate_pure is not None and candidate_pure <= SUCCESS_MAX_PURE_ERROR
        ),
        "selected_k_positive": bool(selected_k > 0),
    }

    rejection_criteria = {
        "macro_f1_below_0.78555": bool(
            candidate_metrics["f1_macro"] < REJECT_MACRO_F1
        ),
        "macro_f1_delta_ci_entirely_below_zero": bool(
            delta_f1["ci95_high"] < 0.0
        ),
        "balanced_accuracy_below_0.77443": bool(
            candidate_metrics["balanced_accuracy"] < REJECT_BALANCED_ACCURACY
        ),
        "false_positive_above_11": bool(
            candidate_metrics["false_positive"] > REJECT_MAX_FP
        ),
        "false_negative_above_18": bool(
            candidate_metrics["false_negative"] > REJECT_MAX_FN
        ),
        "errors_above_27": bool(candidate_metrics["n_errors"] > REJECT_MAX_ERRORS),
        "group_balanced_error_above_0.22208": bool(
            candidate_group_metrics["group_balanced_error_rate"]
            > REJECT_MAX_GROUP_ERROR
        ),
        "group_balanced_error_delta_ci_entirely_above_zero": bool(
            delta_group["ci95_low"] > 0.0
        ),
        "selected_k_zero": bool(selected_k == 0),
    }

    if selected_k == 0:
        verdict = "no_source_projection_justified"
    elif all(success_criteria.values()):
        verdict = "success"
    elif any(rejection_criteria.values()):
        verdict = "rejected"
    else:
        verdict = "inconclusive"

    source_specific_claim_supported = bool(
        verdict == "success"
        and control_summary.get("source_specific_evidence", False)
    )

    return {
        "selected_k": int(selected_k),
        "success_criteria": success_criteria,
        "rejection_criteria": rejection_criteria,
        "verdict": verdict,
        "source_specific_claim_supported": source_specific_claim_supported,
        "note": (
            "A source-specific mechanism claim requires both the predefined "
            "overall success criteria and both shuffled-group percentile "
            "comparisons to pass."
        ),
    }


def write_report(payload: dict) -> None:
    selection = payload["selection"]
    validation = payload["validation"]
    baseline = validation["baseline"]
    candidate = validation["candidate"]
    baseline_groups = validation["baseline_groups"]
    candidate_groups = validation["candidate_groups"]
    bootstrap = payload["bootstrap"]
    control = payload["shuffled_control"]
    outcome = payload["outcome"]
    integrity = payload["integrity"]

    lines = [
        "# Source-Variance Projection Experiment",
        "",
        f"Created: {payload['created_utc']}",
        "",
        "## Summary",
        "",
        f"- Selected k: **{selection['selected_k']}**",
        f"- Verdict: **`{outcome['verdict']}`**",
        f"- Source-specific claim supported: **{outcome['source_specific_claim_supported']}**",
        f"- Validation macro F1: baseline **{baseline['f1_macro']:.5f}**, "
        f"candidate **{candidate['f1_macro']:.5f}**",
        f"- Validation group-balanced error rate: baseline "
        f"**{baseline_groups['group_balanced_error_rate']:.5f}**, candidate "
        f"**{candidate_groups['group_balanced_error_rate']:.5f}**",
        "",
        "## Method",
        "",
        "- Frozen features: ResNet18 mean + standard deviation vectors, dimension "
        f"{payload['data']['feature_dim']}.",
        "- Candidate k values: " + ", ".join(str(value) for value in K_VALUES) + ".",
        "- For k > 0: train-only `StandardScaler`, equal-group-weighted "
        "between-group scatter, remove top-k source-variance directions, second "
        "train-only `StandardScaler`, unchanged `LinearSVC`.",
        "- k = 0 is the exact frozen baseline control: no projection and no second scaler.",
        "- All scalers, group means, scatter matrices, projections, and classifiers are "
        "fitted only on the training partition of each inner fold or on the full training split.",
        "- Validation group identities are used only after predictions are fixed, for "
        "group-level metrics and bootstrap resampling.",
        f"- k selection rule: {selection['rule']}",
        "",
        "## Training-Only Inner CV",
        "",
        "| k | Pooled OOF macro F1 | Pooled OOF balanced accuracy | Pooled OOF group error | Errors | FP | FN |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in payload["inner_cv_summary"]:
        lines.append(
            f"| {row['k']} | {row['macro_f1']:.5f} | {row['balanced_accuracy']:.5f} | "
            f"{row['group_balanced_error_rate']:.5f} | {row['n_errors']} | "
            f"{row['false_positive']} | {row['false_negative']} |"
        )

    lines.extend(
        [
            "",
            f"- Best pooled OOF macro F1: **{selection['best_oof_macro_f1']:.5f}**",
            f"- Shortlist within {selection['f1_tolerance']:.3f}: "
            f"**{selection['shortlist_k']}**",
            f"- Chosen before gain rule: **k={selection['chosen_k_before_gain_rule']}**",
            f"- Gain over k=0: **{selection['gain_over_k0']:+.5f}**",
            f"- Fallback to k=0: **{selection['fallback_to_k0']}**",
            f"- Final selected k: **{selection['selected_k']}**",
            "",
            "## Projection Diagnostics",
            "",
        ]
    )

    full_train_diagnostics = [
        row
        for row in payload["projection_diagnostics"]
        if row["scope"] == "full_train"
    ]
    lines.extend(
        [
            "| k | Groups available | Groups used | Components | Removed between-group variance |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in full_train_diagnostics:
        lines.append(
            f"| {row['requested_k']} | {row['n_groups_total']} | "
            f"{row['n_groups_used']} | {row['n_components']} | "
            f"{row['removed_variance_fraction']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## Validation Comparison",
            "",
            "| Metric | Baseline | Candidate | Difference |",
            "|---|---:|---:|---:|",
        ]
    )
    integer_metrics = {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "n_errors",
        "n_error_free_groups",
        "n_error_groups",
    }

    def format_metric_value(value, integer: bool, signed: bool = False) -> str:
        if value is None or pd.isna(value):
            return "N/A"
        if integer:
            number = int(round(float(value)))
            return f"{number:+d}" if signed else str(number)
        number = float(value)
        return f"{number:+.5f}" if signed else f"{number:.5f}"

    for row in validation["comparison"]:
        is_integer = row["metric"] in integer_metrics
        baseline_value = format_metric_value(row["baseline"], is_integer)
        candidate_value = format_metric_value(row["candidate"], is_integer)
        difference = format_metric_value(row["difference"], is_integer, signed=True)
        lines.append(
            f"| {row['metric']} | {baseline_value} | {candidate_value} | {difference} |"
        )

    lines.extend(
        [
            "",
            "### Group-Level Validation Metrics",
            "",
            f"- Baseline error-free groups: {baseline_groups['n_error_free_groups']} / "
            f"{baseline_groups['n_groups']}; groups with errors: "
            f"{baseline_groups['n_error_groups']}.",
            f"- Candidate error-free groups: {candidate_groups['n_error_free_groups']} / "
            f"{candidate_groups['n_groups']}; groups with errors: "
            f"{candidate_groups['n_error_groups']}.",
            f"- Baseline mixed-group error rate: "
            f"{baseline_groups['mixed_group_error_rate']:.5f}; pure-group error rate: "
            f"{baseline_groups['pure_group_error_rate']:.5f}.",
            f"- Candidate mixed-group error rate: "
            f"{candidate_groups['mixed_group_error_rate']:.5f}; pure-group error rate: "
            f"{candidate_groups['pure_group_error_rate']:.5f}.",
            "",
            "## Paired Group-Clustered Bootstrap",
            "",
            f"Method: {bootstrap['method']}; unit: {bootstrap['unit']}; "
            f"valid resamples: {bootstrap['n_resamples_valid']} / "
            f"{bootstrap['n_resamples_requested']}.",
            "",
            "| Difference | Mean | 95% CI low | 95% CI high |",
            "|---|---:|---:|---:|",
        ]
    )
    for metric in (
        "delta_macro_f1",
        "delta_balanced_accuracy",
        "delta_group_balanced_error_rate",
        "delta_errors",
        "delta_false_positive",
        "delta_false_negative",
    ):
        summary = bootstrap[metric]
        lines.append(
            f"| {metric} | {summary['mean']:+.5f} | "
            f"{summary['ci95_low']:+.5f} | {summary['ci95_high']:+.5f} |"
        )

    lines.extend(
        [
            "",
            "## Group-Shuffled Projection Control",
            "",
        ]
    )
    if control["applicable"]:
        lines.extend(
            [
                f"- Repetitions: {control['n_repetitions']}; seed: {control['seed']}.",
                f"- Randomization: {control['randomization']}",
                f"- Real macro F1: {control['real_macro_f1']:.5f}; control 95th "
                f"percentile: {control['macro_f1_percentile95']:.5f}.",
                f"- Real group-balanced error: "
                f"{control['real_group_balanced_error_rate']:.5f}; control 5th "
                f"percentile: {control['group_balanced_error_percentile5']:.5f}.",
                f"- Real macro F1 exceeds control 95th percentile: "
                f"**{control['macro_f1_exceeds_control_p95']}**.",
                f"- Real group error is below control 5th percentile: "
                f"**{control['group_error_below_control_p5']}**.",
                f"- Source-specific evidence: **{control['source_specific_evidence']}**.",
            ]
        )
    else:
        lines.append(
            f"Not run: {control['reason']} No source-specific claim is made."
        )

    lines.extend(
        [
            "",
            "## Predefined Outcome",
            "",
            f"**Verdict: `{outcome['verdict']}`**",
            "",
            "### Success Criteria",
            "",
            "| Criterion | Passed |",
            "|---|---:|",
        ]
    )
    for key, value in outcome["success_criteria"].items():
        lines.append(f"| {key} | {value} |")

    lines.extend(
        [
            "",
            "### Rejection Criteria",
            "",
            "| Criterion | Triggered |",
            "|---|---:|",
        ]
    )
    for key, value in outcome["rejection_criteria"].items():
        lines.append(f"| {key} | {value} |")

    lines.extend(
        [
            "",
            outcome["note"],
            "",
            "## Limitations",
            "",
            "- Source groups are filename-derived recording-ID proxies, not verified "
            "camera or store metadata.",
            "- The experiment evaluates one validation split and does not establish "
            "generalization to unseen cameras, stores, or recording groups.",
            "- Validation group identities are used only for post-prediction metrics and "
            "bootstrap resampling, not as model inputs.",
            "- The source-variance projection may remove nuisance and label-relevant "
            "variation together.",
            "- Labels are dataset-provided video-level labels and were not independently verified.",
            "- No test row was selected, scored, inspected, or reported.",
            "",
            "## Integrity",
            "",
            f"- Frozen model SHA256 before: `{integrity['frozen_model_sha256_before']}`",
            f"- Frozen model SHA256 after: `{integrity['frozen_model_sha256_after']}`",
            f"- Model unchanged: **{integrity['model_unchanged']}**",
            f"- Features unchanged: **{integrity['features_unchanged']}**",
            f"- Labels unchanged: **{integrity['labels_unchanged']}**",
            f"- Splits unchanged: **{integrity['splits_unchanged']}**",
            f"- Baseline predictions reproduced: **{integrity['baseline_predictions_reproduced']}**",
            f"- Test rows selected: **{integrity['test_videos_selected']}**",
            f"- Test rows scored: **{integrity['test_videos_scored']}**",
            f"- All integrity checks passed: **{integrity['all_checks_passed']}**",
            "",
            "## Outputs",
            "",
        ]
    )
    for name, path in payload["outputs"].items():
        lines.append(f"- `{path}`")

    lines.append("")
    (EXPERIMENT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    started = time.perf_counter()
    print("Starting source-variance projection experiment...", flush=True)

    model_sha_before = sha256_file(MODEL_PIPELINE)
    if model_sha_before != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            f"Frozen model hash mismatch before experiment: {model_sha_before}"
        )

    loaded = load_and_validate_data()
    print("Data integrity checks passed.", flush=True)

    train = loaded["splits"]["train"]
    validation = loaded["splits"]["validation"]
    X_train, y_train, groups_train = train["X"], train["y"], train["groups"]
    X_validation, y_validation, groups_validation = (
        validation["X"],
        validation["y"],
        validation["groups"],
    )

    baseline_pipeline, baseline_classifier, classifier_params = load_baseline()
    (
        baseline_scores,
        baseline_predictions,
        baseline_metrics,
        baseline_group_metrics,
    ) = reproduce_baseline(baseline_pipeline, validation)
    print(
        "Baseline reproduced: "
        f"macro_f1={baseline_metrics['f1_macro']:.5f}, "
        f"group_error={baseline_group_metrics['group_balanced_error_rate']:.5f}",
        flush=True,
    )

    (
        inner_cv_frame,
        inner_cv_summary,
        inner_cv_diagnostics,
        folds,
    ) = run_inner_cv(X_train, y_train, groups_train, classifier_params)
    selection = select_k(inner_cv_summary)
    selected_k = selection["selected_k"]
    print(
        f"Selected k={selected_k} "
        f"(chosen before gain rule={selection['chosen_k_before_gain_rule']}, "
        f"gain={selection['gain_over_k0']:+.5f}).",
        flush=True,
    )

    projection_diagnostics = fit_full_projection_diagnostics(X_train, groups_train)
    all_projection_diagnostics = projection_diagnostics + inner_cv_diagnostics

    if selected_k == 0:
        candidate_predictions = baseline_predictions.copy()
        candidate_scores = baseline_scores.copy()
        full_candidate = None
    else:
        full_candidate = fit_candidate(
            X_train,
            y_train,
            groups_train,
            selected_k,
            classifier_params,
        )
        candidate_predictions, candidate_scores = predict_candidate(
            full_candidate, X_validation
        )

    candidate_metrics = compute_metrics(y_validation, candidate_predictions)
    validation_frame = pd.DataFrame(
        {
            "video_path": validation["paths"],
            "source_group": groups_validation,
            "true_label": y_validation,
            "baseline_score": baseline_scores,
            "baseline_prediction": baseline_predictions,
            "candidate_score": candidate_scores,
            "candidate_prediction": candidate_predictions,
        }
    )
    validation_frame["baseline_error"] = (
        validation_frame["baseline_prediction"] != validation_frame["true_label"]
    )
    validation_frame["candidate_error"] = (
        validation_frame["candidate_prediction"] != validation_frame["true_label"]
    )
    group_n = validation_frame.groupby("source_group")["video_path"].transform("size")
    mixed_by_group = (
        validation_frame.groupby("source_group")["true_label"].nunique() > 1
    )
    validation_frame["group_n"] = group_n.astype(int)
    validation_frame["mixed_label_group"] = (
        validation_frame["source_group"].map(mixed_by_group).astype(bool)
    )
    candidate_group_metrics = compute_group_metrics(
        validation_frame.assign(error=validation_frame["candidate_error"])
    )

    print(
        "Candidate validation: "
        f"macro_f1={candidate_metrics['f1_macro']:.5f}, "
        f"group_error={candidate_group_metrics['group_balanced_error_rate']:.5f}",
        flush=True,
    )

    control_frame, control_summary = run_shuffled_controls(
        X_train,
        y_train,
        groups_train,
        X_validation,
        y_validation,
        groups_validation,
        selected_k,
        classifier_params,
        candidate_metrics,
        candidate_group_metrics,
    )

    bootstrap_frame, bootstrap_summary = bootstrap_group_differences(
        validation_frame, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
    )
    print(
        "Bootstrap complete: "
        f"delta_macro_f1 95% CI "
        f"[{bootstrap_summary['delta_macro_f1']['ci95_low']:+.5f}, "
        f"{bootstrap_summary['delta_macro_f1']['ci95_high']:+.5f}], "
        f"delta_group_error 95% CI "
        f"[{bootstrap_summary['delta_group_balanced_error_rate']['ci95_low']:+.5f}, "
        f"{bootstrap_summary['delta_group_balanced_error_rate']['ci95_high']:+.5f}]",
        flush=True,
    )

    comparison_frame = build_validation_comparison(
        baseline_metrics,
        candidate_metrics,
        baseline_group_metrics,
        candidate_group_metrics,
    )
    group_comparison_frame = build_validation_group_comparison(validation_frame)
    outcome = evaluate_outcome(
        selected_k,
        baseline_metrics,
        candidate_metrics,
        baseline_group_metrics,
        candidate_group_metrics,
        bootstrap_summary,
        control_summary,
    )

    model_sha_after = sha256_file(MODEL_PIPELINE)
    features_sha_after = sha256_file(FEATURES_NPZ)
    labels_sha_after = sha256_file(LABELS_CSV)
    splits_sha_after = sha256_file(SPLITS_JSON)
    hashes_before = loaded["hashes_before"]

    checks = {
        "model_hash_matches_expected_before": (
            model_sha_before == EXPECTED_MODEL_SHA256
        ),
        "model_hash_matches_expected_after": (
            model_sha_after == EXPECTED_MODEL_SHA256
        ),
        "model_unchanged": model_sha_before == model_sha_after,
        "features_unchanged": features_sha_after
        == hashes_before["features_sha256"],
        "labels_unchanged": labels_sha_after == hashes_before["labels_sha256"],
        "splits_unchanged": splits_sha_after == hashes_before["splits_sha256"],
        "labels_hash_matches_expected": labels_sha_after
        == EXPECTED_LABELS_SHA256,
        "split_group_overlap_zero": all(
            value == 0 for value in loaded["split_group_overlap"].values()
        ),
        "test_rows_selected_zero": loaded["test_videos_selected"] == 0,
        "test_rows_scored_zero": loaded["test_videos_scored"] == 0,
        "baseline_predictions_reproduced": True,
        "inner_cv_folds_complete": len(folds) == N_INNER_FOLDS,
    }
    all_checks_passed = bool(all(checks.values()))
    if not all_checks_passed:
        failed = [key for key, value in checks.items() if not value]
        raise SystemExit(f"Integrity check failure after experiment: {failed}")

    integrity = {
        "created_utc": utc_now(),
        "model_sha256_before": model_sha_before,
        "model_sha256_after": model_sha_after,
        "frozen_model_sha256_before": model_sha_before,
        "frozen_model_sha256_after": model_sha_after,
        "features_sha256_before": hashes_before["features_sha256"],
        "features_sha256_after": features_sha_after,
        "labels_sha256_before": hashes_before["labels_sha256"],
        "labels_sha256_after": labels_sha_after,
        "splits_sha256_before": hashes_before["splits_sha256"],
        "splits_sha256_after": splits_sha_after,
        "expected_model_sha256": EXPECTED_MODEL_SHA256,
        "expected_labels_sha256": EXPECTED_LABELS_SHA256,
        "expected_features_config_hash": EXPECTED_FEATURES_CONFIG_HASH,
        "model_unchanged": checks["model_unchanged"],
        "features_unchanged": checks["features_unchanged"],
        "labels_unchanged": checks["labels_unchanged"],
        "splits_unchanged": checks["splits_unchanged"],
        "baseline_predictions_reproduced": True,
        "baseline_metrics_match_metadata": True,
        "split_group_overlap": loaded["split_group_overlap"],
        "test_videos_selected": int(loaded["test_videos_selected"]),
        "test_videos_scored": int(loaded["test_videos_scored"]),
        "test_predictions_written": 0,
        "test_metrics_computed": False,
        "checks": checks,
        "all_checks_passed": all_checks_passed,
    }

    outputs = {
        "run_experiment_py": "experiments/source_variance_projection/run_experiment.py",
        "report_md": "experiments/source_variance_projection/report.md",
        "metrics_json": "experiments/source_variance_projection/metrics.json",
        "inner_cv_results_csv": "experiments/source_variance_projection/inner_cv_results.csv",
        "projection_diagnostics_csv": "experiments/source_variance_projection/projection_diagnostics.csv",
        "validation_comparison_csv": "experiments/source_variance_projection/validation_comparison.csv",
        "validation_predictions_projection_csv": "experiments/source_variance_projection/validation_predictions_projection.csv",
        "validation_group_comparison_csv": "experiments/source_variance_projection/validation_group_comparison.csv",
        "group_bootstrap_differences_csv": "experiments/source_variance_projection/group_bootstrap_differences.csv",
        "shuffled_group_projection_control_csv": "experiments/source_variance_projection/shuffled_group_projection_control.csv",
        "integrity_checks_json": "experiments/source_variance_projection/integrity_checks.json",
    }

    payload = {
        "experiment": "validation-only source-variance projection",
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "data": {
            "feature_dim": int(loaded["feature_dim"]),
            "splits_used": list(USED_SPLITS),
            "train_videos": int(len(y_train)),
            "train_groups": int(len(set(groups_train))),
            "validation_videos": int(len(y_validation)),
            "validation_groups": int(len(set(groups_validation))),
            "test_videos_selected": int(loaded["test_videos_selected"]),
            "test_videos_scored": int(loaded["test_videos_scored"]),
        },
        "method": {
            "name": "training-only top-k source-variance projection",
            "candidate_k": list(K_VALUES),
            "group_scatter_weighting": "equal group weight",
            "groups_used": "training groups with at least two videos",
            "projection": "remove top-k between-group eigenvectors",
            "post_projection_scaler": "second train-only StandardScaler for k > 0",
            "k0_control": "exact frozen baseline pipeline",
            "classifier": "LinearSVC with frozen baseline hyperparameters",
            "inner_cv": f"{N_INNER_FOLDS}-fold StratifiedGroupKFold",
            "inner_cv_seed": CV_SEED,
            "threshold": 0.0,
            "test_used": False,
        },
        "selection": selection,
        "inner_cv_summary": inner_cv_summary,
        "projection_diagnostics": all_projection_diagnostics,
        "validation": {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "baseline_groups": baseline_group_metrics,
            "candidate_groups": candidate_group_metrics,
            "comparison": comparison_frame.to_dict(orient="records"),
            "group_comparison": group_comparison_frame.to_dict(orient="records"),
        },
        "bootstrap": bootstrap_summary,
        "shuffled_control": control_summary,
        "outcome": outcome,
        "integrity": integrity,
        "limitations": [
            "Source groups are filename-derived recording-ID proxies, not verified camera or store metadata.",
            "The experiment evaluates one validation split and does not establish generalization to unseen cameras, stores, or recording groups.",
            "Validation group identities are used only after predictions are fixed, for metrics and bootstrap resampling.",
            "The projection may remove nuisance and label-relevant variation together.",
            "Labels are dataset-provided video-level labels and were not independently verified.",
            "No test row was selected, scored, inspected, or reported.",
        ],
        "outputs": outputs,
    }

    inner_cv_frame.to_csv(
        EXPERIMENT_DIR / "inner_cv_results.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(all_projection_diagnostics).to_csv(
        EXPERIMENT_DIR / "projection_diagnostics.csv",
        index=False,
        lineterminator="\n",
    )
    comparison_frame.to_csv(
        EXPERIMENT_DIR / "validation_comparison.csv",
        index=False,
        lineterminator="\n",
    )
    validation_frame[
        [
            "video_path",
            "source_group",
            "true_label",
            "baseline_score",
            "baseline_prediction",
            "candidate_score",
            "candidate_prediction",
            "baseline_error",
            "candidate_error",
            "group_n",
            "mixed_label_group",
        ]
    ].to_csv(
        EXPERIMENT_DIR / "validation_predictions_projection.csv",
        index=False,
        lineterminator="\n",
    )
    group_comparison_frame.to_csv(
        EXPERIMENT_DIR / "validation_group_comparison.csv",
        index=False,
        lineterminator="\n",
    )
    bootstrap_frame.to_csv(
        EXPERIMENT_DIR / "group_bootstrap_differences.csv",
        index=False,
        lineterminator="\n",
    )
    control_frame.to_csv(
        EXPERIMENT_DIR / "shuffled_group_projection_control.csv",
        index=False,
        lineterminator="\n",
    )
    (EXPERIMENT_DIR / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=json_default),
        encoding="utf-8",
    )
    (EXPERIMENT_DIR / "integrity_checks.json").write_text(
        json.dumps(integrity, indent=2, default=json_default),
        encoding="utf-8",
    )
    write_report(payload)

    print("")
    print("Source-variance projection experiment complete")
    print(f"  Selected k: {selected_k}")
    print(
        f"  Candidate macro F1: {candidate_metrics['f1_macro']:.5f} "
        f"(baseline {baseline_metrics['f1_macro']:.5f})"
    )
    print(
        f"  Candidate group-balanced error: "
        f"{candidate_group_metrics['group_balanced_error_rate']:.5f} "
        f"(baseline {baseline_group_metrics['group_balanced_error_rate']:.5f})"
    )
    print(f"  Verdict: {outcome['verdict']}")
    print(
        f"  Source-specific claim supported: "
        f"{outcome['source_specific_claim_supported']}"
    )
    print(f"  All integrity checks passed: {all_checks_passed}")
    print(f"  Outputs: {EXPERIMENT_DIR}")
    print(f"  Elapsed: {payload['elapsed_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
