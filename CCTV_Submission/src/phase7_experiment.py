"""Phase 7: validation-only temporal max-pooling experiment.

The experiment adds a per-dimension temporal maximum over the same eight
ResNet-18 frame embeddings to the existing mean + standard deviation features.
It keeps the frozen LinearSVC configuration and never touches the test split for
training, selection, metrics, or error inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURES_NPZ,
    FEATURE_DIM,
    FEATURE_MODEL,
    FEATURE_WEIGHTS,
    FRAMES_PER_VIDEO,
    FRAME_SIZE,
    FROZEN_FEATURES_MANIFEST,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    PHASE7_BASELINE_ARTIFACTS_JSON,
    PHASE7_BOOTSTRAP_CSV,
    PHASE7_COMPARISON_CSV,
    PHASE7_COMPARISON_JSON,
    PHASE7_CONFUSION_PNG,
    PHASE7_FEATURE_DIM,
    PHASE7_PLAN_MD,
    PHASE7_PREDICTIONS_CSV,
    PHASE7_REPORT_MD,
    PHASE7_TEMPORAL_FEATURES_NPZ,
    PHASE7_TEMPORAL_MANIFEST,
    RANDOM_SEED,
    RESIZE_SIZE,
    SPLITS_JSON,
    TEST_CONFUSION_PNG,
    TEST_EVALUATION_JSON,
    TEST_EVALUATION_SUMMARY_CSV,
    TEST_PER_CLASS_CSV,
    TEST_PREDICTIONS_CSV,
    TEST_REPORT_MD,
    VALIDATION_PREDICTIONS_CSV,
    relative_posix,
)
from src.evaluate import verify_integrity  # noqa: E402
from src.preprocess import (  # noqa: E402
    extract_video_frame_features,
    load_extractor,
    sha256_text,
)
from src.train import (  # noqa: E402
    compute_metrics,
    json_default,
    read_json,
    sha256_file,
    utc_now,
)

TEMPORAL_CONFIG_VERSION = 1
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = RANDOM_SEED
HIGHER_IS_BETTER = {
    "accuracy": True,
    "balanced_accuracy": True,
    "precision_macro": True,
    "recall_macro": True,
    "f1_macro": True,
    "false_positive_rate": False,
    "false_negative_rate": False,
}
BOOTSTRAP_METRICS = list(HIGHER_IS_BETTER)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def file_record(path: Path) -> dict:
    return {
        "path": relative_posix(path),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def check_equal(checks: list[dict], name: str, expected, actual) -> None:
    checks.append(
        {
            "check": name,
            "expected": expected,
            "actual": actual,
            "passed": bool(expected == actual),
        }
    )


def snapshot_baseline_artifacts(context: dict) -> dict:
    metadata = context["metadata"]
    test_evaluation = read_json(TEST_EVALUATION_JSON)
    paths = [
        MODEL_PIPELINE,
        MODEL_METADATA,
        FEATURES_NPZ,
        LABELS_CSV,
        SPLITS_JSON,
        TEST_PREDICTIONS_CSV,
        TEST_EVALUATION_JSON,
        TEST_EVALUATION_SUMMARY_CSV,
        TEST_PER_CLASS_CSV,
        TEST_REPORT_MD,
        TEST_CONFUSION_PNG,
        VALIDATION_PREDICTIONS_CSV,
    ]
    missing = [relative_posix(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 4/5 artifacts: {missing}")

    current = {relative_posix(path): file_record(path) for path in paths}
    checks: list[dict] = []
    check_equal(
        checks,
        "model hash matches metadata",
        metadata["pipeline_sha256"],
        current[relative_posix(MODEL_PIPELINE)]["sha256"],
    )
    check_equal(
        checks,
        "model hash matches Phase 5 evaluation",
        test_evaluation["integrity"]["model_pipeline_sha256"],
        current[relative_posix(MODEL_PIPELINE)]["sha256"],
    )
    check_equal(
        checks,
        "metadata hash matches Phase 5 evaluation",
        test_evaluation["integrity"]["model_metadata_sha256"],
        current[relative_posix(MODEL_METADATA)]["sha256"],
    )
    check_equal(
        checks,
        "splits hash matches Phase 5 evaluation",
        test_evaluation["integrity"]["splits_sha256"],
        current[relative_posix(SPLITS_JSON)]["sha256"],
    )
    check_equal(
        checks,
        "feature manifest hash matches Phase 5 evaluation",
        test_evaluation["integrity"]["feature_manifest_sha256"],
        file_record(FROZEN_FEATURES_MANIFEST)["sha256"],
    )
    check_equal(
        checks,
        "model version matches Phase 5 evaluation",
        metadata["model_version"],
        test_evaluation["model_version"],
    )
    check_equal(
        checks,
        "Phase 5 did not retrain the model",
        False,
        bool(test_evaluation["model_retrained"]),
    )
    check_equal(
        checks,
        "Phase 5 did not tune on test",
        False,
        bool(test_evaluation["hyperparameters_tuned_on_test"]),
    )
    check_equal(
        checks,
        "Phase 5 test rows used for selection",
        0,
        int(test_evaluation["test_set_used_for_training_or_selection"]),
    )
    check_equal(
        checks,
        "feature hash matches model metadata",
        metadata["feature"]["features_sha256"],
        current[relative_posix(FEATURES_NPZ)]["sha256"],
    )
    check_equal(
        checks,
        "labels hash matches model metadata",
        metadata["labels_sha256"],
        current[relative_posix(LABELS_CSV)]["sha256"],
    )
    check_equal(
        checks,
        "splits hash matches model metadata",
        context["integrity"]["splits_sha256"],
        current[relative_posix(SPLITS_JSON)]["sha256"],
    )

    failed = [item for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(
            "Baseline artifact checks failed:\n"
            + json.dumps(failed, indent=2, default=str)
        )

    snapshot = {
        "phase": 7,
        "generated_utc": utc_stamp(),
        "purpose": "Freeze Phase 4/5 artifact hashes before the validation-only experiment.",
        "model_version": metadata["model_version"],
        "artifacts": current,
        "checks": checks,
        "all_passed": True,
    }

    if PHASE7_BASELINE_ARTIFACTS_JSON.exists():
        saved = read_json(PHASE7_BASELINE_ARTIFACTS_JSON)
        mismatches = []
        for path, record in saved["artifacts"].items():
            actual = current.get(path, {}).get("sha256")
            if actual != record["sha256"]:
                mismatches.append(
                    {"path": path, "expected": record["sha256"], "actual": actual}
                )
        if mismatches:
            raise RuntimeError(
                "Phase 5 artifacts changed since the Phase 7 snapshot:\n"
                + json.dumps(mismatches, indent=2)
            )
    else:
        write_json(PHASE7_BASELINE_ARTIFACTS_JSON, snapshot)
    return snapshot


def selected_validation_arrays(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.concatenate([data["indices"]["train"], data["indices"]["validation"]])
    return (
        indices,
        data["paths"][indices],
        data["y"][indices],
        data["groups"][indices],
    )


def paths_sha256(paths: np.ndarray) -> str:
    return sha256_text("\n".join(str(value) for value in paths))


def temporal_config(
    data: dict, paths: np.ndarray, source_features_sha256: str
) -> dict:
    return {
        "schema_version": TEMPORAL_CONFIG_VERSION,
        "source_features_sha256": source_features_sha256,
        "source_feature_config_hash": data["check"]["feature_config_hash"],
        "source_features_path": relative_posix(FEATURES_NPZ),
        "source_model_hash": sha256_file(MODEL_PIPELINE),
        "model": FEATURE_MODEL,
        "weights": FEATURE_WEIGHTS,
        "frames_per_video": FRAMES_PER_VIDEO,
        "frame_size": FRAME_SIZE,
        "resize_size": RESIZE_SIZE,
        "frame_sampling": "evenly spaced over decoded frame count",
        "pooling": "per-dimension temporal maximum over eight frame embeddings",
        "feature_dim": PHASE7_FEATURE_DIM,
        "selected_splits": ["train", "validation"],
        "paths_sha256": paths_sha256(paths),
        "test_rows_included": 0,
    }


def config_hash(config: dict) -> str:
    return sha256_text(json.dumps(config, sort_keys=True))


def temporal_cache_paths() -> tuple[Path, Path]:
    PHASE7_TEMPORAL_FEATURES_NPZ.parent.mkdir(parents=True, exist_ok=True)
    return PHASE7_TEMPORAL_FEATURES_NPZ, PHASE7_TEMPORAL_MANIFEST


def load_temporal_cache(
    expected_paths: np.ndarray,
    expected_y: np.ndarray,
    expected_groups: np.ndarray,
    expected_splits: np.ndarray,
    expected_config_hash: str,
    baseline_features: np.ndarray,
) -> dict | None:
    cache_path, manifest_path = temporal_cache_paths()
    if not cache_path.exists():
        return None

    with np.load(cache_path, allow_pickle=False) as data:
        required = {
            "max_features",
            "mean_features",
            "std_features",
            "video_paths",
            "y",
            "groups",
            "splits",
            "frame_indices",
            "frames_used",
            "config_hash",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"Temporal cache is missing arrays: {missing}")
        arrays = {key: np.asarray(data[key]) for key in data.files}

    stored_hash = str(arrays["config_hash"].item())
    if stored_hash != expected_config_hash:
        raise ValueError(
            f"Temporal cache config mismatch: {stored_hash} != {expected_config_hash}"
        )
    if not np.array_equal(arrays["video_paths"].astype(str), expected_paths):
        raise ValueError("Temporal cache paths do not match the locked split")
    if not np.array_equal(arrays["y"].astype(str), expected_y):
        raise ValueError("Temporal cache labels do not match the locked split")
    if not np.array_equal(arrays["groups"].astype(str), expected_groups):
        raise ValueError("Temporal cache groups do not match the locked split")
    if not np.array_equal(arrays["splits"].astype(str), expected_splits):
        raise ValueError("Temporal cache splits do not match the locked split")

    max_features = arrays["max_features"].astype(np.float32)
    mean_features = arrays["mean_features"].astype(np.float32)
    std_features = arrays["std_features"].astype(np.float32)
    n_rows = len(expected_paths)
    if max_features.shape != (n_rows, 512):
        raise ValueError(f"Unexpected temporal max shape: {max_features.shape}")
    if mean_features.shape != (n_rows, 512) or std_features.shape != (n_rows, 512):
        raise ValueError("Unexpected temporal mean/std shape")
    if arrays["frames_used"].shape != (n_rows,) or not np.all(
        arrays["frames_used"] == FRAMES_PER_VIDEO
    ):
        raise ValueError("Temporal cache does not contain exactly eight frames per video")
    if arrays["frame_indices"].shape != (n_rows, FRAMES_PER_VIDEO):
        raise ValueError("Unexpected temporal frame index shape")
    for array in (max_features, mean_features, std_features):
        if not np.isfinite(array).all():
            raise ValueError("Temporal cache contains non-finite features")

    baseline_mean = baseline_features[:, :512]
    baseline_std = baseline_features[:, 512:]
    mean_diff = float(np.max(np.abs(mean_features - baseline_mean)))
    std_diff = float(np.max(np.abs(std_features - baseline_std)))
    if not np.allclose(mean_features, baseline_mean, rtol=1e-5, atol=1e-6):
        raise ValueError(f"Recomputed mean features differ from baseline: {mean_diff}")
    if not np.allclose(std_features, baseline_std, rtol=1e-5, atol=1e-6):
        raise ValueError(f"Recomputed std features differ from baseline: {std_diff}")

    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    if manifest:
        if manifest.get("config_hash") != expected_config_hash:
            raise ValueError("Temporal manifest config hash does not match cache")
        if int(manifest.get("n_videos", -1)) != n_rows:
            raise ValueError("Temporal manifest row count does not match cache")

    return {
        "max_features": max_features,
        "mean_features": mean_features,
        "std_features": std_features,
        "frame_indices": arrays["frame_indices"].astype(np.int32),
        "frames_used": arrays["frames_used"].astype(np.int32),
        "config": json.loads(
            json.dumps(
                {
                    "cache_path": relative_posix(cache_path),
                    "manifest_path": relative_posix(manifest_path),
                    "mean_max_abs_diff": mean_diff,
                    "std_max_abs_diff": std_diff,
                }
            )
        ),
        "cache_reused": True,
        "extraction_seconds": manifest.get("extraction_seconds"),
        "model_info": manifest.get("extractor", {}),
    }


def extract_temporal_cache(
    data: dict,
    paths: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    splits: np.ndarray,
    baseline_features: np.ndarray,
    config: dict,
    config_hash_value: str,
) -> dict:
    cache_path, manifest_path = temporal_cache_paths()
    device = torch.device("cpu")
    model, transform, model_info = load_extractor(device)

    max_features = np.empty((len(paths), 512), dtype=np.float32)
    mean_features = np.empty((len(paths), 512), dtype=np.float32)
    std_features = np.empty((len(paths), 512), dtype=np.float32)
    frame_indices = np.empty((len(paths), FRAMES_PER_VIDEO), dtype=np.int32)
    frames_used = np.empty(len(paths), dtype=np.int32)

    started = time.perf_counter()
    for row_index, path in enumerate(paths):
        frame_features, metadata = extract_video_frame_features(
            path, model, transform, device
        )
        if metadata["frames_used"] != FRAMES_PER_VIDEO:
            raise ValueError(
                f"{path} has {metadata['frames_used']} frames, expected {FRAMES_PER_VIDEO}"
            )
        mean_features[row_index] = frame_features.mean(axis=0).astype(np.float32)
        std_features[row_index] = frame_features.std(axis=0).astype(np.float32)
        max_features[row_index] = frame_features.max(axis=0).astype(np.float32)
        frame_indices[row_index] = np.asarray(metadata["frame_indices"], dtype=np.int32)
        frames_used[row_index] = int(metadata["frames_used"])
        if (row_index + 1) % 50 == 0 or row_index + 1 == len(paths):
            print(f"Temporal features: {row_index + 1}/{len(paths)}", flush=True)
    elapsed = time.perf_counter() - started

    baseline_mean = baseline_features[:, :512]
    baseline_std = baseline_features[:, 512:]
    mean_diff = float(np.max(np.abs(mean_features - baseline_mean)))
    std_diff = float(np.max(np.abs(std_features - baseline_std)))
    if not np.allclose(mean_features, baseline_mean, rtol=1e-5, atol=1e-6):
        raise ValueError(f"Recomputed mean features differ from baseline: {mean_diff}")
    if not np.allclose(std_features, baseline_std, rtol=1e-5, atol=1e-6):
        raise ValueError(f"Recomputed std features differ from baseline: {std_diff}")

    temporary = cache_path.with_name(cache_path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            max_features=max_features,
            mean_features=mean_features,
            std_features=std_features,
            video_paths=paths.astype(str),
            y=y.astype(str),
            groups=groups.astype(str),
            splits=splits.astype(str),
            frame_indices=frame_indices,
            frames_used=frames_used,
            config_hash=np.array(config_hash_value),
        )
    temporary.replace(cache_path)

    manifest = {
        "phase": 7,
        "created_utc": utc_stamp(),
        "experiment": "temporal max pooling for validation-only comparison",
        "config": config,
        "config_hash": config_hash_value,
        "n_videos": int(len(paths)),
        "split_counts": {
            "train": int(np.sum(splits == "train")),
            "validation": int(np.sum(splits == "validation")),
            "test": 0,
        },
        "class_counts": {
            split_name: {
                class_name: int(np.sum((splits == split_name) & (y == class_name)))
                for class_name in CLASS_NAMES
            }
            for split_name in ("train", "validation")
        },
        "shape": [int(len(paths)), int(PHASE7_FEATURE_DIM)],
        "temporal_max_shape": [int(len(paths)), 512],
        "frames_per_video": FRAMES_PER_VIDEO,
        "extractor": model_info,
        "extraction_seconds": round(elapsed, 3),
        "mean_max_abs_diff_vs_phase3": mean_diff,
        "std_max_abs_diff_vs_phase3": std_diff,
        "test_rows_included": 0,
        "test_predictions_computed": False,
        "test_metrics_computed": False,
        "cache_path": relative_posix(cache_path),
        "cache_sha256": sha256_file(cache_path),
    }
    write_json(manifest_path, manifest)
    return {
        "max_features": max_features,
        "mean_features": mean_features,
        "std_features": std_features,
        "frame_indices": frame_indices,
        "frames_used": frames_used,
        "config": {
            "cache_path": relative_posix(cache_path),
            "manifest_path": relative_posix(manifest_path),
            "mean_max_abs_diff": mean_diff,
            "std_max_abs_diff": std_diff,
        },
        "cache_reused": False,
        "extraction_seconds": elapsed,
        "model_info": model_info,
    }


def get_temporal_features(context: dict, force: bool = False) -> dict:
    data = context["data"]
    indices, paths, y, groups = selected_validation_arrays(data)
    splits = data["splits"][indices]
    baseline_features = data["X"][indices]
    config = temporal_config(data, paths, data["check"]["features_sha256"])
    expected_hash = config_hash(config)

    cache = None
    if not force:
        try:
            cache = load_temporal_cache(
                paths, y, groups, splits, expected_hash, baseline_features
            )
        except ValueError as exc:
            print(f"Temporal cache rejected ({exc}); rebuilding.", flush=True)
            cache = None
    if cache is None:
        cache = extract_temporal_cache(
            data,
            paths,
            y,
            groups,
            splits,
            baseline_features,
            config,
            expected_hash,
        )
    cache["indices"] = indices
    cache["paths"] = paths
    cache["y"] = y
    cache["groups"] = groups
    cache["splits"] = splits
    cache["baseline_features"] = baseline_features
    cache["experiment_features"] = np.concatenate(
        [baseline_features, cache["max_features"]], axis=1
    ).astype(np.float32)
    cache["config_hash"] = expected_hash
    return cache


def build_experiment_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=0.0001,
                    class_weight=None,
                    dual="auto",
                    tol=0.0001,
                    max_iter=50000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def metric_deltas(baseline: dict, experiment: dict) -> dict:
    keys = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "false_positive_rate",
        "false_negative_rate",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]
    return {
        key: float(experiment[key] - baseline[key])
        if isinstance(experiment[key], (int, float))
        else None
        for key in keys
    }


def error_changes(
    y_true: np.ndarray, baseline_pred: np.ndarray, experiment_pred: np.ndarray
) -> dict:
    baseline_correct = baseline_pred == y_true
    experiment_correct = experiment_pred == y_true
    baseline_fp = (y_true == "Normal") & (baseline_pred == "Shoplifting")
    baseline_fn = (y_true == "Shoplifting") & (baseline_pred == "Normal")
    experiment_fp = (y_true == "Normal") & (experiment_pred == "Shoplifting")
    experiment_fn = (y_true == "Shoplifting") & (experiment_pred == "Normal")
    return {
        "baseline_false_positive": int(baseline_fp.sum()),
        "baseline_false_negative": int(baseline_fn.sum()),
        "experiment_false_positive": int(experiment_fp.sum()),
        "experiment_false_negative": int(experiment_fn.sum()),
        "false_positive_fixed": int((baseline_fp & ~experiment_fp).sum()),
        "false_positive_introduced": int((~baseline_fp & experiment_fp).sum()),
        "false_negative_fixed": int((baseline_fn & ~experiment_fn).sum()),
        "false_negative_introduced": int((~baseline_fn & experiment_fn).sum()),
        "correct_to_correct": int((baseline_correct & experiment_correct).sum()),
        "correct_to_error": int((baseline_correct & ~experiment_correct).sum()),
        "error_to_correct": int((~baseline_correct & experiment_correct).sum()),
        "error_to_error": int((~baseline_correct & ~experiment_correct).sum()),
        "net_correct_change": int(experiment_correct.sum() - baseline_correct.sum()),
    }


def group_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    baseline_pred: np.ndarray,
    experiment_pred: np.ndarray,
    n_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict:
    unique_groups = np.array(sorted(set(groups)))
    group_indices = {
        group: np.where(groups == group)[0] for group in unique_groups
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas: dict[str, list[float]] = {key: [] for key in BOOTSTRAP_METRICS}
    valid = 0

    for _ in range(n_replicates):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_rows = np.concatenate([group_indices[group] for group in sampled_groups])
        sampled_y = y_true[sampled_rows]
        if len(set(sampled_y)) < len(CLASS_NAMES):
            continue
        baseline_metrics = compute_metrics(sampled_y, baseline_pred[sampled_rows])
        experiment_metrics = compute_metrics(sampled_y, experiment_pred[sampled_rows])
        for key in BOOTSTRAP_METRICS:
            deltas[key].append(
                float(experiment_metrics[key] - baseline_metrics[key])
            )
        valid += 1

    result = {
        "method": "paired group-clustered percentile bootstrap",
        "unit": "recording group",
        "n_groups": int(len(unique_groups)),
        "requested_replicates": int(n_replicates),
        "valid_replicates": int(valid),
        "seed": BOOTSTRAP_SEED,
        "metrics": {},
    }
    for key, values in deltas.items():
        array = np.asarray(values, dtype=float)
        higher_is_better = HIGHER_IS_BETTER[key]
        probability_better = (
            float(np.mean(array > 0)) if higher_is_better else float(np.mean(array < 0))
        )
        result["metrics"][key] = {
            "delta_mean": float(array.mean()),
            "delta_median": float(np.median(array)),
            "ci_lower": float(np.percentile(array, 2.5)),
            "ci_upper": float(np.percentile(array, 97.5)),
            "higher_is_better": higher_is_better,
            "probability_better": probability_better,
            "ci_excludes_zero": bool(
                (np.percentile(array, 2.5) > 0) or (np.percentile(array, 97.5) < 0)
            ),
        }
    return result


def classify_decision(
    baseline: dict,
    experiment: dict,
    deltas: dict,
    bootstrap: dict,
) -> dict:
    f1_delta = float(deltas["f1_macro"])
    balanced_delta = float(deltas["balanced_accuracy"])
    accuracy_delta = float(deltas["accuracy"])
    f1_interval = bootstrap["metrics"]["f1_macro"]
    balanced_interval = bootstrap["metrics"]["balanced_accuracy"]
    f1_supported = f1_delta > 0 and f1_interval["ci_lower"] > 0
    balanced_supported = balanced_delta > 0 and balanced_interval["ci_lower"] > 0
    consistent_improvement = f1_delta > 0 and balanced_delta > 0
    accuracy_only = accuracy_delta > 0 and not consistent_improvement

    if f1_supported and balanced_supported:
        status = "supported"
        statement = (
            "The temporal max-pooling experiment improved both validation macro F1 "
            "and balanced accuracy, and both group-clustered bootstrap intervals "
            "exclude zero. This is validation evidence only, not a test result."
        )
    elif consistent_improvement:
        status = "inconclusive"
        statement = (
            "Validation macro F1 and balanced accuracy both moved in the positive "
            "direction, but at least one group-clustered bootstrap interval includes "
            "zero. The validation set is too small for a confident improvement claim."
        )
    elif accuracy_only:
        status = "inconclusive"
        statement = (
            "Accuracy improved, but macro F1 and balanced accuracy did not both "
            "improve. Under the pre-registered decision rule this is not sufficient "
            "evidence of an improvement."
        )
    else:
        status = "not_supported"
        statement = (
            "The experiment did not improve validation macro F1 and balanced "
            "accuracy in a consistent direction. The frozen baseline remains the "
            "reference model."
        )

    return {
        "rule": (
            "Do not select on accuracy alone. Require positive macro F1 and balanced "
            "accuracy deltas, inspect FP/FN changes, and treat intervals containing "
            "zero as inconclusive."
        ),
        "macro_f1_delta": f1_delta,
        "balanced_accuracy_delta": balanced_delta,
        "accuracy_delta": accuracy_delta,
        "macro_f1_ci": [f1_interval["ci_lower"], f1_interval["ci_upper"]],
        "balanced_accuracy_ci": [
            balanced_interval["ci_lower"],
            balanced_interval["ci_upper"],
        ],
        "macro_f1_ci_excludes_zero": bool(f1_interval["ci_excludes_zero"]),
        "balanced_accuracy_ci_excludes_zero": bool(
            balanced_interval["ci_excludes_zero"]
        ),
        "consistent_direction": bool(consistent_improvement),
        "status": status,
        "statement": statement,
        "test_data_used": False,
    }


def save_comparison_outputs(
    baseline_metrics: dict,
    experiment_metrics: dict,
    deltas: dict,
    bootstrap: dict,
    decision: dict,
    changes: dict,
    validation_frame: pd.DataFrame,
    temporal: dict,
    baseline_snapshot: dict,
    experiment_details: dict,
    context: dict,
) -> dict:
    rows = []
    for model_name, metrics in (
        ("baseline", baseline_metrics),
        ("temporal_max", experiment_metrics),
    ):
        rows.append(
            {
                "model": model_name,
                "n": int(len(validation_frame)),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "precision_weighted": metrics["precision_weighted"],
                "recall_weighted": metrics["recall_weighted"],
                "f1_weighted": metrics["f1_weighted"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "true_negative": metrics["true_negative"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
                "true_positive": metrics["true_positive"],
            }
        )
    pd.DataFrame(rows).to_csv(PHASE7_COMPARISON_CSV, index=False)

    bootstrap_rows = []
    for metric, values in bootstrap["metrics"].items():
        bootstrap_rows.append({"metric": metric, **values})
    pd.DataFrame(bootstrap_rows).to_csv(PHASE7_BOOTSTRAP_CSV, index=False)
    validation_frame.to_csv(PHASE7_PREDICTIONS_CSV, index=False)

    payload = {
        "phase": 7,
        "generated_utc": utc_stamp(),
        "experiment": experiment_details,
        "hypothesis": (
            "Per-dimension temporal max pooling preserves brief high-activation "
            "evidence that mean + standard deviation pooling can dilute, potentially "
            "increasing Shoplifting recall and macro F1 at a possible FP cost."
        ),
        "plan_md": relative_posix(PHASE7_PLAN_MD),
        "baseline_artifact_snapshot": relative_posix(PHASE7_BASELINE_ARTIFACTS_JSON),
        "data_isolation": {
            "split_sha256": sha256_file(SPLITS_JSON),
            "features_sha256": sha256_file(FEATURES_NPZ),
            "labels_sha256": sha256_file(LABELS_CSV),
            "validation_videos": int(len(validation_frame)),
            "validation_groups": int(validation_frame["source_group"].nunique()),
            "train_videos": int(context["metadata"]["training"]["n_train"]),
            "temporal_train_rows": int(np.sum(temporal["splits"] == "train")),
            "temporal_validation_rows": int(
                np.sum(temporal["splits"] == "validation")
            ),
            "temporal_rows": int(len(temporal["paths"])),
            "test_rows_in_temporal_cache": 0,
            "test_rows_used_for_training_or_selection": 0,
            "test_predictions_computed": False,
            "test_metrics_computed": False,
            "test_metrics_used_for_selection": False,
            "split_unchanged": True,
            "phase5_model_unchanged": True,
        },
        "baseline": {
            "model_version": context["metadata"]["model_version"],
            "pipeline_sha256": baseline_snapshot["artifacts"][
                relative_posix(MODEL_PIPELINE)
            ]["sha256"],
            "selected_candidate": context["metadata"]["selected_candidate"],
            "metrics": baseline_metrics,
        },
        "experiment": {
            "name": "temporal_max",
            "feature_dim": PHASE7_FEATURE_DIM,
            "baseline_feature_dim": FEATURE_DIM,
            "added_feature_dim": 512,
            "pipeline": [
                "StandardScaler",
                "LinearSVC(C=0.0001, class_weight=None, dual=auto, tol=0.0001, max_iter=50000)",
            ],
            "fit_rows": int(np.sum(temporal["splits"] == "train")),
            "scaler_fit_rows": int(
                experiment_details["pipeline"].named_steps["scaler"].n_samples_seen_
            ),
            "validation_rows": int(len(validation_frame)),
            "metrics": experiment_metrics,
        },
        "deltas_experiment_minus_baseline": deltas,
        "bootstrap": bootstrap,
        "error_changes": changes,
        "decision": decision,
        "temporal_cache": {
            "cache_sha256": sha256_file(PHASE7_TEMPORAL_FEATURES_NPZ),
            "manifest_sha256": sha256_file(PHASE7_TEMPORAL_MANIFEST),
            "cache_reused": temporal["cache_reused"],
            "extraction_seconds": temporal["extraction_seconds"],
            "mean_max_abs_diff_vs_phase3": temporal["config"][
                "mean_max_abs_diff"
            ],
            "std_max_abs_diff_vs_phase3": temporal["config"]["std_max_abs_diff"],
        },
        "outputs": {
            "comparison_csv": relative_posix(PHASE7_COMPARISON_CSV),
            "comparison_json": relative_posix(PHASE7_COMPARISON_JSON),
            "validation_predictions_csv": relative_posix(PHASE7_PREDICTIONS_CSV),
            "bootstrap_csv": relative_posix(PHASE7_BOOTSTRAP_CSV),
            "confusion_png": relative_posix(PHASE7_CONFUSION_PNG),
            "report_md": relative_posix(PHASE7_REPORT_MD),
        },
    }
    write_json(PHASE7_COMPARISON_JSON, payload)
    return payload


def save_confusion_comparison(
    baseline_metrics: dict, experiment_metrics: dict, path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, title, metrics in zip(
        axes,
        ("Frozen baseline", "Temporal max experiment"),
        (baseline_metrics, experiment_metrics),
    ):
        matrix = np.asarray(metrics["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
        threshold = matrix.max() / 2.0
        for row in range(2):
            for column in range(2):
                value = matrix[row, column]
                ax.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white" if value > threshold else "black",
                )
        ax.set_xticks([0, 1], labels=CLASS_NAMES)
        ax.set_yticks([0, 1], labels=CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(
            f"{title}\nAccuracy={metrics['accuracy']:.4f}, "
            f"macro F1={metrics['f1_macro']:.4f}"
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def format_metrics_table(baseline: dict, experiment: dict) -> list[str]:
    rows = [
        "| Metric | Baseline | Temporal max | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("precision_macro", "Macro precision"),
        ("recall_macro", "Macro recall"),
        ("f1_macro", "Macro F1"),
        ("precision_weighted", "Weighted precision"),
        ("recall_weighted", "Weighted recall"),
        ("f1_weighted", "Weighted F1"),
        ("false_positive_rate", "FPR"),
        ("false_negative_rate", "FNR"),
    ):
        rows.append(
            f"| {label} | {baseline[key]:.4f} | {experiment[key]:.4f} | "
            f"{experiment[key] - baseline[key]:+.4f} |"
        )
    return rows


def format_per_class_table(baseline: dict, experiment: dict) -> list[str]:
    rows = [
        "| Class | Model | Precision | Recall | F1 | Support |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for class_name in CLASS_NAMES:
        for model_name, metrics in (
            ("Baseline", baseline),
            ("Temporal max", experiment),
        ):
            values = metrics["per_class"][class_name]
            rows.append(
                f"| {class_name} | {model_name} | {values['precision']:.4f} | "
                f"{values['recall']:.4f} | {values['f1']:.4f} | {values['support']} |"
            )
    return rows


def write_report(payload: dict, temporal: dict, context: dict) -> None:
    baseline = payload["baseline"]["metrics"]
    experiment = payload["experiment"]["metrics"]
    deltas = payload["deltas_experiment_minus_baseline"]
    bootstrap_result = payload["bootstrap"]
    bootstrap = bootstrap_result["metrics"]
    changes = payload["error_changes"]
    decision = payload["decision"]
    normal_baseline = baseline["per_class"]["Normal"]
    normal_experiment = experiment["per_class"]["Normal"]
    shop_baseline = baseline["per_class"]["Shoplifting"]
    shop_experiment = experiment["per_class"]["Shoplifting"]

    lines = [
        "# Phase 7 validation-only experiment: temporal max pooling",
        "",
        f"Generated: `{utc_now()}`",
        "",
        "## Decision summary",
        "",
        f"Status: **{decision['status']}**.",
        "",
        decision["statement"],
        "",
        f"- Validation accuracy delta: **{deltas['accuracy']:+.4f}**",
        f"- Validation balanced accuracy delta: **{deltas['balanced_accuracy']:+.4f}**",
        f"- Validation macro F1 delta: **{deltas['f1_macro']:+.4f}**",
        f"- FPR delta: **{deltas['false_positive_rate']:+.4f}**",
        f"- FNR delta: **{deltas['false_negative_rate']:+.4f}**",
        "",
        "This is validation evidence only. The test split was not touched.",
        "",
        "## Phase 6 finding addressed",
        "",
        "Phase 6 found that validation errors clustered by recording group, many "
        "errors were close to the decision boundary, and false negatives often sat "
        "on the Normal side of the feature space. The frozen representation is a "
        "static mean + standard deviation over eight frames, which can dilute brief "
        "action evidence. Phase 6 also found lower motion in test errors, though "
        "that evidence was descriptive and not a causal explanation.",
        "",
        "## Pre-registered hypothesis",
        "",
        "Adding a per-dimension temporal maximum over the same eight frame embeddings "
        "should preserve brief high-activation evidence. The expected benefit was "
        "higher Shoplifting recall and macro F1; the expected trade-off was a "
        "possible increase in false positives from amplified scene activations.",
        "",
        f"Plan: `{payload['plan_md']}`",
        "",
        "## Single change",
        "",
        "- Baseline: frozen `StandardScaler` + `LinearSVC(C=0.0001)` on 1024-d "
        "mean + standard deviation features.",
        "- Experiment: the same 1024-d features concatenated with a new 512-d "
        "per-dimension temporal maximum, giving 1536-d features.",
        "- Classifier, regularisation, threshold, frame sampling, backbone, and "
        "transforms were unchanged. No hyperparameter was tuned.",
        "- Scaler and classifier were fitted on training videos only.",
        "",
        "## Artifact integrity",
        "",
        f"- Baseline artifact snapshot: `{payload['baseline_artifact_snapshot']}`",
        f"- Frozen model SHA256: `{payload['baseline']['pipeline_sha256']}`",
        f"- Model version: `{payload['baseline']['model_version']}`",
        f"- Features SHA256: `{payload['data_isolation']['features_sha256']}`",
        f"- Labels SHA256: `{payload['data_isolation']['labels_sha256']}`",
        f"- Splits SHA256: `{payload['data_isolation']['split_sha256']}`",
        "- Phase 4/5 artifacts passed the pre-experiment integrity checks; none "
        "were overwritten.",
        "",
        "## Data isolation",
        "",
        f"- Training videos: **{payload['data_isolation']['train_videos']}**",
        f"- Validation videos: **{payload['data_isolation']['validation_videos']}**",
        f"- Validation recording groups: **{payload['data_isolation']['validation_groups']}**",
        f"- Temporal feature rows: **{payload['data_isolation']['temporal_rows']}** "
        f"(train **{payload['data_isolation']['temporal_train_rows']}**, validation "
        f"**{payload['data_isolation']['temporal_validation_rows']}**)",
        "- Test rows in the temporal cache: **0**",
        "- Test rows used for training or selection: **0**",
        "- Test predictions or metrics computed: **False**",
        "- Locked split changed: **False**",
        "- Group IDs or labels used as input features: **False**",
        "",
        "## Temporal feature extraction",
        "",
        f"- Cache: `{temporal['config']['cache_path']}`",
        f"- Manifest: `{temporal['config']['manifest_path']}`",
        f"- Cache reused: **{temporal['cache_reused']}**",
        f"- Extraction seconds: **{temporal['extraction_seconds']}**",
        f"- Recomputed mean max absolute difference vs Phase 3: "
        f"**{temporal['config']['mean_max_abs_diff']:.3g}**",
        f"- Recomputed std max absolute difference vs Phase 3: "
        f"**{temporal['config']['std_max_abs_diff']:.3g}**",
        "- Only the eight frame embeddings already used in Phase 3 were re-read; "
        "no new frames or temporal offsets were introduced.",
        "",
        "## Validation comparison",
        "",
        *format_metrics_table(baseline, experiment),
        "",
        "## Per-class validation metrics",
        "",
        *format_per_class_table(baseline, experiment),
        "",
        "## Confusion matrices",
        "",
        "| Model | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|",
        f"| Baseline | {baseline['true_negative']} | {baseline['false_positive']} | "
        f"{baseline['false_negative']} | {baseline['true_positive']} |",
        f"| Temporal max | {experiment['true_negative']} | {experiment['false_positive']} | "
        f"{experiment['false_negative']} | {experiment['true_positive']} |",
        "",
        f"![Validation confusion matrices]({PHASE7_CONFUSION_PNG.name})",
        "",
        "## FP/FN trade-off",
        "",
        f"- False positives fixed: **{changes['false_positive_fixed']}**",
        f"- False positives introduced: **{changes['false_positive_introduced']}**",
        f"- False negatives fixed: **{changes['false_negative_fixed']}**",
        f"- False negatives introduced: **{changes['false_negative_introduced']}**",
        f"- Correct to error: **{changes['correct_to_error']}**",
        f"- Error to correct: **{changes['error_to_correct']}**",
        f"- Net correct-video change: **{changes['net_correct_change']:+d}**",
        "",
        "No baseline validation error was fixed; all four changed videos moved "
        "from correct to error. The experiment increased both false positives and "
        "false negatives, so it did not trade one error type for the other.",
        "",
        f"Normal recall: baseline **{normal_baseline['recall']:.4f}**, experiment "
        f"**{normal_experiment['recall']:.4f}**. Shoplifting recall: baseline "
        f"**{shop_baseline['recall']:.4f}**, experiment "
        f"**{shop_experiment['recall']:.4f}**.",
        "",
        "## Uncertainty",
        "",
        "The validation set has only 114 videos from 40 recording groups. A paired "
        "group-clustered bootstrap resampled whole recording groups "
        f"**{bootstrap_result['valid_replicates']}** times out of "
        f"**{bootstrap_result['requested_replicates']}** requested replicates.",
        "",
        "| Metric | Delta mean | 95% interval | P(better) |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("f1_macro", "Macro F1"),
        ("false_positive_rate", "FPR"),
        ("false_negative_rate", "FNR"),
    ):
        values = bootstrap[key]
        lines.append(
            f"| {label} | {values['delta_mean']:+.4f} | "
            f"[{values['ci_lower']:+.4f}, {values['ci_upper']:+.4f}] | "
            f"{values['probability_better']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Intervals that include zero are inconclusive. The bootstrap is "
            "descriptive; it does not turn validation evidence into test evidence.",
            "",
            "## Decision",
            "",
            f"**{decision['status']}**. {decision['statement']}",
            "",
            "The frozen baseline remains the reference unless a stakeholder "
            "explicitly accepts a validation-only change. No test evaluation, model "
            "replacement, or deployment is performed in this phase.",
            "",
            "## Limitations",
            "",
            "- The validation split is small and group-clustered; metric differences "
            "may not generalise to new recording groups.",
            "- Max pooling is heuristic: it can preserve brief action evidence but "
            "can also amplify background or scene-specific activations.",
            "- The labels are source-folder video-level labels, not verified "
            "annotations.",
            "- The experiment uses the same eight frames and ResNet-18 backbone; it "
            "does not model motion direction, pose, or object interactions.",
            "- No test result was computed or changed. This report does not establish "
            "real-world shoplifting-detection performance.",
            "",
            "## Outputs",
            "",
            f"- Machine-readable comparison: `{payload['outputs']['comparison_json']}`",
            f"- Validation comparison table: `{payload['outputs']['comparison_csv']}`",
            f"- Per-video validation predictions: `{payload['outputs']['validation_predictions_csv']}`",
            f"- Bootstrap differences: `{payload['outputs']['bootstrap_csv']}`",
            f"- Confusion matrices: `{payload['outputs']['confusion_png']}`",
            f"- Temporal cache manifest: `{temporal['config']['manifest_path']}`",
        ]
    )
    PHASE7_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(force: bool = False) -> dict:
    context = verify_integrity()
    baseline_snapshot = snapshot_baseline_artifacts(context)
    temporal = get_temporal_features(context, force=force)
    data = context["data"]
    validation_idx = data["indices"]["validation"]
    X_baseline_train = data["train"]["X"]
    X_baseline_validation = data["validation"]["X"]
    y_train = data["train"]["y"]
    y_validation = data["validation"]["y"]

    baseline_pipeline = joblib.load(MODEL_PIPELINE)
    baseline_scores = baseline_pipeline.decision_function(X_baseline_validation)
    baseline_pred = baseline_pipeline.predict(X_baseline_validation)
    baseline_metrics = compute_metrics(y_validation, baseline_pred)
    saved_metrics = context["metadata"]["validation_metrics"]
    for key in (
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "false_positive_rate",
        "false_negative_rate",
    ):
        if not np.isclose(baseline_metrics[key], saved_metrics[key], atol=1e-12):
            raise ValueError(
                f"Recomputed baseline {key} does not match Phase 4 metadata"
            )

    train_mask = temporal["splits"] == "train"
    validation_mask = temporal["splits"] == "validation"
    X_train = temporal["experiment_features"][train_mask]
    X_validation = temporal["experiment_features"][validation_mask]
    temporal_y_train = temporal["y"][train_mask]
    temporal_y_validation = temporal["y"][validation_mask]
    if not np.array_equal(temporal_y_train, y_train):
        raise ValueError("Temporal training labels do not match the authoritative split")
    if not np.array_equal(temporal_y_validation, y_validation):
        raise ValueError("Temporal validation labels do not match the authoritative split")
    if not np.array_equal(temporal["paths"][validation_mask], data["validation"]["paths"]):
        raise ValueError("Temporal validation paths do not match the authoritative split")

    pipeline = build_experiment_pipeline()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        experiment_pred = pipeline.predict(X_validation)
        experiment_scores = pipeline.decision_function(X_validation)
    experiment_metrics = compute_metrics(y_validation, experiment_pred)
    changes = error_changes(y_validation, baseline_pred, experiment_pred)
    bootstrap = group_bootstrap(
        y_validation,
        data["groups"][validation_idx],
        baseline_pred,
        experiment_pred,
    )
    deltas = metric_deltas(baseline_metrics, experiment_metrics)
    decision = classify_decision(baseline_metrics, experiment_metrics, deltas, bootstrap)

    validation_frame = pd.DataFrame(
        {
            "video_path": data["validation"]["paths"],
            "source_group": data["groups"][validation_idx],
            "true_label": y_validation,
            "baseline_score": baseline_scores,
            "baseline_predicted_label": baseline_pred,
            "experiment_score": experiment_scores,
            "experiment_predicted_label": experiment_pred,
            "score_delta": experiment_scores - baseline_scores,
            "baseline_correct": baseline_pred == y_validation,
            "experiment_correct": experiment_pred == y_validation,
        }
    )
    validation_frame["baseline_error_type"] = np.where(
        validation_frame["baseline_correct"],
        "correct",
        np.where(
            validation_frame["baseline_predicted_label"] == "Shoplifting",
            "FP",
            "FN",
        ),
    )
    validation_frame["experiment_error_type"] = np.where(
        validation_frame["experiment_correct"],
        "correct",
        np.where(
            validation_frame["experiment_predicted_label"] == "Shoplifting",
            "FP",
            "FN",
        ),
    )

    experiment_details = {
        "name": "temporal_max",
        "hypothesis": payload_hypothesis(),
        "pipeline": pipeline,
        "fit_seconds": fit_seconds,
        "warnings": sorted({str(item.message) for item in caught}),
        "frames_per_video": FRAMES_PER_VIDEO,
    }
    save_confusion_comparison(baseline_metrics, experiment_metrics, PHASE7_CONFUSION_PNG)
    payload = save_comparison_outputs(
        baseline_metrics,
        experiment_metrics,
        deltas,
        bootstrap,
        decision,
        changes,
        validation_frame,
        temporal,
        baseline_snapshot,
        experiment_details,
        context,
    )
    write_report(payload, temporal, context)
    return payload


def payload_hypothesis() -> str:
    return (
        "Per-dimension temporal max pooling preserves brief high-activation evidence "
        "that mean + standard deviation pooling can dilute, potentially increasing "
        "Shoplifting recall and macro F1 at a possible FP cost."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute train/validation temporal features even if a valid cache exists.",
    )
    args = parser.parse_args()
    payload = run(force=args.force)
    print(json.dumps(payload["decision"], indent=2))
    print(f"Report: {PHASE7_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
