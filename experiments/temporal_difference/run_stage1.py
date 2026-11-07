"""Stage 1: pre-registered temporal-difference feature experiment.

The experiment uses the corrected Stage 0 training-only folds, extracts
per-frame ResNet-18 embeddings for the same eight selected frames, converts
the seven adjacent-frame cosine distances into six fixed statistics, and
compares the frozen baseline with the 1030-dimensional candidate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE0_DIR = PROJECT_ROOT / "experiments" / "near_duplicate_rebaseline"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(STAGE0_DIR))

from run_stage0 import (  # noqa: E402
    BASELINE_PARAMS,
    CLASS_NAMES,
    N_FOLDS,
    SEED,
    canonical_json,
    compute_group_metrics,
    compute_metrics,
    load_development_rows,
    load_index,
    load_splits,
    make_pipeline,
    metadata_snapshot,
    read_protocol as read_stage0_protocol,
    sha256_file,
    sha256_text,
    tree_sha,
    utc_now,
    verify_protocol_artifacts as verify_stage0_artifacts,
    write_csv_new,
    write_json_new,
    write_text_new,
)

from src.config import (  # noqa: E402
    FEATURE_MODEL,
    FEATURE_WEIGHTS,
    FRAMES_PER_VIDEO,
    FRAME_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RESIZE_SIZE,
)
from src.preprocess import extract_video_frame_features, load_extractor  # noqa: E402

EXPERIMENT_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXPERIMENT_DIR / "cache" / "train"

FEATURES_NPZ = PROJECT_ROOT / "data" / "processed" / "features.npz"
FEATURES_DIR = PROJECT_ROOT / "data" / "processed" / "features"
FEATURES_INDEX_CSV = PROJECT_ROOT / "data" / "processed" / "features_index.csv"
FROZEN_FEATURES_MANIFEST = PROJECT_ROOT / "data" / "processed" / "features_manifest.json"
PUBLIC_FEATURES_MANIFEST = (
    PROJECT_ROOT / "data" / "processed" / "features_manifest.public.json"
)
SPLITS_JSON = PROJECT_ROOT / "data" / "processed" / "splits.json"
LABELS_CSV = PROJECT_ROOT / "data" / "annotations" / "labels.csv"
MODEL_PIPELINE = PROJECT_ROOT / "models" / "baseline_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "models" / "model_metadata.json"
VALIDATION_PREDICTIONS = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"
VALIDATION_REPORT = PROJECT_ROOT / "reports" / "validation_report.md"
VALIDATION_RESULTS = PROJECT_ROOT / "reports" / "validation_results.json"
FINAL_EVALUATION_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

STAGE0_PROTOCOL_JSON = STAGE0_DIR / "protocol.json"
STAGE0_FOLDS_CSV = STAGE0_DIR / "corrected_folds.csv"
STAGE0_OOF_PREDICTIONS_CSV = STAGE0_DIR / "corrected_oof_predictions.csv"
STAGE0_OOF_SUMMARY_JSON = STAGE0_DIR / "corrected_oof_summary.json"

PROTOCOL_JSON = EXPERIMENT_DIR / "protocol.json"
PROTOCOL_MD = EXPERIMENT_DIR / "protocol.md"
HASHES_BEFORE_JSON = EXPERIMENT_DIR / "hashes_before.json"
FRAME_EMBEDDINGS_NPZ = EXPERIMENT_DIR / "frame_embeddings_train.npz"
TEMPORAL_FEATURES_NPZ = EXPERIMENT_DIR / "temporal_features_train.npz"
EXTRACTION_MANIFEST_JSON = EXPERIMENT_DIR / "extraction_manifest.json"
FOLD_METRICS_CSV = EXPERIMENT_DIR / "fold_metrics.csv"
PAIRED_PREDICTIONS_CSV = EXPERIMENT_DIR / "paired_oof_predictions.csv"
POOLED_METRICS_JSON = EXPERIMENT_DIR / "pooled_metrics.json"
BOOTSTRAP_CSV = EXPERIMENT_DIR / "paired_group_bootstrap_oof.csv"
OOF_SUMMARY_JSON = EXPERIMENT_DIR / "oof_summary.json"
GATE_JSON = EXPERIMENT_DIR / "gate.json"
INTEGRITY_JSON = EXPERIMENT_DIR / "integrity_checks.json"
REPORT_MD = EXPERIMENT_DIR / "report.md"

EXPECTED_STAGE0_PROTOCOL_SHA256 = (
    "82f09a06ef7cf81388b3dfd60a1114d24ba0a4038982377fcd5aa09a1fe7754d"
)
EXPECTED_STAGE0_BASELINE = {
    "f1_macro": 0.7012569907977706,
    "balanced_accuracy": 0.7017350258340244,
    "group_balanced_error_rate": 0.30026035105400184,
    "false_positive": 80,
    "false_negative": 87,
    "n_errors": 167,
}
EXPECTED_TRAIN_VIDEOS = 562
EXPECTED_TRAIN_GROUPS = 189
EXPECTED_FRAMES = 8
EXPECTED_ADJACENT_PAIRS = 7
TEMPORAL_DIM = 6
POOLED_DIM = 1024
CANDIDATE_DIM = POOLED_DIM + TEMPORAL_DIM
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
POOLED_RECONSTRUCTION_TOLERANCE = 1e-5
GATE_MIN_MACRO_F1_GAIN = 0.005
GATE_MAX_GROUP_ERROR_WORSENING = 0.005
CONFIG_VERSION = 1

PRIOR_EXPERIMENT_DIRS = (
    "experiments/classifier_comparison",
    "experiments/group_offset_validation",
    "experiments/sampling_16f",
    "experiments/source_identity_diagnostic",
    "experiments/source_variance_projection",
    "experiments/field_of_view",
    "experiments/near_duplicate_rebaseline",
)

FEATURE_CONFIG = {
    "config_version": CONFIG_VERSION,
    "frame_source": "existing eight evenly spaced frames from the frozen Phase 3 cache",
    "frames_per_video": FRAMES_PER_VIDEO,
    "frame_size": FRAME_SIZE,
    "resize_size": RESIZE_SIZE,
    "frame_sampling": "evenly_spaced_indices over decoded frame count, ascending",
    "model": FEATURE_MODEL,
    "weights": FEATURE_WEIGHTS,
    "feature_layer": "global average pool after layer4 (fc replaced with Identity)",
    "embedding_dim": 512,
    "transform": "Resize(256, bilinear); CenterCrop(224); ToTensor; ImageNet Normalize",
    "normalisation_mean": list(IMAGENET_MEAN),
    "normalisation_std": list(IMAGENET_STD),
    "embedding_normalization": "per-frame L2",
    "adjacent_pairs": EXPECTED_ADJACENT_PAIRS,
    "cosine": "dot(L2(frame_i), L2(frame_i+1)) for i=0..6",
    "statistics": ["mean", "std", "min", "max", "median", "slope"],
    "std_ddof": 0,
    "slope": "ordinary least squares slope against adjacent-step index 0..6",
    "temporal_output_order": [
        "cos_mean",
        "cos_std",
        "cos_min",
        "cos_max",
        "cos_median",
        "cos_slope",
    ],
    "temporal_dim": TEMPORAL_DIM,
    "pooled_dim": POOLED_DIM,
    "candidate_join": "concat(pooled_mean_std_1024, temporal_6)",
    "candidate_dim": CANDIDATE_DIM,
}
FEATURE_CONFIG_HASH = sha256_text(canonical_json(FEATURE_CONFIG))

GATE_RULE = {
    "minimum_pooled_oof_macro_f1_gain": GATE_MIN_MACRO_F1_GAIN,
    "maximum_group_balanced_error_worsening": GATE_MAX_GROUP_ERROR_WORSENING,
    "delta_definition": "candidate minus baseline on identical corrected OOF folds",
    "pass_condition": "delta_macro_f1 >= 0.005 and delta_group_balanced_error <= 0.005",
    "on_failure": "stop; do not extract or evaluate validation features",
    "on_pass": "report OOF results and stop; do not evaluate validation features",
}


def ensure_stage0() -> dict:
    protocol = read_stage0_protocol()
    if protocol["protocol_sha256"] != EXPECTED_STAGE0_PROTOCOL_SHA256:
        raise RuntimeError("Stage 0 protocol hash does not match the reviewed protocol")
    verify_stage0_artifacts(protocol)
    if sha256_file(STAGE0_FOLDS_CSV) != protocol["folds"]["corrected_folds_sha256"]:
        raise RuntimeError("Stage 0 corrected folds hash mismatch")
    if not STAGE0_OOF_SUMMARY_JSON.is_file():
        raise FileNotFoundError(STAGE0_OOF_SUMMARY_JSON)
    if not STAGE0_OOF_PREDICTIONS_CSV.is_file():
        raise FileNotFoundError(STAGE0_OOF_PREDICTIONS_CSV)
    summary = json.loads(STAGE0_OOF_SUMMARY_JSON.read_text(encoding="utf-8"))
    if summary["protocol_sha256"] != EXPECTED_STAGE0_PROTOCOL_SHA256:
        raise RuntimeError("Stage 0 OOF summary protocol hash mismatch")
    return protocol


def source_snapshot(train_rows: pd.DataFrame) -> dict:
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
    for row in train_rows.itertuples(index=False):
        cache_path = FEATURES_DIR / row.cache_file
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        cache_entries.append((row.video_path, sha256_file(cache_path)))
    cache_entries.sort()
    snapshot["data/processed/features/train_caches"] = {
        "kind": "allowed_caches",
        "sha256": sha256_text(canonical_json(cache_entries)),
        "files": len(cache_entries),
    }
    for relative in PRIOR_EXPERIMENT_DIRS:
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


def protocol_markdown(payload: dict) -> str:
    config = payload["feature_config"]
    return "\n".join(
        [
            "# Stage 1 Protocol: Temporal-Difference Features",
            "",
            f"- Protocol SHA256: `{payload['protocol_sha256']}`",
            f"- Created UTC: `{payload['created_utc']}`",
            f"- Stage 0 protocol: `{payload['stage0']['protocol_sha256']}`",
            f"- Stage 0 folds SHA256: `{payload['stage0']['corrected_folds_sha256']}`",
            "",
            "## Scope",
            "",
            "- Corrected training-only group-aware folds from Stage 0.",
            "- Validation features are not extracted or evaluated in Stage 1.",
            "- Test videos, caches, predictions, metrics, and error tables are not accessed.",
            "",
            "## Feature Configuration",
            "",
            f"- Frames: `{config['frames_per_video']}` existing evenly spaced frames per video.",
            f"- Transform: `{config['transform']}`.",
            f"- Embedding: `{config['model']}` / `{config['weights']}`, dimension `{config['embedding_dim']}`, per-frame L2.",
            f"- Adjacent cosine distances: `{config['adjacent_pairs']}` from eight frames.",
            f"- Temporal statistics: `{', '.join(config['statistics'])}`.",
            f"- Temporal output order: `{', '.join(config['temporal_output_order'])}`.",
            f"- Candidate join: `{config['candidate_join']}`, dimension `{config['candidate_dim']}`.",
            f"- Config hash: `{payload['feature_config_hash']}`",
            "",
            "## Frozen Model and Folds",
            "",
            f"- Baseline parameters: `{json.dumps(payload['baseline']['params'], sort_keys=True)}`",
            f"- Folds: `{payload['folds']['algorithm']}(n_splits={payload['folds']['n_splits']}, shuffle=True, random_state={payload['folds']['random_state']})`",
            f"- Training videos: `{payload['folds']['n_videos']}`; corrected components: `{payload['folds']['n_groups']}`.",
            "",
            "## Gate",
            "",
            f"- Candidate macro F1 gain must be at least `{GATE_MIN_MACRO_F1_GAIN}`.",
            f"- Candidate group-balanced error may be at most `{GATE_MAX_GROUP_ERROR_WORSENING}` worse.",
            "- If the gate fails, stop without validation extraction or evaluation.",
            "- If the gate passes, report OOF results and stop without validation evaluation.",
            "",
        ]
    )


def protocol_payload(
    stage0: dict,
    train_rows: pd.DataFrame,
    folds: pd.DataFrame,
    source_hashes: dict,
) -> dict:
    return {
        "experiment": "temporal_difference",
        "stage": "stage_1",
        "protocol_version": 1,
        "created_utc": utc_now(),
        "scope": {
            "splits_used": ["train"],
            "validation_features_extracted": False,
            "validation_evaluated": False,
            "test_access": "none",
        },
        "stage0": {
            "protocol_sha256": stage0["protocol_sha256"],
            "corrected_folds_sha256": stage0["folds"]["corrected_folds_sha256"],
            "oof_predictions_sha256": sha256_file(STAGE0_OOF_PREDICTIONS_CSV),
            "oof_summary_sha256": sha256_file(STAGE0_OOF_SUMMARY_JSON),
            "baseline_reference": EXPECTED_STAGE0_BASELINE,
        },
        "feature_config": FEATURE_CONFIG,
        "feature_config_hash": FEATURE_CONFIG_HASH,
        "baseline": {
            "description": "frozen authoritative StandardScaler + LinearSVC baseline",
            "params": BASELINE_PARAMS,
            "tuning": "none",
            "selection": "none",
        },
        "folds": {
            "source": "experiments/near_duplicate_rebaseline/corrected_folds.csv",
            "algorithm": "StratifiedGroupKFold",
            "n_splits": N_FOLDS,
            "random_state": SEED,
            "n_videos": int(len(folds)),
            "n_groups": int(folds["component_id"].nunique()),
            "fold_hash": stage0["folds"]["corrected_folds_sha256"],
        },
        "gate": GATE_RULE,
        "extraction_scope": {
            "train_videos": int(len(train_rows)),
            "train_groups": int(folds["component_id"].nunique()),
            "train_source_groups": int(train_rows["source_group"].nunique()),
            "validation_videos": 0,
            "test_videos": 0,
            "frame_embeddings_per_video": EXPECTED_FRAMES,
        },
        "source_hashes": source_hashes,
    }


def read_protocol() -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("Stage 1 protocol.json is missing; run protocol first")
    payload = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    expected = payload.pop("protocol_sha256", None)
    actual = sha256_text(canonical_json(payload))
    if expected != actual:
        raise RuntimeError("Stage 1 protocol.json hash verification failed")
    payload["protocol_sha256"] = expected
    if payload["feature_config_hash"] != FEATURE_CONFIG_HASH:
        raise RuntimeError("Stage 1 feature configuration changed after freeze")
    return payload


def run_protocol() -> None:
    stage0 = ensure_stage0()
    _, allowed, _, _ = load_splits()
    index = load_index()
    train_rows = index[index["split"] == "train"].sort_values("video_path").reset_index(
        drop=True
    )
    if len(train_rows) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected training video count")
    if not set(train_rows["video_path"]).issubset(allowed):
        raise RuntimeError("Training rows contain a disallowed path")
    folds = pd.read_csv(STAGE0_FOLDS_CSV)
    if set(folds["video_path"]) != set(train_rows["video_path"]):
        raise RuntimeError("Stage 0 folds do not match training rows")
    if folds["component_id"].nunique() != EXPECTED_TRAIN_GROUPS:
        raise RuntimeError("Unexpected corrected component count")
    source_hashes = source_snapshot(train_rows)
    if PROTOCOL_JSON.exists():
        payload = read_protocol()
        if HASHES_BEFORE_JSON.exists():
            existing = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
            if existing != payload["source_hashes"]:
                raise RuntimeError("hashes_before.json does not match frozen protocol")
        else:
            write_json_new(HASHES_BEFORE_JSON, payload["source_hashes"])
        print(f"Stage 1 protocol already frozen: {payload['protocol_sha256']}")
        print(f"Feature config hash: {FEATURE_CONFIG_HASH}")
        print("Validation features extracted: 0")
        return
    partial = [
        path
        for path in (PROTOCOL_MD, HASHES_BEFORE_JSON, FRAME_EMBEDDINGS_NPZ, TEMPORAL_FEATURES_NPZ)
        if path.exists()
    ]
    if partial:
        raise RuntimeError(
            "Partial Stage 1 output exists without protocol.json: "
            + ", ".join(path.name for path in partial)
        )
    payload = protocol_payload(stage0, train_rows, folds, source_hashes)
    payload["protocol_sha256"] = sha256_text(canonical_json(payload))
    write_json_new(PROTOCOL_JSON, payload)
    write_text_new(PROTOCOL_MD, protocol_markdown(payload))
    write_json_new(HASHES_BEFORE_JSON, source_hashes)
    print(f"Frozen Stage 1 protocol SHA256: {payload['protocol_sha256']}")
    print(f"Feature config hash: {FEATURE_CONFIG_HASH}")
    print(f"Training videos/components: {len(train_rows)}/{folds['component_id'].nunique()}")
    print("Validation features extracted: 0")
    print("Test paths accessed: 0")


def l2_normalize_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if (norms == 0).any():
        raise RuntimeError("Zero-norm frame embedding encountered")
    return array / norms


def adjacent_cosine_distances(frame_embeddings: np.ndarray) -> np.ndarray:
    frames = np.asarray(frame_embeddings, dtype=np.float64)
    if frames.shape != (EXPECTED_FRAMES, 512):
        raise RuntimeError(f"Unexpected frame embedding shape: {frames.shape}")
    normalized = l2_normalize_rows(frames)
    distances = np.sum(normalized[:-1] * normalized[1:], axis=1)
    if distances.shape != (EXPECTED_ADJACENT_PAIRS,):
        raise RuntimeError("Unexpected adjacent cosine distance shape")
    if not np.isfinite(distances).all():
        raise RuntimeError("Adjacent cosine distances contain non-finite values")
    return distances


def temporal_statistics(cosines: np.ndarray) -> np.ndarray:
    values = np.asarray(cosines, dtype=np.float64)
    if values.shape != (EXPECTED_ADJACENT_PAIRS,):
        raise RuntimeError("Expected exactly seven adjacent cosine distances")
    if not np.isfinite(values).all():
        raise RuntimeError("Adjacent cosine distances contain non-finite values")
    step = np.arange(EXPECTED_ADJACENT_PAIRS, dtype=np.float64)
    step_centered = step - step.mean()
    slope = float(
        np.dot(step_centered, values - values.mean()) / np.dot(step_centered, step_centered)
    )
    stats = np.asarray(
        [
            float(values.mean()),
            float(values.std(ddof=0)),
            float(values.min()),
            float(values.max()),
            float(np.median(values)),
            slope,
        ],
        dtype=np.float64,
    )
    if stats.shape != (TEMPORAL_DIM,):
        raise RuntimeError("Unexpected temporal feature shape")
    if not np.isfinite(stats).all():
        raise RuntimeError("Temporal statistics contain non-finite values")
    return stats


def build_temporal_matrix(frame_embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(frame_embeddings, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[1:] != (EXPECTED_FRAMES, 512):
        raise RuntimeError(f"Unexpected frame embedding tensor shape: {frames.shape}")
    normalized = l2_normalize_rows(frames)
    distances = np.sum(normalized[:, :-1, :] * normalized[:, 1:, :], axis=2)
    if distances.shape != (len(frames), EXPECTED_ADJACENT_PAIRS):
        raise RuntimeError("Unexpected batched adjacent cosine shape")
    step = np.arange(EXPECTED_ADJACENT_PAIRS, dtype=np.float64)
    step_centered = step - step.mean()
    denominator = float(np.dot(step_centered, step_centered))
    centered = distances - distances.mean(axis=1, keepdims=True)
    slopes = (centered @ step_centered) / denominator
    stats = np.column_stack(
        [
            distances.mean(axis=1),
            distances.std(axis=1, ddof=0),
            distances.min(axis=1),
            distances.max(axis=1),
            np.median(distances, axis=1),
            slopes,
        ]
    )
    if stats.shape != (len(frames), TEMPORAL_DIM):
        raise RuntimeError("Unexpected temporal matrix shape")
    if not np.isfinite(stats).all() or not np.isfinite(distances).all():
        raise RuntimeError("Temporal features contain non-finite values")
    return distances, stats


def frame_cache_path(row, pooled) -> Path:
    key = sha256_text(
        f"{row.video_path}|{str(pooled['sample_hash'])}|"
        f"{int(pooled['size_bytes'])}|{FEATURE_CONFIG_HASH}"
    )
    return CACHE_DIR / f"frames_{key}.npz"


def load_pooled_cache(row) -> dict:
    cache_path = FEATURES_DIR / row.cache_file
    with np.load(cache_path, allow_pickle=False) as data:
        payload = {
            "feature": np.asarray(data["feature"], dtype=np.float32),
            "frame_indices": np.asarray(data["frame_indices"], dtype=np.int32),
            "frame_count": int(data["frame_count"]),
            "frames_used": int(data["frames_used"]),
            "sample_hash": str(data["sample_hash"]),
            "size_bytes": int(data["size_bytes"]),
            "fps": float(data["fps"]),
            "width": int(data["width"]),
            "height": int(data["height"]),
        }
    if payload["feature"].shape != (POOLED_DIM,):
        raise RuntimeError(f"Unexpected pooled feature shape for {row.video_path}")
    if payload["frames_used"] != EXPECTED_FRAMES:
        raise RuntimeError(f"Unexpected pooled frame count for {row.video_path}")
    if payload["frame_indices"].shape != (EXPECTED_FRAMES,):
        raise RuntimeError(f"Unexpected pooled frame indices for {row.video_path}")
    return payload


def validate_frame_cache(path: Path, row, pooled) -> np.ndarray | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        required = {
            "frame_embeddings",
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
        }
        if not required.issubset(data.files):
            return None
        frames = np.asarray(data["frame_embeddings"], dtype=np.float32)
        frame_indices = np.asarray(data["frame_indices"], dtype=np.int32)
        if str(data["config_hash"]) != FEATURE_CONFIG_HASH:
            return None
        if str(data["video_path"]) != row.video_path:
            return None
        if str(data["label"]) != row.label:
            return None
        if str(data["split"]) != "train":
            return None
        if str(data["source_group"]) != row.source_group:
            return None
        if str(data["sample_hash"]) != str(pooled["sample_hash"]):
            return None
        if int(data["size_bytes"]) != int(pooled["size_bytes"]):
            return None
        if int(data["frame_count"]) != int(pooled["frame_count"]):
            return None
        if int(data["frames_used"]) != EXPECTED_FRAMES:
            return None
        if not np.array_equal(frame_indices, pooled["frame_indices"]):
            return None
        if frames.shape != (EXPECTED_FRAMES, 512):
            return None
        if not np.isfinite(frames).all():
            return None
    return frames


def save_frame_cache(
    path: Path,
    row,
    pooled,
    frames: np.ndarray,
    metadata: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            frame_embeddings=frames.astype(np.float32, copy=False),
            video_path=np.array(row.video_path),
            label=np.array(row.label),
            split=np.array("train"),
            source_group=np.array(row.source_group),
            config_hash=np.array(FEATURE_CONFIG_HASH),
            sample_hash=np.array(str(pooled["sample_hash"])),
            size_bytes=np.int64(pooled["size_bytes"]),
            frame_count=np.int64(pooled["frame_count"]),
            frames_used=np.int32(EXPECTED_FRAMES),
            frame_indices=np.asarray(pooled["frame_indices"], dtype=np.int32),
            fps=np.float32(metadata["fps"]),
            width=np.int32(metadata["width"]),
            height=np.int32(metadata["height"]),
        )
    temporary.replace(path)


def reconstructed_pooled(frames: np.ndarray) -> np.ndarray:
    values = np.asarray(frames, dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    return np.concatenate([mean, std]).astype(np.float32)


def run_extract() -> None:
    protocol = read_protocol()
    stage0 = ensure_stage0()
    if stage0["protocol_sha256"] != protocol["stage0"]["protocol_sha256"]:
        raise RuntimeError("Stage 0 protocol changed after Stage 1 freeze")
    _, allowed, _, _ = load_splits()
    index = load_index()
    train_rows = index[index["split"] == "train"].sort_values("video_path").reset_index(
        drop=True
    )
    if len(train_rows) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected training video count")
    if not set(train_rows["video_path"]).issubset(allowed):
        raise RuntimeError("Extraction requested a path outside the training split")
    folds = pd.read_csv(STAGE0_FOLDS_CSV).set_index("video_path")
    folds = folds.reindex(train_rows["video_path"]).reset_index()
    if folds.isna().any().any():
        raise RuntimeError("Stage 0 folds are missing a training path")
    if not np.array_equal(folds["label"].to_numpy(), train_rows["label"].to_numpy()):
        raise RuntimeError("Stage 0 fold labels do not match training labels")
    if not np.array_equal(
        folds["source_group"].to_numpy(), train_rows["source_group"].to_numpy()
    ):
        raise RuntimeError("Stage 0 fold groups do not match training groups")
    before = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
    current = source_snapshot(train_rows)
    if current != before:
        raise RuntimeError("Authoritative artifacts changed since Stage 1 freeze")

    if FRAME_EMBEDDINGS_NPZ.exists() or TEMPORAL_FEATURES_NPZ.exists() or EXTRACTION_MANIFEST_JSON.exists():
        if not (
            FRAME_EMBEDDINGS_NPZ.exists()
            and TEMPORAL_FEATURES_NPZ.exists()
            and EXTRACTION_MANIFEST_JSON.exists()
        ):
            raise RuntimeError("Partial Stage 1 feature output exists")
        manifest = json.loads(EXTRACTION_MANIFEST_JSON.read_text(encoding="utf-8"))
        if manifest["protocol_sha256"] != protocol["protocol_sha256"]:
            raise RuntimeError("Extraction manifest protocol hash mismatch")
        with np.load(TEMPORAL_FEATURES_NPZ, allow_pickle=False) as data:
            candidate = np.asarray(data["X_candidate"], dtype=np.float32)
            pooled = np.asarray(data["X_pooled"], dtype=np.float32)
            temporal = np.asarray(data["X_temporal"], dtype=np.float32)
            paths = np.asarray(data["video_paths"]).astype(str)
        if candidate.shape != (EXPECTED_TRAIN_VIDEOS, CANDIDATE_DIM):
            raise RuntimeError("Existing candidate feature shape mismatch")
        if pooled.shape != (EXPECTED_TRAIN_VIDEOS, POOLED_DIM):
            raise RuntimeError("Existing pooled feature shape mismatch")
        if temporal.shape != (EXPECTED_TRAIN_VIDEOS, TEMPORAL_DIM):
            raise RuntimeError("Existing temporal feature shape mismatch")
        if list(paths) != train_rows["video_path"].tolist():
            raise RuntimeError("Existing feature path order mismatch")
        if not np.isfinite(candidate).all():
            raise RuntimeError("Existing candidate features contain non-finite values")
        print("Stage 1 features already extracted and validated.")
        print(f"Temporal feature config: {FEATURE_CONFIG_HASH}")
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Local ResNet-18 checkpoint not found; refusing to download: {checkpoint}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, model_info = load_extractor(device)
    pooled_frame, pooled_features = load_development_rows(
        index, allowed, split="train"
    )
    if len(pooled_features) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected pooled feature count")
    if list(pooled_frame["video_path"]) != train_rows["video_path"].tolist():
        raise RuntimeError("Pooled feature order mismatch")

    frame_rows = []
    distances_rows = []
    temporal_rows = []
    reconstruction_diffs = []
    frame_index_matches = 0
    cache_reused = 0
    failures = []
    started = time.perf_counter()
    for number, row in enumerate(train_rows.itertuples(index=False), start=1):
        video_path = PROJECT_ROOT / row.video_path
        if row.video_path not in allowed:
            raise RuntimeError("Internal training-path isolation failure")
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        pooled = load_pooled_cache(row)
        cache_path = frame_cache_path(row, pooled)
        frames = validate_frame_cache(cache_path, row, pooled)
        if frames is None:
            try:
                frames, metadata = extract_video_frame_features(
                    video_path,
                    model,
                    transform,
                    device=device,
                    n_frames=FRAMES_PER_VIDEO,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append({"video_path": row.video_path, "error": repr(exc)})
                raise RuntimeError(
                    f"Frame extraction failed for {row.video_path}: {exc}"
                ) from exc
            if int(metadata["frames_used"]) != EXPECTED_FRAMES:
                raise RuntimeError(f"Unexpected extracted frame count for {row.video_path}")
            if list(metadata["frame_indices"]) != pooled["frame_indices"].tolist():
                raise RuntimeError(
                    f"Extracted frame indices differ from frozen cache for {row.video_path}"
                )
            if int(metadata["frame_count"]) != pooled["frame_count"]:
                raise RuntimeError(f"Frame count mismatch for {row.video_path}")
            save_frame_cache(cache_path, row, pooled, frames, metadata)
        else:
            cache_reused += 1
        if frames.shape != (EXPECTED_FRAMES, 512):
            raise RuntimeError(f"Unexpected frame embedding shape for {row.video_path}")
        if not np.isfinite(frames).all():
            raise RuntimeError(f"Non-finite frame embeddings for {row.video_path}")
        reconstructed = reconstructed_pooled(frames)
        difference = float(np.max(np.abs(reconstructed - pooled["feature"])))
        if difference > POOLED_RECONSTRUCTION_TOLERANCE:
            raise RuntimeError(
                f"Pooled reconstruction differs for {row.video_path}: {difference}"
            )
        frame_index_matches += 1
        reconstruction_diffs.append(difference)
        distances = adjacent_cosine_distances(frames)
        stats = temporal_statistics(distances)
        frame_rows.append(frames.astype(np.float32, copy=False))
        distances_rows.append(distances)
        temporal_rows.append(stats)
        if number % 25 == 0 or number == len(train_rows):
            elapsed = time.perf_counter() - started
            print(
                f"train: processed {number}/{len(train_rows)} videos in {elapsed:.1f}s "
                f"(cache reused {cache_reused})",
                flush=True,
            )

    opened_paths = set(train_rows["video_path"])
    if not opened_paths.issubset(allowed):
        raise RuntimeError("Training-path isolation failure after extraction")
    if len(failures) != 0:
        raise RuntimeError(f"Frame extraction failures: {failures}")

    frames_array = np.stack(frame_rows).astype(np.float32, copy=False)
    distances_array = np.stack(distances_rows).astype(np.float64, copy=False)
    temporal_array = np.stack(temporal_rows).astype(np.float64, copy=False)
    pooled_array = np.asarray(pooled_features, dtype=np.float32)
    candidate_array = np.concatenate([pooled_array, temporal_array], axis=1).astype(
        np.float32, copy=False
    )
    if frames_array.shape != (EXPECTED_TRAIN_VIDEOS, EXPECTED_FRAMES, 512):
        raise RuntimeError("Unexpected frame embedding tensor shape")
    if distances_array.shape != (EXPECTED_TRAIN_VIDEOS, EXPECTED_ADJACENT_PAIRS):
        raise RuntimeError("Unexpected adjacent cosine matrix shape")
    if temporal_array.shape != (EXPECTED_TRAIN_VIDEOS, TEMPORAL_DIM):
        raise RuntimeError("Unexpected temporal feature matrix shape")
    if candidate_array.shape != (EXPECTED_TRAIN_VIDEOS, CANDIDATE_DIM):
        raise RuntimeError("Unexpected candidate feature matrix shape")
    if not np.isfinite(frames_array).all():
        raise RuntimeError("Frame embeddings contain non-finite values")
    if not np.isfinite(distances_array).all():
        raise RuntimeError("Adjacent cosine distances contain non-finite values")
    if not np.isfinite(temporal_array).all():
        raise RuntimeError("Temporal features contain non-finite values")
    if not np.isfinite(candidate_array).all():
        raise RuntimeError("Candidate features contain non-finite values")
    if not np.allclose(
        candidate_array[:, :POOLED_DIM], pooled_array, atol=0.0, rtol=0.0
    ):
        raise RuntimeError("Candidate pooled prefix does not match frozen pooled features")
    if not np.allclose(
        candidate_array[:, POOLED_DIM:], temporal_array, atol=1e-7, rtol=0.0
    ):
        raise RuntimeError("Candidate temporal suffix does not match temporal statistics")

    paths = train_rows["video_path"].to_numpy(dtype=str)
    labels = train_rows["label"].to_numpy(dtype=str)
    groups = train_rows["source_group"].to_numpy(dtype=str)
    components = folds["component_id"].to_numpy(dtype=str)
    fold_ids = folds["fold"].to_numpy(dtype=np.int32)
    frame_indices = np.stack(
        [
            load_pooled_cache(row)["frame_indices"]
            for row in train_rows.itertuples(index=False)
        ]
    )
    output_arrays = {
        "X_pooled": pooled_array,
        "X_temporal": temporal_array,
        "X_candidate": candidate_array,
        "adjacent_cosines": distances_array,
        "frame_indices": frame_indices,
        "video_paths": paths,
        "labels": labels,
        "groups": groups,
        "component_ids": components,
        "folds": fold_ids,
        "config_hash": np.array(FEATURE_CONFIG_HASH),
        "feature_dim": np.int32(CANDIDATE_DIM),
    }
    temporary = TEMPORAL_FEATURES_NPZ.with_name(TEMPORAL_FEATURES_NPZ.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **output_arrays)
    temporary.replace(TEMPORAL_FEATURES_NPZ)

    temporary = FRAME_EMBEDDINGS_NPZ.with_name(FRAME_EMBEDDINGS_NPZ.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            frame_embeddings=frames_array,
            video_paths=paths,
            labels=labels,
            groups=groups,
            component_ids=components,
            folds=fold_ids,
            frame_indices=frame_indices,
            config_hash=np.array(FEATURE_CONFIG_HASH),
        )
    temporary.replace(FRAME_EMBEDDINGS_NPZ)

    cache_files = sorted(CACHE_DIR.glob("frames_*.npz"))
    cache_digest = sha256_text(
        canonical_json([(item.name, sha256_file(item)) for item in cache_files])
    )
    after = source_snapshot(train_rows)
    artifact_checks = compare_snapshots(before, after)
    if not all(check["passed"] for check in artifact_checks):
        raise RuntimeError("Authoritative artifacts changed during extraction")
    manifest = {
        "experiment": "temporal_difference",
        "stage": "stage_1_extraction",
        "protocol_sha256": protocol["protocol_sha256"],
        "feature_config": FEATURE_CONFIG,
        "feature_config_hash": FEATURE_CONFIG_HASH,
        "created_utc": utc_now(),
        "model_info": model_info,
        "device": str(device),
        "dataset": {
            "split": "train",
            "videos": int(len(train_rows)),
            "groups": int(folds["component_id"].nunique()),
            "source_groups": int(train_rows["source_group"].nunique()),
            "class_counts": {
                name: int((train_rows["label"] == name).sum()) for name in CLASS_NAMES
            },
        },
        "cache": {
            "directory": str(CACHE_DIR.relative_to(PROJECT_ROOT).as_posix()),
            "files": len(cache_files),
            "sha256": cache_digest,
            "config_hash": FEATURE_CONFIG_HASH,
        },
        "verification": {
            "frame_indices_matched_to_frozen_pooled_cache": int(frame_index_matches),
            "pooled_reconstruction_max_abs_diff": float(max(reconstruction_diffs)),
            "pooled_reconstruction_tolerance": POOLED_RECONSTRUCTION_TOLERANCE,
            "cache_reused": int(cache_reused),
            "failures": failures,
        },
        "outputs": {
            "frame_embeddings": {
                "path": str(FRAME_EMBEDDINGS_NPZ.relative_to(PROJECT_ROOT).as_posix()),
                "sha256": sha256_file(FRAME_EMBEDDINGS_NPZ),
                "shape": list(frames_array.shape),
            },
            "temporal_features": {
                "path": str(TEMPORAL_FEATURES_NPZ.relative_to(PROJECT_ROOT).as_posix()),
                "sha256": sha256_file(TEMPORAL_FEATURES_NPZ),
                "shape": list(candidate_array.shape),
            },
        },
        "isolation": {
            "train_videos_opened": int(len(train_rows)),
            "validation_videos_opened": 0,
            "validation_features_extracted": 0,
            "test_videos_opened": 0,
            "test_cache_files_loaded": 0,
            "test_predictions_read": 0,
            "test_metrics_read": 0,
            "test_error_tables_read": 0,
        },
    }
    write_json_new(EXTRACTION_MANIFEST_JSON, manifest)
    print(f"Temporal feature config: {FEATURE_CONFIG_HASH}")
    print(
        f"Frame indices matched: {frame_index_matches}/{len(train_rows)}; "
        f"pooled reconstruction max abs diff: {max(reconstruction_diffs):.3e}"
    )
    print(f"Frame cache files: {len(cache_files)}")
    print(f"Validation features extracted: 0")
    print(f"Outputs: {EXPERIMENT_DIR}")


def load_stage1_features() -> tuple[dict, pd.DataFrame]:
    protocol = read_protocol()
    stage0 = ensure_stage0()
    if stage0["protocol_sha256"] != protocol["stage0"]["protocol_sha256"]:
        raise RuntimeError("Stage 0 protocol changed after Stage 1 freeze")
    if not EXTRACTION_MANIFEST_JSON.is_file():
        raise FileNotFoundError("extraction_manifest.json is missing; run extract first")
    manifest = json.loads(EXTRACTION_MANIFEST_JSON.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != protocol["protocol_sha256"]:
        raise RuntimeError("Extraction manifest protocol hash mismatch")
    if sha256_file(TEMPORAL_FEATURES_NPZ) != manifest["outputs"]["temporal_features"]["sha256"]:
        raise RuntimeError("Temporal feature file hash mismatch")
    with np.load(TEMPORAL_FEATURES_NPZ, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    required = {
        "X_pooled",
        "X_temporal",
        "X_candidate",
        "adjacent_cosines",
        "frame_indices",
        "video_paths",
        "labels",
        "groups",
        "component_ids",
        "folds",
        "config_hash",
        "feature_dim",
    }
    if not required.issubset(arrays):
        raise RuntimeError("Temporal feature file is missing arrays")
    if str(arrays["config_hash"]) != FEATURE_CONFIG_HASH:
        raise RuntimeError("Temporal feature config hash mismatch")
    if int(arrays["feature_dim"]) != CANDIDATE_DIM:
        raise RuntimeError("Temporal feature dimension mismatch")
    paths = arrays["video_paths"].astype(str)
    if len(set(paths.tolist())) != len(paths):
        raise RuntimeError("Temporal feature paths are not unique")
    frame = pd.DataFrame(
        {
            "video_path": paths,
            "label": arrays["labels"].astype(str),
            "source_group": arrays["groups"].astype(str),
            "component_id": arrays["component_ids"].astype(str),
            "fold": arrays["folds"].astype(int),
        }
    )
    return arrays, frame


def load_aligned_stage0_folds(train_frame: pd.DataFrame) -> pd.DataFrame:
    folds = pd.read_csv(STAGE0_FOLDS_CSV)
    if sha256_file(STAGE0_FOLDS_CSV) != read_stage0_protocol()["folds"]["corrected_folds_sha256"]:
        raise RuntimeError("Stage 0 folds hash mismatch")
    folds = folds.set_index("video_path").reindex(train_frame["video_path"]).reset_index()
    if folds.isna().any().any():
        raise RuntimeError("Stage 0 folds missing a Stage 1 path")
    if not np.array_equal(folds["label"].to_numpy(), train_frame["label"].to_numpy()):
        raise RuntimeError("Stage 0 fold labels do not match Stage 1 labels")
    if not np.array_equal(
        folds["source_group"].to_numpy(), train_frame["source_group"].to_numpy()
    ):
        raise RuntimeError("Stage 0 fold groups do not match Stage 1 groups")
    if not np.array_equal(
        folds["component_id"].to_numpy(), train_frame["component_id"].to_numpy()
    ):
        raise RuntimeError("Stage 0 components do not match Stage 1 components")
    if not np.array_equal(folds["fold"].to_numpy(), train_frame["fold"].to_numpy()):
        raise RuntimeError("Stage 0 fold assignments do not match Stage 1 folds")
    return folds


def run_cv(
    X: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fold_assignment: np.ndarray,
    model_name: str,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    predictions = np.empty(len(labels), dtype=object)
    scores = np.empty(len(labels), dtype=float)
    rows = []
    for fold in range(N_FOLDS):
        train_indices = np.where(fold_assignment != fold)[0]
        test_indices = np.where(fold_assignment == fold)[0]
        if set(groups[train_indices]) & set(groups[test_indices]):
            raise RuntimeError(f"Fold {fold} has a component overlap")
        pipeline = make_pipeline()
        pipeline.fit(X[train_indices], labels[train_indices])
        fold_scores = np.asarray(
            pipeline.decision_function(X[test_indices]), dtype=float
        )
        fold_predictions = np.asarray(pipeline.predict(X[test_indices])).astype(str)
        predictions[test_indices] = fold_predictions
        scores[test_indices] = fold_scores
        fold_metrics = compute_metrics(labels[test_indices], fold_predictions)
        fold_group_frame = pd.DataFrame(
            {
                "true_label": labels[test_indices],
                "prediction": fold_predictions,
                "error": fold_predictions != labels[test_indices],
                "component_id": groups[test_indices],
            }
        )
        fold_group_metrics = compute_group_metrics(fold_group_frame)
        rows.append(
            {
                "model": model_name,
                "fold": fold,
                "n_train_videos": int(len(train_indices)),
                "n_test_videos": int(len(test_indices)),
                "n_train_groups": int(len(set(groups[train_indices]))),
                "n_test_groups": int(len(set(groups[test_indices]))),
                "macro_f1": fold_metrics["f1_macro"],
                "balanced_accuracy": fold_metrics["balanced_accuracy"],
                "accuracy": fold_metrics["accuracy"],
                "group_balanced_error_rate": fold_group_metrics[
                    "group_balanced_error_rate"
                ],
                "false_positive": fold_metrics["false_positive"],
                "false_negative": fold_metrics["false_negative"],
                "n_errors": fold_metrics["n_errors"],
            }
        )
    if any(value is None for value in predictions):
        raise RuntimeError("Incomplete OOF predictions")
    return predictions.astype(str), scores, pd.DataFrame(rows)


def paired_group_bootstrap(
    frame: pd.DataFrame, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> tuple[pd.DataFrame, dict]:
    group_ids = np.array(sorted(frame["component_id"].unique()))
    group_arrays = {}
    for group, group_frame in frame.groupby("component_id", sort=False):
        group_arrays[group] = {
            "true": group_frame["true_label"].to_numpy(dtype=str),
            "baseline_prediction": group_frame["baseline_prediction"].to_numpy(dtype=str),
            "candidate_prediction": group_frame["candidate_prediction"].to_numpy(dtype=str),
            "baseline_error": group_frame["baseline_error"].to_numpy(dtype=bool),
            "candidate_error": group_frame["candidate_error"].to_numpy(dtype=bool),
        }
    rng = np.random.default_rng(seed)
    rows = []
    invalid = 0
    for _ in range(resamples):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        true_values = np.concatenate([group_arrays[group]["true"] for group in sampled])
        baseline_predictions = np.concatenate(
            [group_arrays[group]["baseline_prediction"] for group in sampled]
        )
        candidate_predictions = np.concatenate(
            [group_arrays[group]["candidate_prediction"] for group in sampled]
        )
        if set(true_values.tolist()) != set(CLASS_NAMES):
            invalid += 1
            continue
        baseline_group_errors = np.asarray(
            [group_arrays[group]["baseline_error"].mean() for group in sampled],
            dtype=float,
        )
        candidate_group_errors = np.asarray(
            [group_arrays[group]["candidate_error"].mean() for group in sampled],
            dtype=float,
        )
        baseline_metrics = compute_metrics(true_values, baseline_predictions)
        candidate_metrics = compute_metrics(true_values, candidate_predictions)
        rows.append(
            {
                "baseline_macro_f1": baseline_metrics["f1_macro"],
                "candidate_macro_f1": candidate_metrics["f1_macro"],
                "delta_macro_f1": (
                    candidate_metrics["f1_macro"] - baseline_metrics["f1_macro"]
                ),
                "baseline_balanced_accuracy": baseline_metrics["balanced_accuracy"],
                "candidate_balanced_accuracy": candidate_metrics["balanced_accuracy"],
                "delta_balanced_accuracy": (
                    candidate_metrics["balanced_accuracy"]
                    - baseline_metrics["balanced_accuracy"]
                ),
                "baseline_group_balanced_error_rate": float(
                    baseline_group_errors.mean()
                ),
                "candidate_group_balanced_error_rate": float(
                    candidate_group_errors.mean()
                ),
                "delta_group_balanced_error_rate": float(
                    candidate_group_errors.mean() - baseline_group_errors.mean()
                ),
                "baseline_false_positive": baseline_metrics["false_positive"],
                "candidate_false_positive": candidate_metrics["false_positive"],
                "delta_false_positive": (
                    candidate_metrics["false_positive"]
                    - baseline_metrics["false_positive"]
                ),
                "baseline_false_negative": baseline_metrics["false_negative"],
                "candidate_false_negative": candidate_metrics["false_negative"],
                "delta_false_negative": (
                    candidate_metrics["false_negative"]
                    - baseline_metrics["false_negative"]
                ),
                "baseline_errors": baseline_metrics["n_errors"],
                "candidate_errors": candidate_metrics["n_errors"],
                "delta_errors": (
                    candidate_metrics["n_errors"] - baseline_metrics["n_errors"]
                ),
            }
        )
    bootstrap = pd.DataFrame(rows)
    if bootstrap.empty:
        raise RuntimeError("All paired group-bootstrap resamples were invalid")
    summary = {
        "method": "paired group-clustered percentile bootstrap",
        "unit": "corrected component_id",
        "duplicate_clusters": "distinct replicate instances; duplicates are not merged",
        "n_resamples_requested": int(resamples),
        "n_valid_resamples": int(len(bootstrap)),
        "n_invalid_resamples": int(invalid),
        "seed": int(seed),
    }
    for metric in (
        "baseline_macro_f1",
        "candidate_macro_f1",
        "delta_macro_f1",
        "baseline_balanced_accuracy",
        "candidate_balanced_accuracy",
        "delta_balanced_accuracy",
        "baseline_group_balanced_error_rate",
        "candidate_group_balanced_error_rate",
        "delta_group_balanced_error_rate",
        "baseline_false_positive",
        "candidate_false_positive",
        "delta_false_positive",
        "baseline_false_negative",
        "candidate_false_negative",
        "delta_false_negative",
        "baseline_errors",
        "candidate_errors",
        "delta_errors",
    ):
        values = bootstrap[metric].to_numpy(dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }
    return bootstrap, summary


def evaluate_gate(
    baseline_metrics: dict,
    candidate_metrics: dict,
    baseline_group: dict,
    candidate_group: dict,
) -> dict:
    delta_macro = candidate_metrics["f1_macro"] - baseline_metrics["f1_macro"]
    delta_group = (
        candidate_group["group_balanced_error_rate"]
        - baseline_group["group_balanced_error_rate"]
    )
    macro_passed = bool(delta_macro >= GATE_MIN_MACRO_F1_GAIN)
    group_passed = bool(delta_group <= GATE_MAX_GROUP_ERROR_WORSENING)
    return {
        "rule": GATE_RULE,
        "baseline_macro_f1": baseline_metrics["f1_macro"],
        "candidate_macro_f1": candidate_metrics["f1_macro"],
        "delta_macro_f1": delta_macro,
        "macro_f1_gain_threshold": GATE_MIN_MACRO_F1_GAIN,
        "macro_f1_gain_passed": macro_passed,
        "baseline_group_balanced_error_rate": baseline_group[
            "group_balanced_error_rate"
        ],
        "candidate_group_balanced_error_rate": candidate_group[
            "group_balanced_error_rate"
        ],
        "delta_group_balanced_error_rate": delta_group,
        "group_error_worsening_threshold": GATE_MAX_GROUP_ERROR_WORSENING,
        "group_error_not_worse_passed": group_passed,
        "passed": bool(macro_passed and group_passed),
        "validation_features_extracted": False,
        "validation_evaluated": False,
        "action": (
            "report OOF and stop; do not evaluate validation"
            if macro_passed and group_passed
            else "stop; do not extract or evaluate validation"
        ),
    }


def run_evaluate() -> None:
    protocol = read_protocol()
    stage0 = ensure_stage0()
    arrays, feature_frame = load_stage1_features()
    if OOF_SUMMARY_JSON.exists():
        summary = json.loads(OOF_SUMMARY_JSON.read_text(encoding="utf-8"))
        print(f"Stage 1 evaluation already complete: {OOF_SUMMARY_JSON}")
        print(f"Gate passed: {summary['gate']['passed']}")
        return
    partial = [
        path
        for path in (
            FOLD_METRICS_CSV,
            PAIRED_PREDICTIONS_CSV,
            POOLED_METRICS_JSON,
            BOOTSTRAP_CSV,
            GATE_JSON,
            INTEGRITY_JSON,
            REPORT_MD,
        )
        if path.exists()
    ]
    if partial:
        raise RuntimeError(
            "Partial Stage 1 evaluation output exists: "
            + ", ".join(path.name for path in partial)
        )
    folds = load_aligned_stage0_folds(feature_frame)
    if len(feature_frame) != EXPECTED_TRAIN_VIDEOS:
        raise RuntimeError("Unexpected Stage 1 training row count")
    if feature_frame["component_id"].nunique() != EXPECTED_TRAIN_GROUPS:
        raise RuntimeError("Unexpected Stage 1 component count")
    before = json.loads(HASHES_BEFORE_JSON.read_text(encoding="utf-8"))
    index = load_index()
    train_rows = index[index["split"] == "train"].sort_values("video_path").reset_index(
        drop=True
    )
    current = source_snapshot(train_rows)
    if current != before:
        raise RuntimeError("Authoritative artifacts changed before evaluation")

    labels = feature_frame["label"].to_numpy(dtype=str)
    groups = feature_frame["component_id"].to_numpy(dtype=str)
    fold_assignment = folds["fold"].to_numpy(dtype=np.int32)
    pooled = arrays["X_pooled"].astype(np.float32, copy=False)
    temporal = arrays["X_temporal"].astype(np.float32, copy=False)
    candidate = arrays["X_candidate"].astype(np.float32, copy=False)
    if candidate.shape != (EXPECTED_TRAIN_VIDEOS, CANDIDATE_DIM):
        raise RuntimeError("Unexpected candidate feature shape")
    if not np.allclose(candidate[:, :POOLED_DIM], pooled, atol=0.0, rtol=0.0):
        raise RuntimeError("Candidate pooled prefix mismatch")
    if not np.allclose(candidate[:, POOLED_DIM:], temporal, atol=1e-7, rtol=0.0):
        raise RuntimeError("Candidate temporal suffix mismatch")

    baseline_predictions, baseline_scores, baseline_folds = run_cv(
        pooled, labels, groups, fold_assignment, "baseline"
    )
    candidate_predictions, candidate_scores, candidate_folds = run_cv(
        candidate, labels, groups, fold_assignment, "temporal_difference"
    )
    if len(baseline_predictions) != len(labels) or len(candidate_predictions) != len(labels):
        raise RuntimeError("Incomplete OOF prediction vectors")

    stage0_predictions = pd.read_csv(STAGE0_OOF_PREDICTIONS_CSV)
    stage0_predictions = stage0_predictions.set_index("video_path").reindex(
        feature_frame["video_path"]
    )
    if stage0_predictions.isna().any().any():
        raise RuntimeError("Stage 0 baseline predictions are missing a path")
    if not np.array_equal(
        stage0_predictions["true_label"].to_numpy(), labels
    ):
        raise RuntimeError("Stage 0 baseline labels do not match Stage 1")
    if not np.array_equal(
        stage0_predictions["prediction"].to_numpy(), baseline_predictions
    ):
        raise RuntimeError("Stage 1 baseline predictions do not match Stage 0")
    if not np.allclose(
        stage0_predictions["score"].to_numpy(dtype=float),
        baseline_scores,
        atol=1e-8,
        rtol=0.0,
    ):
        raise RuntimeError("Stage 1 baseline scores do not match Stage 0")

    baseline_metrics = compute_metrics(labels, baseline_predictions)
    candidate_metrics = compute_metrics(labels, candidate_predictions)
    paired_frame = feature_frame.copy()
    paired_frame["true_label"] = labels
    paired_frame["baseline_prediction"] = baseline_predictions
    paired_frame["candidate_prediction"] = candidate_predictions
    paired_frame["baseline_score"] = baseline_scores
    paired_frame["candidate_score"] = candidate_scores
    paired_frame["baseline_error"] = baseline_predictions != labels
    paired_frame["candidate_error"] = candidate_predictions != labels
    baseline_group = compute_group_metrics(paired_frame, error_col="baseline_error")
    candidate_group = compute_group_metrics(paired_frame, error_col="candidate_error")
    gate = evaluate_gate(
        baseline_metrics, candidate_metrics, baseline_group, candidate_group
    )

    fold_metrics = baseline_folds.merge(
        candidate_folds,
        on=["fold", "n_train_videos", "n_test_videos", "n_train_groups", "n_test_groups"],
        suffixes=("_baseline", "_candidate"),
    )
    fold_metrics["delta_macro_f1"] = (
        fold_metrics["macro_f1_candidate"] - fold_metrics["macro_f1_baseline"]
    )
    fold_metrics["delta_balanced_accuracy"] = (
        fold_metrics["balanced_accuracy_candidate"]
        - fold_metrics["balanced_accuracy_baseline"]
    )
    fold_metrics["delta_group_balanced_error_rate"] = (
        fold_metrics["group_balanced_error_rate_candidate"]
        - fold_metrics["group_balanced_error_rate_baseline"]
    )
    fold_metrics["delta_false_positive"] = (
        fold_metrics["false_positive_candidate"] - fold_metrics["false_positive_baseline"]
    )
    fold_metrics["delta_false_negative"] = (
        fold_metrics["false_negative_candidate"] - fold_metrics["false_negative_baseline"]
    )
    fold_metrics["delta_n_errors"] = (
        fold_metrics["n_errors_candidate"] - fold_metrics["n_errors_baseline"]
    )
    fold_metrics = fold_metrics[
        [
            "fold",
            "n_test_videos",
            "n_test_groups",
            "macro_f1_baseline",
            "macro_f1_candidate",
            "delta_macro_f1",
            "balanced_accuracy_baseline",
            "balanced_accuracy_candidate",
            "delta_balanced_accuracy",
            "group_balanced_error_rate_baseline",
            "group_balanced_error_rate_candidate",
            "delta_group_balanced_error_rate",
            "false_positive_baseline",
            "false_positive_candidate",
            "delta_false_positive",
            "false_negative_baseline",
            "false_negative_candidate",
            "delta_false_negative",
            "n_errors_baseline",
            "n_errors_candidate",
            "delta_n_errors",
        ]
    ].sort_values("fold").reset_index(drop=True)

    bootstrap_frame, bootstrap = paired_group_bootstrap(paired_frame)
    pooled = {
        "baseline": {
            "metrics": baseline_metrics,
            "group_metrics": baseline_group,
        },
        "candidate": {
            "metrics": candidate_metrics,
            "group_metrics": candidate_group,
        },
        "deltas": {
            "macro_f1": candidate_metrics["f1_macro"] - baseline_metrics["f1_macro"],
            "balanced_accuracy": (
                candidate_metrics["balanced_accuracy"]
                - baseline_metrics["balanced_accuracy"]
            ),
            "group_balanced_error_rate": (
                candidate_group["group_balanced_error_rate"]
                - baseline_group["group_balanced_error_rate"]
            ),
            "false_positive": (
                candidate_metrics["false_positive"] - baseline_metrics["false_positive"]
            ),
            "false_negative": (
                candidate_metrics["false_negative"] - baseline_metrics["false_negative"]
            ),
            "n_errors": candidate_metrics["n_errors"] - baseline_metrics["n_errors"],
        },
        "bootstrap": bootstrap,
        "gate": gate,
    }

    after = source_snapshot(train_rows)
    artifact_checks = compare_snapshots(before, after)
    extraction_manifest = json.loads(
        EXTRACTION_MANIFEST_JSON.read_text(encoding="utf-8")
    )
    checks = artifact_checks + [
        {
            "check": "training videos == 562",
            "expected": EXPECTED_TRAIN_VIDEOS,
            "actual": int(len(feature_frame)),
            "passed": bool(len(feature_frame) == EXPECTED_TRAIN_VIDEOS),
        },
        {
            "check": "corrected components == 189",
            "expected": EXPECTED_TRAIN_GROUPS,
            "actual": int(feature_frame["component_id"].nunique()),
            "passed": bool(
                feature_frame["component_id"].nunique() == EXPECTED_TRAIN_GROUPS
            ),
        },
        {
            "check": "baseline predictions match Stage 0",
            "expected": "exact",
            "actual": "exact",
            "passed": True,
        },
        {
            "check": "frame indices match frozen pooled cache",
            "expected": EXPECTED_TRAIN_VIDEOS,
            "actual": int(
                extraction_manifest["verification"][
                    "frame_indices_matched_to_frozen_pooled_cache"
                ]
            ),
            "passed": bool(
                extraction_manifest["verification"][
                    "frame_indices_matched_to_frozen_pooled_cache"
                ]
                == EXPECTED_TRAIN_VIDEOS
            ),
        },
        {
            "check": "pooled reconstruction within tolerance",
            "expected": True,
            "actual": float(
                extraction_manifest["verification"]["pooled_reconstruction_max_abs_diff"]
            ),
            "passed": bool(
                extraction_manifest["verification"]["pooled_reconstruction_max_abs_diff"]
                <= POOLED_RECONSTRUCTION_TOLERANCE
            ),
        },
        {
            "check": "candidate dimension == 1030",
            "expected": CANDIDATE_DIM,
            "actual": int(candidate.shape[1]),
            "passed": bool(candidate.shape[1] == CANDIDATE_DIM),
        },
        {
            "check": "validation features extracted",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["validation_features_extracted"]),
            "passed": bool(
                extraction_manifest["isolation"]["validation_features_extracted"] == 0
            ),
        },
        {
            "check": "validation videos opened",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["validation_videos_opened"]),
            "passed": bool(
                extraction_manifest["isolation"]["validation_videos_opened"] == 0
            ),
        },
        {
            "check": "test videos opened",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["test_videos_opened"]),
            "passed": bool(extraction_manifest["isolation"]["test_videos_opened"] == 0),
        },
        {
            "check": "test cache files loaded",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["test_cache_files_loaded"]),
            "passed": bool(
                extraction_manifest["isolation"]["test_cache_files_loaded"] == 0
            ),
        },
        {
            "check": "test predictions read",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["test_predictions_read"]),
            "passed": bool(
                extraction_manifest["isolation"]["test_predictions_read"] == 0
            ),
        },
        {
            "check": "test metrics read",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["test_metrics_read"]),
            "passed": bool(extraction_manifest["isolation"]["test_metrics_read"] == 0),
        },
        {
            "check": "test error tables read",
            "expected": 0,
            "actual": int(extraction_manifest["isolation"]["test_error_tables_read"]),
            "passed": bool(
                extraction_manifest["isolation"]["test_error_tables_read"] == 0
            ),
        },
    ]
    all_passed = all(bool(check["passed"]) for check in checks)
    integrity = {
        "protocol_sha256": protocol["protocol_sha256"],
        "created_utc": utc_now(),
        "all_passed": all_passed,
        "artifact_checks": artifact_checks,
        "checks": checks,
    }
    write_csv_new(FOLD_METRICS_CSV, fold_metrics)
    prediction_frame = feature_frame.copy()
    prediction_frame["baseline_prediction"] = baseline_predictions
    prediction_frame["candidate_prediction"] = candidate_predictions
    prediction_frame["baseline_score"] = baseline_scores
    prediction_frame["candidate_score"] = candidate_scores
    prediction_frame["baseline_error"] = baseline_predictions != labels
    prediction_frame["candidate_error"] = candidate_predictions != labels
    write_csv_new(
        PAIRED_PREDICTIONS_CSV,
        prediction_frame[
            [
                "video_path",
                "label",
                "source_group",
                "component_id",
                "fold",
                "baseline_prediction",
                "baseline_score",
                "baseline_error",
                "candidate_prediction",
                "candidate_score",
                "candidate_error",
            ]
        ],
    )
    write_json_new(POOLED_METRICS_JSON, pooled)
    write_csv_new(BOOTSTRAP_CSV, bootstrap_frame)
    write_json_new(GATE_JSON, gate)
    write_json_new(INTEGRITY_JSON, integrity)
    summary = {
        "experiment": "temporal_difference",
        "stage": "stage_1",
        "created_utc": utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "stage0_protocol_sha256": stage0["protocol_sha256"],
        "feature_config": FEATURE_CONFIG,
        "feature_config_hash": FEATURE_CONFIG_HASH,
        "scope": {
            "splits_used": ["train"],
            "validation_features_extracted": False,
            "validation_evaluated": False,
            "test_access": "none",
        },
        "folds": {
            "algorithm": "StratifiedGroupKFold",
            "n_splits": N_FOLDS,
            "random_state": SEED,
            "n_videos": int(len(feature_frame)),
            "n_groups": int(feature_frame["component_id"].nunique()),
            "fold_summary": fold_metrics.to_dict(orient="records"),
        },
        "baseline": pooled["baseline"],
        "candidate": pooled["candidate"],
        "deltas": pooled["deltas"],
        "bootstrap": bootstrap,
        "gate": gate,
        "integrity": integrity,
        "extraction_manifest_sha256": sha256_file(EXTRACTION_MANIFEST_JSON),
        "temporal_features_sha256": sha256_file(TEMPORAL_FEATURES_NPZ),
    }
    write_json_new(OOF_SUMMARY_JSON, summary)
    write_text_new(
        REPORT_MD,
        report_markdown(
            protocol,
            summary,
            extraction_manifest,
            fold_metrics,
            integrity,
        ),
    )
    print(
        f"Baseline pooled OOF: macro_f1={baseline_metrics['f1_macro']:.6f}, "
        f"group_error={baseline_group['group_balanced_error_rate']:.6f}, "
        f"FP/FN={baseline_metrics['false_positive']}/{baseline_metrics['false_negative']}"
    )
    print(
        f"Candidate pooled OOF: macro_f1={candidate_metrics['f1_macro']:.6f}, "
        f"group_error={candidate_group['group_balanced_error_rate']:.6f}, "
        f"FP/FN={candidate_metrics['false_positive']}/{candidate_metrics['false_negative']}"
    )
    print(
        f"Delta macro F1: {gate['delta_macro_f1']:+.6f}; "
        f"delta group error: {gate['delta_group_balanced_error_rate']:+.6f}"
    )
    print(f"Gate passed: {gate['passed']}")
    print(f"All integrity checks passed: {all_passed}")
    print("Validation features extracted: 0")
    print(f"Report: {REPORT_MD}")
    if not all_passed:
        raise RuntimeError("Integrity checks failed; inspect integrity_checks.json")


def report_markdown(
    protocol: dict,
    summary: dict,
    extraction_manifest: dict,
    fold_metrics: pd.DataFrame,
    integrity: dict,
) -> str:
    baseline = summary["baseline"]
    candidate = summary["candidate"]
    deltas = summary["deltas"]
    gate = summary["gate"]
    bootstrap = summary["bootstrap"]
    config = summary["feature_config"]
    lines = [
        "# Stage 1: Temporal-Difference Feature Experiment",
        "",
        f"- Protocol SHA256: `{protocol['protocol_sha256']}`",
        f"- Stage 0 protocol: `{protocol['stage0']['protocol_sha256']}`",
        f"- Corrected training folds: `{summary['folds']['n_videos']}` videos / "
        f"`{summary['folds']['n_groups']}` components",
        f"- Validation features extracted: `False`",
        f"- Validation evaluated: `False`",
        "",
        "## Feature Configuration",
        "",
        f"- Frames: `{config['frames_per_video']}` existing evenly spaced frames; original baseline preprocessing.",
        f"- Transform: `{config['transform']}`.",
        f"- Backbone: `{config['model']}` / `{config['weights']}`; embedding dimension `{config['embedding_dim']}`.",
        f"- Per-frame L2 normalization; `{config['adjacent_pairs']}` adjacent cosine distances.",
        f"- Statistics in order: `{', '.join(config['statistics'])}`.",
        f"- Output order: `{', '.join(config['temporal_output_order'])}`.",
        f"- Standard deviation `ddof={config['std_ddof']}`; slope against step index `0..6`.",
        f"- Candidate: `{config['candidate_join']}`; dimension `{config['candidate_dim']}`.",
        f"- Feature config hash: `{config['feature_config_hash'] if 'feature_config_hash' in config else summary['feature_config_hash']}`",
        "",
        "## Extraction Verification",
        "",
        f"- Training videos extracted: `{extraction_manifest['dataset']['videos']}`",
        f"- Frame indices matched to frozen pooled cache: "
        f"`{extraction_manifest['verification']['frame_indices_matched_to_frozen_pooled_cache']}`",
        f"- Pooled reconstruction max absolute difference: "
        f"`{extraction_manifest['verification']['pooled_reconstruction_max_abs_diff']:.3e}`",
        f"- Per-video frame cache files: `{extraction_manifest['cache']['files']}`",
        f"- Extraction failures: `{len(extraction_manifest['verification']['failures'])}`",
        "",
        "## Pooled OOF Results",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "|---|---:|---:|---:|",
        f"| Macro F1 | {baseline['metrics']['f1_macro']:.6f} | "
        f"{candidate['metrics']['f1_macro']:.6f} | {deltas['macro_f1']:+.6f} |",
        f"| Balanced accuracy | {baseline['metrics']['balanced_accuracy']:.6f} | "
        f"{candidate['metrics']['balanced_accuracy']:.6f} | "
        f"{deltas['balanced_accuracy']:+.6f} |",
        f"| Accuracy | {baseline['metrics']['accuracy']:.6f} | "
        f"{candidate['metrics']['accuracy']:.6f} | "
        f"{candidate['metrics']['accuracy'] - baseline['metrics']['accuracy']:+.6f} |",
        f"| Group-balanced error | "
        f"{baseline['group_metrics']['group_balanced_error_rate']:.6f} | "
        f"{candidate['group_metrics']['group_balanced_error_rate']:.6f} | "
        f"{deltas['group_balanced_error_rate']:+.6f} |",
        f"| False positives | {baseline['metrics']['false_positive']} | "
        f"{candidate['metrics']['false_positive']} | {deltas['false_positive']:+d} |",
        f"| False negatives | {baseline['metrics']['false_negative']} | "
        f"{candidate['metrics']['false_negative']} | {deltas['false_negative']:+d} |",
        f"| Errors | {baseline['metrics']['n_errors']} | "
        f"{candidate['metrics']['n_errors']} | {deltas['n_errors']:+d} |",
        "",
        "## Paired Group-Bootstrap Uncertainty",
        "",
        "Intervals are 95% percentile intervals from `10,000` paired group-clustered resamples over the `189` corrected components. Duplicate sampled components are treated as distinct replicate clusters.",
        "",
        "| Metric | Mean | 2.5% | 97.5% |",
        "|---|---:|---:|---:|",
    ]
    for metric in (
        "delta_macro_f1",
        "delta_balanced_accuracy",
        "delta_group_balanced_error_rate",
        "delta_false_positive",
        "delta_false_negative",
        "delta_errors",
    ):
        row = bootstrap[metric]
        lines.append(
            f"| {metric} | {row['mean']:+.6f} | {row['ci95_low']:+.6f} | "
            f"{row['ci95_high']:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Fold-Level Results",
            "",
            "| Fold | Videos | Components | Macro F1 base | Macro F1 cand | Delta | Group err base | Group err cand | Delta | FP base/cand | FN base/cand |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in fold_metrics.itertuples(index=False):
        lines.append(
            f"| {row.fold} | {row.n_test_videos} | {row.n_test_groups} | "
            f"{row.macro_f1_baseline:.6f} | {row.macro_f1_candidate:.6f} | "
            f"{row.delta_macro_f1:+.6f} | "
            f"{row.group_balanced_error_rate_baseline:.6f} | "
            f"{row.group_balanced_error_rate_candidate:.6f} | "
            f"{row.delta_group_balanced_error_rate:+.6f} | "
            f"{row.false_positive_baseline}/{row.false_positive_candidate} | "
            f"{row.false_negative_baseline}/{row.false_negative_candidate} |"
        )
    lines.extend(
        [
            "",
            "## Pre-Registered Gate",
            "",
            f"- Candidate macro F1 gain: `{gate['delta_macro_f1']:+.6f}` "
            f"(required >= `{GATE_MIN_MACRO_F1_GAIN}`): `{gate['macro_f1_gain_passed']}`",
            f"- Candidate group-balanced error change: "
            f"`{gate['delta_group_balanced_error_rate']:+.6f}` "
            f"(required <= `{GATE_MAX_GROUP_ERROR_WORSENING}`): "
            f"`{gate['group_error_not_worse_passed']}`",
            f"- **Gate passed: `{gate['passed']}`**",
            f"- Action: `{gate['action']}`",
            "",
            "## Integrity and Isolation",
            "",
            f"- All integrity checks passed: `{integrity['all_passed']}`",
            f"- Authoritative artifacts compared: `{len(integrity['artifact_checks'])}`",
            f"- Total checks: `{len(integrity['checks'])}`",
            f"- Validation videos opened: `0`",
            f"- Validation features extracted: `0`",
            f"- Test videos/caches/predictions/metrics/errors accessed: `0`",
            "",
            "## Limitations",
            "",
            "- This experiment uses eight sampled frames, not dense frame-level temporal modelling.",
            "- Adjacent-frame cosine statistics summarize motion magnitude and trend, not action localisation.",
            "- The experiment is evaluated on corrected training-only OOF folds; validation was not evaluated.",
            "- The gate was fixed before extraction and was not adapted after seeing results.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("protocol", "extract", "evaluate"))
    args = parser.parse_args()
    started = time.perf_counter()
    if args.stage == "protocol":
        run_protocol()
    elif args.stage == "extract":
        run_extract()
    elif args.stage == "evaluate":
        run_evaluate()
    print(f"Elapsed: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
