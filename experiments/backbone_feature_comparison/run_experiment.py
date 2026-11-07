#!/usr/bin/env python
"""Frozen ResNet-50 feature replacement experiment.

Implements the pre-registered protocol in ``protocol.md`` / ``protocol.json``:

* Extract ResNet-50 (IMAGENET1K_V1) mean+std features for the exact eight
  frame indices stored in the frozen per-video ResNet-18 caches.
* Run corrected training-only group-aware OOF with the unchanged
  StandardScaler + LinearSVC(C=1e-4) pipeline and zero threshold.
* Apply the pre-registered OOF gate before touching clean validation.
* Evaluate clean validation only if the gate passes.
* Never select, read, extract, predict, or score the test split.

Usage
-----
    python -B experiments/backbone_feature_comparison/run_experiment.py

The command is resumable: per-video feature caches are reused and completed
stages are detected.  Generated artifacts are never overwritten with stale
values from a different run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "features"
LOG_DIR = EXP_DIR / "logs"

FEATURES_INDEX_CSV = ROOT / "data" / "processed" / "features_index.csv"
BASELINE_FEATURES_NPZ = ROOT / "data" / "processed" / "features.npz"
BASELINE_CACHE_DIR = ROOT / "data" / "processed" / "features"
BASELINE_PIPELINE = ROOT / "models" / "baseline_pipeline.joblib"

FOLDS_CSV = ROOT / "experiments" / "near_duplicate_rebaseline" / "corrected_folds.csv"
CLEAN_VALIDATION_CSV = (
    ROOT / "experiments" / "near_duplicate_rebaseline" / "clean_validation.csv"
)
BASELINE_OOF_PREDICTIONS = (
    ROOT / "experiments" / "near_duplicate_rebaseline" / "corrected_oof_predictions.csv"
)

TRAIN_FEATURES = EXP_DIR / "train_features.npz"
VALIDATION_FEATURES = EXP_DIR / "validation_features.npz"
MANIFEST = EXP_DIR / "features_manifest.json"
OOF_PREDICTIONS = EXP_DIR / "oof_predictions.csv"
OOF_METRICS = EXP_DIR / "oof_metrics.json"
BOOTSTRAP_DIFFS = EXP_DIR / "group_bootstrap_differences.csv"
VALIDATION_PREDICTIONS = EXP_DIR / "validation_predictions.csv"
VALIDATION_METRICS = EXP_DIR / "validation_metrics.json"
INTEGRITY_CHECKS = EXP_DIR / "integrity_checks.json"
REPORT = EXP_DIR / "report.md"
BASELINE_VALIDATION_PREDICTIONS = EXP_DIR / "baseline_validation_predictions.csv"

BACKBONE = "resnet50"
WEIGHTS_NAME = "IMAGENET1K_V1"
RAW_FEATURE_DIM = 2048
OUTPUT_DIM = 4096
FRAMES_PER_VIDEO = 8
N_FOLDS = 5
CLASS_NAMES = ["Normal", "Shoplifting"]

BASE_CLASSIFIER_PARAMS = {
    "C": 0.0001,
    "class_weight": None,
    "dual": "auto",
    "fit_intercept": True,
    "intercept_scaling": 1,
    "loss": "squared_hinge",
    "max_iter": 50000,
    "multi_class": "ovr",
    "penalty": "l2",
    "random_state": 42,
    "tol": 0.0001,
    "verbose": 0,
}

BASELINE_OOF = {
    "accuracy": 0.702847,
    "balanced_accuracy": 0.701735,
    "macro_f1": 0.701257,
    "group_balanced_error": 0.300260,
    "false_positive": 80,
    "false_negative": 87,
    "errors": 167,
}
BASELINE_VALIDATION = {
    "accuracy": 0.783784,
    "macro_f1": 0.783626,
    "group_balanced_error": 0.199561,
}
OOF_GATE = {
    "macro_f1_min": 0.706257,
    "group_balanced_error_max": 0.305260,
}
VALIDATION_GATE = {
    "macro_f1_min": 0.788626,
    "group_balanced_error_max": 0.204561,
}
TARGET_VALIDATION_ACCURACY = 0.80
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42

PROTECTED_ARTIFACTS = [
    "data/annotations/labels.csv",
    "data/processed/splits.json",
    "data/processed/features.npz",
    "data/processed/features_index.csv",
    "data/processed/features_manifest.json",
    "data/processed/features_manifest.public.json",
    "models/baseline_pipeline.joblib",
    "models/model_metadata.json",
    "reports/validation_results.json",
    "reports/validation_report.md",
    "reports/validation_predictions_selected.csv",
    "reports/final_evaluation",
]

CONFIG = {
    "backbone": BACKBONE,
    "weights": WEIGHTS_NAME,
    "raw_feature_dim": RAW_FEATURE_DIM,
    "feature_layer": "global average pool after layer4; fc replaced with Identity",
    "frames_per_video": FRAMES_PER_VIDEO,
    "resize": 256,
    "resize_interpolation": "bilinear",
    "center_crop": 224,
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "pooling": "mean and std over the stored frame embeddings",
    "output_dim": OUTPUT_DIM,
    "dtype": "float32",
}
CONFIG_HASH = hashlib.sha256(
    json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def snapshot_protected() -> dict:
    snapshot = {}
    for relative in PROTECTED_ARTIFACTS:
        path = ROOT / relative
        if not path.exists():
            snapshot[relative] = None
            continue
        if path.is_dir():
            digest = hashlib.sha256()
            for entry in sorted(p for p in path.rglob("*") if p.is_file()):
                digest.update(entry.relative_to(path).as_posix().encode("utf-8"))
                digest.update(sha256_file(entry).encode("ascii"))
            snapshot[relative] = "dir:" + digest.hexdigest()
        else:
            snapshot[relative] = sha256_file(path)
    return snapshot


def write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing artifact: {path}")
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}", flush=True)


def write_text(path: Path, text: str) -> None:
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing artifact: {path}")
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}", flush=True)


def stable_hash(payload: dict) -> str:
    return sha256_bytes(
        json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def cache_key(row: dict, frame_indices: list[int]) -> str:
    extraction_hash = stable_hash(
        {
            "config_hash": CONFIG_HASH,
            "backbone": BACKBONE,
            "weights": WEIGHTS_NAME,
            "frame_indices": [int(i) for i in frame_indices],
        }
    )
    payload = (
        f"{row['video_path']}|{row['sample_hash']}|{int(row['size_bytes'])}|"
        f"{extraction_hash}"
    )
    return sha256_bytes(payload.encode("utf-8"))


# ---------------------------------------------------------------------------
# backbone
# ---------------------------------------------------------------------------


def load_backbone() -> tuple[nn.Module, transforms.Compose, torch.device]:
    device = torch.device("cpu")
    weights = ResNet50_Weights[WEIGHTS_NAME]
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()

    probe = torch.zeros(1, 3, 224, 224, device=device)
    with torch.inference_mode():
        output = model(probe)
    if tuple(output.shape) != (1, RAW_FEATURE_DIM):
        raise RuntimeError(f"Unexpected ResNet-50 feature shape: {tuple(output.shape)}")

    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )
    print(
        f"loaded {BACKBONE} {WEIGHTS_NAME} on {device} "
        f"(torch={torch.__version__}, threads={torch.get_num_threads()})",
        flush=True,
    )
    return model, transform, device


def read_frame_at(capture: cv2.VideoCapture, index: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = capture.read()
    if ok and frame is not None:
        return frame

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    last = None
    for _ in range(int(index) + 1):
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        last = frame
    return last


def extract_one(
    row: dict,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    baseline_path = BASELINE_CACHE_DIR / row["baseline_cache_file"]
    if not baseline_path.is_file():
        raise RuntimeError(f"Missing baseline cache: {baseline_path}")
    with np.load(baseline_path, allow_pickle=False) as baseline:
        frame_indices = [int(i) for i in baseline["frame_indices"].tolist()]
        frame_count = int(baseline["frame_count"])
        baseline_frames_used = int(baseline["frames_used"])
        sample_hash = str(baseline["sample_hash"])
        size_bytes = int(baseline["size_bytes"])

    if not frame_indices:
        raise RuntimeError(f"No frame indices stored for {row['video_path']}")
    if len(frame_indices) != baseline_frames_used:
        raise RuntimeError(f"Frame-index count mismatch for {row['video_path']}")
    if len(frame_indices) != FRAMES_PER_VIDEO:
        raise RuntimeError(
            f"Expected {FRAMES_PER_VIDEO} stored frame indices for "
            f"{row['video_path']}, got {len(frame_indices)}"
        )

    video_path = ROOT / row["video_path"]
    if not video_path.is_file():
        raise RuntimeError(f"Video file is missing: {video_path}")
    if int(video_path.stat().st_size) != size_bytes:
        raise RuntimeError(f"Video size changed: {row['video_path']}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {row['video_path']}")
    try:
        actual_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if actual_count and actual_count != frame_count:
            raise RuntimeError(
                f"Frame count changed for {row['video_path']}: "
                f"{actual_count} != {frame_count}"
            )
        tensors = []
        for index in frame_indices:
            frame = read_frame_at(capture, index)
            if frame is None:
                raise RuntimeError(
                    f"Could not decode frame {index} of {row['video_path']}"
                )
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensors.append(transform(Image.fromarray(rgb)))
    finally:
        capture.release()

    batch = torch.stack(tensors).to(device)
    with torch.inference_mode():
        frame_features = model(batch)
    if tuple(frame_features.shape) != (len(frame_indices), RAW_FEATURE_DIM):
        raise RuntimeError(
            f"Unexpected frame feature shape for {row['video_path']}: "
            f"{tuple(frame_features.shape)}"
        )
    pooled = torch.cat(
        [frame_features.mean(dim=0), frame_features.std(dim=0, unbiased=False)]
    )
    feature = pooled.detach().cpu().numpy().astype(np.float32)
    if feature.shape != (OUTPUT_DIM,):
        raise RuntimeError(f"Unexpected pooled feature shape: {feature.shape}")
    if not np.isfinite(feature).all():
        raise RuntimeError(f"Non-finite feature values for {row['video_path']}")

    metadata = {
        "frame_count": frame_count,
        "frames_used": len(frame_indices),
        "frame_indices": frame_indices,
        "sample_hash": sample_hash,
        "size_bytes": size_bytes,
    }
    return feature, metadata


# ---------------------------------------------------------------------------
# data loading (train and clean validation only; no test rows selected)
# ---------------------------------------------------------------------------


def load_feature_index() -> pd.DataFrame:
    index = pd.read_csv(FEATURES_INDEX_CSV, dtype=str)
    required = {"video_path", "label", "split", "source_group", "cache_file"}
    missing = required - set(index.columns)
    if missing:
        raise RuntimeError(f"features_index.csv is missing columns: {sorted(missing)}")
    index = index[index["split"].isin(["train", "validation"])].copy()
    return index


def load_train_rows() -> list[dict]:
    folds = pd.read_csv(FOLDS_CSV, dtype=str)
    if len(folds) != 562:
        raise RuntimeError(f"Expected 562 corrected training rows, got {len(folds)}")
    if folds["video_path"].duplicated().any():
        raise RuntimeError("corrected_folds.csv contains duplicate video paths")
    if set(folds["split"]) != {"train"}:
        raise RuntimeError("corrected_folds.csv contains a non-train split")
    index = load_feature_index().set_index("video_path")
    rows = []
    for record in folds.to_dict("records"):
        path = record["video_path"]
        if path not in index.index:
            raise RuntimeError(f"Training video missing from feature index: {path}")
        base = index.loc[path]
        rows.append(
            {
                "video_path": path,
                "label": record["label"],
                "split": record["split"],
                "source_group": record["source_group"],
                "component_id": record["component_id"],
                "fold": int(record["fold"]),
                "baseline_cache_file": base["cache_file"],
            }
        )
    return rows


def load_validation_rows() -> list[dict]:
    membership = pd.read_csv(CLEAN_VALIDATION_CSV, dtype=str)
    membership = membership[membership["included"].str.lower() == "true"].copy()
    if len(membership) != 111:
        raise RuntimeError(
            f"Expected 111 included clean-validation rows, got {len(membership)}"
        )
    if membership["video_path"].duplicated().any():
        raise RuntimeError("clean_validation.csv contains duplicate video paths")
    index = load_feature_index().set_index("video_path")
    rows = []
    for record in membership.to_dict("records"):
        path = record["video_path"]
        if path not in index.index:
            raise RuntimeError(f"Validation video missing from feature index: {path}")
        base = index.loc[path]
        if base["split"] != "validation":
            raise RuntimeError(f"Clean-validation video is not in validation split: {path}")
        rows.append(
            {
                "video_path": path,
                "label": record["label"],
                "split": base["split"],
                "source_group": record["source_group"],
                "component_id": record["component_id"],
                "fold": -1,
                "baseline_cache_file": base["cache_file"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------


def _load_manifest() -> dict:
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"created_utc": now(), "config": CONFIG, "config_hash": CONFIG_HASH, "videos": {}}


def _save_manifest(manifest: dict) -> None:
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def extract_rows(rows: list[dict], stacked_path: Path, stage: str) -> None:
    expected = 562 if stage == "train" else 111
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} {stage} rows, got {len(rows)}")
    if stacked_path.is_file():
        print(f"{stacked_path.name} already exists; skipping extraction", flush=True)
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    model, transform, device = load_backbone()

    started = time.perf_counter()
    features = []
    cache_keys = []
    cached_hits = 0
    for position, row in enumerate(rows, start=1):
        baseline_path = BASELINE_CACHE_DIR / row["baseline_cache_file"]
        with np.load(baseline_path, allow_pickle=False) as baseline:
            frame_indices = [int(i) for i in baseline["frame_indices"].tolist()]
            sample_hash = str(baseline["sample_hash"])
            size_bytes = int(baseline["size_bytes"])
        key = cache_key(
            {
                "video_path": row["video_path"],
                "sample_hash": sample_hash,
                "size_bytes": size_bytes,
            },
            frame_indices,
        )
        cache_path = CACHE_DIR / f"{key}.npz"

        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                feature = np.asarray(cached["feature"], dtype=np.float32)
            if feature.shape != (OUTPUT_DIM,):
                raise RuntimeError(f"Bad cached feature shape: {cache_path}")
            if not np.isfinite(feature).all():
                raise RuntimeError(f"Non-finite cached feature: {cache_path}")
            cached_hits += 1
        else:
            feature, metadata = extract_one(row, model, transform, device)
            temporary = cache_path.with_name(cache_path.name + ".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    feature=feature,
                    video_path=np.array(row["video_path"]),
                    label=np.array(row["label"]),
                    split=np.array(row["split"]),
                    source_group=np.array(row["source_group"]),
                    component_id=np.array(row["component_id"]),
                    fold=np.int32(row["fold"]),
                    config_hash=np.array(CONFIG_HASH),
                    backbone=np.array(BACKBONE),
                    weights=np.array(WEIGHTS_NAME),
                    sample_hash=np.array(metadata["sample_hash"]),
                    size_bytes=np.int64(metadata["size_bytes"]),
                    frame_count=np.int64(metadata["frame_count"]),
                    frames_used=np.int32(metadata["frames_used"]),
                    frame_indices=np.asarray(metadata["frame_indices"], dtype=np.int32),
                )
            temporary.replace(cache_path)

        features.append(feature)
        cache_keys.append(key)
        manifest["videos"][row["video_path"]] = {
            "cache_key": key,
            "cache_file": f"features/{key}.npz",
            "feature_sha256": sha256_file(cache_path),
            "label": row["label"],
            "split": row["split"],
            "source_group": row["source_group"],
            "component_id": row["component_id"],
            "frame_indices": frame_indices,
            "stage": stage,
        }

        if position % 10 == 0 or position == len(rows):
            elapsed = time.perf_counter() - started
            rate = position / elapsed if elapsed else 0.0
            eta = (len(rows) - position) / rate if rate else 0.0
            print(
                f"[{stage}] {position}/{len(rows)} videos "
                f"(cache hits={cached_hits}, {rate:.2f} vid/s, eta={eta/60:.1f} min)",
                flush=True,
            )
            _save_manifest(manifest)

    X = np.stack(features).astype(np.float32)
    if X.shape != (len(rows), OUTPUT_DIM):
        raise RuntimeError(f"Unexpected stacked feature shape: {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("Stacked features contain non-finite values")

    payload = {
        "X": X,
        "y": np.asarray([row["label"] for row in rows]),
        "paths": np.asarray([row["video_path"] for row in rows]),
        "groups": np.asarray([row["source_group"] for row in rows]),
        "components": np.asarray([row["component_id"] for row in rows]),
        "folds": np.asarray([int(row["fold"]) for row in rows], dtype=np.int32),
        "cache_keys": np.asarray(cache_keys),
        "config_hash": np.array(CONFIG_HASH),
        "stage": np.array(stage),
    }
    temporary = stacked_path.with_name(stacked_path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(stacked_path)
    manifest["last_updated_utc"] = now()
    _save_manifest(manifest)

    elapsed = time.perf_counter() - started
    print(
        f"[{stage}] extracted {len(rows)} videos in {elapsed/60:.2f} min "
        f"(cache hits={cached_hits}); saved {stacked_path.name}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# metrics and bootstrap
# ---------------------------------------------------------------------------


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(CLASS_NAMES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in cm.ravel())
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "macro_f1": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "n_errors": int(fp + fn),
    }


def compute_group_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, components: np.ndarray
) -> dict:
    components = np.asarray(components, dtype=str)
    errors = np.asarray(y_true, dtype=str) != np.asarray(y_pred, dtype=str)
    unique = sorted(set(components.tolist()))
    rates = np.asarray(
        [float(errors[components == unit].mean()) for unit in unique], dtype=float
    )
    return {
        "n_components": int(len(unique)),
        "group_balanced_error_rate": float(rates.mean()),
        "group_balanced_accuracy": float(1.0 - rates.mean()),
        "group_error_rate_std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
        "n_error_free_components": int((rates == 0).sum()),
        "n_error_components": int((rates > 0).sum()),
    }


def fit_predict(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> tuple[Pipeline, np.ndarray, np.ndarray]:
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


def bootstrap_differences(
    y: np.ndarray,
    components: np.ndarray,
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    y = np.asarray(y, dtype=str)
    components = np.asarray(components, dtype=str)
    baseline_predictions = np.asarray(baseline_predictions, dtype=str)
    candidate_predictions = np.asarray(candidate_predictions, dtype=str)
    unique = np.asarray(sorted(set(components.tolist())), dtype=str)
    indices_by_component = {unit: np.where(components == unit)[0] for unit in unique}
    baseline_error = {
        unit: float(np.mean(baseline_predictions[indices] != y[indices]))
        for unit, indices in indices_by_component.items()
    }
    candidate_error = {
        unit: float(np.mean(candidate_predictions[indices] != y[indices]))
        for unit, indices in indices_by_component.items()
    }

    rng = np.random.default_rng(seed)
    values = {
        "delta_macro_f1": [],
        "delta_accuracy": [],
        "delta_balanced_accuracy": [],
        "delta_group_balanced_error_rate": [],
        "delta_errors": [],
        "delta_false_positive": [],
        "delta_false_negative": [],
    }
    for _ in range(n_resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([indices_by_component[unit] for unit in sampled])
        y_sample = y[indices]
        baseline_sample = baseline_predictions[indices]
        candidate_sample = candidate_predictions[indices]
        values["delta_macro_f1"].append(
            f1_score(
                y_sample,
                candidate_sample,
                labels=list(CLASS_NAMES),
                average="macro",
                zero_division=0,
            )
            - f1_score(
                y_sample,
                baseline_sample,
                labels=list(CLASS_NAMES),
                average="macro",
                zero_division=0,
            )
        )
        values["delta_accuracy"].append(
            accuracy_score(y_sample, candidate_sample)
            - accuracy_score(y_sample, baseline_sample)
        )
        values["delta_balanced_accuracy"].append(
            balanced_accuracy_score(y_sample, candidate_sample)
            - balanced_accuracy_score(y_sample, baseline_sample)
        )
        values["delta_group_balanced_error_rate"].append(
            np.mean([candidate_error[unit] for unit in sampled])
            - np.mean([baseline_error[unit] for unit in sampled])
        )
        baseline_cm = confusion_matrix(y_sample, baseline_sample, labels=list(CLASS_NAMES))
        candidate_cm = confusion_matrix(
            y_sample, candidate_sample, labels=list(CLASS_NAMES)
        )
        values["delta_errors"].append(
            int((candidate_sample != y_sample).sum() - (baseline_sample != y_sample).sum())
        )
        values["delta_false_positive"].append(int(candidate_cm[0, 1] - baseline_cm[0, 1]))
        values["delta_false_negative"].append(int(candidate_cm[1, 0] - baseline_cm[1, 0]))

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


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------


def stage_extract_train() -> None:
    extract_rows(load_train_rows(), TRAIN_FEATURES, stage="train")


def stage_extract_validation() -> None:
    if not OOF_METRICS.is_file():
        raise RuntimeError("OOF metrics are missing; run the OOF stage first")
    gate = json.loads(OOF_METRICS.read_text(encoding="utf-8"))["gate"]
    if not gate["passed"]:
        raise RuntimeError(
            "OOF gate failed; the protocol forbids clean-validation extraction"
        )
    extract_rows(load_validation_rows(), VALIDATION_FEATURES, stage="validation")


def _load_stacked(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Missing stacked features: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {
            "X": np.asarray(data["X"], dtype=np.float32),
            "y": np.asarray(data["y"]).astype(str),
            "paths": np.asarray(data["paths"]).astype(str),
            "groups": np.asarray(data["groups"]).astype(str),
            "components": np.asarray(data["components"]).astype(str),
            "folds": np.asarray(data["folds"], dtype=int),
            "cache_keys": np.asarray(data["cache_keys"]).astype(str),
        }


def stage_oof() -> bool:
    if OOF_PREDICTIONS.is_file() or OOF_METRICS.is_file():
        print("OOF artifacts already exist; skipping OOF stage", flush=True)
        return bool(json.loads(OOF_METRICS.read_text(encoding="utf-8"))["gate"]["passed"])

    data = _load_stacked(TRAIN_FEATURES)
    X, y, paths = data["X"], data["y"], data["paths"]
    groups, components, folds = data["groups"], data["components"], data["folds"]
    if len(y) != 562:
        raise RuntimeError(f"Expected 562 training videos, got {len(y)}")
    if set(folds.tolist()) != set(range(N_FOLDS)):
        raise RuntimeError("Unexpected corrected fold assignment")

    baseline_frame = pd.read_csv(BASELINE_OOF_PREDICTIONS, dtype=str)
    baseline_frame = baseline_frame.set_index("video_path")
    missing = [path for path in paths if path not in baseline_frame.index]
    if missing:
        raise RuntimeError(f"Baseline OOF predictions missing {len(missing)} videos")
    baseline_predictions = baseline_frame.loc[paths, "prediction"].to_numpy(dtype=str)
    baseline_y = baseline_frame.loc[paths, "true_label"].to_numpy(dtype=str)
    if not np.array_equal(baseline_y, y):
        raise RuntimeError("Baseline OOF labels are misaligned")
    baseline_components = baseline_frame.loc[paths, "component_id"].to_numpy(dtype=str)
    if not np.array_equal(baseline_components, components):
        raise RuntimeError("Baseline OOF components are misaligned")

    baseline_recomputed = compute_metrics(y, baseline_predictions)
    baseline_group = compute_group_metrics(y, baseline_predictions, components)
    print(
        "baseline control: "
        f"macro_f1={baseline_recomputed['macro_f1']:.6f} "
        f"(expected {BASELINE_OOF['macro_f1']:.6f}), "
        f"group_err={baseline_group['group_balanced_error_rate']:.6f} "
        f"(expected {BASELINE_OOF['group_balanced_error']:.6f})",
        flush=True,
    )
    for key in ("accuracy", "balanced_accuracy", "macro_f1"):
        if abs(baseline_recomputed[key] - BASELINE_OOF[key]) > 1e-4:
            raise RuntimeError(f"Baseline control mismatch for {key}")
    if (
        abs(
            baseline_group["group_balanced_error_rate"]
            - BASELINE_OOF["group_balanced_error"]
        )
        > 1e-4
    ):
        raise RuntimeError("Baseline control mismatch for group-balanced error")

    fold_rows = []
    oof_predictions = np.full(len(y), "", dtype=object)
    oof_scores = np.zeros(len(y), dtype=float)
    for fold_index in range(N_FOLDS):
        train_index = np.where(folds != fold_index)[0]
        test_index = np.where(folds == fold_index)[0]
        _, predictions, scores = fit_predict(X[train_index], y[train_index], X[test_index])
        oof_predictions[test_index] = predictions
        oof_scores[test_index] = scores
        metrics = compute_metrics(y[test_index], predictions)
        group_metrics = compute_group_metrics(
            y[test_index], predictions, components[test_index]
        )
        fold_rows.append(
            {
                "fold": int(fold_index),
                "n_train_videos": int(len(train_index)),
                "n_test_videos": int(len(test_index)),
                "n_train_components": int(len(set(components[train_index].tolist()))),
                "n_test_components": int(len(set(components[test_index].tolist()))),
                **metrics,
                "group_balanced_error_rate": group_metrics["group_balanced_error_rate"],
            }
        )
        print(
            f"fold {fold_index}: macro_f1={metrics['macro_f1']:.6f}, "
            f"accuracy={metrics['accuracy']:.6f}, "
            f"group_err={group_metrics['group_balanced_error_rate']:.6f}, "
            f"FP={metrics['false_positive']}, FN={metrics['false_negative']}",
            flush=True,
        )

    oof_predictions = oof_predictions.astype(str)
    if np.any(oof_predictions == ""):
        raise RuntimeError("Incomplete OOF predictions")

    pooled = compute_metrics(y, oof_predictions)
    pooled_group = compute_group_metrics(y, oof_predictions, components)
    gate_passed = (
        pooled["macro_f1"] >= OOF_GATE["macro_f1_min"]
        and pooled_group["group_balanced_error_rate"]
        <= OOF_GATE["group_balanced_error_max"]
    )
    gate = {
        "passed": bool(gate_passed),
        "macro_f1": pooled["macro_f1"],
        "macro_f1_min": OOF_GATE["macro_f1_min"],
        "macro_f1_baseline": BASELINE_OOF["macro_f1"],
        "group_balanced_error_rate": pooled_group["group_balanced_error_rate"],
        "group_balanced_error_max": OOF_GATE["group_balanced_error_max"],
        "group_balanced_error_baseline": BASELINE_OOF["group_balanced_error"],
    }

    print("computing 10,000 paired component-clustered bootstrap resamples...", flush=True)
    bootstrap = bootstrap_differences(y, components, baseline_predictions, oof_predictions)
    bootstrap.insert(0, "stage", "oof")
    bootstrap.to_csv(BOOTSTRAP_DIFFS, index=False)

    prediction_rows = []
    for path, label, group, component, fold, score, prediction in zip(
        paths, y, groups, components, folds, oof_scores, oof_predictions
    ):
        prediction_rows.append(
            {
                "video_path": path,
                "source_group": group,
                "component_id": component,
                "true_label": label,
                "fold": int(fold),
                "score": float(score),
                "prediction": prediction,
                "error": bool(prediction != label),
            }
        )
    pd.DataFrame(prediction_rows).to_csv(OOF_PREDICTIONS, index=False)

    payload = {
        "created_utc": now(),
        "protocol_sha256": "170f6caf6a01cbe038884ea599af5521291f58247ad93b763885e305ea2c51ba",
        "config_hash": CONFIG_HASH,
        "backbone": BACKBONE,
        "weights": WEIGHTS_NAME,
        "n_videos": int(len(y)),
        "n_components": int(len(set(components.tolist()))),
        "n_folds": N_FOLDS,
        "pooled": {**pooled, **pooled_group},
        "baseline_reference": BASELINE_OOF,
        "baseline_recomputed": {
            **baseline_recomputed,
            "group_balanced_error_rate": baseline_group["group_balanced_error_rate"],
        },
        "gate": gate,
        "fold_metrics": fold_rows,
        "bootstrap": bootstrap.drop(columns=["stage"]).to_dict("records"),
    }
    write_json(OOF_METRICS, payload)
    print(
        f"OOF pooled macro_f1={pooled['macro_f1']:.6f}, "
        f"accuracy={pooled['accuracy']:.6f}, "
        f"group_err={pooled_group['group_balanced_error_rate']:.6f}; "
        f"gate={'PASS' if gate_passed else 'FAIL'}",
        flush=True,
    )
    return gate_passed


def _baseline_validation_predictions(paths: np.ndarray) -> np.ndarray:
    with np.load(BASELINE_FEATURES_NPZ, allow_pickle=False) as data:
        base_paths = np.asarray(data["video_paths"]).astype(str)
        base_X = np.asarray(data["X"], dtype=np.float32)
    lookup = {path: index for index, path in enumerate(base_paths.tolist())}
    missing = [path for path in paths if path not in lookup]
    if missing:
        raise RuntimeError(f"Baseline features missing for {len(missing)} videos")
    indices = np.asarray([lookup[path] for path in paths], dtype=int)
    pipeline = joblib.load(BASELINE_PIPELINE)
    predictions = np.asarray(pipeline.predict(base_X[indices]), dtype=str)
    scores = np.asarray(pipeline.decision_function(base_X[indices]), dtype=float)
    return predictions, scores


def stage_validation() -> bool:
    if VALIDATION_PREDICTIONS.is_file() or VALIDATION_METRICS.is_file():
        print("Validation artifacts already exist; skipping validation stage", flush=True)
        return bool(
            json.loads(VALIDATION_METRICS.read_text(encoding="utf-8"))["goal"]["accuracy_met"]
        )

    if not OOF_METRICS.is_file():
        raise RuntimeError("OOF metrics are missing")
    if not json.loads(OOF_METRICS.read_text(encoding="utf-8"))["gate"]["passed"]:
        raise RuntimeError("OOF gate failed; clean validation is forbidden")

    train = _load_stacked(TRAIN_FEATURES)
    validation = _load_stacked(VALIDATION_FEATURES)
    X_train, y_train = train["X"], train["y"]
    X_val, y_val = validation["X"], validation["y"]
    paths = validation["paths"]
    groups = validation["groups"]
    components = validation["components"]
    if len(y_train) != 562 or len(y_val) != 111:
        raise RuntimeError(
            f"Unexpected split sizes: train={len(y_train)}, validation={len(y_val)}"
        )

    pipeline, predictions, scores = fit_predict(X_train, y_train, X_val)
    metrics = compute_metrics(y_val, predictions)
    group_metrics = compute_group_metrics(y_val, predictions, components)

    baseline_predictions, baseline_scores = _baseline_validation_predictions(paths)
    baseline_metrics = compute_metrics(y_val, baseline_predictions)
    baseline_group = compute_group_metrics(y_val, baseline_predictions, components)
    print(
        f"clean-validation baseline: accuracy={baseline_metrics['accuracy']:.6f}, "
        f"macro_f1={baseline_metrics['macro_f1']:.6f}, "
        f"group_err={baseline_group['group_balanced_error_rate']:.6f}",
        flush=True,
    )
    if abs(baseline_metrics["macro_f1"] - BASELINE_VALIDATION["macro_f1"]) > 1e-4:
        raise RuntimeError("Clean-validation baseline control mismatch (macro F1)")
    if (
        abs(
            baseline_group["group_balanced_error_rate"]
            - BASELINE_VALIDATION["group_balanced_error"]
        )
        > 1e-4
    ):
        raise RuntimeError("Clean-validation baseline control mismatch (group error)")

    validation_gate_passed = (
        metrics["macro_f1"] >= VALIDATION_GATE["macro_f1_min"]
        and group_metrics["group_balanced_error_rate"]
        <= VALIDATION_GATE["group_balanced_error_max"]
    )
    accuracy_met = metrics["accuracy"] >= TARGET_VALIDATION_ACCURACY

    print("computing validation bootstrap resamples...", flush=True)
    bootstrap = bootstrap_differences(
        y_val, components, baseline_predictions, predictions
    )
    bootstrap.insert(0, "stage", "validation")
    existing = pd.read_csv(BOOTSTRAP_DIFFS)
    pd.concat([existing, bootstrap], ignore_index=True).to_csv(BOOTSTRAP_DIFFS, index=False)

    rows = []
    for path, label, group, component, score, prediction, baseline_prediction, baseline_score in zip(
        paths,
        y_val,
        groups,
        components,
        scores,
        predictions,
        baseline_predictions,
        baseline_scores,
    ):
        rows.append(
            {
                "video_path": path,
                "source_group": group,
                "component_id": component,
                "true_label": label,
                "score": float(score),
                "prediction": prediction,
                "error": bool(prediction != label),
                "baseline_score": float(baseline_score),
                "baseline_prediction": baseline_prediction,
                "baseline_error": bool(baseline_prediction != label),
            }
        )
    pd.DataFrame(rows).to_csv(VALIDATION_PREDICTIONS, index=False)
    pd.DataFrame(
        {
            "video_path": paths,
            "true_label": y_val,
            "prediction": baseline_predictions,
            "score": baseline_scores,
        }
    ).to_csv(BASELINE_VALIDATION_PREDICTIONS, index=False)

    macro_f1_row = bootstrap[bootstrap["metric"] == "delta_macro_f1"].iloc[0]
    ci_not_below_zero = bool(macro_f1_row["ci_high"] > 0.0)
    confirmation_met = bool(validation_gate_passed and ci_not_below_zero)
    goal_met = bool(confirmation_met and accuracy_met)

    payload = {
        "created_utc": now(),
        "config_hash": CONFIG_HASH,
        "backbone": BACKBONE,
        "weights": WEIGHTS_NAME,
        "n_train_videos": int(len(y_train)),
        "n_validation_videos": int(len(y_val)),
        "n_validation_groups": int(len(set(groups.tolist()))),
        "metrics": {**metrics, **group_metrics},
        "baseline_reference": BASELINE_VALIDATION,
        "baseline_recomputed": {
            **baseline_metrics,
            "group_balanced_error_rate": baseline_group["group_balanced_error_rate"],
        },
        "delta": {
            "accuracy": metrics["accuracy"] - baseline_metrics["accuracy"],
            "macro_f1": metrics["macro_f1"] - baseline_metrics["macro_f1"],
            "group_balanced_error_rate": group_metrics["group_balanced_error_rate"]
            - baseline_group["group_balanced_error_rate"],
            "errors": metrics["n_errors"] - baseline_metrics["n_errors"],
        },
        "gate": {
            "passed": validation_gate_passed,
            "macro_f1_min": VALIDATION_GATE["macro_f1_min"],
            "group_balanced_error_max": VALIDATION_GATE["group_balanced_error_max"],
            "bootstrap_ci_not_entirely_below_zero": ci_not_below_zero,
            "confirmation_met": confirmation_met,
        },
        "goal": {
            "target_accuracy": TARGET_VALIDATION_ACCURACY,
            "accuracy": metrics["accuracy"],
            "accuracy_met": accuracy_met,
            "goal_met": goal_met,
        },
        "bootstrap": bootstrap.drop(columns=["stage"]).to_dict("records"),
    }
    write_json(VALIDATION_METRICS, payload)
    print(
        f"clean-validation: accuracy={metrics['accuracy']:.6f}, "
        f"macro_f1={metrics['macro_f1']:.6f}, "
        f"group_err={group_metrics['group_balanced_error_rate']:.6f}; "
        f"accuracy target {'MET' if accuracy_met else 'NOT MET'}; "
        f"confirmation {'MET' if confirmation_met else 'NOT MET'}",
        flush=True,
    )
    return goal_met


# ---------------------------------------------------------------------------
# report and integrity
# ---------------------------------------------------------------------------


def _markdown_metrics(pooled: dict) -> str:
    return (
        "| metric | value |\n"
        "| --- | --- |\n"
        f"| accuracy | {pooled['accuracy']:.6f} |\n"
        f"| balanced accuracy | {pooled['balanced_accuracy']:.6f} |\n"
        f"| macro F1 | {pooled['macro_f1']:.6f} |\n"
        f"| group-balanced error | {pooled['group_balanced_error_rate']:.6f} |\n"
        f"| false positives | {pooled['false_positive']} |\n"
        f"| false negatives | {pooled['false_negative']} |\n"
        f"| errors | {pooled['n_errors']} |\n"
    )


def stage_report(integrity: dict, elapsed_total: float) -> None:
    if REPORT.is_file():
        print("report.md already exists; skipping report generation", flush=True)
        return
    oof = json.loads(OOF_METRICS.read_text(encoding="utf-8"))
    bootstrap = pd.read_csv(BOOTSTRAP_DIFFS)
    lines = [
        "# Backbone feature comparison: frozen ResNet-50 vs frozen ResNet-18",
        "",
        f"- Generated: {now()}",
        f"- Protocol: `experiments/backbone_feature_comparison/protocol.md` "
        f"(SHA256 `170f6caf6a01cbe038884ea599af5521291f58247ad93b763885e305ea2c51ba`)",
        f"- Backbone: `{BACKBONE}` `{WEIGHTS_NAME}` (frozen)",
        f"- Feature: mean+std over the exact eight stored frame indices, {OUTPUT_DIM}-d",
        f"- Classifier: `StandardScaler` + `LinearSVC(C=0.0001)`, threshold 0.0",
        f"- Total runtime: {elapsed_total/60:.1f} min",
        "",
        "## Corrected training-only OOF",
        "",
        f"{oof['n_videos']} videos across {oof['n_components']} components and "
        f"{oof['n_folds']} group-aware folds.",
        "",
        _markdown_metrics(oof["pooled"]),
        "### Per-fold",
        "",
        "| fold | train | test | macro F1 | accuracy | group error | FP | FN |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fold in oof["fold_metrics"]:
        lines.append(
            f"| {fold['fold']} | {fold['n_train_videos']} | {fold['n_test_videos']} | "
            f"{fold['macro_f1']:.6f} | {fold['accuracy']:.6f} | "
            f"{fold['group_balanced_error_rate']:.6f} | "
            f"{fold['false_positive']} | {fold['false_negative']} |"
        )
    gate = oof["gate"]
    lines.extend(
        [
            "",
            "### OOF gate",
            "",
            f"- macro F1 {gate['macro_f1']:.6f} vs required "
            f">= {gate['macro_f1_min']:.6f} (baseline {gate['macro_f1_baseline']:.6f})",
            f"- group-balanced error {gate['group_balanced_error_rate']:.6f} vs required "
            f"<= {gate['group_balanced_error_max']:.6f} "
            f"(baseline {gate['group_balanced_error_baseline']:.6f})",
            f"- result: **{'PASS' if gate['passed'] else 'FAIL'}**",
            "",
            "### Paired component-clustered bootstrap (OOF)",
            "",
            "| metric | mean delta | 95% CI low | 95% CI high |",
            "| --- | --- | --- | --- |",
        ]
    )
    for metric, group in bootstrap[bootstrap["stage"] == "oof"].groupby("metric", sort=False):
        row = group.iloc[0]
        lines.append(
            f"| {metric} | {row['mean']:+.6f} | {row['ci_low']:+.6f} | "
            f"{row['ci_high']:+.6f} |"
        )

    lines.append("")
    if not gate["passed"]:
        lines.extend(
            [
                "## Clean validation",
                "",
                "Not evaluated. The pre-registered OOF gate failed, so the protocol "
                "forbids extracting or scoring clean-validation features.",
                "",
                "## Conclusion",
                "",
                "Frozen ResNet-50 features did **not** clear the pre-registered OOF "
                "gate. The ResNet-18 baseline remains the preferred backbone, and the "
                "test split was not used.",
            ]
        )
    else:
        validation = json.loads(VALIDATION_METRICS.read_text(encoding="utf-8"))
        lines.extend(
            [
                "## Clean validation confirmation",
                "",
                f"{validation['n_validation_videos']} videos across "
                f"{validation['n_validation_groups']} groups. Model fit on all 562 "
                "corrected training videos.",
                "",
                _markdown_metrics(validation["metrics"]),
                f"- Baseline accuracy {validation['baseline_recomputed']['accuracy']:.6f}, "
                f"macro F1 {validation['baseline_recomputed']['macro_f1']:.6f}",
                f"- Delta accuracy {validation['delta']['accuracy']:+.6f}, "
                f"delta macro F1 {validation['delta']['macro_f1']:+.6f}, "
                f"delta group error {validation['delta']['group_balanced_error_rate']:+.6f}",
                "",
                "| requirement | result |",
                "| --- | --- |",
                f"| macro F1 >= {validation['gate']['macro_f1_min']:.6f} | "
                f"{'PASS' if validation['gate']['passed'] else 'FAIL'} |",
                f"| group error <= {validation['gate']['group_balanced_error_max']:.6f} | "
                f"{'PASS' if validation['gate']['passed'] else 'FAIL'} |",
                f"| bootstrap 95% CI not entirely below zero | "
                f"{'PASS' if validation['gate']['bootstrap_ci_not_entirely_below_zero'] else 'FAIL'} |",
                f"| accuracy >= {TARGET_VALIDATION_ACCURACY:.2f} (user goal) | "
                f"{'PASS' if validation['goal']['accuracy_met'] else 'FAIL'} |",
                "",
                "### Paired component-clustered bootstrap (validation)",
                "",
                "| metric | mean delta | 95% CI low | 95% CI high |",
                "| --- | --- | --- | --- |",
            ]
        )
        for metric, group in bootstrap[
            bootstrap["stage"] == "validation"
        ].groupby("metric", sort=False):
            row = group.iloc[0]
            lines.append(
                f"| {metric} | {row['mean']:+.6f} | {row['ci_low']:+.6f} | "
                f"{row['ci_high']:+.6f} |"
            )
        lines.extend(
            [
                "",
                "## Conclusion",
                "",
                (
                    "Frozen ResNet-50 features passed the OOF gate and reached the "
                    "80% clean-validation accuracy goal."
                    if validation["goal"]["goal_met"]
                    else "Frozen ResNet-50 features passed the OOF gate but did not "
                    "meet the 80% clean-validation accuracy goal (or the confirmation "
                    "requirements)."
                ),
                "",
                "The locked test split was not selected, read, extracted, predicted, "
                "or scored.",
            ]
        )

    lines.extend(
        [
            "",
            "## Integrity",
            "",
            f"- Protected artifacts unchanged: "
            f"{'yes' if integrity['protected_unchanged'] else 'NO'}",
            f"- Test rows selected/read/extracted/predicted/scored: 0/0/0/0/0",
            f"- Cache files written: {integrity['n_cache_files']}",
            f"- Finite features: {'yes' if integrity['finite'] else 'NO'}",
            "",
            "## Limitations",
            "",
            "- ResNet-50 is still a frozen ImageNet backbone and may not remove "
            "source/scene identity.",
            "- The clean validation subset is a restricted confirmation set, not a "
            "new independent test set.",
            "- Source groups are filename-derived proxies and the dataset is small.",
            "- The locked test result was not re-evaluated.",
            "",
        ]
    )
    write_text(REPORT, "\n".join(lines) + "\n")


def build_integrity(before: dict, after: dict, extraction_start: float) -> dict:
    cache_files = sorted(CACHE_DIR.glob("*.npz")) if CACHE_DIR.is_dir() else []
    finite = True
    dims_ok = True
    for cache in cache_files:
        with np.load(cache, allow_pickle=False) as data:
            feature = np.asarray(data["feature"], dtype=np.float32)
        if not np.isfinite(feature).all():
            finite = False
        if feature.shape != (OUTPUT_DIM,):
            dims_ok = False
    changed = {
        relative: {"before": before.get(relative), "after": after.get(relative)}
        for relative in PROTECTED_ARTIFACTS
        if before.get(relative) != after.get(relative)
    }
    payload = {
        "created_utc": now(),
        "protected_before": before,
        "protected_after": after,
        "protected_unchanged": not changed,
        "protected_changes": changed,
        "n_cache_files": len(cache_files),
        "finite": finite,
        "dimensions_ok": dims_ok,
        "output_dim": OUTPUT_DIM,
        "test_rows_selected": 0,
        "test_rows_read": 0,
        "test_videos_opened": 0,
        "test_features_extracted": 0,
        "test_predictions_read": 0,
        "test_metrics_read": 0,
        "test_error_tables_read": 0,
        "extraction_seconds": time.perf_counter() - extraction_start,
        "config_hash": CONFIG_HASH,
    }
    write_json(INTEGRITY_CHECKS, payload)
    if changed:
        raise RuntimeError(f"Protected artifacts changed: {sorted(changed)}")
    if not finite or not dims_ok:
        raise RuntimeError("Feature validation failed")
    return payload


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "extract-train", "oof", "extract-validation", "validation", "report"],
    )
    args = parser.parse_args()

    start = time.perf_counter()
    before = snapshot_protected()

    if args.stage in ("all", "extract-train"):
        stage_extract_train()
    if args.stage in ("all", "oof"):
        gate_passed = stage_oof()
        if not gate_passed:
            integrity = build_integrity(before, snapshot_protected(), start)
            stage_report(integrity, time.perf_counter() - start)
            print(
                "OOF gate failed. Per protocol, clean validation and test were not used.",
                flush=True,
            )
            return 0
    if args.stage in ("all", "extract-validation"):
        stage_extract_validation()
    if args.stage in ("all", "validation"):
        stage_validation()
    if args.stage in ("all", "report"):
        integrity = build_integrity(before, snapshot_protected(), start)
        stage_report(integrity, time.perf_counter() - start)

    print(f"done in {(time.perf_counter() - start)/60:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
