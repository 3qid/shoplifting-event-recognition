"""Phase 3: sample frames and extract cached ResNet-18 video features.

Design:
- 8 evenly spaced frames per video.
- torchvision ResNet-18 with IMAGENET1K_V1 weights, fc replaced by Identity.
- Official evaluation preprocessing: resize 256, center crop 224, RGB,
  ImageNet mean/std normalisation.
- Each video becomes mean(features) concatenated with std(features): 1024-d.
- One compressed .npz cache file per video, validated before reuse.

The test split is included in feature extraction so that it is ready for the
final evaluation, but no test label or test performance is used for any choice
in this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_CACHE_VERSION,
    FEATURE_DIM,
    FEATURE_FAILURES_CSV,
    FEATURE_INDEX_CSV,
    FEATURE_MODEL,
    FEATURE_REPORT_MD,
    FEATURE_WEIGHTS,
    FEATURES_DIR,
    FEATURES_MANIFEST,
    FEATURES_NPZ,
    FRAME_SIZE,
    FRAMES_PER_VIDEO,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABELS_CSV,
    PROCESSED_DIR,
    REPORTS_DIR,
    RESIZE_SIZE,
    SPLITS_JSON,
    SPLIT_NAMES,
    relative_posix,
)

CACHE_SCHEMA_VERSION = 1


class ExtractionError(RuntimeError):
    """Raised when a video cannot be decoded or featurised."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _base_version(name: str) -> str:
    """Return the public package version without a local CUDA build suffix."""
    return metadata.version(name).split("+", 1)[0]


def extraction_config() -> dict:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_version": FEATURE_CACHE_VERSION,
        "model": FEATURE_MODEL,
        "weights": FEATURE_WEIGHTS,
        "frames_per_video": FRAMES_PER_VIDEO,
        "frame_size": FRAME_SIZE,
        "resize_size": RESIZE_SIZE,
        "frame_sampling": "evenly spaced over decoded frame count",
        "color_order": "RGB",
        "normalisation_mean": list(IMAGENET_MEAN),
        "normalisation_std": list(IMAGENET_STD),
        "pooling": "mean + standard deviation",
        "feature_dim": FEATURE_DIM,
        "torch_version": _base_version("torch"),
        "torchvision_version": _base_version("torchvision"),
    }


def config_hash(config: dict) -> str:
    return sha256_text(json.dumps(config, sort_keys=True))


def load_manifests() -> tuple[pd.DataFrame, dict, dict[str, str]]:
    """Load and cross-check labels.csv and splits.json without changing them."""
    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"Missing labels file: {LABELS_CSV}")
    if not SPLITS_JSON.exists():
        raise FileNotFoundError(
            f"Missing split manifest: {SPLITS_JSON}\nRun: python src/split.py"
        )

    labels = pd.read_csv(LABELS_CSV)
    required = {
        "video_path",
        "label",
        "label_source",
        "source_group",
        "readable",
        "sample_hash",
        "size_bytes",
        "frame_count",
        "fps",
        "width",
        "height",
    }
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(
            f"labels.csv is missing columns {sorted(missing)}. "
            "Re-run: python src/inspect_dataset.py"
        )

    split_manifest = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    if not split_manifest.get("test_set", {}).get("locked"):
        raise ValueError("Refusing to continue: the test set is not marked locked")

    labels_sha = hashlib.sha256(LABELS_CSV.read_bytes()).hexdigest()
    expected_sha = split_manifest.get("dataset", {}).get("labels_sha256")
    if labels_sha != expected_sha:
        raise ValueError(
            "labels.csv does not match the split manifest. "
            "Do not regenerate the split unless the data genuinely changed."
        )

    split_map: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        if split_name not in split_manifest["splits"]:
            raise ValueError(f"Split manifest is missing '{split_name}'")
        for video in split_manifest["splits"][split_name]["videos"]:
            if video in split_map:
                raise ValueError(f"Video appears in more than one split: {video}")
            split_map[video] = split_name

    readable = labels[labels["readable"]].copy()
    if set(readable["video_path"]) != set(split_map):
        missing_from_split = sorted(set(readable["video_path"]) - set(split_map))
        missing_from_labels = sorted(set(split_map) - set(readable["video_path"]))
        raise ValueError(
            "Readable videos and split manifest do not match. "
            f"Missing from split: {missing_from_split[:5]}; "
            f"missing from labels: {missing_from_labels[:5]}"
        )

    unknown = set(readable["label"]) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unexpected labels: {sorted(unknown)}")

    labels = labels.merge(
        pd.DataFrame({"video_path": list(split_map), "split": list(split_map.values())}),
        on="video_path",
        how="left",
        validate="one_to_one",
    )
    labels = labels.sort_values("video_path").reset_index(drop=True)
    return labels, split_manifest, split_map


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(
                RESIZE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.CenterCrop(FRAME_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_extractor(device: torch.device) -> tuple[nn.Module, transforms.Compose, dict]:
    weights = ResNet18_Weights[FEATURE_WEIGHTS]
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()

    probe = torch.zeros(1, 3, FRAME_SIZE, FRAME_SIZE, device=device)
    with torch.inference_mode():
        output = model(probe)
    if tuple(output.shape) != (1, 512):
        raise RuntimeError(f"Unexpected ResNet-18 feature shape: {tuple(output.shape)}")

    info = {
        "weights_enum": weights.name,
        "weights_url": weights.url,
        "feature_layer": "global average pool after layer4 (fc replaced with Identity)",
        "raw_feature_dim": 512,
        "official_transforms": str(weights.transforms()),
        "probe_shape": list(output.shape),
        "device": str(device),
    }
    return model, build_transform(), info


def evenly_spaced_indices(frame_count: int, n_frames: int) -> list[int]:
    if frame_count <= 0:
        raise ExtractionError("Video reports zero frames")
    if n_frames <= 0:
        raise ExtractionError("n_frames must be positive")
    count = min(n_frames, frame_count)
    indices = np.linspace(0, frame_count - 1, num=count).round().astype(int)
    indices = np.unique(np.clip(indices, 0, frame_count - 1))
    return [int(i) for i in indices]


def read_frame_at(capture: cv2.VideoCapture, index: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if ok and frame is not None:
        return frame

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    last = None
    for _ in range(index + 1):
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        last = frame
    return last


def count_frames_sequentially(capture: cv2.VideoCapture) -> int:
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return count


def _extract_video_frame_tensor(
    video_path: Path | str,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    n_frames: int = FRAMES_PER_VIDEO,
) -> tuple[torch.Tensor, dict]:
    path = Path(video_path)
    if not path.is_file():
        raise ExtractionError(f"Video file does not exist: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ExtractionError("OpenCV could not open the video")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if frame_count <= 0:
            frame_count = count_frames_sequentially(capture)
        if frame_count <= 0:
            raise ExtractionError("Video contains no decodable frames")

        indices = evenly_spaced_indices(frame_count, n_frames)
        frames = []
        for index in indices:
            frame = read_frame_at(capture, index)
            if frame is None:
                raise ExtractionError(
                    f"Could not decode frame {index} of {frame_count}"
                )
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(transform(Image.fromarray(rgb)))

        if not frames:
            raise ExtractionError("No frames were sampled")

        batch = torch.stack(frames).to(device)
        with torch.inference_mode():
            frame_features = model(batch)

        if frame_features.ndim != 2 or frame_features.shape[1] != 512:
            raise ExtractionError(
                f"Unexpected frame-feature shape: {tuple(frame_features.shape)}"
            )
        if frame_features.shape[0] != len(indices):
            raise ExtractionError("Frame-feature count does not match sampled frames")

        metadata = {
            "frame_count": int(frame_count),
            "frames_used": int(len(indices)),
            "frame_indices": indices,
            "fps": fps,
            "width": width,
            "height": height,
        }
        return frame_features, metadata
    finally:
        capture.release()


def extract_video_frame_features(
    video_path: Path | str,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    n_frames: int = FRAMES_PER_VIDEO,
) -> tuple[np.ndarray, dict]:
    """Return unpooled frame-level ResNet features, shape (frames_used, 512)."""
    frame_features, metadata = _extract_video_frame_tensor(
        video_path, model, transform, device, n_frames=n_frames
    )
    array = frame_features.detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(array).all():
        raise ExtractionError("Frame features contain non-finite values")
    return array, metadata


def extract_video_features(
    video_path: Path | str,
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    n_frames: int = FRAMES_PER_VIDEO,
) -> tuple[np.ndarray, dict]:
    frame_features, metadata = _extract_video_frame_tensor(
        video_path, model, transform, device, n_frames=n_frames
    )

    feature = torch.cat(
        [
            frame_features.mean(dim=0),
            frame_features.std(dim=0, unbiased=False),
        ]
    )
    array = feature.detach().cpu().numpy().astype(np.float32)
    if array.shape != (FEATURE_DIM,):
        raise ExtractionError(f"Unexpected pooled feature shape: {array.shape}")
    if not np.isfinite(array).all():
        raise ExtractionError("Pooled feature contains non-finite values")
    return array, metadata


def cache_key(
    video_path: str, sample_hash: str, size_bytes: int, extraction_hash: str
) -> str:
    payload = f"{video_path}|{sample_hash}|{int(size_bytes)}|{extraction_hash}"
    return sha256_text(payload)


def cache_file(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.npz"


def save_cached_feature(
    cache_path: Path,
    feature: np.ndarray,
    row: pd.Series,
    extraction_hash: str,
    metadata: dict,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            feature=np.asarray(feature, dtype=np.float32),
            video_path=np.array(str(row["video_path"])),
            label=np.array(str(row["label"])),
            split=np.array(str(row["split"])),
            source_group=np.array(str(row["source_group"])),
            config_hash=np.array(extraction_hash),
            sample_hash=np.array(str(row["sample_hash"])),
            size_bytes=np.int64(row["size_bytes"]),
            frame_count=np.int64(metadata["frame_count"]),
            frames_used=np.int32(metadata["frames_used"]),
            frame_indices=np.asarray(metadata["frame_indices"], dtype=np.int32),
            fps=np.float32(metadata["fps"]),
            width=np.int32(metadata["width"]),
            height=np.int32(metadata["height"]),
        )
    temporary.replace(cache_path)


def _scalar(data, key: str):
    value = data[key]
    if getattr(value, "shape", None) == ():
        return value.item()
    return value


def load_cached_feature(
    cache_path: Path,
    expected: dict,
    feature_dim: int = FEATURE_DIM,
) -> tuple[np.ndarray | None, dict | None, str | None]:
    """Return (feature, metadata, None) or (None, None, reason)."""
    if not cache_path.exists():
        return None, None, "cache file missing"

    try:
        with np.load(cache_path, allow_pickle=False) as data:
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
            }
            missing = required - set(data.files)
            if missing:
                return None, None, f"cache missing fields: {sorted(missing)}"

            feature = np.asarray(data["feature"], dtype=np.float32)
            if feature.shape != (feature_dim,):
                return None, None, f"bad feature shape: {feature.shape}"
            if not np.isfinite(feature).all():
                return None, None, "feature contains non-finite values"

            for key, expected_value in expected.items():
                actual = _scalar(data, key)
                if isinstance(expected_value, int):
                    actual = int(actual)
                elif isinstance(expected_value, str):
                    actual = str(actual)
                if actual != expected_value:
                    return None, None, (
                        f"{key} mismatch: cache={actual!r}, expected={expected_value!r}"
                    )

            metadata = {
                "frame_count": int(_scalar(data, "frame_count")),
                "frames_used": int(_scalar(data, "frames_used")),
                "frame_indices": np.asarray(data["frame_indices"]).astype(int).tolist(),
                "fps": float(_scalar(data, "fps")),
                "width": int(_scalar(data, "width")),
                "height": int(_scalar(data, "height")),
            }
            return feature, metadata, None
    except Exception as exc:  # noqa: BLE001 - invalid cache must be reported
        return None, None, f"could not read cache: {type(exc).__name__}: {exc}"


def process_all(
    labels: pd.DataFrame,
    extraction_hash: str,
    cache_dir: Path,
    force: bool,
    device: torch.device,
) -> tuple[list[dict], list[dict], dict[str, np.ndarray], Counter, dict | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    records: list[dict] = []
    failures: list[dict] = []
    features: dict[str, np.ndarray] = {}
    model = None
    transform = None
    model_info = None

    total = len(labels)
    for index, (_, row) in enumerate(labels.iterrows(), start=1):
        rel = str(row["video_path"])
        stats["total"] += 1

        if not bool(row["readable"]):
            reason = "labels.csv marks this video as unreadable"
            stats["failed"] += 1
            failures.append(
                {
                    "video_path": rel,
                    "label": str(row["label"]),
                    "split": str(row["split"]),
                    "error": reason,
                }
            )
            records.append(
                {
                    "video_path": rel,
                    "label": str(row["label"]),
                    "split": str(row["split"]),
                    "source_group": str(row["source_group"]),
                    "cache_file": "",
                    "status": "failed",
                    "frame_count": row.get("frame_count"),
                    "frames_used": 0,
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "error": reason,
                }
            )
            continue

        key = cache_key(
            rel, str(row["sample_hash"]), int(row["size_bytes"]), extraction_hash
        )
        cache_path = cache_file(cache_dir, key)
        expected = {
            "video_path": rel,
            "label": str(row["label"]),
            "split": str(row["split"]),
            "source_group": str(row["source_group"]),
            "config_hash": extraction_hash,
            "sample_hash": str(row["sample_hash"]),
            "size_bytes": int(row["size_bytes"]),
        }

        feature = None
        metadata = None
        status = ""
        error = ""
        invalid_reason = ""

        if not force:
            feature, metadata, invalid_reason = load_cached_feature(
                cache_path, expected
            )
            if feature is not None:
                stats["cache_hits"] += 1
                status = "cache_hit"
            elif cache_path.exists():
                stats["cache_invalid"] += 1
                status = "recomputed"
            else:
                stats["cache_misses"] += 1
                status = "extracted"

        if feature is None:
            if model is None:
                print("Loading ResNet-18 pretrained weights...", flush=True)
                model, transform, model_info = load_extractor(device)

            try:
                feature, metadata = extract_video_features(
                    PROJECT_ROOT / rel, model, transform, device
                )
                stats["extracted"] += 1
                if status == "recomputed":
                    stats["recomputed_after_invalid_cache"] += 1
                status = status or "extracted"
            except Exception as exc:  # noqa: BLE001 - report, never skip silently
                error = f"{type(exc).__name__}: {exc}"
                stats["failed"] += 1
                failures.append(
                    {
                        "video_path": rel,
                        "label": str(row["label"]),
                        "split": str(row["split"]),
                        "error": error,
                    }
                )
                records.append(
                    {
                        "video_path": rel,
                        "label": str(row["label"]),
                        "split": str(row["split"]),
                        "source_group": str(row["source_group"]),
                        "cache_file": cache_path.name,
                        "status": "failed",
                        "frame_count": row.get("frame_count"),
                        "frames_used": 0,
                        "width": row.get("width"),
                        "height": row.get("height"),
                        "error": error,
                    }
                )
                continue

            save_cached_feature(
                cache_path, feature, row, extraction_hash, metadata
            )
            stats["cache_written"] += 1

        features[rel] = feature
        records.append(
            {
                "video_path": rel,
                "label": str(row["label"]),
                "split": str(row["split"]),
                "source_group": str(row["source_group"]),
                "cache_file": cache_path.name,
                "status": status,
                "frame_count": metadata["frame_count"],
                "frames_used": metadata["frames_used"],
                "width": metadata["width"],
                "height": metadata["height"],
                "error": error or invalid_reason,
            }
        )

        if index % 25 == 0 or index == total:
            print(
                f"  processed {index}/{total} "
                f"(hits={stats['cache_hits']}, extracted={stats['extracted']}, "
                f"failed={stats['failed']})",
                flush=True,
            )

    return records, failures, features, stats, model_info


def build_combined_features(
    labels: pd.DataFrame,
    features: dict[str, np.ndarray],
    extraction_hash: str,
) -> dict:
    ordered = labels[labels["video_path"].isin(features)].copy()
    ordered = ordered.sort_values("video_path").reset_index(drop=True)
    if len(ordered) != len(features):
        raise RuntimeError("Mismatch between successful features and labels")

    matrix = np.stack(
        [features[path] for path in ordered["video_path"]], axis=0
    ).astype(np.float32)

    if matrix.shape[1] != FEATURE_DIM:
        raise RuntimeError(f"Expected {FEATURE_DIM} features, got {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("Combined feature matrix contains non-finite values")

    paths = ordered["video_path"].to_numpy(dtype=str)
    labels_array = ordered["label"].to_numpy(dtype=str)
    splits_array = ordered["split"].to_numpy(dtype=str)
    groups_array = ordered["source_group"].to_numpy(dtype=str)

    if len(set(paths)) != len(paths):
        raise RuntimeError("Duplicate video paths in combined features")

    np.savez_compressed(
        FEATURES_NPZ,
        X=matrix,
        y=labels_array,
        video_paths=paths,
        splits=splits_array,
        groups=groups_array,
        config_hash=np.array(extraction_hash),
        feature_dim=np.int32(FEATURE_DIM),
    )

    return {
        "n_features": int(matrix.shape[0]),
        "feature_dim": int(matrix.shape[1]),
        "dtype": str(matrix.dtype),
        "all_finite": bool(np.isfinite(matrix).all()),
        "labels": {c: int((labels_array == c).sum()) for c in CLASS_NAMES},
        "splits": dict(Counter(splits_array.tolist())),
        "output": relative_posix(FEATURES_NPZ),
    }


def write_failures(failures: list[dict]) -> None:
    frame = pd.DataFrame(failures)
    if frame.empty:
        frame = pd.DataFrame(columns=["video_path", "label", "split", "error"])
    frame.to_csv(FEATURE_FAILURES_CSV, index=False, lineterminator="\n")


def write_index(records: list[dict]) -> None:
    frame = pd.DataFrame(records).sort_values("video_path").reset_index(drop=True)
    frame.to_csv(FEATURE_INDEX_CSV, index=False, lineterminator="\n")


def write_report(manifest: dict) -> None:
    dataset = manifest["dataset"]
    cache = manifest["cache"]
    validation = manifest["feature_validation"]
    config = manifest["extraction_config"]

    lines = [
        "# Feature Extraction Report",
        "",
        f"Generated: `{manifest['created_utc']}`",
        f"Elapsed: **{manifest['elapsed_seconds']:.1f} seconds**",
        "",
        "## Extraction setup",
        "",
        f"- Model: `{config['model']}` with `{config['weights']}` pretrained weights",
        f"- Frames per video: **{config['frames_per_video']}**, evenly spaced",
        f"- Preprocessing: Resize({config['resize_size']}), CenterCrop({config['frame_size']}), "
        "RGB, ImageNet mean/std",
        f"- Pooling: **{config['pooling']}**",
        f"- Feature dimension: **{config['feature_dim']}**",
        f"- Device: `{manifest['device']}`",
        f"- Config hash: `{manifest['config_hash']}`",
        "",
        "## Results",
        "",
        f"- Expected videos: **{dataset['n_expected']}**",
        f"- Successfully featurised: **{dataset['n_successful']}**",
        f"- Failed: **{dataset['n_failed']}**",
        "",
        "| Split | Videos with features | Normal | Shoplifting |",
        "|---|---:|---:|---:|",
    ]
    for split_name in SPLIT_NAMES:
        info = dataset["per_split"][split_name]
        lines.append(
            f"| {split_name} | {info['videos']} | {info['class_counts']['Normal']} | "
            f"{info['class_counts']['Shoplifting']} |"
        )

    lines += [
        "",
        "## Cache statistics",
        "",
        "| Measure | Count |",
        "|---|---:|",
        f"| Cache hits | {cache['hits']} |",
        f"| Cache misses | {cache['misses']} |",
        f"| Invalid cache entries recomputed | {cache['invalid']} |",
        f"| Features extracted | {cache['extracted']} |",
        f"| Cache files written | {cache['cache_written']} |",
        f"| Failures | {cache['failed']} |",
        "",
        f"- Cache directory: `{cache['directory']}`",
        f"- Cache schema: `{config['cache_schema_version']}`",
        "",
        "## Feature validation",
        "",
        f"- Combined matrix shape: **{validation['shape']}**",
        f"- dtype: `{validation['dtype']}`",
        f"- All values finite: **{validation['all_finite']}**",
        f"- Every path unique and associated with one label/split: "
        f"**{validation['paths_unique']}**",
        "",
    ]

    if manifest["failures"]:
        lines += ["## Failed extractions", ""]
        for failure in manifest["failures"]:
            lines.append(
                f"- `{failure['video_path']}` ({failure['split']}) — {failure['error']}"
            )
    else:
        lines += ["## Failed extractions", "", "No extraction failures.", ""]

    lines += [
        "## Test-set policy",
        "",
        "Features for the locked test split were extracted so that the cache is ready, "
        "but **no test label or test performance was used** to choose the extractor, "
        "preprocessing, features, or any hyperparameter. The test split remains locked.",
        "",
        "## Warnings and limitations",
        "",
    ]
    for warning in manifest["warnings"]:
        lines.append(f"- {warning}")
    lines += [
        "",
        "## Outputs",
        "",
        f"- Combined features: `{relative_posix(FEATURES_NPZ)}`",
        f"- Feature manifest: `{relative_posix(FEATURES_MANIFEST)}`",
        f"- Per-video index: `{relative_posix(FEATURE_INDEX_CSV)}`",
        f"- Failure log: `{relative_posix(FEATURE_FAILURES_CSV)}`",
        "",
        "Original videos were opened read-only and were not modified.",
        "",
    ]
    FEATURE_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract cached ResNet-18 features for all videos."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore valid cache entries and recompute every video.",
    )
    args = parser.parse_args()

    start = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    labels, split_manifest, _ = load_manifests()
    config = extraction_config()
    extraction_hash = config_hash(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    print(f"Videos to process: {len(labels)}")
    print(f"Device: {device}")
    print(f"Extraction config hash: {extraction_hash[:16]}...")
    if args.force:
        print("Force mode: valid cache entries will be recomputed.")

    records, failures, features, stats, model_info = process_all(
        labels, extraction_hash, FEATURES_DIR, args.force, device
    )

    combined = build_combined_features(labels, features, extraction_hash)
    write_failures(failures)
    write_index(records)

    successful = labels[labels["video_path"].isin(features)]
    per_split = {}
    for split_name in SPLIT_NAMES:
        subset = successful[successful["split"] == split_name]
        counts = Counter(subset["label"].tolist())
        per_split[split_name] = {
            "videos": int(len(subset)),
            "class_counts": {c: int(counts[c]) for c in CLASS_NAMES},
        }

    weights = ResNet18_Weights[FEATURE_WEIGHTS]
    verified_model_info = {
        "weights_enum": weights.name,
        "weights_url": weights.url,
        "raw_feature_dim": 512,
        "feature_layer": "global average pool after layer4 (fc replaced with Identity)",
        "official_transforms": str(weights.transforms()),
        "loaded_this_run": model_info is not None,
    }
    if model_info is not None:
        verified_model_info.update(model_info)

    paths = successful["video_path"].tolist()
    warnings = [
        "Validation and test features are cached for later use; no test performance was computed.",
        "Features are frame-based aggregates and do not explicitly model motion or time order.",
        "Labels are the source-folder video-level labels, not independently verified annotations.",
    ]
    if model_info is None:
        warnings.append(
            "All features came from a valid cache, so pretrained weights were not reloaded."
        )
    if failures:
        warnings.append(
            f"{len(failures)} videos failed extraction. See the failure log before training."
        )

    manifest = {
        "phase": 3,
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.time() - start, 2),
        "extraction_config": config,
        "config_hash": extraction_hash,
        "model_info": verified_model_info,
        "device": str(device),
        "dataset": {
            "labels_csv": "data/annotations/labels.csv",
            "splits_json": "data/processed/splits.json",
            "labels_sha256": split_manifest["dataset"]["labels_sha256"],
            "n_expected": int(len(labels)),
            "n_successful": int(len(successful)),
            "n_failed": int(len(failures)),
            "per_split": per_split,
        },
        "cache": {
            "directory": relative_posix(FEATURES_DIR),
            "hits": int(stats["cache_hits"]),
            "misses": int(stats["cache_misses"]),
            "invalid": int(stats["cache_invalid"]),
            "extracted": int(stats["extracted"]),
            "cache_written": int(stats["cache_written"]),
            "failed": int(stats["failed"]),
        },
        "feature_validation": {
            "shape": [combined["n_features"], combined["feature_dim"]],
            "dtype": combined["dtype"],
            "all_finite": combined["all_finite"],
            "feature_dim": int(combined["feature_dim"]),
            "paths_unique": bool(len(paths) == len(set(paths))),
            "labels": combined["labels"],
            "splits": combined["splits"],
        },
        "failures": failures,
        "warnings": warnings,
        "test_set_locked": True,
        "outputs": {
            "features_npz": relative_posix(FEATURES_NPZ),
            "features_manifest": relative_posix(FEATURES_MANIFEST),
            "features_index_csv": relative_posix(FEATURE_INDEX_CSV),
            "failures_csv": relative_posix(FEATURE_FAILURES_CSV),
            "report_md": relative_posix(FEATURE_REPORT_MD),
        },
    }
    FEATURES_MANIFEST.write_text(
        json.dumps(json_safe(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(manifest)

    print("")
    print("Feature extraction complete")
    print(f"  Expected videos      : {manifest['dataset']['n_expected']}")
    print(f"  Successfully cached  : {manifest['dataset']['n_successful']}")
    print(f"  Failed               : {manifest['dataset']['n_failed']}")
    print(f"  Cache hits/misses    : {stats['cache_hits']}/{stats['cache_misses']}")
    print(f"  Invalid cache entries: {stats['cache_invalid']}")
    print(f"  Combined matrix      : {combined['n_features']} x {combined['feature_dim']}")
    print(f"  All finite           : {combined['all_finite']}")
    print(f"  Features file        : {FEATURES_NPZ}")
    print(f"  Manifest             : {FEATURES_MANIFEST}")
    print(f"  Report               : {FEATURE_REPORT_MD}")

    if failures:
        print("")
        print(
            f"WARNING: {len(failures)} videos failed. See {FEATURE_FAILURES_CSV}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
