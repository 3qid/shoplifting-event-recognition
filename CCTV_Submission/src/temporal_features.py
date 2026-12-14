"""Phase 9: extract unpooled per-frame ResNet-18 features.

Each video is represented by a sequence of frame embeddings with shape
``(frames_used, 512)`` instead of a single mean/std pooled vector. Sequences are
sampled evenly across the decoded video and cached individually. The combined
artifact pads every sequence to a fixed number of frames and stores the true
length plus a boolean frame mask.

Run with::

    python -m src.temporal_features --splits train,validation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocess as pp  # noqa: E402
from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_MODEL,
    FEATURE_WEIGHTS,
    FRAME_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RESIZE_SIZE,
    SPLIT_NAMES,
    TEMPORAL_CACHE_DIR,
    TEMPORAL_CACHE_SCHEMA_VERSION,
    TEMPORAL_FAILURES_CSV,
    TEMPORAL_FEATURE_CACHE_VERSION,
    TEMPORAL_FEATURE_REPORT_MD,
    TEMPORAL_FEATURES_NPZ,
    TEMPORAL_FRAME_DIM,
    TEMPORAL_FRAMES_PER_VIDEO,
    TEMPORAL_INDEX_CSV,
    TEMPORAL_MANIFEST,
    TEMPORAL_MAX_FRAMES,
    TEMPORAL_MIN_FRAMES,
    relative_posix,
)

REQUIRED_CACHE_FIELDS = {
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
    "frames_per_video",
    "frame_indices",
    "fps",
    "width",
    "height",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def extraction_config(n_frames: int) -> dict:
    return {
        "cache_schema_version": TEMPORAL_CACHE_SCHEMA_VERSION,
        "cache_version": TEMPORAL_FEATURE_CACHE_VERSION,
        "model": FEATURE_MODEL,
        "weights": FEATURE_WEIGHTS,
        "frames_per_video": int(n_frames),
        "frame_size": FRAME_SIZE,
        "resize_size": RESIZE_SIZE,
        "frame_sampling": "evenly spaced over decoded frame count",
        "color_order": "RGB",
        "normalisation_mean": list(IMAGENET_MEAN),
        "normalisation_std": list(IMAGENET_STD),
        "pooling": "none (per-frame sequence)",
        "frame_dim": TEMPORAL_FRAME_DIM,
        "torch_version": metadata.version("torch"),
        "torchvision_version": metadata.version("torchvision"),
    }


def save_cached_frames(
    cache_path: Path,
    frames: np.ndarray,
    row: pd.Series,
    extraction_hash: str,
    metadata: dict,
    frames_per_video: int,
) -> None:
    array = np.asarray(frames, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != TEMPORAL_FRAME_DIM:
        raise ValueError(f"Unexpected frame-feature shape: {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Frame features contain non-finite values")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            feature=array,
            video_path=np.array(str(row["video_path"])),
            label=np.array(str(row["label"])),
            split=np.array(str(row["split"])),
            source_group=np.array(str(row["source_group"])),
            config_hash=np.array(extraction_hash),
            sample_hash=np.array(str(row["sample_hash"])),
            size_bytes=np.int64(row["size_bytes"]),
            frame_count=np.int64(metadata["frame_count"]),
            frames_used=np.int32(array.shape[0]),
            frames_per_video=np.int32(frames_per_video),
            frame_indices=np.asarray(metadata["frame_indices"], dtype=np.int32),
            fps=np.float32(metadata["fps"]),
            width=np.int32(metadata["width"]),
            height=np.int32(metadata["height"]),
        )
    temporary.replace(cache_path)


def load_cached_frames(
    cache_path: Path,
    expected: dict,
    frames_per_video: int,
    frame_dim: int = TEMPORAL_FRAME_DIM,
) -> tuple[np.ndarray | None, dict | None, str | None]:
    if not cache_path.exists():
        return None, None, "cache file missing"

    try:
        with np.load(cache_path, allow_pickle=False) as data:
            missing = REQUIRED_CACHE_FIELDS.difference(data.files)
            if missing:
                return None, None, f"cache missing fields: {sorted(missing)}"

            feature = np.asarray(data["feature"], dtype=np.float32)
            if feature.ndim != 2 or feature.shape[1] != frame_dim:
                return None, None, f"bad frame-feature shape: {feature.shape}"
            if feature.shape[0] <= 0 or feature.shape[0] > frames_per_video:
                return None, None, (
                    f"bad frame count {feature.shape[0]} for target {frames_per_video}"
                )
            if not np.isfinite(feature).all():
                return None, None, "frame features contain non-finite values"

            target = int(pp._scalar(data, "frames_per_video"))
            if target != frames_per_video:
                return None, None, (
                    f"frames_per_video mismatch: cache={target}, "
                    f"expected={frames_per_video}"
                )

            for key, expected_value in expected.items():
                actual = pp._scalar(data, key)
                if isinstance(expected_value, int):
                    actual = int(actual)
                elif isinstance(expected_value, str):
                    actual = str(actual)
                if actual != expected_value:
                    return None, None, (
                        f"{key} mismatch: cache={actual!r}, expected={expected_value!r}"
                    )

            frame_indices = np.asarray(data["frame_indices"]).astype(int)
            if frame_indices.shape != (feature.shape[0],):
                return None, None, "frame_indices do not match frame count"

            metadata = {
                "frame_count": int(pp._scalar(data, "frame_count")),
                "frames_used": int(feature.shape[0]),
                "frame_indices": frame_indices.tolist(),
                "fps": float(pp._scalar(data, "fps")),
                "width": int(pp._scalar(data, "width")),
                "height": int(pp._scalar(data, "height")),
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
    frames_per_video: int,
) -> tuple[
    list[dict],
    list[dict],
    dict[str, np.ndarray],
    dict[str, list[int]],
    Counter,
    dict | None,
]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    records: list[dict] = []
    failures: list[dict] = []
    features: dict[str, np.ndarray] = {}
    frame_indices_map: dict[str, list[int]] = {}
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

        key = pp.cache_key(
            rel, str(row["sample_hash"]), int(row["size_bytes"]), extraction_hash
        )
        cache_path = pp.cache_file(cache_dir, key)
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
            feature, metadata, invalid_reason = load_cached_frames(
                cache_path, expected, frames_per_video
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
                model, transform, model_info = pp.load_extractor(device)

            try:
                feature, metadata = pp.extract_video_frame_features(
                    PROJECT_ROOT / rel,
                    model,
                    transform,
                    device,
                    n_frames=frames_per_video,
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

            save_cached_frames(
                cache_path,
                feature,
                row,
                extraction_hash,
                metadata,
                frames_per_video,
            )
            stats["cache_written"] += 1

        features[rel] = feature
        frame_indices_map[rel] = list(metadata["frame_indices"])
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
                "error": error or (invalid_reason if status == "recomputed" else ""),
            }
        )

        if index % 25 == 0 or index == total:
            print(
                f"  processed {index}/{total} "
                f"(hits={stats['cache_hits']}, extracted={stats['extracted']}, "
                f"failed={stats['failed']})",
                flush=True,
            )

    return records, failures, features, frame_indices_map, stats, model_info


def build_combined_features(
    labels: pd.DataFrame,
    features: dict[str, np.ndarray],
    frame_indices: dict[str, list[int]],
    extraction_hash: str,
    frames_per_video: int,
) -> dict:
    ordered = labels[labels["video_path"].isin(features)].copy()
    ordered = ordered.sort_values("video_path").reset_index(drop=True)
    if len(ordered) != len(features):
        raise RuntimeError("Mismatch between successful features and labels")

    n_videos = len(ordered)
    matrix = np.zeros(
        (n_videos, frames_per_video, TEMPORAL_FRAME_DIM), dtype=np.float32
    )
    mask = np.zeros((n_videos, frames_per_video), dtype=bool)
    lengths = np.zeros(n_videos, dtype=np.int32)
    indices_array = np.full((n_videos, frames_per_video), -1, dtype=np.int32)

    for position, path in enumerate(ordered["video_path"]):
        sequence = np.asarray(features[path], dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != TEMPORAL_FRAME_DIM:
            raise RuntimeError(f"Unexpected frame features for {path}: {sequence.shape}")
        if sequence.shape[0] > frames_per_video:
            raise RuntimeError(
                f"{path} has {sequence.shape[0]} frames, target is {frames_per_video}"
            )
        count = int(sequence.shape[0])
        matrix[position, :count] = sequence
        mask[position, :count] = True
        lengths[position] = count
        indices = list(frame_indices[path])
        if len(indices) != count:
            raise RuntimeError(f"Frame index count mismatch for {path}")
        indices_array[position, :count] = np.asarray(indices, dtype=np.int32)

    if not np.isfinite(matrix).all():
        raise RuntimeError("Combined frame-feature matrix contains non-finite values")
    if not np.array_equal(mask.sum(axis=1), lengths):
        raise RuntimeError("Frame mask does not match sequence lengths")

    paths = ordered["video_path"].to_numpy(dtype=str)
    labels_array = ordered["label"].to_numpy(dtype=str)
    splits_array = ordered["split"].to_numpy(dtype=str)
    groups_array = ordered["source_group"].to_numpy(dtype=str)

    if len(set(paths)) != len(paths):
        raise RuntimeError("Duplicate video paths in combined features")

    TEMPORAL_FEATURES_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        TEMPORAL_FEATURES_NPZ,
        X=matrix,
        mask=mask,
        lengths=lengths,
        frame_indices=indices_array,
        y=labels_array,
        video_paths=paths,
        splits=splits_array,
        groups=groups_array,
        config_hash=np.array(extraction_hash),
        frame_dim=np.int32(TEMPORAL_FRAME_DIM),
        frames_per_video=np.int32(frames_per_video),
    )

    return {
        "n_videos": int(n_videos),
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "all_finite": bool(np.isfinite(matrix).all()),
        "paths_unique": bool(len(set(paths)) == len(paths)),
        "mask_matches_lengths": bool(
            np.array_equal(mask.sum(axis=1), lengths)
        ),
        "lengths_min": int(lengths.min()) if n_videos else 0,
        "lengths_max": int(lengths.max()) if n_videos else 0,
        "lengths_mean": float(lengths.mean()) if n_videos else 0.0,
        "labels": {cls: int((labels_array == cls).sum()) for cls in CLASS_NAMES},
        "splits": dict(Counter(splits_array.tolist())),
        "output": relative_posix(TEMPORAL_FEATURES_NPZ),
    }


def write_failures(failures: list[dict]) -> None:
    frame = pd.DataFrame(failures)
    if frame.empty:
        frame = pd.DataFrame(columns=["video_path", "label", "split", "error"])
    TEMPORAL_FAILURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TEMPORAL_FAILURES_CSV, index=False, lineterminator="\n")


def write_index(records: list[dict]) -> None:
    frame = pd.DataFrame(records)
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "video_path",
                "label",
                "split",
                "source_group",
                "cache_file",
                "status",
                "frame_count",
                "frames_used",
                "width",
                "height",
                "error",
            ]
        )
    frame = frame.sort_values("video_path").reset_index(drop=True)
    TEMPORAL_INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TEMPORAL_INDEX_CSV, index=False, lineterminator="\n")


def write_manifest(manifest: dict) -> None:
    TEMPORAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    temporary = TEMPORAL_MANIFEST.with_name(TEMPORAL_MANIFEST.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, default=pp.json_safe) + "\n",
        encoding="utf-8",
    )
    temporary.replace(TEMPORAL_MANIFEST)


def write_report(manifest: dict) -> None:
    dataset = manifest["dataset"]
    cache = manifest["cache"]
    validation = manifest["feature_validation"]
    config = manifest["extraction_config"]

    lines = [
        "# Temporal Feature Extraction Report",
        "",
        f"Generated: `{manifest['created_utc']}`",
        f"Elapsed: **{manifest['elapsed_seconds']:.1f} seconds**",
        "",
        "## Extraction setup",
        "",
        f"- Model: `{config['model']}` with `{config['weights']}` pretrained weights",
        f"- Frames per video: **{config['frames_per_video']}**, evenly spaced",
        f"- Preprocessing: Resize({config['resize_size']}), "
        f"CenterCrop({config['frame_size']}), RGB, ImageNet mean/std",
        "- Pooling: **none**; every sampled frame keeps its own 512-d embedding",
        f"- Frame feature dimension: **{config['frame_dim']}**",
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
        "",
        "## Combined sequence validation",
        "",
        f"- Combined matrix shape: **{validation['shape']}**",
        f"- dtype: `{validation['dtype']}`",
        f"- All values finite: **{validation['all_finite']}**",
        f"- Every path unique: **{validation['paths_unique']}**",
        f"- Mask matches lengths: **{validation['mask_matches_lengths']}**",
        f"- Sequence length min/mean/max: "
        f"**{validation['lengths_min']} / {validation['lengths_mean']:.2f} / "
        f"{validation['lengths_max']}**",
        "",
    ]

    if manifest["failures"]:
        lines += ["## Failed extractions", ""]
        for failure in manifest["failures"]:
            lines.append(
                f"- `{failure['video_path']}` ({failure['split']}) - "
                f"{failure['error']}"
            )
        lines.append("")
    else:
        lines += ["## Failed extractions", "", "No extraction failures.", ""]

    lines += [
        "## Test-set policy",
        "",
        f"- Test rows included in this extraction: **{manifest['test_rows_included']}**",
        "- The test split remains locked and is never used by the temporal training "
        "script for fitting, early stopping, hyperparameter selection, or reporting.",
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
        f"- Combined temporal features: `{relative_posix(TEMPORAL_FEATURES_NPZ)}`",
        f"- Feature manifest: `{relative_posix(TEMPORAL_MANIFEST)}`",
        f"- Per-video index: `{relative_posix(TEMPORAL_INDEX_CSV)}`",
        f"- Failure log: `{relative_posix(TEMPORAL_FAILURES_CSV)}`",
        "",
    ]
    TEMPORAL_FEATURE_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    TEMPORAL_FEATURE_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def parse_splits(value: str) -> list[str]:
    if value == "all":
        return list(SPLIT_NAMES)
    requested = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(requested) - set(SPLIT_NAMES))
    if unknown:
        raise ValueError(f"Unknown splits: {unknown}")
    if not requested:
        raise ValueError("At least one split must be requested")
    return requested


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames",
        type=int,
        default=TEMPORAL_FRAMES_PER_VIDEO,
        help="Frames sampled per video (16-32)",
    )
    parser.add_argument(
        "--splits",
        default="train,validation",
        help="Comma-separated splits or 'all' (default: train,validation)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--force", action="store_true", help="Recompute all caches")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for smoke tests; 0 means all selected videos",
    )
    args = parser.parse_args(argv)

    if not TEMPORAL_MIN_FRAMES <= args.frames <= TEMPORAL_MAX_FRAMES:
        raise ValueError(
            f"--frames must be between {TEMPORAL_MIN_FRAMES} and "
            f"{TEMPORAL_MAX_FRAMES}"
        )

    started = time.perf_counter()
    device = resolve_device(args.device)
    labels, split_manifest, _ = pp.load_manifests()

    requested_splits = parse_splits(args.splits)
    selected = labels[labels["split"].isin(requested_splits)].copy()
    if args.limit > 0:
        selected = selected.sort_values("video_path").head(args.limit).copy()
    selected = selected.sort_values("video_path").reset_index(drop=True)

    config = extraction_config(args.frames)
    extraction_hash = pp.config_hash(config)
    print("Temporal feature extraction")
    print(f"  Videos selected: {len(selected)}")
    print(f"  Splits: {requested_splits}")
    print(f"  Frames per video: {args.frames}")
    print(f"  Device: {device}")
    print(f"  Config hash: {extraction_hash}")

    records, failures, features, frame_indices, stats, model_info = process_all(
        selected,
        extraction_hash,
        TEMPORAL_CACHE_DIR,
        args.force,
        device,
        args.frames,
    )
    validation = build_combined_features(
        selected, features, frame_indices, extraction_hash, args.frames
    )

    successful = labels[labels["video_path"].isin(features)]
    per_split = {}
    for split_name in SPLIT_NAMES:
        subset = successful[successful["split"] == split_name]
        per_split[split_name] = {
            "videos": int(len(subset)),
            "class_counts": {
                cls: int((subset["label"] == cls).sum()) for cls in CLASS_NAMES
            },
        }

    test_rows_included = int((successful["split"] == "test").sum())
    warnings = [
        "Sequences are sampled evenly, so short local events may fall between "
        "sampled frames.",
        "Video-level labels are inherited from the source folders and are not "
        "independent frame-level annotations.",
        "Frame features are frozen ImageNet-pretrained ResNet-18 embeddings; the "
        "backbone itself is not fine-tuned.",
    ]
    if test_rows_included:
        warnings.append(
            "Test features were cached for a future locked evaluation, but the "
            "temporal training script never reads test rows."
        )
    else:
        warnings.append(
            "The test split was not extracted; it can be extracted later with "
            "--splits test after the model and training protocol are frozen."
        )

    manifest = {
        "phase": 9,
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "device": str(device),
        "config_hash": extraction_hash,
        "extraction_config": config,
        "dataset": {
            "n_expected": int(len(selected)),
            "n_successful": int(len(features)),
            "n_failed": int(len(failures)),
            "requested_splits": requested_splits,
            "per_split": per_split,
            "class_counts": {
                cls: int((successful["label"] == cls).sum()) for cls in CLASS_NAMES
            },
        },
        "cache": {
            "directory": relative_posix(TEMPORAL_CACHE_DIR),
            "hits": int(stats["cache_hits"]),
            "misses": int(stats["cache_misses"]),
            "invalid": int(stats["cache_invalid"]),
            "extracted": int(stats["extracted"]),
            "cache_written": int(stats["cache_written"]),
            "failed": int(stats["failed"]),
            "recomputed_after_invalid_cache": int(
                stats["recomputed_after_invalid_cache"]
            ),
        },
        "feature_validation": validation,
        "extractor": model_info,
        "split_manifest_test_locked": bool(split_manifest["test_set"]["locked"]),
        "test_rows_included": test_rows_included,
        "test_set_locked": True,
        "warnings": warnings,
        "failures": failures,
    }

    write_index(records)
    write_failures(failures)
    write_manifest(manifest)
    write_report(manifest)

    print("\nTemporal feature extraction complete")
    print(f"  Successful: {len(features)}")
    print(f"  Failed: {len(failures)}")
    print(f"  Combined shape: {validation['shape']}")
    print(f"  Output: {relative_posix(TEMPORAL_FEATURES_NPZ)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
