"""Validation-only test of denser frame sampling.

This experiment changes one thing relative to the frozen baseline: it samples
16 evenly spaced frames per video instead of 8. It keeps the ResNet-18 backbone,
transforms, mean/std pooling, StandardScaler, LinearSVC(C=0.0001), and decision
threshold unchanged.

Only training and validation videos are read or extracted. The test split is
never selected, extracted, predicted, or scored.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FEATURE_DIM,
    FRAME_SIZE,
    LABELS_CSV,
    MODEL_METADATA,
    MODEL_PIPELINE,
    RANDOM_SEED,
    RESIZE_SIZE,
    SPLITS_JSON,
)
from src.preprocess import (  # noqa: E402
    evenly_spaced_indices,
    extract_video_features,
    load_extractor,
)
from src.train import compute_metrics  # noqa: E402

EXPERIMENT_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXPERIMENT_DIR / "cache"
N_FRAMES = 16
EXPECTED_MODEL_SHA256 = (
    "cb7439e81b38b237c3c25bcfcf9ff7075c2d6c7568b0159c766e810d450daeb8"
)
BASELINE_PREDICTIONS = PROJECT_ROOT / "reports" / "validation_predictions_selected.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(video_path: str) -> str:
    payload = f"{video_path}|{N_FRAMES}|{EXPECTED_MODEL_SHA256}|resnet18-mean-std-v1"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sampling_stats(frame_count: int, fps: float, n_frames: int) -> dict:
    indices = evenly_spaced_indices(frame_count, n_frames)
    gaps = np.diff(indices) / fps if len(indices) > 1 and fps > 0 else np.array([])
    return {
        "frames_used": len(indices),
        "first_frame": int(indices[0]),
        "last_frame": int(indices[-1]),
        "median_gap_seconds": float(np.median(gaps)) if len(gaps) else None,
        "max_gap_seconds": float(np.max(gaps)) if len(gaps) else None,
    }


def load_validation_rows() -> tuple[pd.DataFrame, dict]:
    labels = pd.read_csv(LABELS_CSV)
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    required = {"train", "validation"}
    if set(splits["splits"]) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split names in splits.json")

    split_map = {}
    for split_name in ("train", "validation"):
        for path in splits["splits"][split_name]["videos"]:
            if path in split_map:
                raise ValueError(f"Video assigned to multiple selected splits: {path}")
            split_map[path] = split_name

    test_paths = set(splits["splits"]["test"]["videos"])
    selected_paths = set(split_map)
    if selected_paths & test_paths:
        raise ValueError("Selected train/validation paths overlap the locked test split")

    rows = labels[labels["video_path"].isin(selected_paths)].copy()
    if len(rows) != 676:
        raise ValueError(f"Expected 676 train+validation videos, found {len(rows)}")
    rows["split"] = rows["video_path"].map(split_map)
    rows = rows.sort_values("video_path").reset_index(drop=True)
    if not (rows["split"] == rows["video_path"].map(split_map)).all():
        raise ValueError("Split mapping failed")
    return rows, splits


def load_or_extract_features(
    rows: pd.DataFrame,
    model,
    transform,
    device: torch.device,
) -> tuple[np.ndarray, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    features = []
    coverage_rows = []
    started = time.perf_counter()

    for index, row in rows.iterrows():
        video_path = row["video_path"]
        cache_path = CACHE_DIR / f"{cache_key(video_path)}.npz"
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            feature = np.asarray(cached["feature"], dtype=np.float32)
            frame_indices = np.asarray(cached["frame_indices"], dtype=np.int32)
            frame_count = int(cached["frame_count"].item())
            fps = float(cached["fps"].item())
        else:
            feature, metadata = extract_video_features(
                PROJECT_ROOT / video_path,
                model,
                transform,
                device,
                n_frames=N_FRAMES,
            )
            frame_indices = np.asarray(metadata["frame_indices"], dtype=np.int32)
            frame_count = int(metadata["frame_count"])
            fps = float(metadata["fps"])
            np.savez_compressed(
                cache_path,
                feature=np.asarray(feature, dtype=np.float32),
                frame_indices=frame_indices,
                frame_count=np.int64(frame_count),
                fps=np.float32(fps),
                width=np.int32(metadata["width"]),
                height=np.int32(metadata["height"]),
            )

        if feature.shape != (FEATURE_DIM,):
            raise ValueError(f"Unexpected feature shape for {video_path}: {feature.shape}")
        if len(frame_indices) != N_FRAMES:
            raise ValueError(f"Expected {N_FRAMES} frames for {video_path}, got {len(frame_indices)}")
        if not np.isfinite(feature).all():
            raise ValueError(f"Non-finite feature values for {video_path}")

        features.append(feature)
        stats = sampling_stats(frame_count, fps, N_FRAMES)
        coverage_rows.append(
            {
                "video_path": video_path,
                "split": row["split"],
                "frame_count": frame_count,
                "fps": fps,
                **{f"sixteen_{key}": value for key, value in stats.items()},
            }
        )
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"  extracted/cached {index + 1}/{len(rows)} videos")

    elapsed = time.perf_counter() - started
    return np.stack(features), pd.DataFrame(coverage_rows), elapsed


def main() -> int:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    model_sha_before = sha256_file(MODEL_PIPELINE)
    if model_sha_before != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            "Frozen model hash changed before experiment: "
            f"{model_sha_before} != {EXPECTED_MODEL_SHA256}"
        )

    rows, splits = load_validation_rows()
    baseline = pd.read_csv(BASELINE_PREDICTIONS)
    if len(baseline) != 114:
        raise ValueError(f"Expected 114 validation predictions, found {len(baseline)}")
    baseline = baseline.sort_values("video_path").reset_index(drop=True)
    if set(baseline["video_path"]) != set(rows.loc[rows["split"] == "validation", "video_path"]):
        raise ValueError("Baseline predictions do not match validation paths")

    baseline_metrics = compute_metrics(
        baseline["true_label"].to_numpy(),
        baseline["predicted_label"].to_numpy(),
    )
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    saved_metrics = metadata["validation_metrics"]
    for key in ("f1_macro", "balanced_accuracy", "false_positive", "false_negative"):
        if not np.isclose(baseline_metrics[key], saved_metrics[key], rtol=0, atol=1e-12):
            raise ValueError(f"Baseline {key} does not match saved model metadata")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting {N_FRAMES}-frame features on {device}")
    model, transform, extractor_info = load_extractor(device)
    X, coverage, extraction_seconds = load_or_extract_features(
        rows, model, transform, device
    )

    y = rows["label"].to_numpy()
    train_mask = rows["split"].eq("train").to_numpy()
    validation_mask = rows["split"].eq("validation").to_numpy()
    if train_mask.sum() != 562 or validation_mask.sum() != 114:
        raise ValueError("Unexpected train/validation row counts")

    pipeline = Pipeline(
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
    pipeline.fit(X[train_mask], y[train_mask])
    validation_paths = rows.loc[validation_mask, "video_path"].to_numpy()
    validation_true = y[validation_mask]
    validation_pred = pipeline.predict(X[validation_mask])
    validation_scores = pipeline.decision_function(X[validation_mask])
    experiment_metrics = compute_metrics(validation_true, validation_pred)

    predictions = pd.DataFrame(
        {
            "video_path": validation_paths,
            "true_label": validation_true,
            "predicted_label": validation_pred,
            "decision_score": validation_scores,
        }
    )
    predictions["error"] = predictions["true_label"] != predictions["predicted_label"]

    comparison = baseline.rename(
        columns={
            "true_label": "true_label",
            "predicted_label": "baseline_predicted_label",
            "score": "baseline_decision_score",
        }
    ).merge(
        predictions.rename(
            columns={
                "predicted_label": "sixteen_predicted_label",
                "decision_score": "sixteen_decision_score",
                "error": "sixteen_error",
            }
        ),
        on=["video_path", "true_label"],
        how="inner",
        validate="one_to_one",
    )
    baseline_error = comparison["baseline_predicted_label"] != comparison["true_label"]
    experiment_error = comparison["sixteen_predicted_label"] != comparison["true_label"]
    transitions = comparison.loc[baseline_error].copy()
    transitions["fixed_by_16f"] = ~experiment_error.loc[baseline_error].to_numpy()
    transitions["new_error_type"] = np.where(
        experiment_error.loc[baseline_error].to_numpy(),
        "still_error",
        "fixed",
    )

    model_sha_after = sha256_file(MODEL_PIPELINE)
    if model_sha_after != EXPECTED_MODEL_SHA256:
        raise SystemExit(
            "Frozen model hash changed after experiment: "
            f"{model_sha_after} != {EXPECTED_MODEL_SHA256}"
        )

    delta = {
        key: float(experiment_metrics[key] - baseline_metrics[key])
        for key in (
            "accuracy",
            "balanced_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "false_positive_rate",
            "false_negative_rate",
        )
    }
    summary = {
        "experiment": "16 evenly spaced frames vs frozen 8-frame baseline",
        "purpose": "Validation-only sampling-sensitivity test; no test evaluation",
        "hypothesis": (
            "Denser sampling may retain evidence from brief Shoplifting actions "
            "that falls between the eight baseline sample points. This is a "
            "hypothesis, not an established cause."
        ),
        "single_change": {
            "frames_per_video": {"baseline": 8, "experiment": N_FRAMES},
            "sampling": "evenly spaced over decoded frame count",
            "backbone": "resnet18",
            "feature_pooling": "mean + standard deviation",
            "classifier": "StandardScaler + LinearSVC(C=0.0001)",
            "threshold": 0.0,
            "hyperparameters_tuned": False,
        },
        "data_isolation": {
            "selected_splits": ["train", "validation"],
            "train_videos": int(train_mask.sum()),
            "validation_videos": int(validation_mask.sum()),
            "test_videos_selected": 0,
            "test_features_extracted": 0,
            "test_predictions_computed": False,
            "test_metrics_computed": False,
            "test_set_used_for_selection": False,
        },
        "artifacts": {
            "frozen_model_sha256_before": model_sha_before,
            "frozen_model_sha256_after": model_sha_after,
            "model_unchanged": model_sha_before == model_sha_after == EXPECTED_MODEL_SHA256,
            "baseline_predictions_file": "reports/validation_predictions_selected.csv",
            "feature_dim": FEATURE_DIM,
            "frame_size": FRAME_SIZE,
            "resize_size": RESIZE_SIZE,
            "extractor": extractor_info,
            "extraction_seconds": round(extraction_seconds, 3),
        },
        "sampling_coverage": {
            "eight_frame_median_max_gap_seconds": float(
                (
                    (coverage["frame_count"] - 1)
                    / 7
                    / coverage["fps"]
                ).median()
            ),
            "sixteen_frame_median_max_gap_seconds": float(
                coverage["sixteen_max_gap_seconds"].median()
            ),
            "note": (
                "Coverage gap is descriptive. Existing artifacts contain no event "
                "timestamps, so this does not prove that any error is caused by sampling."
            ),
        },
        "baseline_validation_metrics": baseline_metrics,
        "experiment_validation_metrics": experiment_metrics,
        "delta_experiment_minus_baseline": delta,
        "error_transitions": {
            "baseline_errors": int(baseline_error.sum()),
            "experiment_errors": int(experiment_error.sum()),
            "baseline_errors_fixed": int((baseline_error & ~experiment_error).sum()),
            "new_errors_introduced": int((~baseline_error & experiment_error).sum()),
            "baseline_false_positives": int(baseline_metrics["false_positive"]),
            "experiment_false_positives": int(experiment_metrics["false_positive"]),
            "baseline_false_negatives": int(baseline_metrics["false_negative"]),
            "experiment_false_negatives": int(experiment_metrics["false_negative"]),
        },
        "limitations": [
            "Only one fixed 16-frame sampling definition was tested.",
            "The dataset has no event timestamps, so missed-event attribution cannot be measured directly.",
            "Validation has 114 videos and errors are correlated within recording groups.",
            "This is a single validation experiment, not a model selection procedure.",
        ],
    }

    (EXPERIMENT_DIR / "validation_comparison.json").write_text(
        json.dumps(summary, indent=2, default=float),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"model": "frozen_8f_baseline", **baseline_metrics},
            {"model": "experiment_16f", **experiment_metrics},
        ]
    ).to_csv(EXPERIMENT_DIR / "validation_metrics.csv", index=False)
    predictions.to_csv(EXPERIMENT_DIR / "validation_predictions_16f.csv", index=False)
    transitions.to_csv(EXPERIMENT_DIR / "baseline_error_transitions.csv", index=False)
    coverage.to_csv(EXPERIMENT_DIR / "sampling_coverage.csv", index=False)

    report = f"""# 16-frame sampling experiment

Validation-only comparison. The test split was not selected, extracted, predicted, or scored.

## Single change

- Baseline: 8 evenly spaced frames, mean + standard deviation, StandardScaler + LinearSVC(C=0.0001).
- Experiment: 16 evenly spaced frames, same backbone, transforms, pooling, scaler, classifier, and threshold.
- No hyperparameter tuning.

## Validation metrics

| Metric | 8-frame baseline | 16-frame experiment | Delta |
|---|---:|---:|---:|
| Accuracy | {baseline_metrics['accuracy']:.4f} | {experiment_metrics['accuracy']:.4f} | {delta['accuracy']:+.4f} |
| Balanced accuracy | {baseline_metrics['balanced_accuracy']:.4f} | {experiment_metrics['balanced_accuracy']:.4f} | {delta['balanced_accuracy']:+.4f} |
| Macro precision | {baseline_metrics['precision_macro']:.4f} | {experiment_metrics['precision_macro']:.4f} | {delta['precision_macro']:+.4f} |
| Macro recall | {baseline_metrics['recall_macro']:.4f} | {experiment_metrics['recall_macro']:.4f} | {delta['recall_macro']:+.4f} |
| Macro F1 | {baseline_metrics['f1_macro']:.4f} | {experiment_metrics['f1_macro']:.4f} | {delta['f1_macro']:+.4f} |
| False positives | {baseline_metrics['false_positive']} | {experiment_metrics['false_positive']} | {experiment_metrics['false_positive'] - baseline_metrics['false_positive']:+d} |
| False negatives | {baseline_metrics['false_negative']} | {experiment_metrics['false_negative']} | {experiment_metrics['false_negative'] - baseline_metrics['false_negative']:+d} |
| FPR | {baseline_metrics['false_positive_rate']:.4f} | {experiment_metrics['false_positive_rate']:.4f} | {delta['false_positive_rate']:+.4f} |
| FNR | {baseline_metrics['false_negative_rate']:.4f} | {experiment_metrics['false_negative_rate']:.4f} | {delta['false_negative_rate']:+.4f} |

## Error transitions

- Baseline errors: **{summary['error_transitions']['baseline_errors']}**
- Experiment errors: **{summary['error_transitions']['experiment_errors']}**
- Baseline errors fixed: **{summary['error_transitions']['baseline_errors_fixed']}**
- New errors introduced: **{summary['error_transitions']['new_errors_introduced']}**

## Sampling coverage

- Median maximum gap, 8-frame baseline: **{summary['sampling_coverage']['eight_frame_median_max_gap_seconds']:.3f} s**
- Median maximum gap, 16-frame experiment: **{summary['sampling_coverage']['sixteen_frame_median_max_gap_seconds']:.3f} s**
- This does not prove that sampling caused any particular error; the dataset has no event timestamps.

## Integrity

- Frozen model SHA256 before: `{model_sha_before}`
- Frozen model SHA256 after: `{model_sha_after}`
- Model unchanged: **{summary['artifacts']['model_unchanged']}**
- Test rows used: **0**

## Limitation

This is one validation-only experiment with a single sampling definition. No improvement is claimed unless the measured validation metrics support it.
"""
    (EXPERIMENT_DIR / "report.md").write_text(report, encoding="utf-8")

    print("\nValidation comparison")
    print(
        f"  baseline macro F1={baseline_metrics['f1_macro']:.4f}, "
        f"balanced accuracy={baseline_metrics['balanced_accuracy']:.4f}, "
        f"FP={baseline_metrics['false_positive']}, FN={baseline_metrics['false_negative']}"
    )
    print(
        f"  16-frame macro F1={experiment_metrics['f1_macro']:.4f}, "
        f"balanced accuracy={experiment_metrics['balanced_accuracy']:.4f}, "
        f"FP={experiment_metrics['false_positive']}, FN={experiment_metrics['false_negative']}"
    )
    print(
        "  delta macro F1="
        f"{delta['f1_macro']:+.4f}, delta balanced accuracy="
        f"{delta['balanced_accuracy']:+.4f}"
    )
    print(f"  model SHA256 unchanged={summary['artifacts']['model_unchanged']}")
    print(f"Outputs: {EXPERIMENT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
