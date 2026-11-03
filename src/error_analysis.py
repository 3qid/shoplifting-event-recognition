"""Phase 6: analyze validation and held-out test errors without changing the model.

The script verifies the Phase 4/5 artifacts, builds error tables, computes
observable frame/video statistics and feature-space similarity to training
examples, and writes supplementary summaries. It never fits a model, changes a
threshold, or overwrites Phase 5 outputs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    ERROR_REVIEW_DIR,
    FEATURES_NPZ,
    LABELS_CSV,
    MODEL_PIPELINE,
    PHASE6_ANALYSIS_JSON,
    PHASE6_GROUP_SUMMARY_CSV,
    PHASE6_REPORT_MD,
    PHASE6_VIDEO_METRICS_CSV,
    PROJECT_ROOT as CONFIG_PROJECT_ROOT,
    TEST_ERROR_CSV,
    TEST_EVALUATION_JSON,
    TEST_PREDICTIONS_CSV,
    VALIDATION_ERROR_CSV,
    VALIDATION_PREDICTIONS_CSV,
    relative_posix,
)
from src.evaluate import verify_integrity  # noqa: E402
from src.train import compute_metrics, json_default, read_json, utc_now  # noqa: E402

FRAMES_FOR_METRICS = 8
METRIC_COLUMNS = [
    "brightness_mean",
    "contrast_std",
    "blur_laplacian_var",
    "edge_density",
    "colorfulness",
    "motion_mean",
    "motion_max",
]


def utc_stamp() -> str:
    return utc_now()


def metric_agreement(saved: dict, computed: dict) -> tuple[bool, list[str]]:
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
    ]
    mismatches = [
        key for key in keys if not np.isclose(saved[key], computed[key], rtol=0, atol=1e-12)
    ]
    if saved["confusion_matrix"] != computed["confusion_matrix"]:
        mismatches.append("confusion_matrix")
    return not mismatches, mismatches


def load_and_verify_predictions() -> dict:
    context = verify_integrity()
    data = context["data"]
    metadata = context["metadata"]
    pipeline = context["pipeline"]

    validation = pd.read_csv(VALIDATION_PREDICTIONS_CSV)
    test = pd.read_csv(TEST_PREDICTIONS_CSV)
    if "score" in validation.columns:
        validation = validation.rename(columns={"score": "decision_score"})
    for frame in (validation, test):
        if "decision_score" not in frame.columns:
            raise ValueError("Prediction file lacks a decision score column")

    path_to_group = dict(zip(data["paths"], data["groups"]))
    for frame in (validation, test):
        frame["source_group"] = frame["video_path"].map(path_to_group)
        if frame["source_group"].isna().any():
            raise ValueError("Prediction path missing from authoritative features")

    expected_validation_paths = list(data["validation"]["paths"])
    expected_test_paths = list(data["test"]["paths"])
    if list(validation["video_path"]) != expected_validation_paths:
        raise ValueError("Validation prediction paths/order do not match the split")
    if list(test["video_path"]) != expected_test_paths:
        raise ValueError("Test prediction paths/order do not match the split")

    X_validation = data["X"][data["validation"]["indices"]]
    X_test = data["X"][data["test"]["indices"]]
    expected_validation_predictions = pipeline.predict(X_validation)
    expected_test_predictions = pipeline.predict(X_test)
    expected_validation_scores = pipeline.decision_function(X_validation)
    expected_test_scores = pipeline.decision_function(X_test)

    if not np.array_equal(validation["predicted_label"].to_numpy(), expected_validation_predictions):
        raise ValueError("Validation predictions do not match the saved model")
    if not np.array_equal(test["predicted_label"].to_numpy(), expected_test_predictions):
        raise ValueError("Test predictions do not match the saved model")
    if not np.allclose(validation["decision_score"].to_numpy(), expected_validation_scores, atol=1e-8):
        raise ValueError("Validation scores do not match the saved model")
    if not np.allclose(test["decision_score"].to_numpy(), expected_test_scores, atol=1e-8):
        raise ValueError("Test scores do not match the saved model")

    if not np.array_equal(validation["true_label"].to_numpy(), data["validation"]["y"]):
        raise ValueError("Validation labels do not match the locked split")
    if not np.array_equal(test["true_label"].to_numpy(), data["test"]["y"]):
        raise ValueError("Test labels do not match the locked split")

    validation_metrics = compute_metrics(
        validation["true_label"].to_numpy(), validation["predicted_label"].to_numpy()
    )
    test_metrics = compute_metrics(
        test["true_label"].to_numpy(), test["predicted_label"].to_numpy()
    )
    validation_ok, validation_mismatches = metric_agreement(
        metadata["validation_metrics"], validation_metrics
    )
    if not validation_ok:
        raise ValueError(f"Validation predictions disagree with Phase 4 metrics: {validation_mismatches}")

    test_evaluation = read_json(TEST_EVALUATION_JSON)
    test_ok, test_mismatches = metric_agreement(test_evaluation["test_metrics"], test_metrics)
    if not test_ok:
        raise ValueError(f"Test predictions disagree with Phase 5 metrics: {test_mismatches}")
    if test_evaluation["model_version"] != metadata["model_version"]:
        raise ValueError("Phase 5 evaluation model version does not match model metadata")
    if test_evaluation["integrity"]["model_pipeline_sha256"] != context["integrity"]["model_pipeline_sha256"]:
        raise ValueError("Phase 5 evaluation model hash does not match the saved model")

    return {
        "context": context,
        "data": data,
        "metadata": metadata,
        "validation": validation,
        "test": test,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_evaluation": test_evaluation,
    }


def feature_similarity(loaded: dict, paths: list[str]) -> pd.DataFrame:
    data = loaded["data"]
    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    paths_array = data["paths"]
    path_to_index = {path: index for index, path in enumerate(paths_array)}
    train_indices = data["indices"]["train"]
    train_X = X[train_indices]
    train_y = y[train_indices]
    train_paths = paths_array[train_indices]
    train_groups = groups[train_indices]

    train_norms = np.linalg.norm(train_X, axis=1, keepdims=True)
    train_norms[train_norms == 0] = 1.0
    train_unit = train_X / train_norms

    centroids = np.stack(
        [train_X[train_y == class_name].mean(axis=0) for class_name in CLASS_NAMES],
        axis=0,
    )
    centroid_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroid_norms[centroid_norms == 0] = 1.0
    centroids_unit = centroids / centroid_norms

    rows = []
    for path in paths:
        vector = X[path_to_index[path]]
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            unit = vector
        else:
            unit = vector / norm
        centroid_similarities = centroids_unit @ unit
        neighbor_similarities = train_unit @ unit
        best_index = int(np.argmax(neighbor_similarities))
        rows.append(
            {
                "video_path": path,
                "cosine_to_train_normal_centroid": float(centroid_similarities[0]),
                "cosine_to_train_shoplifting_centroid": float(centroid_similarities[1]),
                "centroid_margin": float(centroid_similarities[1] - centroid_similarities[0]),
                "nearest_train_video": str(train_paths[best_index]),
                "nearest_train_label": str(train_y[best_index]),
                "nearest_train_group": str(train_groups[best_index]),
                "nearest_train_similarity": float(neighbor_similarities[best_index]),
            }
        )
    return pd.DataFrame(rows)


def colorfulness(image_bgr: np.ndarray) -> float:
    blue, green, red = cv2.split(image_bgr.astype("float"))
    rg = red - green
    yb = 0.5 * (red + green) - blue
    std_root = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean_root = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std_root + 0.3 * mean_root)


def sample_frames(capture: cv2.VideoCapture, frame_count: int, n: int) -> list[np.ndarray]:
    if frame_count <= 0:
        return []
    positions = np.linspace(0, frame_count - 1, n).astype(int)
    frames = []
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
    return frames


def video_observable_metrics(video_path: str) -> dict:
    absolute_path = CONFIG_PROJECT_ROOT / video_path
    capture = cv2.VideoCapture(str(absolute_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Unable to open video for metrics: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = sample_frames(capture, frame_count, FRAMES_FOR_METRICS)
    capture.release()

    if not frames:
        raise RuntimeError(f"No frames decoded for video metrics: {video_path}")

    grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    small_grays = [
        cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA) for gray in grays
    ]
    brightness = [float(gray.mean()) for gray in grays]
    contrast = [float(gray.std()) for gray in grays]
    blur = [float(cv2.Laplacian(gray, cv2.CV_64F).var()) for gray in grays]
    edge_density = [
        float(np.mean(cv2.Canny(gray, 100, 200) > 0)) for gray in grays
    ]
    colorful = [colorfulness(frame) for frame in frames]
    differences = [
        float(np.mean(np.abs(first.astype(float) - second.astype(float))) / 255.0)
        for first, second in zip(small_grays[:-1], small_grays[1:])
    ]

    return {
        "frames_decoded": len(frames),
        "brightness_mean": float(np.mean(brightness)),
        "contrast_std": float(np.mean(contrast)),
        "blur_laplacian_var": float(np.mean(blur)),
        "edge_density": float(np.mean(edge_density)),
        "colorfulness": float(np.mean(colorful)),
        "motion_mean": float(np.mean(differences)) if differences else 0.0,
        "motion_max": float(np.max(differences)) if differences else 0.0,
    }


def build_split_frame(predictions: pd.DataFrame, split: str, loaded: dict) -> pd.DataFrame:
    frame = predictions.copy()
    frame["split"] = split
    frame["error_type"] = "correct"
    false_positive = (frame["true_label"] == "Normal") & (frame["predicted_label"] == "Shoplifting")
    false_negative = (frame["true_label"] == "Shoplifting") & (frame["predicted_label"] == "Normal")
    frame.loc[false_positive, "error_type"] = "false_positive"
    frame.loc[false_negative, "error_type"] = "false_negative"
    frame["abs_decision_score"] = frame["decision_score"].abs()

    labels = pd.read_csv(LABELS_CSV)
    label_columns = [
        "video_path",
        "duration_s",
        "width",
        "height",
        "fps",
        "frame_count",
        "size_bytes",
        "sample_hash",
    ]
    frame = frame.merge(
        labels[label_columns],
        on="video_path",
        how="left",
        validate="one_to_one",
    )
    similarity = feature_similarity(loaded, frame["video_path"].tolist())
    frame = frame.merge(similarity, on="video_path", how="left", validate="one_to_one")
    return frame


def add_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = []
    started = time.perf_counter()
    for index, path in enumerate(frame["video_path"], start=1):
        metrics.append({"video_path": path, **video_observable_metrics(path)})
        if index % 25 == 0 or index == len(frame):
            print(f"  frame metrics {index}/{len(frame)} ({time.perf_counter() - started:.1f}s)")
    metric_frame = pd.DataFrame(metrics)
    return frame.merge(metric_frame, on="video_path", how="left", validate="one_to_one")


def error_output(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    prefix = "val" if split == "validation" else "test"
    errors = frame[frame["error_type"] != "correct"].copy()
    errors = errors.sort_values(
        ["error_type", "abs_decision_score", "video_path"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    counters = {"false_positive": 0, "false_negative": 0}
    error_ids = []
    for error_type in errors["error_type"]:
        counters[error_type] += 1
        short = "fp" if error_type == "false_positive" else "fn"
        error_ids.append(f"{prefix}_{short}_{counters[error_type]:02d}")
    errors.insert(0, "error_id", error_ids)
    return errors


ERROR_COLUMNS = [
    "error_id",
    "split",
    "error_type",
    "video_path",
    "source_group",
    "true_label",
    "predicted_label",
    "decision_score",
    "abs_decision_score",
    "duration_s",
    "width",
    "height",
    "fps",
    "frame_count",
    "size_bytes",
    "sample_hash",
    "cosine_to_train_normal_centroid",
    "cosine_to_train_shoplifting_centroid",
    "centroid_margin",
    "nearest_train_video",
    "nearest_train_label",
    "nearest_train_group",
    "nearest_train_similarity",
    "brightness_mean",
    "contrast_std",
    "blur_laplacian_var",
    "edge_density",
    "colorfulness",
    "motion_mean",
    "motion_max",
    "frames_decoded",
]


def group_summary(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, group), subset in analysis.groupby(["split", "source_group"], sort=True):
        errors = subset[subset["error_type"] != "correct"]
        rows.append(
            {
                "split": split,
                "source_group": group,
                "n_videos": int(len(subset)),
                "normal_count": int((subset["true_label"] == "Normal").sum()),
                "shoplifting_count": int((subset["true_label"] == "Shoplifting").sum()),
                "mixed_label_group": bool(
                    (subset["true_label"] == "Normal").any()
                    and (subset["true_label"] == "Shoplifting").any()
                ),
                "errors": int(len(errors)),
                "false_positives": int((errors["error_type"] == "false_positive").sum()),
                "false_negatives": int((errors["error_type"] == "false_negative").sum()),
                "error_rate": float(len(errors) / len(subset)) if len(subset) else 0.0,
                "error_videos": ";".join(errors["video_path"].tolist()),
            }
        )
    return pd.DataFrame(rows)


def metric_summary(analysis: pd.DataFrame) -> list[dict]:
    rows = []
    order = ["correct", "false_positive", "false_negative"]
    for split in ("validation", "test"):
        for error_type in order:
            subset = analysis[
                (analysis["split"] == split) & (analysis["error_type"] == error_type)
            ]
            if subset.empty:
                continue
            row = {
                "split": split,
                "error_type": error_type,
                "n": int(len(subset)),
                "median_abs_decision_score": float(subset["abs_decision_score"].median()),
                "median_duration_s": float(subset["duration_s"].median()),
            }
            for column in METRIC_COLUMNS:
                row[f"median_{column}"] = float(subset[column].median())
            rows.append(row)
    return rows


def score_summary(analysis: pd.DataFrame) -> list[dict]:
    rows = []
    for split in ("validation", "test"):
        for error_type in ("correct", "false_positive", "false_negative"):
            subset = analysis[
                (analysis["split"] == split) & (analysis["error_type"] == error_type)
            ]
            if subset.empty:
                continue
            scores = subset["abs_decision_score"]
            rows.append(
                {
                    "split": split,
                    "error_type": error_type,
                    "n": int(len(subset)),
                    "median_abs_score": float(scores.median()),
                    "min_abs_score": float(scores.min()),
                    "max_abs_score": float(scores.max()),
                    "at_or_below_0_10": int((scores <= 0.10).sum()),
                    "at_or_below_0_20": int((scores <= 0.20).sum()),
                }
            )
    return rows


def feature_summary(analysis: pd.DataFrame) -> list[dict]:
    rows = []
    for split in ("validation", "test"):
        for error_type in ("false_positive", "false_negative"):
            subset = analysis[
                (analysis["split"] == split) & (analysis["error_type"] == error_type)
            ]
            if subset.empty:
                continue
            rows.append(
                {
                    "split": split,
                    "error_type": error_type,
                    "n": int(len(subset)),
                    "nearest_train_matches_true": int(
                        (subset["nearest_train_label"] == subset["true_label"]).sum()
                    ),
                    "nearest_train_matches_predicted": int(
                        (subset["nearest_train_label"] == subset["predicted_label"]).sum()
                    ),
                    "median_nearest_train_similarity": float(
                        subset["nearest_train_similarity"].median()
                    ),
                    "median_centroid_margin": float(subset["centroid_margin"].median()),
                    "centroid_points_to_true_class": int(
                        (
                            (subset["true_label"] == "Normal") & (subset["centroid_margin"] < 0)
                        ).sum()
                        + (
                            (subset["true_label"] == "Shoplifting")
                            & (subset["centroid_margin"] > 0)
                        ).sum()
                    ),
                }
            )
    return rows


def write_report(payload: dict, path: Path) -> None:
    def metric_rows(rows: list[dict], split: str, keys: list[tuple[str, str]]) -> list[str]:
        selected = [row for row in rows if row["split"] == split]
        lines = ["| Outcome | Videos | " + " | ".join(label for label, _ in keys) + " |"]
        lines.append("|---|---:|" + "|".join("---:" for _ in keys) + "|")
        for row in selected:
            values = [
                str(row[key]) if isinstance(row[key], int) else f"{row[key]:.4f}"
                for _, key in keys
            ]
            lines.append(
                f"| {row['error_type'].replace('_', ' ').title()} | {row['n']} | "
                + " | ".join(values)
                + " |"
            )
        return lines

    def group_rows(split: str) -> list[str]:
        rows = payload["group_summary_top"][split]
        lines = ["| Recording group | Videos | Errors | FP | FN | Error rate | Mixed labels |",
                 "|---|---:|---:|---:|---:|---:|:---:|"]
        for row in rows:
            lines.append(
                f"| `{row['source_group']}` | {row['n_videos']} | {row['errors']} | "
                f"{row['false_positives']} | {row['false_negatives']} | "
                f"{row['error_rate']:.1%} | {'Yes' if row['mixed_label_group'] else 'No'} |"
            )
        if not rows:
            lines.append("| None | 0 | 0 | 0 | 0 | 0.0% | No |")
        return lines

    counts = payload["counts"]
    score_keys = [
        ("Median absolute score", "median_abs_score"),
        ("At/below 0.10", "at_or_below_0_10"),
        ("At/below 0.20", "at_or_below_0_20"),
    ]
    video_keys = [
        ("Median duration (s)", "median_duration_s"),
        ("Brightness", "median_brightness_mean"),
        ("Contrast", "median_contrast_std"),
        ("Blur variance", "median_blur_laplacian_var"),
        ("Edge density", "median_edge_density"),
        ("Colorfulness", "median_colorfulness"),
        ("Motion", "median_motion_mean"),
    ]
    feature_rows = payload["feature_summary"]

    lines = [
        "# Phase 6 error analysis",
        "",
        f"Generated: `{payload['created_utc']}`",
        "",
        "## Scope and verification",
        "",
        f"- Model version: `{payload['model_version']}`",
        f"- Selected candidate: `{payload['selected_candidate']}`",
        "- Phase 4 validation metrics, Phase 5 test metrics, and the Phase 5 model hash were verified.",
        "- The saved pipeline and locked split were inspected; this phase does not train, tune, or change the model.",
        "- Validation and test errors are reported separately. The test split remains held out and is not used for future model selection.",
        "",
        "## Error counts",
        "",
        "| Split | Videos | Errors | False positives | False negatives |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("validation", "test"):
        row = counts[split]
        lines.append(
            f"| {split.title()} | {row['n_videos']} | {row['errors']} | "
            f"{row['false_positives']} | {row['false_negatives']} |"
        )

    lines.extend(["", "## Decision-score patterns", ""])
    for split in ("validation", "test"):
        lines.extend([f"### {split.title()}", ""])
        lines.extend(metric_rows(payload["score_summary"], split, score_keys))
        lines.append("")

    lines.extend([
        "Small absolute decision scores indicate predictions closer to the classifier boundary; they are not calibrated probabilities.",
        "",
        "## Observable video metrics",
        "",
        "Medians summarize sampled-video properties by outcome. Brightness, contrast, blur variance, edge density, colorfulness, and adjacent-sample pixel change are descriptive measurements; they do not establish why a prediction was correct or wrong.",
        "",
    ])
    for split in ("validation", "test"):
        lines.extend([f"### {split.title()}", ""])
        lines.extend(metric_rows(payload["metric_summary"], split, video_keys))
        lines.append("")

    lines.extend([
        "## Feature-space comparisons",
        "",
        "Nearest-neighbor and class-centroid comparisons use cached features from training videos only. They are descriptive and are not additional model predictions.",
        "",
        "| Split | Error type | Videos | Nearest train label matches true | Matches predicted | Median similarity | Median centroid margin | Centroid points to true |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in feature_rows:
        lines.append(
            f"| {row['split'].title()} | {row['error_type'].replace('_', ' ').title()} | "
            f"{row['n']} | {row['nearest_train_matches_true']} | "
            f"{row['nearest_train_matches_predicted']} | "
            f"{row['median_nearest_train_similarity']:.4f} | "
            f"{row['median_centroid_margin']:.4f} | "
            f"{row['centroid_points_to_true_class']} |"
        )

    lines.extend([
        "",
        "## Recording-group concentration",
        "",
        "The split is grouped by source recording, so clips within one recording can share scene characteristics. The following highest-error-rate groups are descriptive; small group sizes make their rates unstable.",
        "",
    ])
    for split in ("validation", "test"):
        lines.extend([f"### {split.title()}", ""])
        group_count = payload["group_counts"][split]
        lines.append(
            f"{group_count['groups_with_errors']} of {group_count['groups']} groups contain errors; "
            f"{group_count['mixed_label_groups']} groups have mixed labels and "
            f"{group_count['error_groups_mixed_label']} mixed-label groups contain errors."
        )
        lines.append("")
        lines.extend(group_rows(split))
        lines.append("")

    outputs = payload["outputs"]
    lines.extend([
        "## Outputs",
        "",
        f"- Validation errors: `{outputs['validation_errors_csv']}`",
        f"- Test errors: `{outputs['test_errors_csv']}`",
        f"- Metrics for all validation/test videos: `{outputs['video_metrics_csv']}`",
        f"- Recording-group summary: `{outputs['group_summary_csv']}`",
        f"- Local review gallery directory: `{outputs['review_dir']}`",
        "",
        "Each error table includes the video path, source group, true/predicted labels, decision score, metadata, training-feature comparisons, and observable video metrics.",
        "",
        "## Limitations and review guidance",
        "",
        "- The labels are dataset-provided video-level labels and were not independently verified.",
        "- Sampled frames and simple video statistics can miss relevant temporal context.",
        "- The dataset and held-out sample are limited; these results do not establish real-world performance or deployment readiness.",
        "- A model flag or dataset label is not evidence of theft or criminal intent. Human review must consider the full video and context.",
        "- No threshold change, model retraining, or test-guided selection was performed.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    started = time.perf_counter()
    loaded = load_and_verify_predictions()
    data = loaded["data"]
    validation = build_split_frame(loaded["validation"], "validation", loaded)
    test = build_split_frame(loaded["test"], "test", loaded)
    analysis = pd.concat([validation, test], ignore_index=True)
    print(f"Computing observable frame metrics for {len(analysis)} validation/test videos")
    analysis = add_metrics(analysis)

    validation_errors = error_output(analysis[analysis["split"] == "validation"], "validation")
    test_errors = error_output(analysis[analysis["split"] == "test"], "test")
    validation_errors[ERROR_COLUMNS].to_csv(VALIDATION_ERROR_CSV, index=False)
    test_errors[ERROR_COLUMNS].to_csv(TEST_ERROR_CSV, index=False)
    analysis.to_csv(PHASE6_VIDEO_METRICS_CSV, index=False)

    groups = group_summary(analysis)
    groups.to_csv(PHASE6_GROUP_SUMMARY_CSV, index=False)

    payload = {
        "phase": 6,
        "created_utc": utc_stamp(),
        "model_version": loaded["metadata"]["model_version"],
        "selected_candidate": loaded["metadata"]["selected_candidate"],
        "verification": {
            "phase4_validation_metrics_match": True,
            "phase5_test_metrics_match": True,
            "phase5_model_hash_match": True,
            "model_pipeline": relative_posix(MODEL_PIPELINE),
            "features_npz": relative_posix(FEATURES_NPZ),
        },
        "counts": {
            split: {
                "n_videos": int((analysis["split"] == split).sum()),
                "errors": int(((analysis["split"] == split) & (analysis["error_type"] != "correct")).sum()),
                "false_positives": int(((analysis["split"] == split) & (analysis["error_type"] == "false_positive")).sum()),
                "false_negatives": int(((analysis["split"] == split) & (analysis["error_type"] == "false_negative")).sum()),
            }
            for split in ("validation", "test")
        },
        "metric_summary": metric_summary(analysis),
        "score_summary": score_summary(analysis),
        "feature_summary": feature_summary(analysis),
        "group_summary_top": {
            split: groups[groups["split"] == split]
            .sort_values(["error_rate", "errors", "n_videos"], ascending=False)
            .head(10)
            .to_dict(orient="records")
            for split in ("validation", "test")
        },
        "group_counts": {
            split: {
                "groups": int(groups[groups["split"] == split].shape[0]),
                "groups_with_errors": int((groups[groups["split"] == split]["errors"] > 0).sum()),
                "mixed_label_groups": int(groups[groups["split"] == split]["mixed_label_group"].sum()),
                "error_groups_mixed_label": int(
                    (
                        (groups["split"] == split)
                        & (groups["errors"] > 0)
                        & groups["mixed_label_group"]
                    ).sum()
                ),
            }
            for split in ("validation", "test")
        },
        "outputs": {
            "report": relative_posix(PHASE6_REPORT_MD),
            "validation_errors_csv": relative_posix(VALIDATION_ERROR_CSV),
            "test_errors_csv": relative_posix(TEST_ERROR_CSV),
            "video_metrics_csv": relative_posix(PHASE6_VIDEO_METRICS_CSV),
            "group_summary_csv": relative_posix(PHASE6_GROUP_SUMMARY_CSV),
            "review_dir": relative_posix(ERROR_REVIEW_DIR),
        },
        "guardrails": {
            "model_retrained": False,
            "model_artifacts_modified": False,
            "threshold_changed": False,
            "phase5_reports_overwritten": False,
            "test_split_changed": False,
            "next_model_selection_uses_test": False,
        },
    }
    with PHASE6_ANALYSIS_JSON.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)
    write_report(payload, PHASE6_REPORT_MD)

    print("\nError counts")
    for split in ("validation", "test"):
        subset = analysis[analysis["split"] == split]
        errors = subset[subset["error_type"] != "correct"]
        print(
            f"  {split}: {len(errors)} errors "
            f"(FP={int((errors['error_type'] == 'false_positive').sum())}, "
            f"FN={int((errors['error_type'] == 'false_negative').sum())})"
        )
    print(f"\nValidation errors: {VALIDATION_ERROR_CSV}")
    print(f"Test errors: {TEST_ERROR_CSV}")
    print(f"Video metrics: {PHASE6_VIDEO_METRICS_CSV}")
    print(f"Group summary: {PHASE6_GROUP_SUMMARY_CSV}")
    print(f"Analysis JSON: {PHASE6_ANALYSIS_JSON}")
    print(f"Analysis report: {PHASE6_REPORT_MD}")
    print(f"Elapsed: {time.perf_counter() - started:.1f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
