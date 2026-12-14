from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_DIM,
    FRAMES_PER_VIDEO,
    MODEL_METADATA,
    MODEL_PIPELINE,
)
from src.demo import load_reference_model, predict_video  # noqa: E402
from src.preprocess import (  # noqa: E402
    build_transform,
    evenly_spaced_indices,
    load_extractor,
    read_frame_at,
)
from src.train import compute_metrics  # noqa: E402

OUT_DIR = PROJECT_ROOT / "experiments" / "ucf_crime_external_evaluation"
INVENTORY = PROJECT_ROOT / "data" / "external" / "ucf_crime" / "inventory.csv"
TEMPORAL_TXT = Path(r"C:\Users\Hamda\Downloads\Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
SEED = 42

PROTECTED = [
    "models/baseline_pipeline.joblib",
    "models/model_metadata.json",
    "data/processed/features.npz",
    "data/processed/features_manifest.public.json",
    "data/annotations/labels.csv",
    "data/processed/splits.json",
    "reports/test_predictions.csv",
    "reports/test_evaluation.json",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    frame = pd.DataFrame(rows)
    if columns:
        frame = frame[columns]
    frame.to_csv(path, index=False, lineterminator="\n")


def protected_hashes() -> dict[str, str]:
    return {name: sha256_file(PROJECT_ROOT / name) for name in PROTECTED}


def build_selection(inventory: pd.DataFrame) -> tuple[list[dict], dict]:
    shop = inventory[
        (inventory["class"] == "Shoplifting")
        & (inventory["split"] == "test")
        & inventory["temporal_start_frame"].notna()
    ].copy()
    normal = inventory[(inventory["class"] == "Normal") & (inventory["split"] == "test")].copy()
    if len(shop) != 21 or len(normal) != 150:
        raise RuntimeError(f"Unexpected populations: shop={len(shop)}, normal={len(normal)}")

    candidates = sorted(normal["filename"].tolist())
    chosen = set(random.Random(SEED).sample(candidates, 21))
    normal = normal[normal["filename"].isin(chosen)].copy()
    if len(normal) != 21:
        raise RuntimeError("Normal selection failed")

    selected = pd.concat([shop, normal], ignore_index=True)
    selected = selected.sort_values(["class", "filename"]).reset_index(drop=True)
    manifest_rows = []
    for _, row in selected.iterrows():
        manifest_rows.append(
            {
                "filename": row["filename"],
                "class": row["class"],
                "true_label": row["class"],
                "ucf_split": row["split"],
                "split_source": row["split_source"],
                "path": row["path"],
                "source_archive": row["source_archive"],
                "source_entry": row["source_entry"],
                "duration_sec": row["duration_sec"],
                "fps": row["fps"],
                "frame_count": row["frame_count"],
                "resolution": row["resolution"],
                "readable": row["readable"],
                "temporal_start_frame": row["temporal_start_frame"],
                "temporal_end_frame": row["temporal_end_frame"],
                "temporal_start2_frame": row["temporal_start2_frame"],
                "temporal_end2_frame": row["temporal_end2_frame"],
                "selection_seed": SEED,
            }
        )

    method = {
        "selection_seed": SEED,
        "shoplifting_rule": (
            "class=Shoplifting, split=test, temporal_start_frame present in "
            "data/external/ucf_crime/inventory.csv"
        ),
        "normal_rule": (
            "random.Random(42).sample(sorted(150 Normal test filenames), 21) "
            "from data/external/ucf_crime/inventory.csv"
        ),
        "unknown_split_videos_used": 0,
        "selection_inspects_labels_only": True,
        "selection_uses_model_predictions": False,
        "temporal_annotation_source": str(TEMPORAL_TXT),
        "n_shoplifting": 21,
        "n_normal": 21,
        "total": 42,
    }
    return manifest_rows, method


def temporal_analysis(manifest: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for row in manifest:
        if row["class"] != "Shoplifting":
            continue
        frame_count = int(row["frame_count"])
        fps = float(row["fps"])
        indices = evenly_spaced_indices(frame_count, FRAMES_PER_VIDEO)
        step = (frame_count - 1) / fps / (len(indices) - 1) if len(indices) > 1 else 0.0

        s1 = int(float(row["temporal_start_frame"]))
        e1 = int(float(row["temporal_end_frame"]))
        s1c = max(0, min(s1, frame_count - 1))
        e1c = max(s1c, min(e1, frame_count - 1))
        hits1 = sum(s1c <= idx <= e1c for idx in indices)
        gap1 = 0 if hits1 else min(min(abs(idx - s1c), abs(idx - e1c)) for idx in indices)

        s2v = row["temporal_start2_frame"]
        s2 = int(float(s2v)) if s2v != "" and not pd.isna(s2v) else -1
        e2v = row["temporal_end2_frame"]
        e2 = int(float(e2v)) if e2v != "" and not pd.isna(e2v) else -1
        hits2 = ""
        gap2 = ""
        if s2 >= 0 and e2 >= 0:
            s2c = max(0, min(s2, frame_count - 1))
            e2c = max(s2c, min(e2, frame_count - 1))
            hits2 = sum(s2c <= idx <= e2c for idx in indices)
            gap2 = 0 if hits2 else min(min(abs(idx - s2c), abs(idx - e2c)) for idx in indices)

        rows.append(
            {
                "filename": row["filename"],
                "class": row["class"],
                "frame_count": frame_count,
                "fps": fps,
                "duration_sec": round(frame_count / fps, 3) if fps else "",
                "event1_start": s1,
                "event1_end": e1,
                "event1_frames": e1 - s1 + 1,
                "event1_sec": round((e1 - s1 + 1) / fps, 3) if fps else "",
                "event1_fraction_of_video": round((e1 - s1 + 1) / frame_count, 5),
                "event2_start": s2,
                "event2_end": e2,
                "sampled_frame_indices": ";".join(str(i) for i in indices),
                "samples_in_event1": hits1,
                "nearest_sample_gap_frames_event1": gap1,
                "nearest_sample_gap_sec_event1": round(gap1 / fps, 3) if fps else "",
                "samples_in_event2": hits2,
                "nearest_sample_gap_frames_event2": gap2,
                "sampling_step_sec": round(step, 3),
            }
        )

    event_sec = [r["event1_sec"] for r in rows]
    fractions = [r["event1_fraction_of_video"] for r in rows]
    steps = [r["sampling_step_sec"] for r in rows]
    gaps = [r["nearest_sample_gap_sec_event1"] for r in rows if r["samples_in_event1"] == 0]
    aggregate = {
        "n_videos": len(rows),
        "frames_per_video": FRAMES_PER_VIDEO,
        "videos_with_sampled_frame_in_event1": sum(r["samples_in_event1"] > 0 for r in rows),
        "videos_with_sampled_frame_in_event2_if_present": sum(
            r["samples_in_event2"] > 0 for r in rows if r["samples_in_event2"] != ""
        ),
        "event1_duration_sec_median": float(np.median(event_sec)),
        "event1_duration_sec_min": float(min(event_sec)),
        "event1_duration_sec_max": float(max(event_sec)),
        "event1_fraction_of_video_median": float(np.median(fractions)),
        "sampling_step_sec_median": float(np.median(steps)),
        "sampling_step_sec_max": float(max(steps)),
        "n_videos_event_missed": len(gaps),
        "missed_event_nearest_sample_gap_sec_median": float(np.median(gaps)) if gaps else None,
        "missed_event_nearest_sample_gap_sec_max": float(max(gaps)) if gaps else None,
        "interpretation": (
            "A sampled frame inside the annotated interval does not prove the model "
            "sees the event; a miss means none of the eight whole-video frames falls "
            "inside that interval."
        ),
    }
    return rows, aggregate


def extract_window_features(
    path: Path,
    start: int,
    end: int,
    model,
    transform,
    device,
) -> tuple[np.ndarray, dict]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the video")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_count <= 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0
            while True:
                ok, _ = capture.read()
                if not ok:
                    break
                frame_count += 1
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if frame_count <= 0:
            raise RuntimeError("Video contains no decodable frames")

        start_clamped = max(0, min(int(start), frame_count - 1))
        end_clamped = max(start_clamped, min(int(end), frame_count - 1))
        window_length = end_clamped - start_clamped + 1
        relative = evenly_spaced_indices(window_length, FRAMES_PER_VIDEO)
        indices = [start_clamped + value for value in relative]

        frames = []
        for index in indices:
            frame = read_frame_at(capture, index)
            if frame is None:
                raise RuntimeError(f"Could not decode frame {index}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(transform(Image.fromarray(rgb)))
        if not frames:
            raise RuntimeError("No frames sampled from event window")

        batch = torch.stack(frames).to(device)
        with torch.inference_mode():
            frame_features = model(batch)
        if frame_features.ndim != 2 or frame_features.shape[1] != 512:
            raise RuntimeError("Unexpected frame-feature shape")
        pooled = torch.cat(
            [frame_features.mean(dim=0), frame_features.std(dim=0, unbiased=False)]
        )
        array = pooled.detach().cpu().numpy().astype(np.float32)
        if array.shape != (FEATURE_DIM,) or not np.isfinite(array).all():
            raise RuntimeError("Invalid event-window feature")
        metadata = {
            "frame_count": frame_count,
            "fps": fps,
            "window_start": start_clamped,
            "window_end": end_clamped,
            "window_length": window_length,
            "frame_indices": indices,
        }
        return array, metadata
    finally:
        capture.release()


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hashes_before = protected_hashes()

    inventory = pd.read_csv(INVENTORY)
    manifest_rows, selection_method = build_selection(inventory)
    write_csv(
        OUT_DIR / "selection_manifest.csv",
        manifest_rows,
        columns=list(manifest_rows[0].keys()),
    )
    manifest_sha = sha256_file(OUT_DIR / "selection_manifest.csv")
    write_json(
        OUT_DIR / "selection_manifest.json",
        {
            **selection_method,
            "manifest_csv": "selection_manifest.csv",
            "manifest_csv_sha256": manifest_sha,
        },
    )

    temporal_rows, temporal_summary = temporal_analysis(manifest_rows)
    write_csv(
        OUT_DIR / "temporal_sampling_analysis.csv",
        temporal_rows,
        columns=list(temporal_rows[0].keys()),
    )
    write_json(OUT_DIR / "temporal_sampling_summary.json", temporal_summary)

    pipeline, model_metadata = load_reference_model()
    device = torch.device("cpu")
    extractor = load_extractor(device)
    feature_model, transform, _ = extractor

    whole_predictions = []
    for row in manifest_rows:
        result = predict_video(
            PROJECT_ROOT / row["path"],
            pipeline=pipeline,
            metadata=model_metadata,
            extractor=extractor,
            device=device,
        )
        whole_predictions.append(
            {
                "filename": row["filename"],
                "class": row["class"],
                "true_label": row["class"],
                "ucf_split": row["ucf_split"],
                "path": row["path"],
                "source_archive": row["source_archive"],
                "source_entry": row["source_entry"],
                "predicted_label": result["predicted_label"],
                "correct": result["predicted_label"] == row["class"],
                "decision_score": result["decision_score"],
                "score_direction": result["score_direction"],
                "score_is_probability": result["score_is_probability"],
                "score_is_calibrated": result["score_is_calibrated"],
                "model_version": result["model_version"],
                "model_sha256": result["model_sha256"],
                "feature_config_hash": result["feature_config_hash"],
                "frames_used": result["frames_used"],
                "frame_count": result["frame_count"],
                "frame_indices": ";".join(str(i) for i in result["frame_indices"]),
                "fps": result["fps"],
                "duration_seconds": result["duration_seconds"],
                "width": row["resolution"].split("x")[0],
                "height": row["resolution"].split("x")[1],
                "temporal_start_frame": row["temporal_start_frame"],
                "temporal_end_frame": row["temporal_end_frame"],
                "temporal_start2_frame": row["temporal_start2_frame"],
                "temporal_end2_frame": row["temporal_end2_frame"],
                "retrained": result["retrained"],
                "split_modified": result["split_modified"],
            }
        )

    write_csv(
        OUT_DIR / "whole_video_predictions.csv",
        whole_predictions,
        columns=list(whole_predictions[0].keys()),
    )
    y_true = np.asarray([row["true_label"] for row in whole_predictions])
    y_pred = np.asarray([row["predicted_label"] for row in whole_predictions])
    whole_metrics = compute_metrics(y_true, y_pred)
    whole_metrics["labels"] = list(CLASS_NAMES)
    whole_metrics["n_videos"] = int(len(y_true))
    whole_metrics["class_counts"] = {
        cls: int(np.sum(y_true == cls)) for cls in CLASS_NAMES
    }
    write_json(OUT_DIR / "whole_video_metrics.json", whole_metrics)

    per_class_rows = []
    for cls in CLASS_NAMES:
        values = whole_metrics["per_class"][cls]
        per_class_rows.append(
            {
                "class": cls,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "support": values["support"],
            }
        )
    write_csv(OUT_DIR / "whole_video_per_class.csv", per_class_rows)

    matrix = np.asarray(whole_metrics["confusion_matrix"])
    write_csv(
        OUT_DIR / "whole_video_confusion_matrix.csv",
        [
            {
                "true_label": CLASS_NAMES[i],
                "predicted_Normal": int(matrix[i, 0]),
                "predicted_Shoplifting": int(matrix[i, 1]),
            }
            for i in range(2)
        ],
    )

    event_predictions = []
    for row in manifest_rows:
        if row["class"] != "Shoplifting":
            continue
        path = PROJECT_ROOT / row["path"]
        feature, meta = extract_window_features(
            path,
            int(float(row["temporal_start_frame"])),
            int(float(row["temporal_end_frame"])),
            feature_model,
            transform,
            device,
        )
        margin = feature.reshape(1, -1)
        predicted = str(pipeline.predict(margin)[0])
        score = float(pipeline.decision_function(margin)[0])
        expected = str(pipeline.classes_[1]) if score > 0 else str(pipeline.classes_[0])
        if predicted != expected or not np.isfinite(score):
            raise RuntimeError("Event-window prediction inconsistent with decision score")
        event_predictions.append(
            {
                "filename": row["filename"],
                "true_label": "Shoplifting",
                "path": row["path"],
                "window_start": meta["window_start"],
                "window_end": meta["window_end"],
                "window_length": meta["window_length"],
                "window_duration_sec": round(meta["window_length"] / meta["fps"], 3)
                if meta["fps"]
                else "",
                "predicted_label": predicted,
                "correct": predicted == "Shoplifting",
                "decision_score": score,
                "score_direction": "positive, leaning Shoplifting" if score > 0 else "negative, leaning Normal",
                "score_is_probability": False,
                "score_is_calibrated": False,
                "model_version": model_metadata["model_version"],
                "model_sha256": model_metadata["pipeline_sha256"],
                "frames_used": len(meta["frame_indices"]),
                "frame_indices": ";".join(str(i) for i in meta["frame_indices"]),
            }
        )

    write_csv(
        OUT_DIR / "event_window_predictions.csv",
        event_predictions,
        columns=list(event_predictions[0].keys()),
    )
    whole_by_name = {row["filename"]: row for row in whole_predictions}
    paired = []
    for row in event_predictions:
        whole_correct = bool(whole_by_name[row["filename"]]["correct"])
        event_correct = bool(row["correct"])
        if whole_correct and event_correct:
            outcome = "both_correct"
        elif event_correct:
            outcome = "event_only_correct"
        elif whole_correct:
            outcome = "whole_only_correct"
        else:
            outcome = "both_wrong"
        paired.append(
            {
                "filename": row["filename"],
                "whole_video_correct": whole_correct,
                "event_window_correct": event_correct,
                "outcome": outcome,
                "whole_video_decision_score": whole_by_name[row["filename"]]["decision_score"],
                "event_window_decision_score": row["decision_score"],
            }
        )
    write_csv(OUT_DIR / "event_vs_whole_paired.csv", paired)

    event_scores = [row["decision_score"] for row in event_predictions]
    event_metrics = {
        "n_annotated_shoplifting_videos": len(event_predictions),
        "event_window_recall": float(np.mean([row["correct"] for row in event_predictions])),
        "mean_decision_score": float(np.mean(event_scores)),
        "median_decision_score": float(np.median(event_scores)),
        "whole_video_recall_same_21": float(
            np.mean([whole_by_name[row["filename"]]["correct"] for row in event_predictions])
        ),
        "paired_outcomes": {
            key: sum(row["outcome"] == key for row in paired)
            for key in ("both_correct", "event_only_correct", "whole_only_correct", "both_wrong")
        },
        "normal_event_windows_available": 0,
        "metrics_not_computed": [
            "accuracy",
            "balanced_accuracy",
            "macro F1",
            "false positives",
            "false positive rate",
        ],
        "reason": (
            "Temporal annotations contain anomaly intervals for shoplifting test videos "
            "and -1 for all normal test videos; no annotated normal event windows exist, "
            "so a two-class event-window evaluation would require invented windows."
        ),
        "preprocessing_difference": (
            "Same ResNet-18, transforms, pooling, scaler, classifier, threshold and 8-frame "
            "count as the frozen baseline; only the sampling interval changes from the full "
            "video to the annotated first event window."
        ),
    }
    write_json(OUT_DIR / "event_window_metrics.json", event_metrics)

    hashes_after = protected_hashes()
    unchanged = hashes_before == hashes_after
    if not unchanged:
        raise RuntimeError("Protected artifact hashes changed during evaluation")

    versions = {}
    for name in ("scikit-learn", "numpy", "pandas", "joblib", "torch", "torchvision", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"

    commands_txt = (
        'python -m py_compile "experiments\\ucf_crime_external_evaluation\\run_external_evaluation.py"\n'
        'python "experiments\\ucf_crime_external_evaluation\\run_external_evaluation.py"\n'
    )
    (OUT_DIR / "commands.txt").write_text(commands_txt, encoding="utf-8")
    outputs = sorted(
        {path.name for path in OUT_DIR.iterdir() if path.is_file()}
        | {"report.md", "run_metadata.json"}
    )
    run_metadata = {
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "command": "python experiments/ucf_crime_external_evaluation/run_external_evaluation.py",
        "script": "experiments/ucf_crime_external_evaluation/run_external_evaluation.py",
        "selection_seed": SEED,
        "device": str(device),
        "python": sys.version,
        "package_versions": versions,
        "model_version": model_metadata["model_version"],
        "model_sha256": model_metadata["pipeline_sha256"],
        "feature_config_hash": model_metadata["feature"]["feature_config_hash"],
        "frames_per_video": FRAMES_PER_VIDEO,
        "inventory_sha256": sha256_file(INVENTORY),
        "temporal_annotation_source": str(TEMPORAL_TXT),
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "protected_artifacts_unchanged": unchanged,
        "no_retraining": True,
        "no_scaler_refit": True,
        "no_threshold_tuning": True,
        "unknown_split_videos_used": 0,
        "outputs": outputs,
    }
    write_json(OUT_DIR / "run_metadata.json", run_metadata)

    cm = whole_metrics["confusion_matrix"]
    normal = whole_metrics["per_class"]["Normal"]
    shop = whole_metrics["per_class"]["Shoplifting"]
    report = [
        "# UCF-Crime external evaluation of the frozen baseline",
        "",
        f"Generated: `{run_metadata['created_utc']}`",
        "",
        "## Protocol",
        "",
        "- Model: untouched `models/baseline_pipeline.joblib` (StandardScaler + LinearSVC, C=0.0001).",
        f"- Features: existing 8-frame ResNet-18 mean+std pipeline, 1024-d, config hash `{model_metadata['feature']['feature_config_hash']}`.",
        "- No retraining, scaler refit, threshold change, or use of the 29 unknown-split videos.",
        "- All 42 selected videos are UCF-Crime test-split: 21 Shoplifting with temporal annotations + 21 Normal sampled with seed 42.",
        "- Original dataset, splits, model, and original test metrics were hash-verified unchanged.",
        "",
        "## Whole-video results (42 videos, 21 per class)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Accuracy | {whole_metrics['accuracy']:.4f} |",
        f"| Balanced accuracy | {whole_metrics['balanced_accuracy']:.4f} |",
        f"| Macro F1 | {whole_metrics['f1_macro']:.4f} |",
        f"| Macro precision | {whole_metrics['precision_macro']:.4f} |",
        f"| Macro recall | {whole_metrics['recall_macro']:.4f} |",
        "",
        "Confusion matrix (labels ordered Normal, Shoplifting): "
        f"TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}.",
        "",
        f"- Normal: precision {normal['precision']:.4f}, recall {normal['recall']:.4f}, F1 {normal['f1']:.4f}.",
        f"- Shoplifting: precision {shop['precision']:.4f}, recall {shop['recall']:.4f}, F1 {shop['f1']:.4f}.",
        f"- False positives: {whole_metrics['false_positive']}; false negatives: {whole_metrics['false_negative']}.",
        f"- Original internal held-out test accuracy for reference: 0.7373 (118 videos, different dataset).",
        "",
        "## Temporal sampling coverage",
        "",
        f"- Videos with at least one of 8 sampled frames inside the annotated event: {temporal_summary['videos_with_sampled_frame_in_event1']}/{temporal_summary['n_videos']}.",
        f"- Median annotated event duration: {temporal_summary['event1_duration_sec_median']:.3f} s.",
        f"- Median sampling step between consecutive frames: {temporal_summary['sampling_step_sec_median']:.3f} s; maximum {temporal_summary['sampling_step_sec_max']:.3f} s.",
        f"- Event intervals missed entirely by sampling: {temporal_summary['n_videos_event_missed']}/{temporal_summary['n_videos']}.",
        "",
        "## Separate event-window evaluation (21 annotated Shoplifting events)",
        "",
        f"- Event-window recall: {event_metrics['event_window_recall']:.4f}.",
        f"- Whole-video recall on the same 21 videos: {event_metrics['whole_video_recall_same_21']:.4f}.",
        f"- Paired outcomes: {event_metrics['paired_outcomes']}.",
        "- No accuracy, balanced accuracy, macro F1, or false-positive rate is reported here: "
        "normal videos have no annotated event windows (-1), so any normal window would be invented.",
        "- This is a deliberate change of sampling interval for a separate diagnostic, "
        "not a change to the frozen whole-video preprocessing.",
        "",
        "## Limitations",
        "",
        "- 42 videos is a small, artificially balanced sample; it does not represent real-world shoplifting prevalence.",
        "- All normal videos are UCF-Crime test-split clips, and shoplifting split membership is verified for only 21 videos.",
        "- Recording-group IDs for UCF-Crime are unavailable; potential overlap between source recordings cannot be assessed.",
        "- Scene, camera, resolution, duration, and label-construction differences from the original Zenodo dataset are substantial.",
        "- The eight-frame aggregate ignores motion and temporal order; decision scores are uncalibrated margins, not probabilities.",
        "",
        "## Conclusion",
        "",
        "The frozen pipeline processes UCF-Crime videos without error. The metrics above describe "
        "performance on one small balanced external sample only. They are not sufficient to declare "
        "good or poor generalization: sampling coverage, scene/recording bias, and the 42-video "
        "sample size must be considered together with the metrics.",
        "",
        "## Outputs",
        "",
    ]
    report.extend(f"- `{name}`" for name in outputs)
    report.append("")
    (OUT_DIR / "report.md").write_text("\n".join(report), encoding="utf-8")

    print("Compatibility: frozen model loaded and verified")
    print(f"Selection: {len(manifest_rows)} videos, seed {SEED}")
    print(
        "Whole-video: "
        f"acc={whole_metrics['accuracy']:.4f} "
        f"bal_acc={whole_metrics['balanced_accuracy']:.4f} "
        f"macroF1={whole_metrics['f1_macro']:.4f} "
        f"TN/FP/FN/TP={cm[0][0]}/{cm[0][1]}/{cm[1][0]}/{cm[1][1]}"
    )
    print(
        f"Temporal: {temporal_summary['videos_with_sampled_frame_in_event1']}/"
        f"{temporal_summary['n_videos']} events sampled"
    )
    print(f"Event-window recall: {event_metrics['event_window_recall']:.4f}")
    print(f"Protected artifacts unchanged: {unchanged}")
    print(f"Elapsed: {run_metadata['elapsed_seconds']:.1f} s")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
