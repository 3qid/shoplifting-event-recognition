"""Local demonstration of the frozen LinearSVC baseline.

The demo loads the saved Phase 4/5 model, sends one local video through the
existing Phase 3 preprocessing, and reports the dataset label plus the raw
LinearSVC decision-function margin. It never trains, tunes, reads dataset labels,
or modifies the locked split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_DIM,
    FEATURES_MANIFEST,
    FRAMES_PER_VIDEO,
    FRAME_SIZE,
    MODEL_METADATA,
    MODEL_PIPELINE,
    RESIZE_SIZE,
    VIDEO_EXTENSIONS,
    relative_posix,
)
from src.preprocess import (  # noqa: E402
    ExtractionError,
    extract_video_features,
    load_extractor,
)

DEMO_WARNING = (
    "EXPERIMENTAL CLASSIFICATION ONLY. This output is not proof of theft, "
    "criminal intent, or any other wrongdoing. It is a research baseline on a "
    "small dataset and must not be used to accuse, monitor, or make decisions "
    "about people."
)
SCORE_EXPLANATION = (
    "The model score is the raw LinearSVC decision-function margin. Positive "
    "values favour Shoplifting and negative values favour Normal. Its magnitude "
    "is distance from the model's decision boundary, not a calibrated probability, "
    "confidence estimate, or evidence of intent."
)


class DemoError(RuntimeError):
    """Raised when the local demonstration cannot produce a valid prediction."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_reference_model(
    model_path: Path = MODEL_PIPELINE,
    metadata_path: Path = MODEL_METADATA,
    feature_manifest_path: Path = FEATURES_MANIFEST,
):
    """Load and verify the frozen reference model and preprocessing metadata."""
    for path in (model_path, metadata_path, feature_manifest_path):
        if not path.exists():
            raise DemoError(f"Required artifact is missing: {relative_posix(path)}")

    metadata = read_json(metadata_path)
    feature_manifest = read_json(feature_manifest_path)
    expected_hash = metadata.get("pipeline_sha256")
    actual_hash = sha256_file(model_path)
    if actual_hash != expected_hash:
        raise DemoError(
            "The saved model hash does not match model_metadata.json. "
            "Refusing to make a prediction."
        )
    if metadata.get("feature", {}).get("feature_config_hash") != feature_manifest.get(
        "config_hash"
    ):
        raise DemoError(
            "The model metadata and feature manifest disagree about the "
            "preprocessing configuration."
        )
    if int(metadata["feature"]["feature_dim"]) != FEATURE_DIM:
        raise DemoError("The model metadata does not describe 1024-d features.")

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise DemoError(f"Could not load the saved model: {exc}") from exc

    if list(getattr(pipeline, "named_steps", {})) != ["scaler", "classifier"]:
        raise DemoError("The saved model is not the expected scaler + classifier pipeline.")
    if [str(value) for value in getattr(pipeline, "classes_", [])] != list(CLASS_NAMES):
        raise DemoError("The saved model classes do not match the project classes.")
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(scaler, "mean_") or int(scaler.mean_.shape[0]) != FEATURE_DIM:
        raise DemoError("The saved scaler was not fitted for 1024-d features.")
    if not hasattr(classifier, "decision_function"):
        raise DemoError("The saved classifier has no decision_function.")

    return pipeline, metadata


def validate_video_path(video_path: str | Path) -> Path:
    path = Path(video_path).expanduser()
    if not path.exists():
        raise DemoError(f"Video file does not exist: {path}")
    if not path.is_file():
        raise DemoError(f"Video path is not a file: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise DemoError(f"Unsupported video extension '{path.suffix}'. Supported: {supported}")
    return path.resolve()


def predict_video(
    video_path: str | Path,
    pipeline=None,
    metadata: dict | None = None,
    extractor=None,
    device: str | torch.device = "cpu",
) -> dict:
    """Predict one local video with the frozen reference model."""
    path = validate_video_path(video_path)
    if pipeline is None or metadata is None:
        pipeline, metadata = load_reference_model()

    device_object = torch.device(device)
    if extractor is None:
        extractor = load_extractor(device_object)
    feature_model, transform, _ = extractor

    try:
        feature, frame_metadata = extract_video_features(
            path,
            feature_model,
            transform,
            device_object,
            n_frames=FRAMES_PER_VIDEO,
        )
    except ExtractionError as exc:
        raise DemoError(f"Could not process the video: {exc}") from exc
    except Exception as exc:
        raise DemoError(f"Unexpected video-processing failure: {exc}") from exc

    feature = np.asarray(feature, dtype=np.float32)
    if feature.shape != (FEATURE_DIM,) or not np.isfinite(feature).all():
        raise DemoError("The extracted feature vector is invalid.")
    matrix = feature.reshape(1, -1)

    try:
        predicted_label = str(pipeline.predict(matrix)[0])
        score = float(pipeline.decision_function(matrix)[0])
    except Exception as exc:
        raise DemoError(f"The saved model could not score the video: {exc}") from exc
    if not np.isfinite(score):
        raise DemoError("The model returned a non-finite decision score.")
    if predicted_label not in CLASS_NAMES:
        raise DemoError(f"The model returned an unexpected label: {predicted_label}")

    negative_class = str(pipeline.classes_[0])
    positive_class = str(pipeline.classes_[1])
    expected_label = positive_class if score > 0 else negative_class
    if predicted_label != expected_label:
        raise DemoError(
            "The saved model's label and decision-function sign disagree; "
            "refusing to display an inconsistent result."
        )

    if score > 0:
        direction = "positive, leaning Shoplifting"
    elif score < 0:
        direction = "negative, leaning Normal"
    else:
        direction = "exactly zero, on the decision boundary"

    frame_count = int(frame_metadata["frame_count"])
    fps = float(frame_metadata["fps"])
    duration = frame_count / fps if fps > 0 else None

    return {
        "video_path": relative_posix(path)
        if path.is_relative_to(PROJECT_ROOT)
        else str(path),
        "video_name": path.name,
        "predicted_label": predicted_label,
        "dataset_label": predicted_label,
        "decision_score": score,
        "score_type": "decision_function",
        "score_threshold": 0.0,
        "score_direction": direction,
        "score_magnitude": abs(score),
        "score_is_probability": False,
        "score_is_calibrated": False,
        "score_interpretation": SCORE_EXPLANATION,
        "warning": DEMO_WARNING,
        "negative_class": negative_class,
        "positive_class": positive_class,
        "model_version": metadata["model_version"],
        "model_sha256": metadata["pipeline_sha256"],
        "feature_config_hash": metadata["feature"]["feature_config_hash"],
        "frames_used": int(frame_metadata["frames_used"]),
        "frame_indices": list(frame_metadata["frame_indices"]),
        "frame_count": frame_count,
        "fps": fps,
        "duration_seconds": round(duration, 3) if duration is not None else None,
        "preprocessing": {
            "model": "resnet18",
            "weights": "IMAGENET1K_V1",
            "frames_per_video": FRAMES_PER_VIDEO,
            "resize_size": RESIZE_SIZE,
            "center_crop_size": FRAME_SIZE,
            "pooling": "mean + standard deviation",
            "feature_dim": FEATURE_DIM,
        },
        "retrained": False,
        "split_modified": False,
        "labels_used_for_prediction": False,
    }


def format_result_text(result: dict) -> str:
    score = result["decision_score"]
    lines = [
        f"Video: {result['video_name']}",
        f"Predicted dataset label: {result['predicted_label']}",
        f"Model decision score: {score:+.6f}",
        f"Score direction: {result['score_direction']}",
        f"Score interpretation: {result['score_interpretation']}",
        f"Frames used: {result['frames_used']} of {result['frame_count']}",
        f"Model version: {result['model_version']}",
        "",
        result["warning"],
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Path to one local video file.")
    parser.add_argument(
        "--video",
        dest="video_option",
        help="Path to one local video file (alternative to the positional path).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full JSON result.")
    parser.add_argument("--device", default="cpu", help="Torch device, default cpu.")
    args = parser.parse_args(argv)

    video = args.video_option or args.video
    if not video:
        parser.error("provide a video path, either positionally or with --video")

    try:
        result = predict_video(video, device=args.device)
    except DemoError as exc:
        print(f"Demo error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_result_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
