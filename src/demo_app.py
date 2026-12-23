"""Local Streamlit demonstration for the frozen LinearSVC baseline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import VIDEO_EXTENSIONS
from src.demo import (
    DEMO_WARNING,
    DemoError,
    load_reference_model,
    predict_video,
)
from src.preprocess import load_extractor


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_reference_model()


@st.cache_resource(show_spinner=False)
def cached_extractor():
    return load_extractor(torch.device("cpu"))


def save_uploaded_video(uploaded) -> Path:
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded.read())
        return Path(handle.name)


def main() -> None:
    st.set_page_config(
        page_title="Local Shoplifting Baseline Demo",
        layout="centered",
    )
    st.title("Local CCTV Shoplifting Baseline Demo")
    st.caption(
        "Local research demonstration using the frozen LinearSVC baseline. "
        "No video, frame, or dataset content is sent to an external service."
    )
    st.warning(DEMO_WARNING)

    try:
        pipeline, metadata = cached_model()
        extractor = cached_extractor()
    except DemoError as exc:
        st.error(f"The local model could not be loaded: {exc}")
        return

    with st.sidebar:
        st.header("Model")
        st.write(f"Version: `{metadata['model_version']}`")
        st.write("Pipeline: `StandardScaler` + `LinearSVC(C=0.0001)`")
        st.write("Features: 8-frame ResNet-18 mean + standard deviation")
        st.write("Test set locked: `True`")
        st.write("This demo does not retrain or tune the model.")

    st.subheader("Choose a local video")
    uploaded = st.file_uploader(
        "Choose a video from this computer",
        type=sorted(extension.lstrip(".") for extension in VIDEO_EXTENSIONS),
        help="The file is processed locally in this running app.",
    )
    path_text = st.text_input(
        "Or enter a local video path",
        placeholder=r"C:\path\to\video.mp4",
    )

    if uploaded is not None:
        st.video(uploaded)
    elif path_text.strip():
        preview_path = Path(path_text.strip()).expanduser()
        if preview_path.exists() and preview_path.is_file():
            st.video(str(preview_path))
        else:
            st.info("The local path does not exist or is not a file.")

    if uploaded is None and not path_text.strip():
        st.info("Choose a video or enter a local path, then run the classification.")
        return

    if st.button("Classify local video", type="primary"):
        temporary_path: Path | None = None
        try:
            if uploaded is not None:
                temporary_path = save_uploaded_video(uploaded)
                video_path = temporary_path
            else:
                video_path = Path(path_text.strip()).expanduser()
            result = predict_video(
                video_path,
                pipeline=pipeline,
                metadata=metadata,
                extractor=extractor,
            )
        except DemoError as exc:
            st.error(f"Could not classify this video: {exc}")
        else:
            st.subheader("Result")
            left, right = st.columns(2)
            left.metric("Predicted dataset label", result["predicted_label"])
            right.metric("Decision-function score", f"{result['decision_score']:+.6f}")
            st.write(f"**Score direction:** {result['score_direction']}")
            st.info(result["score_interpretation"])
            st.caption(
                "A positive score favours Shoplifting and a negative score favours "
                "Normal. The score is not a probability and is not calibrated."
            )
            with st.expander("Model and preprocessing details"):
                st.json(
                    {
                        "model_version": result["model_version"],
                        "model_sha256": result["model_sha256"],
                        "score_type": result["score_type"],
                        "score_threshold": result["score_threshold"],
                        "score_is_probability": result["score_is_probability"],
                        "score_is_calibrated": result["score_is_calibrated"],
                        "frames_used": result["frames_used"],
                        "frame_count": result["frame_count"],
                        "duration_seconds": result["duration_seconds"],
                        "preprocessing": result["preprocessing"],
                        "retrained": result["retrained"],
                        "split_modified": result["split_modified"],
                        "labels_used_for_prediction": result[
                            "labels_used_for_prediction"
                        ],
                    }
                )
            st.warning(DEMO_WARNING)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
