from __future__ import annotations

import __main__
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

import src.accuracy_runner as ar
from src.config import CLASS_NAMES, VIDEO_EXTENSIONS
from src.temporal_model import TemporalVideoClassifier
from src.v2 import inference as v2inference
from src.v2.paths import BEST_JSON

__main__.train_temporal = ar.train_temporal


@st.cache_resource(show_spinner=False)
def load_selected_context():
    selected = ar.read_json(ar.SELECTED_JSON)
    if selected.get("kind") != "single" or len(selected.get("names", [])) != 1:
        raise RuntimeError("The app requires a single-model validation selection")
    name = selected["names"][0]
    state_path = ar.MODEL_DIR / f"{name}.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    config = state["config"]
    feature_value = str(config["features"])
    feature_path = Path(feature_value)
    if not feature_path.is_absolute():
        feature_path = ar.PROJECT_ROOT / feature_path
    with np.load(feature_path, allow_pickle=True) as payload:
        frames_per_video = int(payload["frames_per_video"])
    backbone = backbone_for_feature_file(feature_path.name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalVideoClassifier(
        input_dim=int(np.asarray(state["scaler_mean"]).shape[0]),
        architecture=str(config["architecture"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    backbone_model, feature_dim = ar.build_backbone(backbone, device)
    mean = torch.tensor(ar.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ar.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    if feature_dim != int(np.asarray(state["scaler_mean"]).shape[0]):
        raise RuntimeError("Saved model and backbone feature dimensions differ")
    return {
        "selected": selected,
        "name": name,
        "feature_file": feature_path.name,
        "backbone": backbone,
        "frames_per_video": frames_per_video,
        "device": device,
        "model": model,
        "backbone_model": backbone_model,
        "mean": mean,
        "std": std,
        "scaler_mean": np.asarray(state["scaler_mean"], dtype=np.float32),
        "scaler_scale": np.asarray(state["scaler_scale"], dtype=np.float32),
        "threshold": float(selected["threshold"]),
    }


def backbone_for_feature_file(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("resnet50"):
        return "resnet50"
    if lowered.startswith("convnext"):
        return "convnext_tiny"
    raise RuntimeError(f"Unsupported feature file for local prediction: {name}")


@st.cache_data(show_spinner=False, ttl="1m")
def load_experiments() -> pd.DataFrame:
    if not ar.EXPERIMENTS_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(ar.EXPERIMENTS_CSV)


@st.cache_data(show_spinner=False, ttl="1m")
def load_final_metrics() -> dict | None:
    if not ar.FINAL_METRICS_JSON.exists():
        return None
    return ar.read_json(ar.FINAL_METRICS_JSON)


def validation_table(experiments: pd.DataFrame) -> pd.DataFrame:
    if experiments.empty or "stage" not in experiments.columns:
        return pd.DataFrame()
    rows = experiments[experiments["stage"] == "validation"].copy()
    rows = rows.sort_values(
        ["accuracy", "f1_macro", "roc_auc"], ascending=False
    )
    columns = [
        "experiment_id",
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "roc_auc",
        "threshold",
        "epochs",
    ]
    columns = [column for column in columns if column in rows.columns]
    return rows[columns].head(10).reset_index(drop=True)


def cv_table(experiments: pd.DataFrame) -> pd.DataFrame:
    if experiments.empty or "stage" not in experiments.columns:
        return pd.DataFrame()
    rows = experiments[
        (experiments["stage"] == "cv")
        & (~experiments["experiment_id"].astype(str).str.endswith("_oof"))
    ].copy()
    rows = rows.sort_values("accuracy", ascending=False)
    columns = [
        "experiment_id",
        "accuracy",
        "f1_macro",
        "balanced_accuracy",
        "roc_auc",
        "epochs",
    ]
    columns = [column for column in columns if column in rows.columns]
    return rows[columns].reset_index(drop=True)


def save_uploaded_video(uploaded) -> Path:
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded.getbuffer())
        return Path(handle.name)


def predict_video(video_path: Path, context: dict) -> tuple[float, str]:
    frames = ar.decode_uniform_frames(video_path, int(context["frames_per_video"]))
    features = ar.extract_from_frames(
        frames[None],
        context["backbone_model"],
        context["device"],
        context["mean"],
        context["std"],
        batch_size=max(1, int(context["frames_per_video"])),
    )
    features = (
        (features - context["scaler_mean"]) / context["scaler_scale"]
    ).astype(np.float32)
    probabilities = ar.predict_temporal(
        context["model"], features, context["device"], batch_size=1
    )
    probability = float(probabilities[0, 1])
    label = CLASS_NAMES[int(probability >= context["threshold"])]
    return probability, label


def format_metric(value, digits: int = 4) -> str:
    if value is None:
        return "not available"
    return f"{float(value):.{digits}f}"


def main() -> None:
    st.set_page_config(
        page_title="CCTV action classifier",
        page_icon=":material/videocam:",
        layout="wide",
    )
    st.title("CCTV action classifier")
    st.caption(
        "Local research dashboard for the validation-selected temporal model. "
        "No video, frame, or dataset content is sent to an external service."
    )
    st.warning(
        "Research output only. Do not use this model for surveillance, accusation, "
        "or automated decisions about people."
    )

    model_version = st.radio(
        "Model version",
        ["v1 frozen model", "v2 repeated-CV model"],
        horizontal=True,
    )
    v2_pipeline = None
    if model_version == "v2 repeated-CV model":
        try:
            with st.spinner("Loading the v2 repeated-CV model"):
                v2_pipeline = v2inference.load_pipeline()
        except Exception as exc:
            st.error(f"The v2 model could not be loaded: {exc}")
            return
        payload = v2_pipeline["payload"]
        context = {
            "name": payload["experiment"],
            "feature_file": Path(payload["feature_path"]).name,
            "backbone": Path(payload["feature_path"]).stem.split("_")[0],
            "frames_per_video": "feature pipeline",
            "device": v2_pipeline["device"],
            "threshold": float(payload["threshold"]),
            "frozen": "v2 repeated group CV",
        }
        selected = payload
        selected_metrics = {
            "accuracy": payload.get("cv_nested_accuracy_mean"),
            "f1_macro": payload.get("cv_nested_f1_macro_mean"),
            "roc_auc": None,
        }
    else:
        try:
            with st.spinner("Loading the selected model"):
                context = load_selected_context()
        except Exception as exc:
            st.error(f"The selected model could not be loaded: {exc}")
            return
        selected = context["selected"]
        selected_metrics = selected.get("validation_metrics", {})
    final_metrics = load_final_metrics()
    experiments = load_experiments()

    with st.sidebar:
        st.header("Selected model")
        st.write(f"Experiment: `{context['name']}`")
        st.write(f"Features: `{context['feature_file']}`")
        st.write(f"Backbone: `{context['backbone']}`")
        st.write(f"Frames: `{context['frames_per_video']}`")
        st.write(f"Device: `{context['device']}`")
        st.write(f"Threshold: `{context['threshold']:.3f}`")
        st.write(
            f"Frozen: `{context.get('frozen', selected.get('created_utc', 'unknown'))}`"
        )
        st.caption(
            "Selected by v2 repeated group CV; this is not a new held-out test."
            if v2_pipeline is not None
            else "Selection used validation data only."
        )

    overview, diagnostics, prediction = st.tabs(
        ["Overview", "Diagnostics", "Local prediction"]
    )

    with overview:
        metric_prefix = "CV" if v2_pipeline is not None else "Validation"
        st.subheader("Repeated group CV" if v2_pipeline is not None else "Validation selection")
        with st.container(horizontal=True):
            st.metric(
                f"{metric_prefix} accuracy",
                format_metric(selected_metrics.get("accuracy")),
                border=True,
            )
            st.metric(
                f"{metric_prefix} macro F1",
                format_metric(selected_metrics.get("f1_macro")),
                border=True,
            )
            st.metric(
                f"{metric_prefix} ROC-AUC",
                format_metric(selected_metrics.get("roc_auc")),
                border=True,
            )
            st.metric(
                f"{metric_prefix} threshold",
                f"{context['threshold']:.3f}",
                border=True,
            )

        st.subheader("Held-out test")
        if final_metrics is None:
            st.info(
                "The final held-out test has not been evaluated yet. "
                "Validation accuracy is not test accuracy."
            )
        else:
            metrics = final_metrics.get("metrics", {})
            with st.container(horizontal=True):
                st.metric(
                    "Test accuracy",
                    format_metric(metrics.get("accuracy")),
                    border=True,
                )
                st.metric(
                    "Test balanced accuracy",
                    format_metric(metrics.get("balanced_accuracy")),
                    border=True,
                )
                st.metric(
                    "Test macro F1",
                    format_metric(metrics.get("f1_macro")),
                    border=True,
                )
                st.metric(
                    "Test ROC-AUC",
                    format_metric(metrics.get("roc_auc")),
                    border=True,
                )
            st.caption(f"Evaluated: `{final_metrics.get('timestamp', 'unknown')}`")

        st.subheader("Interpretation")
        if v2_pipeline is not None:
            st.write(
                "This v2 result is the mean of repeated group-aware cross-validation "
                "over the full 794-video pool. It is not a new untouched test result; "
                "the spent final test split was not reused for selection or evaluation."
            )
        else:
            st.write(
                "The selected model reached 85.09% on a small validation split, but "
                "group-aware cross-validation was around 72.8% for this feature and "
                "model family. Treat the validation result as optimistic until the "
                "single held-out test evaluation is complete."
            )

    with diagnostics:
        st.subheader("Top validation experiments")
        validation = validation_table(experiments)
        if validation.empty:
            st.info("No validation experiments are logged.")
        else:
            st.dataframe(
                validation,
                hide_index=True,
                alt="Top validation experiments ranked by accuracy",
            )

        st.subheader("Group-aware cross-validation")
        cross_validation = cv_table(experiments)
        if cross_validation.empty:
            st.info("No cross-validation experiments are logged.")
        else:
            st.dataframe(
                cross_validation,
                hide_index=True,
                alt="Group-aware cross-validation results sorted by mean accuracy",
            )

        st.subheader("Full experiment log")
        if experiments.empty:
            st.info("No experiments are logged.")
        else:
            st.dataframe(
                experiments,
                hide_index=True,
                alt="Full logged experiment history",
            )

    with prediction:
        st.subheader("Classify a local video")
        st.caption(
            "The file is processed with the exact selected feature pipeline and "
            "its nested/out-of-fold selected threshold. The output is a model "
            "probability, not evidence of wrongdoing."
        )
        uploaded = st.file_uploader(
            "Choose a video from this computer",
            type=sorted(extension.lstrip(".") for extension in VIDEO_EXTENSIONS),
            help="The file stays in this running app and is deleted after prediction.",
        )
        if uploaded is None:
            st.info("Choose a video, then run the classification.")
            return
        st.video(uploaded, alt="Uploaded video preview")
        if st.button("Classify video", type="primary", icon=":material/play_arrow:"):
            temporary_path: Path | None = None
            try:
                temporary_path = save_uploaded_video(uploaded)
                if v2_pipeline is None:
                    probability, label = predict_video(temporary_path, context)
                else:
                    probability, label = v2inference.predict_video_v2(
                        temporary_path, v2_pipeline
                    )
            except Exception as exc:
                st.error(f"Could not classify this video: {exc}")
            else:
                left, right = st.columns(2)
                left.metric("Predicted label", label, border=True)
                right.metric(
                    "Shoplifting probability",
                    f"{probability:.4f}",
                    border=True,
                )
                st.caption(
                    f"Decision rule: probability >= {context['threshold']:.3f} "
                    f"predicts Shoplifting. Classes: {', '.join(CLASS_NAMES)}."
                )
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
