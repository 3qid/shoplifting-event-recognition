import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.config import CLASS_NAMES, FEATURE_DIM, FEATURES_MANIFEST, MODEL_METADATA
from src.demo import (
    DEMO_WARNING,
    SCORE_EXPLANATION,
    DemoError,
    format_result_text,
    load_reference_model,
    main,
    predict_video,
)


def make_test_video(path: Path, frames: int = 12) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((48, 64, 3), (index * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture(scope="session")
def reference_model():
    return load_reference_model()


@pytest.fixture(scope="session")
def extractor():
    from src.preprocess import load_extractor

    return load_extractor(torch.device("cpu"))


def test_reference_model_loads_with_verified_contract(reference_model):
    pipeline, metadata = reference_model
    assert list(pipeline.named_steps) == ["scaler", "classifier"]
    assert [str(value) for value in pipeline.classes_] == list(CLASS_NAMES)
    assert pipeline.named_steps["scaler"].mean_.shape == (FEATURE_DIM,)
    assert pipeline.named_steps["scaler"].n_samples_seen_ == 562
    assert metadata["selected_candidate"] == "linsvc_c0.0001"
    assert metadata["score_type"] == "decision_function"


def test_public_feature_manifest_is_portable():
    manifest = json.loads(FEATURES_MANIFEST.read_text(encoding="utf-8"))
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))

    assert FEATURES_MANIFEST.name == "features_manifest.public.json"
    assert manifest["config_hash"] == metadata["feature"]["feature_config_hash"]
    assert manifest["cache"]["directory"] == "data/processed/features"
    for value in manifest["outputs"].values():
        assert not Path(value).is_absolute()
        assert "\\" not in value
        assert not value.startswith("C:")

    text = FEATURES_MANIFEST.read_text(encoding="utf-8")
    home = Path.home()
    for marker in (str(home), home.as_posix(), home.name):
        assert marker not in text


def test_model_hash_mismatch_is_rejected(tmp_path):
    from shutil import copyfile

    from src.config import MODEL_PIPELINE

    bad_model = tmp_path / "bad_model.joblib"
    copyfile(MODEL_PIPELINE, bad_model)
    with bad_model.open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(DemoError, match="hash does not match"):
        load_reference_model(
            model_path=bad_model,
            metadata_path=MODEL_METADATA,
            feature_manifest_path=FEATURES_MANIFEST,
        )


def test_predict_video_returns_label_score_and_warning(
    tmp_path, reference_model, extractor
):
    pipeline, metadata = reference_model
    video_path = make_test_video(tmp_path / "synthetic.mp4")
    result = predict_video(
        video_path,
        pipeline=pipeline,
        metadata=metadata,
        extractor=extractor,
    )

    assert result["predicted_label"] in CLASS_NAMES
    assert result["dataset_label"] == result["predicted_label"]
    assert np.isfinite(result["decision_score"])
    assert result["score_type"] == "decision_function"
    assert result["score_threshold"] == 0.0
    assert result["score_is_probability"] is False
    assert result["score_is_calibrated"] is False
    assert "not a calibrated probability" in result["score_interpretation"]
    assert result["warning"] == DEMO_WARNING
    assert "not proof of theft" in result["warning"]
    assert result["frames_used"] == 8
    assert len(result["frame_indices"]) == 8
    assert result["preprocessing"]["feature_dim"] == FEATURE_DIM
    assert result["retrained"] is False
    assert result["split_modified"] is False
    assert result["labels_used_for_prediction"] is False
    assert "true_label" not in result

    expected = (
        result["positive_class"]
        if result["decision_score"] > 0
        else result["negative_class"]
    )
    assert result["predicted_label"] == expected

    text = format_result_text(result)
    assert "Predicted dataset label:" in text
    assert "Model decision score:" in text
    assert DEMO_WARNING in text


def test_missing_video_and_bad_extension_have_clear_errors(tmp_path):
    with pytest.raises(DemoError, match="does not exist"):
        predict_video(tmp_path / "missing.mp4")

    text_file = tmp_path / "notes.txt"
    text_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(DemoError, match="Unsupported video extension"):
        predict_video(text_file)


def test_corrupt_video_is_reported_as_demo_error(
    tmp_path, reference_model, extractor
):
    pipeline, metadata = reference_model
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real video")

    with pytest.raises(DemoError, match="Could not process the video"):
        predict_video(
            corrupt,
            pipeline=pipeline,
            metadata=metadata,
            extractor=extractor,
        )


def test_cli_error_path_returns_nonzero(tmp_path, capsys):
    missing = tmp_path / "missing.mp4"
    code = main([str(missing)])
    captured = capsys.readouterr()
    assert code == 2
    assert "Demo error" in captured.err
    assert "does not exist" in captured.err


def test_cli_accepts_video_option(tmp_path, capsys):
    missing = tmp_path / "missing.mp4"
    code = main(["--video", str(missing)])
    captured = capsys.readouterr()
    assert code == 2
    assert "Demo error" in captured.err
    assert "does not exist" in captured.err


def test_score_explanation_is_not_probability_language():
    assert "not a calibrated probability" in SCORE_EXPLANATION
    assert "confidence estimate" in SCORE_EXPLANATION
    assert "evidence of intent" in SCORE_EXPLANATION
