from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import preprocess as pp
from src.config import FEATURE_DIM, FRAME_SIZE


def make_test_video(path: Path, frames: int = 12, width: int = 64, height: int = 48) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height)
    )
    assert writer.isOpened(), "Could not create synthetic test video"
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), (index * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def sample_row(video_path: str = "normal/normal/example.mp4") -> pd.Series:
    return pd.Series(
        {
            "video_path": video_path,
            "label": "Normal",
            "split": "train",
            "source_group": "main1",
            "sample_hash": "abc123",
            "size_bytes": 12345,
        }
    )


def sample_metadata() -> dict:
    return {
        "frame_count": 120,
        "frames_used": 8,
        "frame_indices": [0, 17, 34, 51, 68, 85, 102, 119],
        "fps": 30.0,
        "width": 640,
        "height": 352,
    }


def expected_values(row: pd.Series, extraction_hash: str = "hash") -> dict:
    return {
        "video_path": str(row["video_path"]),
        "label": str(row["label"]),
        "split": str(row["split"]),
        "source_group": str(row["source_group"]),
        "config_hash": extraction_hash,
        "sample_hash": str(row["sample_hash"]),
        "size_bytes": int(row["size_bytes"]),
    }


def test_evenly_spaced_indices():
    indices = pp.evenly_spaced_indices(100, 8)
    assert len(indices) == 8
    assert indices[0] == 0
    assert indices[-1] == 99
    assert len(set(indices)) == 8
    assert indices == sorted(indices)

    short = pp.evenly_spaced_indices(5, 8)
    assert len(short) == 5
    assert short == [0, 1, 2, 3, 4]

    with pytest.raises(pp.ExtractionError):
        pp.evenly_spaced_indices(0, 8)


def test_build_transform_shape():
    transform = pp.build_transform()
    image = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    tensor = transform(image)
    assert tuple(tensor.shape) == (3, FRAME_SIZE, FRAME_SIZE)
    assert torch.isfinite(tensor).all()


def test_cache_key_depends_on_config_and_video():
    base = pp.cache_key("normal/x.mp4", "hash", 100, "config-a")
    assert base != pp.cache_key("normal/x.mp4", "hash", 100, "config-b")
    assert base != pp.cache_key("normal/y.mp4", "hash", 100, "config-a")
    assert base != pp.cache_key("normal/x.mp4", "other", 100, "config-a")
    assert base != pp.cache_key("normal/x.mp4", "hash", 101, "config-a")


def test_cache_roundtrip_and_validation(tmp_path):
    row = sample_row()
    metadata = sample_metadata()
    feature = np.linspace(-1, 1, FEATURE_DIM, dtype=np.float32)
    cache_path = tmp_path / "feature.npz"

    pp.save_cached_feature(cache_path, feature, row, "hash", metadata)
    loaded, loaded_metadata, reason = pp.load_cached_feature(
        cache_path, expected_values(row)
    )
    assert reason is None
    assert loaded is not None
    np.testing.assert_allclose(loaded, feature)
    assert loaded_metadata["frame_count"] == 120
    assert loaded_metadata["frame_indices"] == metadata["frame_indices"]

    _, _, reason = pp.load_cached_feature(
        cache_path, expected_values(row, extraction_hash="other")
    )
    assert reason is not None and "config_hash mismatch" in reason

    wrong_label = expected_values(row)
    wrong_label["label"] = "Shoplifting"
    _, _, reason = pp.load_cached_feature(cache_path, wrong_label)
    assert reason is not None and "label mismatch" in reason

    bad_feature = np.full(FEATURE_DIM, np.nan, dtype=np.float32)
    nan_path = tmp_path / "nan.npz"
    pp.save_cached_feature(nan_path, bad_feature, row, "hash", metadata)
    _, _, reason = pp.load_cached_feature(nan_path, expected_values(row))
    assert reason is not None and "non-finite" in reason

    bad_shape_path = tmp_path / "shape.npz"
    pp.save_cached_feature(
        bad_shape_path, np.zeros(10, dtype=np.float32), row, "hash", metadata
    )
    _, _, reason = pp.load_cached_feature(bad_shape_path, expected_values(row))
    assert reason is not None and "bad feature shape" in reason


def test_extract_video_features_from_synthetic_video(tmp_path):
    video_path = make_test_video(tmp_path / "synthetic.avi", frames=12)
    device = torch.device("cpu")
    model, transform, info = pp.load_extractor(device)
    assert info["raw_feature_dim"] == 512

    feature, metadata = pp.extract_video_features(
        video_path, model, transform, device, n_frames=4
    )
    assert feature.shape == (FEATURE_DIM,)
    assert feature.dtype == np.float32
    assert np.isfinite(feature).all()
    assert metadata["frames_used"] == 4
    assert len(metadata["frame_indices"]) == 4
    assert metadata["frame_count"] == 12
    assert metadata["frame_indices"][0] == 0
    assert metadata["frame_indices"][-1] == 11


def test_extract_video_frame_features_match_pooled_features(tmp_path):
    video_path = make_test_video(tmp_path / "synthetic_frames.avi", frames=12)
    device = torch.device("cpu")
    model, transform, _ = pp.load_extractor(device)

    frame_features, frame_metadata = pp.extract_video_frame_features(
        video_path, model, transform, device, n_frames=4
    )
    feature, pooled_metadata = pp.extract_video_features(
        video_path, model, transform, device, n_frames=4
    )

    assert frame_features.shape == (4, 512)
    assert frame_features.dtype == np.float32
    assert np.isfinite(frame_features).all()
    assert frame_metadata["frames_used"] == 4
    assert pooled_metadata["frame_indices"] == frame_metadata["frame_indices"]

    pooled_from_frames = np.concatenate(
        [
            frame_features.mean(axis=0, dtype=np.float32),
            frame_features.std(axis=0, dtype=np.float32),
        ]
    )
    np.testing.assert_allclose(feature, pooled_from_frames, rtol=1e-5, atol=1e-6)


def test_missing_video_raises_clear_error(tmp_path):
    with pytest.raises(pp.ExtractionError, match="does not exist"):
        pp.extract_video_features(
            tmp_path / "missing.mp4", model=None, transform=None, device=torch.device("cpu")
        )


def test_real_manifests_match_and_test_is_locked():
    labels, manifest, split_map = pp.load_manifests()
    assert len(labels) == 794
    assert len(split_map) == 794
    assert manifest["test_set"]["locked"] is True
    assert set(labels.loc[labels["readable"], "video_path"]) == set(split_map)
    frequent = labels["label"].value_counts().to_dict()
    assert frequent == {"Shoplifting": 431, "Normal": 363}
