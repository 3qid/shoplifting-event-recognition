from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import temporal_features as tf


def sample_row(path: str, label: str, split: str, group: str) -> pd.Series:
    return pd.Series(
        {
            "video_path": path,
            "label": label,
            "split": split,
            "source_group": group,
            "sample_hash": f"hash-{path}",
            "size_bytes": 1234,
        }
    )


def sample_metadata(frames: int) -> dict:
    return {
        "frame_count": 100,
        "frames_used": frames,
        "frame_indices": list(range(frames)),
        "fps": 30.0,
        "width": 640,
        "height": 352,
    }


def test_cache_roundtrip_for_frame_sequences(tmp_path):
    row = sample_row("normal/normal/example.mp4", "Normal", "train", "main1")
    frames = np.linspace(-1, 1, 4 * 512, dtype=np.float32).reshape(4, 512)
    cache_path = tmp_path / "cache.npz"

    tf.save_cached_frames(
        cache_path,
        frames,
        row,
        "config-hash",
        sample_metadata(4),
        frames_per_video=6,
    )
    loaded, metadata, reason = tf.load_cached_frames(
        cache_path,
        {
            "video_path": row["video_path"],
            "label": row["label"],
            "split": row["split"],
            "source_group": row["source_group"],
            "config_hash": "config-hash",
            "sample_hash": row["sample_hash"],
            "size_bytes": int(row["size_bytes"]),
        },
        frames_per_video=6,
    )

    assert reason is None
    assert loaded is not None
    np.testing.assert_allclose(loaded, frames)
    assert metadata["frames_used"] == 4
    assert metadata["frame_indices"] == [0, 1, 2, 3]


def test_cache_rejects_config_mismatch(tmp_path):
    row = sample_row("normal/normal/example.mp4", "Normal", "train", "main1")
    frames = np.zeros((3, 512), dtype=np.float32)
    cache_path = tmp_path / "cache.npz"
    tf.save_cached_frames(
        cache_path,
        frames,
        row,
        "config-a",
        sample_metadata(3),
        frames_per_video=6,
    )

    loaded, metadata, reason = tf.load_cached_frames(
        cache_path,
        {"config_hash": "config-b"},
        frames_per_video=6,
    )

    assert loaded is None
    assert metadata is None
    assert "config_hash mismatch" in reason


def test_combined_features_are_padded_and_masked(tmp_path, monkeypatch):
    output = tmp_path / "temporal_features.npz"
    monkeypatch.setattr(tf, "TEMPORAL_FEATURES_NPZ", output)
    monkeypatch.setattr(tf, "relative_posix", lambda path: Path(path).name)

    labels = pd.DataFrame(
        [
            {
                "video_path": "a.mp4",
                "label": "Normal",
                "split": "train",
                "source_group": "g1",
            },
            {
                "video_path": "b.mp4",
                "label": "Shoplifting",
                "split": "validation",
                "source_group": "g2",
            },
        ]
    )
    features = {
        "a.mp4": np.ones((4, 512), dtype=np.float32),
        "b.mp4": np.full((2, 512), 2.0, dtype=np.float32),
    }
    frame_indices = {"a.mp4": [0, 1, 2, 3], "b.mp4": [0, 99]}

    result = tf.build_combined_features(
        labels, features, frame_indices, "hash", frames_per_video=6
    )

    assert result["shape"] == [2, 6, 512]
    assert result["mask_matches_lengths"] is True
    assert result["lengths_min"] == 2
    assert result["lengths_max"] == 4

    with np.load(output, allow_pickle=False) as data:
        X = data["X"]
        mask = data["mask"]
        lengths = data["lengths"]
        indices = data["frame_indices"]

    assert X.shape == (2, 6, 512)
    assert np.all(X[0, 4:] == 0)
    assert np.all(X[1, 2:] == 0)
    np.testing.assert_array_equal(lengths, np.array([4, 2], dtype=np.int32))
    assert np.array_equal(mask.sum(axis=1), lengths)
    assert np.array_equal(indices[0, :4], np.arange(4))
    assert np.array_equal(indices[1, :2], np.array([0, 99]))
    assert np.all(indices[1, 2:] == -1)


def test_combined_features_reject_duplicate_paths(tmp_path, monkeypatch):
    output = tmp_path / "temporal_features.npz"
    monkeypatch.setattr(tf, "TEMPORAL_FEATURES_NPZ", output)
    monkeypatch.setattr(tf, "relative_posix", lambda path: Path(path).name)

    labels = pd.DataFrame(
        [
            {
                "video_path": "a.mp4",
                "label": "Normal",
                "split": "train",
                "source_group": "g1",
            },
            {
                "video_path": "a.mp4",
                "label": "Normal",
                "split": "train",
                "source_group": "g1",
            },
        ]
    )
    features = {"a.mp4": np.ones((2, 512), dtype=np.float32)}
    frame_indices = {"a.mp4": [0, 1]}

    with pytest.raises(RuntimeError, match="Mismatch"):
        tf.build_combined_features(
            labels, features, frame_indices, "hash", frames_per_video=4
        )


def test_parse_splits():
    assert tf.parse_splits("train,validation") == ["train", "validation"]
    assert tf.parse_splits("all") == ["train", "validation", "test"]
    with pytest.raises(ValueError, match="Unknown splits"):
        tf.parse_splits("train,holdout")
