from __future__ import annotations

import numpy as np

from src.v2 import data as v2data


def test_center_transform_removes_each_video_temporal_mean():
    X = np.random.default_rng(0).normal(size=(6, 8, 4)).astype(np.float32)
    centered, mask = v2data.transform_features(X, "center")
    assert centered.shape == X.shape
    assert mask.shape == (6, 8) and mask.all()
    assert np.allclose(centered.mean(axis=1), 0.0, atol=1.0e-6)


def test_diff_transform_uses_adjacent_differences():
    X = np.arange(6 * 8 * 4, dtype=np.float32).reshape(6, 8, 4) / 100.0
    differenced, mask = v2data.transform_features(X, "diff")
    assert differenced.shape == (6, 7, 4)
    assert mask.shape == (6, 7) and mask.all()
    assert np.allclose(differenced[0, 3], X[0, 4] - X[0, 3], atol=1.0e-6)


def test_center_diff_transform_concatenates_and_masks_padding():
    X = np.random.default_rng(1).normal(size=(3, 5, 6)).astype(np.float32)
    combined, mask = v2data.transform_features(X, "center_diff")
    assert combined.shape == (3, 5, 12)
    assert mask.shape == (3, 5)
    assert not mask[:, -1].any()
    assert np.allclose(combined[:, :, :6].mean(axis=1), 0.0, atol=1.0e-6)


def test_raw_transform_preserves_input():
    X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    raw, mask = v2data.transform_features(X, "raw")
    assert np.array_equal(raw, X)
    assert mask.all()
