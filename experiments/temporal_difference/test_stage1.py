from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT))

from run_stage1 import (  # noqa: E402
    adjacent_cosine_distances,
    build_temporal_matrix,
    evaluate_gate,
    paired_group_bootstrap,
    reconstructed_pooled,
    temporal_statistics,
)


def basis_frames() -> np.ndarray:
    frames = np.zeros((8, 512), dtype=np.float64)
    for index in range(8):
        frames[index, index] = 1.0
    return frames


def test_adjacent_cosine_distances_are_orthogonal() -> None:
    distances = adjacent_cosine_distances(basis_frames())
    assert distances.shape == (7,)
    assert np.allclose(distances, 0.0)


def test_adjacent_cosine_distances_are_one_for_identical_frames() -> None:
    frames = np.ones((8, 512), dtype=np.float64)
    distances = adjacent_cosine_distances(frames)
    assert np.allclose(distances, 1.0)


def test_temporal_statistics_use_expected_order_and_ddof_zero() -> None:
    cosines = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64)
    stats = temporal_statistics(cosines)
    expected = np.array(
        [
            cosines.mean(),
            cosines.std(ddof=0),
            cosines.min(),
            cosines.max(),
            np.median(cosines),
            0.1,
        ]
    )
    assert stats.shape == (6,)
    assert np.allclose(stats, expected)


def test_batched_temporal_matrix_matches_scalar_path() -> None:
    rng = np.random.default_rng(7)
    frames = rng.normal(size=(5, 8, 512))
    distances, stats = build_temporal_matrix(frames)
    assert distances.shape == (5, 7)
    assert stats.shape == (5, 6)
    for index in range(len(frames)):
        assert np.allclose(
            distances[index], adjacent_cosine_distances(frames[index])
        )
        assert np.allclose(stats[index], temporal_statistics(distances[index]))


def test_reconstructed_pooled_uses_mean_and_std() -> None:
    frames = np.arange(8 * 512, dtype=np.float64).reshape(8, 512)
    pooled = reconstructed_pooled(frames)
    assert pooled.shape == (1024,)
    assert np.allclose(pooled[:512], frames.mean(axis=0), atol=1e-6)
    assert np.allclose(pooled[512:], frames.std(axis=0, ddof=0), atol=1e-6)


def test_gate_requires_both_conditions() -> None:
    baseline_metrics = {"f1_macro": 0.70}
    candidate_metrics_pass = {"f1_macro": 0.706}
    candidate_metrics_fail = {"f1_macro": 0.704}
    baseline_group = {"group_balanced_error_rate": 0.30}
    candidate_group_pass = {"group_balanced_error_rate": 0.304}
    candidate_group_fail = {"group_balanced_error_rate": 0.306}
    assert evaluate_gate(
        baseline_metrics, candidate_metrics_pass, baseline_group, candidate_group_pass
    )["passed"]
    assert not evaluate_gate(
        baseline_metrics, candidate_metrics_fail, baseline_group, candidate_group_pass
    )["passed"]
    assert not evaluate_gate(
        baseline_metrics, candidate_metrics_pass, baseline_group, candidate_group_fail
    )["passed"]


def test_paired_group_bootstrap_returns_valid_resamples() -> None:
    frame = pd.DataFrame(
        {
            "component_id": ["a", "a", "b", "c", "d"],
            "true_label": ["Normal", "Normal", "Shoplifting", "Normal", "Shoplifting"],
            "baseline_prediction": [
                "Normal",
                "Shoplifting",
                "Shoplifting",
                "Normal",
                "Shoplifting",
            ],
            "candidate_prediction": [
                "Normal",
                "Normal",
                "Shoplifting",
                "Normal",
                "Shoplifting",
            ],
            "baseline_error": [False, True, False, False, False],
            "candidate_error": [False, False, False, False, False],
        }
    )
    bootstrap, summary = paired_group_bootstrap(frame, resamples=50, seed=3)
    assert len(bootstrap) == summary["n_valid_resamples"]
    assert summary["n_valid_resamples"] > 0
    assert summary["n_resamples_requested"] == 50
    assert "delta_macro_f1" in bootstrap.columns
    assert "ci95_low" in summary["delta_macro_f1"]
