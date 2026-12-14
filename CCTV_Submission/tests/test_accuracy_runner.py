from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal

from src import accuracy_runner as ar
from src.config import CLASS_NAMES


def test_positive_probabilities_supports_one_and_two_dimensional_arrays():
    one_dimensional = np.asarray([0.1, 0.9], dtype=np.float32)
    two_dimensional = np.asarray([[0.8, 0.2], [0.3, 0.7]], dtype=np.float32)

    assert_array_equal(ar.positive_probabilities(one_dimensional), one_dimensional)
    assert_allclose(ar.positive_probabilities(two_dimensional), [0.2, 0.7])


def test_indices_for_threshold_uses_positive_probability():
    probabilities = np.asarray([[0.8, 0.2], [0.4, 0.6]], dtype=np.float32)
    assert_array_equal(ar.indices_for(probabilities, 0.5), [0, 1])
    assert_array_equal(ar.indices_for(probabilities[:, 1], 0.5), [0, 1])


def test_group_balanced_error_averages_group_errors():
    y_true = np.asarray([0, 1, 0, 1])
    y_pred = np.asarray([0, 1, 1, 1])
    groups = np.asarray(["a", "a", "b", "b"])

    assert ar.group_balanced_error(y_true, y_pred, groups) == pytest.approx(0.25)


def test_collate_sequences_pads_and_masks_sequences():
    batch = [
        (
            torch.as_tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
            torch.tensor(0, dtype=torch.long),
        ),
        (
            torch.as_tensor([[5.0, 6.0]], dtype=torch.float32),
            torch.tensor(1, dtype=torch.long),
        ),
    ]
    padded, mask, labels, lengths = ar.collate_sequences(batch)

    assert tuple(padded.shape) == (2, 2, 2)
    assert_array_equal(mask, np.asarray([[True, True], [True, False]]))
    assert labels.tolist() == [0, 1]
    assert_array_equal(lengths, [2, 1])
    assert_allclose(padded[1, 1], [0.0, 0.0])


def test_select_best_uses_validation_rows_only(tmp_path, monkeypatch):
    experiments = pd.DataFrame(
        [
            {
                "experiment_id": "best",
                "stage": "validation",
                "accuracy": 0.9,
                "f1_macro": 0.8,
                "balanced_accuracy": 0.89,
                "roc_auc": 0.92,
                "group_balanced_error": 0.1,
                "threshold": 0.6,
            },
            {
                "experiment_id": "lower",
                "stage": "validation",
                "accuracy": 0.8,
                "f1_macro": 0.75,
                "balanced_accuracy": 0.79,
                "roc_auc": 0.81,
                "group_balanced_error": 0.2,
                "threshold": 0.5,
            },
            {
                "experiment_id": "cv_but_better",
                "stage": "cv",
                "accuracy": 0.99,
                "f1_macro": 0.99,
                "balanced_accuracy": 0.99,
                "roc_auc": 0.99,
                "group_balanced_error": 0.01,
                "threshold": 0.5,
            },
        ]
    )
    csv_path = tmp_path / "experiments.csv"
    selected_path = tmp_path / "selected_model.json"
    experiments.to_csv(csv_path, index=False, lineterminator="\n")
    monkeypatch.setattr(ar, "EXPERIMENTS_CSV", csv_path)
    monkeypatch.setattr(ar, "SELECTED_JSON", selected_path)

    ar.select_best(SimpleNamespace())
    selected = json.loads(selected_path.read_text(encoding="utf-8"))

    assert selected["kind"] == "single"
    assert selected["names"] == ["best"]
    assert selected["threshold"] == pytest.approx(0.6)
    assert selected["validation_metrics"]["accuracy"] == pytest.approx(0.9)


def make_feature_payload(tmp_path, groups: list[str]):
    labels = pd.DataFrame(
        {
            "video_path": ["normal/normal/a.mp4", "shoplifting/shoplifting/b.mp4"],
            "label": [CLASS_NAMES[0], CLASS_NAMES[1]],
            "split": ["train", "validation"],
            "source_group": groups,
        }
    )
    feature_path = tmp_path / "features.npz"
    np.savez_compressed(
        feature_path,
        X=np.zeros((2, 2, 3), dtype=np.float32),
        y=np.asarray([0, 1], dtype=np.int64),
        splits=np.asarray(["train", "validation"]),
        groups=np.asarray(groups),
        paths=labels["video_path"].astype(str).to_numpy(),
        feature_dim=np.int64(3),
        frames_per_video=np.int64(2),
        config_hash=np.asarray("hash"),
    )
    return feature_path, labels


def test_load_features_accepts_matching_manifest(tmp_path, monkeypatch):
    feature_path, labels = make_feature_payload(tmp_path, ["group_a", "group_b"])
    monkeypatch.setattr(ar.pp, "load_manifests", lambda: (labels, {}, {}))

    payload = ar.load_features(feature_path)

    assert_array_equal(payload["y"], [0, 1])
    assert_array_equal(payload["groups"], ["group_a", "group_b"])


def test_load_features_rejects_group_overlap(tmp_path, monkeypatch):
    feature_path, labels = make_feature_payload(tmp_path, ["same_group", "same_group"])
    monkeypatch.setattr(ar.pp, "load_manifests", lambda: (labels, {}, {}))

    with pytest.raises(ValueError, match="Group overlap between train and validation"):
        ar.load_features(feature_path)
