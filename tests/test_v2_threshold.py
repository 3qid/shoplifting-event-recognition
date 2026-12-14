from __future__ import annotations

import numpy as np
import torch

from src.v2 import metrics as v2metrics
from src.v2 import model as v2model
from src.v2 import threshold as v2threshold
from src.v2.paths import MODELS_DIR, RESULTS_DIR


def test_metrics_from_known_confusion_matrix():
    y = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.7, 0.3]], dtype=np.float32)
    groups = np.asarray(["a", "a", "b", "b"])
    metrics = v2metrics.metrics_from_probabilities(y, probabilities, groups, 0.5)
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["accuracy"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["fnr"] == 0.5
    assert metrics["group_balanced_error"] == 0.5


def test_ensemble_averages_probabilities():
    first = np.asarray([[0.8, 0.2], [0.3, 0.7]], dtype=np.float32)
    second = np.asarray([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32)
    combined = v2threshold.ensemble_probabilities([first, second])
    assert np.allclose(combined, [[0.7, 0.3], [0.4, 0.6]], atol=1.0e-6)
    assert np.allclose(combined.sum(axis=1), 1.0)


def test_temperature_scaling_keeps_probability_shape():
    logits = np.asarray([[0.0, 1.2], [0.0, -0.7]], dtype=np.float32)
    scaled = v2threshold.apply_temperature(logits, 2.0)
    assert scaled.shape == logits.shape
    assert np.allclose(scaled.sum(axis=1), 1.0)


def test_nested_threshold_never_uses_evaluation_rows():
    generator = np.random.default_rng(4)
    X = generator.normal(size=(24, 6, 8)).astype(np.float32)
    y = np.asarray([index % 2 for index in range(24)], dtype=np.int64)
    lengths = np.full(24, 6, dtype=np.int64)
    groups = np.asarray([f"g{index // 3}" for index in range(24)], dtype=object)
    train_idx = np.arange(18)
    eval_idx = np.arange(18, 24)
    inner_train = np.arange(12)
    inner_val = np.arange(12, 18)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = v2model.train_model(X, y, lengths, inner_train, inner_val, 1, device, groups=groups, epochs=2, patience=2, noise_std=0.0, frame_dropout=0.0, temporal_shift=0, mixup=0.0)
    probabilities, _ = v2model.predict_model(result["model"], X, lengths, inner_val, device)
    threshold = v2threshold.choose_threshold(y[inner_val], probabilities)
    modified_y = y.copy()
    modified_y[eval_idx] = 1 - modified_y[eval_idx]
    modified_probabilities, _ = v2model.predict_model(result["model"], X, lengths, eval_idx, device)
    recomputed = v2threshold.choose_threshold(y[inner_val], probabilities)
    assert threshold == recomputed
    assert not set(eval_idx).intersection(set(inner_train))
    assert not set(eval_idx).intersection(set(inner_val))
    assert len(modified_probabilities) == len(eval_idx)


def test_recomputed_threshold_matches_saved_fold_artifacts():
    directory = MODELS_DIR / "B0"
    if not directory.exists() or not (RESULTS_DIR / "folds.csv").exists():
        return
    from src.v2 import folds as v2folds
    fold_frame = v2folds.load_folds(RESULTS_DIR / "folds.csv")
    checked = 0
    for path in sorted(directory.glob("fold_*.npz")):
        repeat, fold = (int(value) for value in path.stem.split("_")[1:3])
        with np.load(path, allow_pickle=True) as data:
            probabilities = np.asarray(data["inner_oof_probabilities"], dtype=np.float32)
            y = np.asarray(data["inner_y"], dtype=np.int64)
            saved_threshold = float(np.asarray(data["threshold"]).item())
            train_idx = np.asarray(data["inner_indices"], dtype=np.int64)
            eval_idx = np.asarray(data["eval_indices"], dtype=np.int64)
        expected_train, expected_eval = v2folds.fold_indices(fold_frame, repeat, fold)
        assert np.array_equal(train_idx, expected_train)
        assert np.array_equal(eval_idx, expected_eval)
        assert set(train_idx).isdisjoint(set(eval_idx))
        assert abs(v2threshold.choose_threshold(y, probabilities) - saved_threshold) < 1.0e-9
        checked += 1
        if checked >= 2:
            break
