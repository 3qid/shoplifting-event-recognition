import numpy as np
import pytest

from src import train_temporal as tt


def synthetic_split(rows: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.array([0, 1] * (rows // 2), dtype=np.int64)
    groups = np.array([f"g{index // 2}" for index in range(rows)])
    indices = np.arange(rows, dtype=np.int64)
    return y, groups, indices


@pytest.mark.parametrize("strategy", ["group", "stratified_group"])
def test_group_folds_have_no_group_leakage(strategy):
    y, groups, _ = synthetic_split()
    folds = tt.make_group_folds(y, groups, n_splits=3, strategy=strategy, seed=7)

    assert len(folds) == 3
    seen = np.zeros(len(y), dtype=int)
    for train_positions, validation_positions in folds:
        assert not set(groups[train_positions]) & set(groups[validation_positions])
        assert len(np.unique(y[train_positions])) == 2
        assert len(validation_positions) > 0
        seen[validation_positions] += 1
    assert np.all(seen == 1)


def test_inner_validation_is_group_disjoint():
    y, groups, indices = synthetic_split()
    inner_train, inner_validation = tt.split_inner_validation(
        indices, y, groups, validation_fraction=0.2, seed=3
    )

    assert len(inner_validation) > 0
    assert set(inner_train) | set(inner_validation) == set(indices)
    assert not set(inner_train) & set(inner_validation)
    assert not set(groups[inner_train]) & set(groups[inner_validation])
    assert len(np.unique(y[inner_train])) == 2


def test_scaler_fits_on_valid_frames_only():
    X = np.zeros((2, 4, 2), dtype=np.float32)
    mask = np.array(
        [[1, 1, 0, 0], [1, 0, 0, 0]],
        dtype=bool,
    )
    X[0, 0] = [1.0, 2.0]
    X[0, 1] = [3.0, 4.0]
    X[0, 2:] = 999.0
    X[1, 0] = [5.0, 6.0]
    X[1, 1:] = -999.0

    scaler = tt.fit_scaler(X, mask, np.array([0, 1]))
    transformed, transformed_mask = tt.transform_subset(
        X, mask, np.array([0, 1]), scaler
    )

    np.testing.assert_allclose(scaler.mean_, np.array([3.0, 4.0]))
    assert transformed_mask.tolist() == mask.tolist()
    assert np.all(transformed[~transformed_mask] == 0)


def test_dataset_augmentation_keeps_a_valid_frame():
    X = np.ones((1, 4, 2), dtype=np.float32)
    mask = np.array([[1, 1, 0, 0]], dtype=bool)
    dataset = tt.TemporalFeatureDataset(
        X,
        np.array([1]),
        mask,
        augment=True,
        noise_std=0.1,
        frame_dropout=1.0,
    )

    x, returned_mask, label = dataset[0]

    assert label.item() == 1
    assert returned_mask.any()
    assert torch_isfinite(x)


def torch_isfinite(tensor) -> bool:
    return bool(np.isfinite(tensor.numpy()).all())


def test_group_balanced_error():
    y_true = np.array(["Normal", "Normal", "Shoplifting", "Shoplifting"])
    y_pred = np.array(["Normal", "Shoplifting", "Shoplifting", "Shoplifting"])
    groups = np.array(["a", "a", "b", "b"])

    assert tt.group_balanced_error(y_true, y_pred, groups) == pytest.approx(0.25)


def test_selection_key_prefers_macro_f1():
    better = {
        "f1_macro": 0.8,
        "group_balanced_error": 0.3,
        "balanced_accuracy": 0.7,
    }
    worse = {
        "f1_macro": 0.7,
        "group_balanced_error": 0.1,
        "balanced_accuracy": 0.9,
    }
    assert tt.selection_key(better) > tt.selection_key(worse)
